//! The Premiere Pro ingest pre-work, its presets and its proxy companion,
//! end to end.
//!
//! The fixtures are real files: a variable frame rate H.264 source with two
//! sound tracks, written by the product's own writer, and then read back
//! through the product's own decoders. Nothing here shells out to another
//! program and nothing is asserted against a stored answer.

use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
use disc_library::media_pipeline::mp4::{
    read_sample, read_tracks, AudioTrackSpec, Mp4Brand, Mp4Writer, PcmDepth,
};
use disc_library::media_pipeline::prores::decode_prores_frame;
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};
use disc_library::premiere_ingest;
use disc_library::premiere_ingest::dnxhr::decode_dnxhr_frame;

/// The picture size of the fixture; both are whole pairs of pixels and both
/// are a whole number of macroblocks wide and high.
const WIDTH: usize = 160;
const HEIGHT: usize = 120;
/// The number of pictures the fixture holds.
const FRAMES: usize = 12;
/// The length of every picture in the fixture, in twenty-fifths of a second.
///
/// The list holds three different lengths, so the fixture is a variable frame
/// rate file: the pictures do not all last the same time.
const SOURCE_DURATIONS: [u32; FRAMES] = [1, 1, 2, 1, 1, 3, 1, 2, 1, 1, 1, 2];
/// The rate the fixture's clock runs at.
const SOURCE_RATE: u32 = 25;
/// The sound rate of both fixture tracks.
const SAMPLE_RATE: u32 = 48_000;
/// How late the second sound track starts.
const LATE_LEAD_MS: u64 = 40;

static SCRATCH_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A fresh scratch directory inside the build tree.
fn scratch(label: &str) -> PathBuf {
    let base = std::env::var("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let index = SCRATCH_COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = base.join(format!(
        "premiere-ingest-{label}-{}-{index}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch directory is created");
    dir
}

/// Run one operation and fail the test with the reason when it is refused.
fn run(request: Value) -> Value {
    premiere_ingest::operation(&request)
        .unwrap_or_else(|e| panic!("the operation is refused: {e}\nrequest: {request}"))
}

/// The picture of one frame of the fixture.
fn picture(index: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![0u8; WIDTH * HEIGHT];
    let mut u = vec![128u8; (WIDTH / 2) * (HEIGHT / 2)];
    let mut v = vec![128u8; (WIDTH / 2) * (HEIGHT / 2)];
    for row in 0..HEIGHT {
        for column in 0..WIDTH {
            y[row * WIDTH + column] =
                ((index * 23 + row * 7 + column * 3) % 200 + 20) as u8;
        }
    }
    for sample in 0..u.len() {
        u[sample] = (90 + sample % 50) as u8;
        v[sample] = (170 - sample % 40) as u8;
    }
    (y, u, v)
}

/// The sound of the fixture: a steady tone on both channels of the first
/// track and a slower one on the second.
fn tone(sample_rate: u32, milliseconds: u64, hz: f32, phase: f32) -> Vec<f32> {
    let count = (milliseconds * u64::from(sample_rate) / 1_000) as usize;
    (0..count)
        .map(|index| {
            let time = index as f32 / sample_rate as f32;
            (time * hz * std::f32::consts::TAU + phase).sin() * 0.5
        })
        .collect()
}

/// Write the variable frame rate source the operation works on.
///
/// The file holds H.264 pictures of three different lengths and two sound
/// tracks: a stereo track that starts with the picture and a mono track that
/// starts forty milliseconds later.
fn build_source(path: &Path) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, SOURCE_RATE, 4_000);
    config.keyframe_interval = SOURCE_RATE;
    let mut encoder = RealH264Encoder::with_config(config);

    let mut writer =
        Mp4Writer::create(path, WIDTH as u32, HEIGHT as u32, SOURCE_RATE, &MediaTags::default(), &[])
            .expect("the source writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_config(encoder.avcc_record());
    writer.set_picture_rate(SOURCE_RATE, 1)
        .expect("the source clock runs at twenty-five");

    let total_ms = u64::from(SOURCE_DURATIONS.iter().sum::<u32>()) * 1_000 / u64::from(SOURCE_RATE);
    let stereo = writer.add_audio(AudioTrackSpec::pcm(
        "Dialogue",
        *b"eng",
        SAMPLE_RATE,
        2,
        PcmDepth::Bits16,
    ));
    let mono = writer.add_audio(AudioTrackSpec::pcm(
        "Commentary",
        *b"fra",
        SAMPLE_RATE,
        1,
        PcmDepth::Bits24,
    ));
    writer.set_audio_frame_samples(stereo, 1_024);
    writer.set_audio_frame_samples(mono, 1_024);
    writer.set_audio_lead_ms(mono, LATE_LEAD_MS);

    for index in 0..FRAMES {
        let (y, u, v) = picture(index);
        let (coded, _receipt) = encoder.encode_yuv420p(
            &topology,
            &y,
            &u,
            &v,
            index as u64 * 1_000_000 / u64::from(SOURCE_RATE),
            index == 0,
        );
        writer
            .write_video_sample(&coded.avcc_sample, coded.keyframe)
            .expect("the source picture is written");
    }
    writer
        .set_video_durations(&SOURCE_DURATIONS)
        .expect("the picture lengths are set");

    let stereo_samples: Vec<_> = tone(SAMPLE_RATE, total_ms, 440.0, 0.0)
        .into_iter().flat_map(|sample| [sample, -sample]).collect();
    let mono_samples = tone(SAMPLE_RATE, total_ms - LATE_LEAD_MS, 220.0, 0.25);
    writer.write_pcm_samples(stereo, &stereo_samples).unwrap();
    writer.write_pcm_samples(mono, &mono_samples).unwrap();

    writer.finish().expect("the source file is finished");
}

/// The picture track of a written file.
fn video_track(path: &Path) -> disc_library::media_pipeline::mp4::Mp4Track {
    let tracks = read_tracks(path).unwrap_or_else(|e| panic!("{} reads: {e}", path.display()));
    tracks
        .into_iter()
        .find(|track| track.is_video())
        .unwrap_or_else(|| panic!("{} holds no video track", path.display()))
}

/// The sound tracks of a written file.
fn audio_tracks(path: &Path) -> Vec<disc_library::media_pipeline::mp4::Mp4Track> {
    let tracks = read_tracks(path).unwrap_or_else(|e| panic!("{} reads: {e}", path.display()));
    tracks.into_iter().filter(|track| track.is_audio()).collect()
}

/// The first picture of a written file.
fn first_sample(path: &Path, track: &disc_library::media_pipeline::mp4::Mp4Track) -> Vec<u8> {
    let mut file = fs::File::open(path).expect("the written file opens");
    read_sample(&mut file, track, 0).expect("the first picture reads")
}

/// The header of a wave file, read back from the bytes.
fn read_wav(path: &Path) -> (u16, u16, u32, u16, Vec<u8>) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{} reads: {e}", path.display()));
    assert_eq!(&bytes[0..4], b"RIFF", "{} is not a wave file", path.display());
    assert_eq!(&bytes[8..12], b"WAVE", "{} is not a wave file", path.display());
    assert_eq!(&bytes[12..16], b"fmt ", "{} has no format chunk", path.display());
    let format = u16::from_le_bytes([bytes[20], bytes[21]]);
    let channels = u16::from_le_bytes([bytes[22], bytes[23]]);
    let rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let bits = u16::from_le_bytes([bytes[34], bytes[35]]);
    assert_eq!(&bytes[36..40], b"data", "{} has no data chunk", path.display());
    let data = bytes[44..].to_vec();
    (format, channels, rate, bits, data)
}

#[test]
fn linked_render_preserves_sowt_in24_and_wav_sample_bytes() {
    use disc_library::disc_mastering::aac_dec::{open_mp4_media_stream, DecodedMp4Audio};
    let dir = scratch("linked");
    let source = dir.join("source.mov");
    let master = dir.join("master.mov");
    let proxy = dir.join("proxy.mov");
    build_source(&source);
    let mut bytes = fs::read(&source).unwrap();
    let audio = audio_tracks(&source);
    let first = audio[0].offsets[0] as usize;
    let second = audio[1].offsets[0] as usize;
    // Independently authored bytes, so matching reader and writer mistakes
    // cannot cancel. Make the second track little-endian via enda.
    let sowt = [0x34, 0x12, 0xcc, 0xed, 0x00, 0x80, 0xff, 0x7f];
    let in24_le = [
        0x56, 0x34, 0x12, 0xaa, 0xcb, 0xed, 0, 0, 0x80, 0xff, 0xff, 0x7f,
    ];
    let in24_be = [
        0x12, 0x34, 0x56, 0xed, 0xcb, 0xaa, 0x80, 0, 0, 0x7f, 0xff, 0xff,
    ];
    bytes[first..first + sowt.len()].copy_from_slice(&sowt);
    let flag = bytes.windows(4).position(|w| w == b"enda").unwrap() + 4;
    bytes[flag..flag + 2].copy_from_slice(&[0, 1]);
    for (offset, size) in audio[1].offsets.iter().zip(&audio[1].sizes) {
        let at = *offset as usize;
        for sample in bytes[at..at + *size as usize].chunks_exact_mut(3) {
            sample.reverse();
        }
    }
    bytes[second..second + in24_le.len()].copy_from_slice(&in24_le);
    fs::write(&source, &bytes).unwrap();

    let mut stream = open_mp4_media_stream(&source).unwrap();
    let Some(DecodedMp4Audio::Pcm(decoded)) = stream.take_audio() else {
        panic!("expected PCM")
    };
    assert_eq!(
        &decoded.samples[..4],
        &[0x1234, -0x1234, -32768, 32767].map(|n| n as f32 / 32768.0)
    );

    let report = run(json!({
        "action": "render", "input": source, "output": master, "proxy_output": proxy,
        "output_dir": dir.join("stems"), "proxy_scale": "half", "frame_rate": "24",
        "preset": "h264_vbr_2pass_1080p"
    }));
    assert_eq!(report["proxy"]["relink"]["master"], json!(master));
    assert_eq!(report["proxy"]["output_frames"], report["output_frames"]);
    assert_eq!(report["stems"]["duration_ms"], report["duration_ms"]);
    assert_eq!(
        video_track(&master).sample_durations,
        video_track(&proxy).sample_durations
    );
    assert_eq!(video_track(&proxy).width, WIDTH as u32 / 2);
    let delay = (LATE_LEAD_MS * u64::from(SAMPLE_RATE) / 1000) as usize * 3;
    for path in [&master, &proxy] {
        let tracks = audio_tracks(path);
        assert_eq!(tracks.len(), 2);
        assert_eq!(tracks[0].codec, "sowt");
        assert_eq!(tracks[1].codec, "in24");
        assert_eq!(tracks[0].duration_ticks, 17 * 2000); // exact 17/24 second
        assert_eq!(tracks[1].duration_ticks, tracks[0].duration_ticks);
        assert_eq!(&first_sample(path, &tracks[0])[..8], &sowt);
        let wide = first_sample(path, &tracks[1]);
        assert!(wide[..delay].iter().all(|&b| b == 0));
        assert_eq!(&wide[delay..delay + 12], &in24_be);
        assert!(fs::read(path).unwrap().windows(6).any(|b| b == b"enda\0\0"));
    }
    let files = &report["stems"]["files"];
    let (_, _, _, bits, wav16) = read_wav(Path::new(files[0]["file"].as_str().unwrap()));
    assert_eq!(bits, 24);
    assert_eq!(
        &wav16[..12],
        &[0, 0x34, 0x12, 0, 0xcc, 0xed, 0, 0, 0x80, 0, 0xff, 0x7f]
    );
    let (_, _, _, bits, wav24) = read_wav(Path::new(files[1]["file"].as_str().unwrap()));
    assert_eq!(bits, 24);
    assert_eq!(&wav24[delay..delay + 12], &in24_le);
    assert_eq!(wav24.len(), 17 * 2000 * 3);
    assert!(!fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .any(|entry| entry.path().extension().is_some_and(|e| e == "yuv")));
}

#[test]
fn b_frame_ctts_ticks_drive_the_decoder_and_cfr_plan() {
    use disc_library::disc_mastering::aac_dec::open_mp4_video_stream;
    use disc_library::media_pipeline::quality::{busy_scene, encode_scene_to_mp4};
    use premiere_ingest::cfr::{analyze_source, plan_constant_rate, FrameRate};
    let path = scratch("bframes").join("reordered.mp4");
    let mut config = H264EncoderConfig::new(160, 128, 25, 600);
    config.b_frames = 1;
    encode_scene_to_mp4(&busy_scene, 12, 160, 128, config, &path).unwrap();
    let track = video_track(&path);
    assert_eq!(track.sample_delta, 1000);
    assert!(track.composition_offsets.iter().any(|&n| n >= 1000));
    let timing = analyze_source(&path).unwrap();
    assert_eq!(
        timing.tick_pts,
        (0..12).map(|n| n * 1000).collect::<Vec<_>>()
    );
    assert_eq!(timing.tick_durations, vec![1000; 12]);
    assert!(!timing.variable_frame_rate);
    let plan = plan_constant_rate(&timing, FrameRate::whole(25)).unwrap();
    assert_eq!(plan.mapping, (0..12).collect::<Vec<_>>());
    let mut stream = open_mp4_video_stream(&path).unwrap();
    for i in 0..12 {
        let frame = stream.next_frame().unwrap().unwrap();
        assert_eq!((frame.pts_ms, frame.duration_ms), (i * 40, 40));
    }
    assert!(stream.next_frame().unwrap().is_none());
}

#[test]
fn signed_ctts_preserves_negative_pts_and_uses_the_track_end() {
    use disc_library::disc_mastering::aac_dec::open_mp4_video_stream;
    use premiere_ingest::cfr::{analyze_source, plan_constant_rate, FrameRate};
    let path = scratch("signed").join("signed.mp4");
    let mut writer = Mp4Writer::create(
        &path,
        WIDTH as u32,
        HEIGHT as u32,
        25,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(WIDTH, HEIGHT, 25, 800));
    writer.set_video_config(encoder.avcc_record());
    for (index, offset) in [0, 2, 0, -2].into_iter().enumerate() {
        let (y, u, v) = picture(index);
        let (sample, _) =
            encoder.encode_yuv420p(&topo, &y, &u, &v, index as u64 * 40000, index == 0);
        writer
            .write_video_sample_at(&sample.avcc_sample, sample.keyframe, offset)
            .unwrap();
    }
    writer.finish().unwrap();
    // Author v1 offsets directly in media ticks. Absolute PTS in decode
    // order are -700, 2400, -200, 800. Two distinct points precede zero.
    let mut bytes = fs::read(&path).unwrap();
    let at = bytes.windows(4).position(|b| b == b"ctts").unwrap() + 4;
    bytes[at] = 1;
    for (i, offset) in [-700i32, 1400, -2200, -2200].into_iter().enumerate() {
        let pos = at + 12 + 8 * i;
        bytes[pos..pos + 4].copy_from_slice(&offset.to_be_bytes());
    }
    fs::write(&path, bytes).unwrap();
    let timing = analyze_source(&path).unwrap();
    assert_eq!(timing.tick_pts, [0, 500, 1500, 3100]);
    assert_eq!(timing.tick_durations, [500, 1000, 1600, 900]);
    assert_eq!(timing.duration_ms, 160);
    assert_eq!(
        plan_constant_rate(&timing, FrameRate::whole(25))
            .unwrap()
            .mapping,
        [0, 1, 2, 2]
    );
    let stream = open_mp4_video_stream(&path).unwrap();
    assert_eq!(
        stream.display_timings(),
        &[(0, 20), (20, 40), (60, 64), (124, 36)]
    );
}

#[test]
fn cfr_lock_finds_the_variable_rate_and_writes_a_constant_rate_mezzanine() {
    let dir = scratch("cfr");
    let source = dir.join("source.mp4");
    build_source(&source);

    let analysis = run(json!({"action": "analyze", "input": source.to_string_lossy()}));
    assert_eq!(analysis["variable_frame_rate"], json!(true));
    assert_eq!(analysis["frames"], json!(FRAMES));
    assert!(
        analysis["distinct_frame_durations"].as_u64().unwrap_or(0) > 1,
        "the source holds three picture lengths, so the analysis must name more than one"
    );
    assert_eq!(analysis["nominal_frame_rate"], json!("25"));
    assert_eq!(analysis["duration_ms"], json!(680));

    let plan = run(json!({
        "action": "plan",
        "input": source.to_string_lossy(),
        "frame_rate": "24",
    }));
    assert_eq!(plan["frame_rate"], json!("24"));
    assert_eq!(plan["source_frames"], json!(FRAMES));
    // The fixture lasts six hundred and eighty milliseconds, which is
    // seventeen pictures at twenty-four frames a second.
    assert_eq!(plan["output_frames"], json!(17));
    assert_eq!(plan["output_duration_ms"], json!(709));

    // A request that names no frame rate is locking the picture to the rate
    // it was shot at.
    let native = run(json!({
        "action": "plan",
        "input": source.to_string_lossy(),
    }));
    assert_eq!(native["frame_rate"], json!("25"));

    let output = dir.join("locked.mov");
    let rendered = run(json!({
        "action": "render",
        "input": source.to_string_lossy(),
        "output": output.to_string_lossy(),
        "codec": "prores_422",
        "frame_rate": "24",
    }));
    assert_eq!(rendered["output_frames"], json!(17));
    assert_eq!(rendered["frame_rate"], json!("24"));
    assert_eq!(rendered["source_variable_frame_rate"], json!(true));
    assert!(output.is_file(), "the mezzanine is written");

    let track = video_track(&output);
    assert_eq!(track.sizes.len(), 17);
    let lengths: BTreeSet<u32> = track.sample_durations.iter().copied().collect();
    assert_eq!(
        lengths.len(),
        1,
        "the mezzanine must be constant frame rate, its lengths are {:?}",
        track.sample_durations
    );
}

#[test]
fn prores_and_dnxhr_mezzanines_are_files_of_their_own_format() {
    let dir = scratch("codecs");
    let source = dir.join("source.mp4");
    build_source(&source);

    // ProRes: the file carries the ProRes sample entry and every picture
    // decodes as a ProRes picture of the right size.
    let prores = dir.join("master.mov");
    let report = run(json!({
        "action": "render",
        "input": source.to_string_lossy(),
        "output": prores.to_string_lossy(),
        "codec": "prores_422",
    }));
    assert_eq!(report["codec"], json!("prores_422"));
    assert_eq!(report["bit_depth"], json!(10));
    let track = video_track(&prores);
    assert_eq!(track.codec, "apcn", "ProRes 422 carries the apcn entry");
    let frame = first_sample(&prores, &track);
    assert_eq!(&frame[4..8], b"icpf", "the picture is a ProRes picture");
    let decoded = decode_prores_frame(&frame).expect("the ProRes picture decodes");
    assert_eq!(decoded.width, WIDTH);
    assert_eq!(decoded.height, HEIGHT);
    assert_eq!(decoded.y10.len(), WIDTH * HEIGHT);

    // DNxHR: the file carries the DNxHR sample entry and every picture is a
    // VC-3 frame that names its own coding identifier.
    let dnxhr = dir.join("master_dnxhr.mov");
    let report = run(json!({
        "action": "render",
        "input": source.to_string_lossy(),
        "output": dnxhr.to_string_lossy(),
        "codec": "dnxhr_hq",
    }));
    assert_eq!(report["codec"], json!("dnxhr_hq"));
    let track = video_track(&dnxhr);
    assert_eq!(track.codec, "AVdh", "DNxHR HQ carries the AVdh entry");
    let frame = first_sample(&dnxhr, &track);
    assert_eq!(frame[4], 0x03, "the picture is a DNxHR picture");
    let cid = u32::from_be_bytes([frame[0x28], frame[0x29], frame[0x2a], frame[0x2b]]);
    assert_eq!(cid, 1272, "DNxHR HQ is coding identifier 1272");
    let decoded = decode_dnxhr_frame(&frame).expect("the DNxHR picture decodes");
    assert_eq!(decoded.width, WIDTH);
    assert_eq!(decoded.height, HEIGHT);
    assert_eq!(decoded.cid, 1272);
    assert_eq!(decoded.y.len(), WIDTH * HEIGHT);

    // The ten bit DNxHR path keeps its depth in the header and in the
    // decoded picture.
    let hqx = dir.join("master_hqx.mov");
    let report = run(json!({
        "action": "render",
        "input": source.to_string_lossy(),
        "output": hqx.to_string_lossy(),
        "codec": "dnxhr_hqx",
    }));
    assert_eq!(report["codec"], json!("dnxhr_hqx"));
    assert_eq!(report["bit_depth"], json!(10));
    let track = video_track(&hqx);
    let frame = first_sample(&hqx, &track);
    let cid = u32::from_be_bytes([frame[0x28], frame[0x29], frame[0x2a], frame[0x2b]]);
    assert_eq!(cid, 1271, "DNxHR HQX is coding identifier 1271");
    let decoded = decode_dnxhr_frame(&frame).expect("the ten bit picture decodes");
    assert_eq!(decoded.bit_depth, 10);
    assert_eq!(decoded.cid, 1271);
    assert_eq!(decoded.y.len(), WIDTH * HEIGHT);
}

#[test]
fn the_presets_drive_the_native_encoder_with_the_bitrate_they_name() {
    let dir = scratch("presets");
    let source = dir.join("source.mp4");
    build_source(&source);

    let low = dir.join("low.mp4");
    let low_report = run(json!({
        "action": "render",
        "input": source.to_string_lossy(),
        "output": low.to_string_lossy(),
        "preset": "h264_vbr_1pass_1080p",
        "rate_control": "vbr_1pass",
        "target_bitrate": 120,
        "max_bitrate": 200,
    }));
    assert_eq!(low_report["rate_control"]["mode"], json!("vbr_1pass"));
    assert_eq!(low_report["rate_control"]["target_bitrate_kbps"], json!(120));
    assert_eq!(low_report["rate_control"]["max_bitrate_kbps"], json!(200));

    let high = dir.join("high.mp4");
    let high_report = run(json!({
        "action": "render",
        "input": source.to_string_lossy(),
        "output": high.to_string_lossy(),
        "rate_control": "vbr_1pass",
        "target_bitrate": 6_000,
        "max_bitrate": 9_000,
    }));
    assert_eq!(high_report["rate_control"]["mode"], json!("vbr_1pass"));
    // A rate control is the H.264 encoder's control, so a request that asks
    // for one without naming a codec is asking for the H.264 mezzanine.
    assert_eq!(high_report["codec"], json!("h264"));
    assert!(
        high_report["bytes"].as_u64().unwrap_or(0) > low_report["bytes"].as_u64().unwrap_or(0),
        "a higher target bitrate must spend more bits: {} against {}",
        high_report["bytes"],
        low_report["bytes"]
    );
    assert!(
        high_report["bitrate_kbps"].as_u64().unwrap_or(0)
            > low_report["bitrate_kbps"].as_u64().unwrap_or(0),
        "the measured bitrate must follow the target: {} against {}",
        high_report["bitrate_kbps"],
        low_report["bitrate_kbps"]
    );

    // The two pass rate control measures the pictures first, so its file is
    // not the same file the one pass control writes.
    let two = dir.join("two.mp4");
    let two_report = run(json!({
        "action": "render",
        "input": source.to_string_lossy(),
        "output": two.to_string_lossy(),
        "rate_control": "vbr_2pass",
        "target_bitrate": 6_000,
        "max_bitrate": 9_000,
    }));
    assert_eq!(two_report["rate_control"]["mode"], json!("vbr_2pass"));
    assert_eq!(two_report["codec"], json!("h264"));
    assert!(two.is_file());
    let two_digest = digest_of(&two);
    let one_digest = digest_of(&high);
    assert_ne!(
        two_digest, one_digest,
        "the two pass rate control must not write the one pass file again"
    );

    // The native encoder wrote all three files as H.264 pictures.
    for path in [&low, &high, &two] {
        let track = video_track(path);
        assert_eq!(
            track.codec, "avc1",
            "{} must hold H.264 pictures",
            path.display()
        );
    }

    // Every H.264 mezzanine holds the locked picture count at one picture
    // length, so the file is a constant frame rate file of the locked
    // duration and not a shorter one.
    let locked = run(json!({
        "action": "plan",
        "input": source.to_string_lossy(),
    }));
    let locked_frames = locked["output_frames"].as_u64().unwrap_or(0);
    assert_eq!(locked_frames, 17);
    for path in [&low, &high, &two] {
        let track = video_track(path);
        assert_eq!(
            track.sizes.len() as u64,
            locked_frames,
            "{} must hold the locked picture count",
            path.display()
        );
        let lengths: BTreeSet<u32> = track.sample_durations.iter().copied().collect();
        assert_eq!(
            lengths.len(),
            1,
            "{} must be constant frame rate, its lengths are {:?}",
            path.display(),
            track.sample_durations
        );
    }

    // A constant rate factor is a different rate control and names itself.
    let crf = dir.join("crf.mp4");
    let crf_report = run(json!({
        "action": "render",
        "input": source.to_string_lossy(),
        "output": crf.to_string_lossy(),
        "rate_control": "crf",
        "crf": 20,
    }));
    assert_eq!(crf_report["rate_control"]["mode"], json!("crf"));
    assert_eq!(crf_report["rate_control"]["crf"], json!(20));
    assert!(crf.is_file());
}

#[test]
fn the_stems_are_cut_against_the_picture_timeline() {
    let dir = scratch("stems");
    let source = dir.join("source.mp4");
    build_source(&source);
    // The source carries two sound tracks, and both are cut.
    assert_eq!(
        audio_tracks(&source).len(),
        2,
        "the source carries two sound tracks"
    );

    let report = run(json!({
        "action": "split",
        "input": source.to_string_lossy(),
        "output_dir": dir.join("stems").to_string_lossy(),
        "stem_layout": "track",
    }));
    assert_eq!(report["layout"], json!("track"));
    assert_eq!(report["tracks"], json!(2));
    let files = report["files"].as_array().expect("the split names its files");
    assert_eq!(files.len(), 2, "one file per sound track");
    assert_eq!(files[0]["channels"], json!(2));
    assert_eq!(files[1]["channels"], json!(1));

    // The first track starts with the picture, so its stem starts with sound.
    let first = PathBuf::from(files[0]["file"].as_str().unwrap());
    let (format, channels, rate, bits, data) = read_wav(&first);
    assert_eq!(format, 1, "the stem is uncompressed");
    assert_eq!(channels, 2);
    assert_eq!(rate, SAMPLE_RATE);
    assert_eq!(bits, 24);
    // The stem runs for as long as the picture does.
    let expected = 680u64 * u64::from(SAMPLE_RATE) / 1_000;
    assert_eq!(data.len() as u64, expected * 2 * 3);

    // The second track starts forty milliseconds late, so its stem holds
    // silence for that long and then carries the sound.
    let second = PathBuf::from(files[1]["file"].as_str().unwrap());
    let (_, channels, _, _, data) = read_wav(&second);
    assert_eq!(channels, 1);
    let silence = (0..(LATE_LEAD_MS * u64::from(SAMPLE_RATE) / 1_000) as usize)
        .any(|index| data[index * 3..index * 3 + 3] != [0, 0, 0]);
    assert!(
        !silence,
        "the late track must be held back by silence for the delay"
    );

    // One file per channel writes every channel on its own.
    let per_channel = dir.join("channels");
    let report = run(json!({
        "action": "split",
        "input": source.to_string_lossy(),
        "output_dir": per_channel.to_string_lossy(),
        "stem_layout": "channel",
    }));
    assert_eq!(report["layout"], json!("channel"));
    let files = report["files"].as_array().expect("the split names its files");
    assert_eq!(files.len(), 3, "two channels of the first track and one of the second");
    for file in files {
        let (_, channels, _, _, _) = read_wav(PathBuf::from(file["file"].as_str().unwrap()).as_path());
        assert_eq!(channels, 1, "a channel file holds one channel");
    }
}

#[test]
fn the_proxy_companion_relinks_to_the_master() {
    let dir = scratch("proxy");
    let source = dir.join("source.mp4");
    build_source(&source);

    let master = dir.join("master.mov");
    let master_report = run(json!({
        "action": "render",
        "input": source.to_string_lossy(),
        "output": master.to_string_lossy(),
        "codec": "prores_422",
    }));
    assert_eq!(master_report["width"], json!(WIDTH as u64));

    let proxy = dir.join("edit.mov");
    let proxy_report = run(json!({
        "action": "proxy",
        "input": source.to_string_lossy(),
        "output": proxy.to_string_lossy(),
        "proxy_scale": "half",
    }));
    assert_eq!(proxy_report["proxy_scale"], json!("half"));
    assert_eq!(proxy_report["width"], json!((WIDTH / 2) as u64));
    assert_eq!(proxy_report["height"], json!((HEIGHT / 2) as u64));
    assert_eq!(
        proxy_report["output_frames"], master_report["output_frames"],
        "the proxy holds the same number of pictures as the master, so it relinks"
    );

    let master_track = video_track(&master);
    let proxy_track = video_track(&proxy);
    assert_eq!(proxy_track.sizes.len(), master_track.sizes.len());
    assert_eq!(proxy_track.width, (WIDTH / 2) as u32);
    assert_eq!(proxy_track.height, (HEIGHT / 2) as u32);
    assert!(
        proxy_track.codec.starts_with("apc"),
        "the proxy is cut frame by frame, its entry is {}",
        proxy_track.codec
    );
}

#[test]
fn the_resource_modes_change_the_work_and_not_the_pictures() {
    let dir = scratch("modes");
    let source = dir.join("source.mp4");
    build_source(&source);

    let mut sizes = Vec::new();
    for mode in ["standard", "performance", "yolo"] {
        let status = run(json!({"action": "status", "resource_mode": mode}));
        assert_eq!(status["resource_mode"], json!(mode));
        assert!(status["workers"].as_u64().unwrap_or(0) >= 1);

        let output = dir.join(format!("{mode}.mov"));
        let report = run(json!({
            "action": "render",
            "input": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "codec": "prores_422",
            "resource_mode": mode,
        }));
        assert_eq!(report["resource_mode"], json!(mode));
        sizes.push(fs::read(&output).expect("the mezzanine reads").len());
    }
    assert_eq!(
        sizes[0], sizes[1],
        "the standard and performance modes write the same pictures"
    );
    assert_eq!(
        sizes[1], sizes[2],
        "the performance and yolo modes write the same pictures"
    );

    let standard = run(json!({"action": "status", "resource_mode": "standard"}));
    let yolo = run(json!({"action": "status", "resource_mode": "yolo"}));
    assert!(
        yolo["workers"].as_u64().unwrap_or(0) >= standard["workers"].as_u64().unwrap_or(0),
        "the yolo mode never runs less work at once than the standard mode"
    );
}

#[test]
fn the_operation_refuses_what_it_cannot_do() {
    let dir = scratch("refusals");
    let source = dir.join("source.mp4");
    build_source(&source);

    let refused = premiere_ingest::operation(&json!({"action": "transcode"}))
        .expect_err("an unknown action is refused");
    assert!(refused.contains("unknown action"), "{refused}");

    let refused = premiere_ingest::operation(&json!({"action": "analyze"}))
        .expect_err("a missing input is refused");
    assert!(refused.contains("input"), "{refused}");

    let refused = premiere_ingest::operation(&json!({
        "action": "analyze",
        "input": dir.join("absent.mp4").to_string_lossy(),
    }))
    .expect_err("a missing file is refused");
    assert!(refused.contains("not a file"), "{refused}");

    let refused = premiere_ingest::operation(&json!({
        "action": "render",
        "input": source.to_string_lossy(),
        "codec": "h265",
    }))
    .expect_err("an unknown codec is refused");
    assert!(refused.contains("unknown codec"), "{refused}");

    let refused = premiere_ingest::operation(&json!({
        "action": "plan",
        "input": source.to_string_lossy(),
        "frame_rate": "0",
    }))
    .expect_err("an unknown frame rate is refused");
    assert!(refused.contains("frame rate"), "{refused}");

    let refused = premiere_ingest::operation(&json!({
        "action": "plan",
        "input": source.to_string_lossy(),
        "frame_rate": "twelve",
    }))
    .expect_err("a frame rate that is not a number is refused");
    assert!(refused.contains("frame rate"), "{refused}");

    let refused = premiere_ingest::operation(&json!({
        "action": "render",
        "input": source.to_string_lossy(),
        "preset": "no_such_preset",
    }))
    .expect_err("an unknown preset is refused");
    assert!(refused.contains("unknown preset"), "{refused}");

    let refused = premiere_ingest::operation(&json!({
        "action": "render",
        "input": source.to_string_lossy(),
        "resource_mode": "turbo",
    }))
    .expect_err("an unknown resource mode is refused");
    assert!(refused.contains("resource_mode"), "{refused}");
}

#[test]
fn the_saved_defaults_accept_only_the_fields_the_operation_reads() {
    let mut values = serde_json::Map::new();
    values.insert("codec".into(), json!("prores_422"));
    values.insert("target_bitrate".into(), json!(8_000));
    values.insert("proxy_scale".into(), json!("quarter"));
    premiere_ingest::validate_defaults(&values).expect("the fields are accepted");

    let mut values = serde_json::Map::new();
    values.insert("action".into(), json!("render"));
    let refused = premiere_ingest::validate_defaults(&values).expect_err("a run field is refused");
    assert!(refused.contains("unknown field"), "{refused}");

    let mut values = serde_json::Map::new();
    values.insert("codec".into(), json!("h265"));
    let refused = premiere_ingest::validate_defaults(&values).expect_err("a bad codec is refused");
    assert!(refused.contains("unknown codec"), "{refused}");

    premiere_ingest::validate_default_field("frame_rate", json!("23.976"))
        .expect("a frame rate is accepted");
    let refused = premiere_ingest::validate_default_field("frame_rate", json!("12.5"))
        .expect_err("a bad frame rate is refused");
    assert!(refused.contains("frame rate"), "{refused}");
}

/// The binary the test drives.
fn binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_disc-library"))
}

/// The digest of a written file, so two files are compared by their
/// content rather than by megabytes of bytes in a failure message.
fn digest_of(path: &Path) -> String {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{} reads: {e}", path.display()));
    format!("sha256:{:x}", Sha256::digest(&bytes))
}

#[test]
fn a_named_preset_reaches_the_encoder_through_the_command_line() {
    let dir = scratch("cli-preset");
    let data = dir.join("data");
    fs::create_dir_all(&data).expect("the data directory is created");
    let exe = binary();
    assert!(exe.is_file(), "the product binary is built at {}", exe.display());
    let source = dir.join("source.mp4");
    build_source(&source);

    // The command line carries the preset through the settings merge, so the
    // preset that is named is the codec and the rate control that run with.
    for (preset, codec, mode) in [
        ("h264_vbr_2pass_1080p", "h264", "vbr_2pass"),
        ("h264_crf_18", "h264", "crf"),
        ("dnxhr_hqx_master", "dnxhr_hqx", ""),
        ("prores_hq_master", "prores_hq", ""),
    ] {
        let output = Command::new(&exe)
            .env("DISC_LIBRARY_DATA", &data)
            .args([
                "--premiere-ingest",
                "render",
                &json!({
                    "input": source,
                    "output": dir.join(format!("{preset}.out")),
                    "preset": preset,
                }).to_string(),
            ])
            .output()
            .expect("the command line runs");
        assert!(
            output.status.success(),
            "the command line failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: Value =
            serde_json::from_slice(&output.stdout).expect("the command line answers with JSON");
        assert_eq!(report["codec"], json!(codec), "the preset {preset} names its codec: {report}");
        if mode.is_empty() {
            assert!(
                report["rate_control"].is_null(),
                "the preset {preset} codes every picture on its own"
            );
        } else {
            assert_eq!(report["rate_control"]["mode"], json!(mode), "the preset {preset} names its rate control");
        }
    }

    // A request that names a rate control without naming a codec is asking
    // for the H.264 encoder, and the command line says so.
    let output = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--premiere-ingest",
            "render",
            &json!({
                "input": source,
                "output": dir.join("rate.mov"),
                "rate_control": "vbr_1pass",
                "target_bitrate": 2000,
            }).to_string(),
        ])
        .output()
        .expect("the command line runs");
    assert!(
        output.status.success(),
        "the command line failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value =
        serde_json::from_slice(&output.stdout).expect("the command line answers with JSON");
    assert_eq!(report["codec"], json!("h264"));
    assert_eq!(report["rate_control"]["mode"], json!("vbr_1pass"));
    assert_eq!(report["rate_control"]["target_bitrate_kbps"], json!(2_000));
}

#[test]
fn flat_mcp_ingest_and_cli_use_the_same_request() {
    let dir = scratch("cli");
    let data = dir.join("data");
    fs::create_dir_all(&data).expect("the data directory is created");
    let exe = binary();
    assert!(
        exe.is_file(),
        "the product binary is built at {}",
        exe.display()
    );

    let output = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--premiere-ingest",
            "status",
            r#"{"resource_mode":"standard"}"#,
        ])
        .output()
        .expect("the command line runs");
    assert!(
        output.status.success(),
        "the command line failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let from_cli: Value =
        serde_json::from_slice(&output.stdout).expect("the command line answers with JSON");
    assert_eq!(from_cli["action"], json!("status"));
    assert_eq!(from_cli["resource_mode"], json!("standard"));

    let from_operation = run(json!({"action": "status", "resource_mode": "standard"}));
    assert_eq!(from_cli["codecs"], from_operation["codecs"]);
    assert_eq!(from_cli["presets"], from_operation["presets"]);
    assert_eq!(from_cli["actions"], from_operation["actions"]);
    assert_eq!(from_cli["workers"], from_operation["workers"]);

    // The served surface answers the same operation.
    let port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a port is free");
        listener.local_addr().expect("the port is known").port()
    };
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\nnormal\noff\n",
    )
    .expect("the settings are written");
    let server = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("the server starts");
    struct Server(Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let mut server = Server(server);
    let key = wait_for_key(&data, &mut server.0);
    let reply = call(
        port,
        &key,
        "premiere_ingest",
        json!({"action": "status", "resource_mode": "standard"}),
    );
    let served = reply
        .pointer("/result/content/0/text")
        .and_then(Value::as_str)
        .and_then(|text| serde_json::from_str::<Value>(text).ok())
        .or_else(|| {
            reply
                .pointer("/result/structuredContent")
                .and_then(|value| value.get("result"))
                .cloned()
        })
        .unwrap_or_else(|| panic!("the served operation answers with a result: {reply}"));
    assert_eq!(served["action"], json!("status"));
    assert_eq!(served["codecs"], from_operation["codecs"]);
    assert_eq!(served["presets"], from_operation["presets"]);

    let source = dir.join("flat request.mov");
    build_source(&source);
    let tools = rpc(port, &key, "tools/list", json!({}));
    let schema = &tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "premiere_ingest")
        .unwrap()["inputSchema"];
    assert_eq!(schema["properties"]["input"]["type"], "string");
    assert_eq!(
        schema["properties"]["action"]["enum"],
        json!(premiere_ingest::ACTIONS)
    );
    for (field, definition) in premiere_ingest::IngestRequest::properties()
        .as_object()
        .unwrap()
    {
        assert_eq!(&schema["properties"][field], definition);
    }
    let analyze = json!({"action": "analyze", "input": source});
    for args in [
        analyze.clone(),
        json!({"input":source}),
        json!({"input":analyze}),
        json!({"request":analyze}),
        json!({"request":analyze.to_string()}),
    ] {
        let reply = call(port, &key, "premiere_ingest", args);
        assert_eq!(reply["result"]["isError"], false, "{reply}");
        let result = &reply["result"]["structuredContent"];
        assert_eq!(result["action"], "analyze");
        assert_eq!(result["input"], json!(source));
        assert_eq!(result["frames"], FRAMES);
    }
    let plan = call(
        port,
        &key,
        "premiere_ingest",
        json!({"input":source, "action":"plan", "frame_rate":"24"}),
    );
    assert_eq!(
        plan["result"]["structuredContent"]["output_frames"], 17,
        "{plan}"
    );
    let dest = dir.join("served.mov");
    let render = call(
        port,
        &key,
        "premiere_ingest",
        json!({
            "input":source, "action":"render", "output":dest, "codec":"prores_422"
        }),
    );
    assert_eq!(render["result"]["isError"], false, "{render}");
    assert_eq!(video_track(&dest).sizes.len(), 17);
    for args in [
        json!({"input":analyze,"action":"status"}),
        json!({"input":source,"request":analyze}),
        json!({"request":{"request":analyze}}),
        json!({"input":source, "action":"analyze", "unexpected":true}),
        json!({"input":source, "action":"analyze", "output":dest}),
        json!({"input":"{\"action\":\"status\"}"}),
    ] {
        let rejected = call(port, &key, "premiere_ingest", args);
        assert_eq!(rejected["result"]["isError"], true, "{rejected}");
    }
}

/// The server's pairing key, once it has written it.
fn wait_for_key(data: &Path, server: &mut Child) -> String {
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        if let Ok(key) = fs::read_to_string(data.join("server.key")) {
            if !key.trim().is_empty() {
                return key.trim().to_owned();
            }
        }
        if let Ok(Some(status)) = server.try_wait() {
            panic!("the server stopped before it wrote its key: {status}");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("the server wrote no key");
}

/// One JSON-RPC call to the served product.
fn call(port: u16, key: &str, tool: &str, input: Value) -> Value {
    rpc(port, key, "tools/call", json!({"name": tool, "arguments": input}))
}

fn rpc(port: u16, key: &str, method: &str, params: Value) -> Value {
    let body = json!({"jsonrpc":"2.0", "id":1, "method":method, "params":params}).to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server connects");
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .expect("the read timeout sets");
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("the request writes");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("the reply reads");
    let text = String::from_utf8_lossy(&raw).to_string();
    let (_, payload) = text
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("the reply has a body: {text}"));
    serde_json::from_str(payload.trim())
        .unwrap_or_else(|e| panic!("the reply is JSON: {e} ({payload})"))
}

#[test]
fn the_operations_widget_declares_the_operation_with_the_fields_it_reads() {
    let widget = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let text = fs::read_to_string(&widget).expect("the operations widget is readable");
    let document: Value = serde_json::from_str(&text).expect("the operations widget is JSON");

    let control = document["controls"]["premiere_ingest"]
        .as_object()
        .expect("the widget declares the premiere ingest control");
    assert!(
        document["controls"]["dvd_remote"].is_object(),
        "upstream dvd_remote control must remain intact after merge"
    );
    assert_eq!(control["label"], json!("Premiere ingest"));
    assert_eq!(
        control["actions"],
        json!(["status", "analyze", "plan", "render", "split", "proxy"])
    );

    // Every field the panel offers is one the operation reads, and every
    // choice the panel offers is one the operation accepts, so the panel
    // cannot reach a value the operation refuses.
    let fields = control["fields"]
        .as_array()
        .expect("the control lists its fields")
        .iter()
        .map(|field| field.as_str().expect("the field is text"))
        .collect::<Vec<&str>>();
    let mut named = BTreeSet::new();
    for field in &fields {
        let (name, rest) = field.split_once(':').expect("the field names a type");
        named.insert(name.to_owned());
        if let Some(choices) = rest.strip_prefix("choice:") {
            let offered = choices.split('|').collect::<Vec<&str>>();
            let accepted: Vec<&str> = match name {
                "frame_rate" => premiere_ingest::FRAME_RATE_CHOICES.to_vec(),
                "codec" => premiere_ingest::CODEC_CHOICES.to_vec(),
                "preset" => premiere_ingest::PRESET_CHOICES.to_vec(),
                "rate_control" => premiere_ingest::RATE_CONTROL_CHOICES.to_vec(),
                "stem_layout" => premiere_ingest::STEM_LAYOUT_CHOICES.to_vec(),
                "proxy_scale" => premiere_ingest::PROXY_SCALE_CHOICES.to_vec(),
                "resource_mode" => premiere_ingest::RESOURCE_MODE_CHOICES.to_vec(),
                other => panic!("the control offers a choice field the operation does not read: {other}"),
            };
            assert_eq!(
                offered, accepted,
                "the panel must offer the choices the operation accepts for {name}"
            );
        }
    }
    for expected in [
        "input",
        "output",
        "proxy_output",
        "output_dir",
        "frame_rate",
        "codec",
        "preset",
        "rate_control",
        "target_bitrate",
        "max_bitrate",
        "crf",
        "stem_layout",
        "proxy_scale",
        "resource_mode",
        "workers",
    ] {
        assert!(
            named.contains(expected),
            "the control must offer the {expected} field"
        );
    }

    // The digest in the widget is the digest of the widget itself.
    let mut body = document.clone();
    let declared = body
        .as_object_mut()
        .expect("the widget is an object")
        .remove("content_digest")
        .expect("the widget names its digest");
    let canonical = serde_json::to_string(&body).expect("the widget is serialisable");
    let digest = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared.as_str().unwrap_or(""), digest);
}

#[test]
fn streaming_audio_stays_within_standard_budget_and_enforces_ceilings() {
    use disc_library::memory_budget::{BudgetPolicy, Ceiling, MemoryCapacity, ResourceMode};
    use premiere_ingest::cfr::{analyze_source, plan_constant_rate, FrameRate};
    use premiere_ingest::stems::{
        audio_streaming_working_bytes, decode_tracks_with_policy, write_tracks_with_policy,
        StemLayout, STREAM_BLOCK_FRAMES,
    };

    // Even for a 4-hour 8-channel track written to master + proxy + stems,
    // streaming working memory stays tiny (< 2 MiB vs > 41 GiB unstreamed).
    let working =
        audio_streaming_working_bytes(8, STREAM_BLOCK_FRAMES, Some(StemLayout::Track), 2, 16_384);
    assert!(
        working < 2 * 1024 * 1024,
        "streaming working set must stay bounded, got {working} bytes"
    );

    let dir = scratch("f2-budget");
    let source = dir.join("source.mov");
    build_source(&source);
    let tracks = read_tracks(&source).expect("tracks read");
    let timing = analyze_source(&source).expect("timing analyzes");
    let rate = FrameRate::whole(24);
    let plan = plan_constant_rate(&timing, rate).expect("plan succeeds");

    // A tight Standard ceiling below the minimum streaming working set must be
    // refused truthfully instead of silently exceeding the R16 ceiling.
    let tight_standard = BudgetPolicy::with_ceiling(
        ResourceMode::Standard,
        MemoryCapacity::new(32u64 << 30, 16u64 << 30, 0, 0, false),
        2u64 << 30,
        Ceiling::Bytes(32 * 1024),
    );
    let file = fs::File::open(&source).expect("source opens");
    let refused = write_tracks_with_policy(
        file,
        &source,
        &tracks,
        &timing,
        rate,
        &plan,
        &tight_standard,
        &mut [],
        Some((dir.join("tight").as_path(), StemLayout::Track)),
    )
    .expect_err("tight Standard ceiling refuses oversized working set");
    assert!(
        refused.contains("ceiling") || refused.contains("budget"),
        "expected memory ceiling error, got: {refused}"
    );

    // Full-track materialization via decode_tracks_with_policy also enforces
    // Standard mode's ceiling rather than allocating unbounded RAM.
    let refused_decode = decode_tracks_with_policy(&source, &tight_standard)
        .expect_err("full-track decode refuses when track exceeds Standard ceiling");
    assert!(
        refused_decode.contains("ceiling"),
        "expected memory ceiling error, got: {refused_decode}"
    );

    // Standard mode on a 32 GiB host (16 GiB ceiling) streams cleanly.
    let standard_32g = BudgetPolicy::new(
        ResourceMode::Standard,
        MemoryCapacity::new(32u64 << 30, 16u64 << 30, 0, 0, false),
    );
    let file = fs::File::open(&source).expect("source opens");
    let (_, report) = write_tracks_with_policy(
        file,
        &source,
        &tracks,
        &timing,
        rate,
        &plan,
        &standard_32g,
        &mut [],
        Some((dir.join("standard_ok").as_path(), StemLayout::Track)),
    )
    .expect("Standard 32 GiB policy streams stems cleanly");
    assert_eq!(report["files"].as_array().map(Vec::len), Some(2));

    // YOLO mode lifts software budget caps even when synthetic capacity is tiny.
    let yolo_policy = BudgetPolicy::with_ceiling(
        ResourceMode::Yolo,
        MemoryCapacity::new(64 * 1024, 64 * 1024, 0, 0, false),
        0,
        Ceiling::Bytes(32 * 1024),
    );
    let file = fs::File::open(&source).expect("source opens");
    let (_, yolo_report) = write_tracks_with_policy(
        file,
        &source,
        &tracks,
        &timing,
        rate,
        &plan,
        &yolo_policy,
        &mut [],
        Some((dir.join("yolo_ok").as_path(), StemLayout::Track)),
    )
    .expect("YOLO lifts software memory caps");
    assert_eq!(yolo_report["files"].as_array().map(Vec::len), Some(2));
}

#[test]
fn numeric_bounds_match_mcp_schema_across_core_presets_defaults_and_registry() {
    use premiere_ingest::presets::{resolve_codec_and_rate, RateControl};
    use premiere_ingest::IngestRequest;

    // Invalid numeric values outside advertised MCP schema bounds must be
    // refused consistently across every surface.
    for (field, bad_val) in [
        ("target_bitrate", json!(0)),
        ("max_bitrate", json!(0)),
        ("crf", json!(52)),
        ("crf", json!(255)),
    ] {
        let mut fields = serde_json::Map::new();
        fields.insert("action".into(), json!("render"));
        fields.insert(field.into(), bad_val.clone());
        assert!(
            IngestRequest::validate_fields(&fields).is_err(),
            "validate_fields must reject {field}={bad_val}"
        );
        assert!(
            premiere_ingest::operation(&Value::Object(fields)).is_err(),
            "operation must reject {field}={bad_val}"
        );
        let mut defaults = serde_json::Map::new();
        defaults.insert(field.into(), bad_val.clone());
        assert!(
            premiere_ingest::validate_defaults(&defaults).is_err(),
            "validate_defaults must reject {field}={bad_val}"
        );
        assert!(
            premiere_ingest::validate_default_field(field, bad_val.clone()).is_err(),
            "validate_default_field must reject {field}={bad_val}"
        );
    }

    // Preset / RateControl construction enforces the exact same bounds.
    assert!(RateControl::parse("vbr_1pass", Some(0), None, None).is_none());
    assert!(RateControl::parse("vbr_1pass", Some(1_000), Some(0), None).is_none());
    assert!(RateControl::parse("vbr_2pass", Some(0), None, None).is_none());
    assert!(RateControl::parse("vbr_2pass", Some(1_000), Some(0), None).is_none());
    assert!(RateControl::parse("crf", None, None, Some(52)).is_none());
    assert!(RateControl::parse("cqp", None, None, Some(52)).is_none());

    let bad_req: IngestRequest = serde_json::from_value(json!({
        "action": "render",
        "rate_control": "crf",
        "crf": 52
    }))
    .expect("request parses");
    assert!(resolve_codec_and_rate(&bad_req).is_err());

    let bad_br: IngestRequest = serde_json::from_value(json!({
        "action": "render",
        "target_bitrate": 0
    }))
    .expect("request parses");
    assert!(resolve_codec_and_rate(&bad_br).is_err());

    // Exact inclusive boundary values (1, 0, 51) are accepted everywhere.
    assert!(RateControl::parse("vbr_1pass", Some(1), Some(1), None).is_some());
    assert!(RateControl::parse("crf", None, None, Some(0)).is_some());
    assert!(RateControl::parse("crf", None, None, Some(51)).is_some());
    for (field, ok_val) in [
        ("target_bitrate", json!(1)),
        ("max_bitrate", json!(1)),
        ("crf", json!(0)),
        ("crf", json!(51)),
    ] {
        let mut fields = serde_json::Map::new();
        fields.insert("action".into(), json!("render"));
        fields.insert(field.into(), ok_val.clone());
        IngestRequest::validate_fields(&fields)
            .unwrap_or_else(|e| panic!("validate_fields should accept {field}={ok_val}: {e}"));
        premiere_ingest::validate_default_field(field, ok_val.clone())
            .unwrap_or_else(|e| panic!("validate_default_field should accept {field}={ok_val}: {e}"));
    }
}

#[test]
fn matroska_source_works_end_to_end_across_analyze_plan_render_proxy_and_split() {
    use disc_library::media_pipeline::aac_lc::encode_aac_lc_frame;
    use disc_library::media_pipeline::mkv::{write_mkv, MkvAudioTrack, MkvPacket, MkvVideoTrack};

    let dir = scratch("f4-mkv");
    let source = dir.join("vfr_source.mkv");

    // Encode H.264 frames with variable durations matching SOURCE_DURATIONS.
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, SOURCE_RATE, 4_000);
    config.keyframe_interval = SOURCE_RATE;
    let mut encoder = RealH264Encoder::with_config(config);

    let mut video_packets = Vec::with_capacity(FRAMES);
    let mut ts_ms = 0u64;
    for (index, &dur_ticks) in SOURCE_DURATIONS.iter().enumerate() {
        let (y, u, v) = picture(index);
        let dur_ms = u64::from(dur_ticks) * 1_000 / u64::from(SOURCE_RATE);
        let (coded, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, ts_ms * 1_000, index == 0);
        video_packets.push(MkvPacket {
            timestamp_ms: ts_ms,
            duration_ms: dur_ms,
            keyframe: coded.keyframe,
            data: coded.avcc_sample,
        });
        ts_ms += dur_ms;
    }
    let total_ms = ts_ms;

    // Track 1: 24-bit little-endian stereo PCM.
    let pcm_samples = tone(SAMPLE_RATE, total_ms, 440.0, 0.0);
    let mut pcm_bytes = Vec::with_capacity(pcm_samples.len() * 2 * 3);
    for s in &pcm_samples {
        let q_l = PcmDepth::Bits24.quantize(*s);
        let q_r = PcmDepth::Bits24.quantize(-*s);
        pcm_bytes.extend_from_slice(&q_l.to_le_bytes()[..3]);
        pcm_bytes.extend_from_slice(&q_r.to_le_bytes()[..3]);
    }
    let pcm_track = MkvAudioTrack {
        codec_id: "A_PCM/INT/LIT".to_owned(),
        codec_private: Vec::new(),
        sample_rate: SAMPLE_RATE,
        channels: 2,
        bit_depth: 24,
        language: *b"eng",
        name: "Dialogue".to_owned(),
        default_track: true,
        codec_delay_ns: 0,
        packets: vec![MkvPacket {
            timestamp_ms: 0,
            duration_ms: total_ms,
            keyframe: true,
            data: pcm_bytes,
        }],
    };

    // Track 2: AAC-LC stereo track encoded by the product's own AAC-LC encoder.
    let aac_pcm: Vec<i16> = tone(SAMPLE_RATE, total_ms, 330.0, 0.1)
        .into_iter()
        .flat_map(|s| {
            let v = (s * 32_767.0).round() as i16;
            [v, v]
        })
        .collect();
    let mut aac_history = vec![[0.0; 1024]; 2];
    let mut aac_packets = Vec::new();
    for (idx, chunk) in aac_pcm.chunks_exact(1024 * 2).enumerate() {
        let au = encode_aac_lc_frame(chunk, &mut aac_history, 2, SAMPLE_RATE, 192);
        aac_packets.push(MkvPacket {
            timestamp_ms: (idx as u64 * 1024 * 1_000) / u64::from(SAMPLE_RATE),
            duration_ms: 21,
            keyframe: true,
            data: au,
        });
    }
    let aac_track = MkvAudioTrack {
        codec_id: "A_AAC".to_owned(),
        codec_private: vec![0x11, 0x90], // 48 kHz, stereo AAC-LC
        sample_rate: SAMPLE_RATE,
        channels: 2,
        bit_depth: 16,
        language: *b"spa",
        name: "Music".to_owned(),
        default_track: false,
        codec_delay_ns: 0,
        packets: aac_packets,
    };

    let video_track_spec = MkvVideoTrack {
        codec_id: "V_MPEG4/ISO/AVC".to_owned(),
        codec_private: encoder.avcc_record(),
        width: WIDTH as u32,
        height: HEIGHT as u32,
        fps: (SOURCE_RATE, 1),
        packets: video_packets,
    };
    write_mkv(&source, Some(&video_track_spec), &[pcm_track, aac_track]).expect("write mkv");

    // 1. Analyze
    let analysis = run(json!({"action": "analyze", "input": source}));
    assert_eq!(analysis["container"], json!("matroska"));
    assert_eq!(analysis["frames"], json!(FRAMES));
    assert_eq!(analysis["variable_frame_rate"], json!(true));
    assert_eq!(analysis["audio_tracks"].as_array().map(Vec::len), Some(2));

    // 2. Plan
    let plan = run(json!({"action": "plan", "input": source, "frame_rate": "24"}));
    assert_eq!(plan["output_frames"], json!(17));

    // 3. Render with linked proxy + stems
    let master = dir.join("mkv_master.mov");
    let proxy = dir.join("mkv_proxy.mov");
    let stems_dir = dir.join("mkv_stems");
    let rendered = run(json!({
        "action": "render",
        "input": source,
        "output": master,
        "proxy_output": proxy,
        "output_dir": stems_dir,
        "codec": "prores_422",
        "frame_rate": "24",
        "proxy_scale": "half",
    }));
    assert_eq!(rendered["output_frames"], json!(17));
    assert_eq!(video_track(&master).sizes.len(), 17);
    assert_eq!(video_track(&proxy).sizes.len(), 17);
    assert_eq!(audio_tracks(&master).len(), 2);
    assert_eq!(audio_tracks(&proxy).len(), 2);
    let master_frame = first_sample(&master, &video_track(&master));
    let decoded = decode_prores_frame(&master_frame).expect("rendered MKV frame decodes as ProRes");
    assert_eq!((decoded.width, decoded.height), (WIDTH, HEIGHT));
    assert_eq!(rendered["stems"]["files"].as_array().map(Vec::len), Some(2));

    // 4. Standalone proxy from MKV
    let standalone_proxy = dir.join("mkv_proxy_only.mov");
    let proxy_report = run(json!({
        "action": "proxy",
        "input": source,
        "output": standalone_proxy,
        "proxy_scale": "half",
        "frame_rate": "24",
    }));
    assert_eq!(proxy_report["output_frames"], json!(17));
    assert_eq!(video_track(&standalone_proxy).width, (WIDTH / 2) as u32);

    // 5. Standalone split from MKV
    let split_dir = dir.join("mkv_split_only");
    let split_report = run(json!({
        "action": "split",
        "input": source,
        "output_dir": split_dir,
        "stem_layout": "track",
        "frame_rate": "24",
    }));
    assert_eq!(split_report["files"].as_array().map(Vec::len), Some(2));
}

#[test]
fn dnxhr_and_prores_mezzanines_decode_in_production_render_and_proxy_paths() {
    let dir = scratch("f4-mezzanine-roundtrip");
    let source = dir.join("source.mov");
    build_source(&source);

    // Produce 8-bit DNxHR HQ, 10-bit DNxHR HQX, and 10-bit ProRes 422 mezzanines.
    let dnxhr_hq = dir.join("dnxhr_hq.mov");
    run(json!({
        "action": "render",
        "input": source,
        "output": dnxhr_hq,
        "codec": "dnxhr_hq",
        "frame_rate": "24",
    }));
    let dnxhr_hqx = dir.join("dnxhr_hqx.mov");
    run(json!({
        "action": "render",
        "input": source,
        "output": dnxhr_hqx,
        "codec": "dnxhr_hqx",
        "frame_rate": "24",
    }));
    let prores_422 = dir.join("prores_422.mov");
    run(json!({
        "action": "render",
        "input": source,
        "output": prores_422,
        "codec": "prores_422",
        "frame_rate": "24",
    }));

    // Production render + linked proxy + stems from 8-bit DNxHR HQ input.
    let from_dnxhr = dir.join("from_dnxhr_hq.mov");
    let from_dnxhr_proxy = dir.join("from_dnxhr_hq_proxy.mov");
    let report = run(json!({
        "action": "render",
        "input": dnxhr_hq,
        "output": from_dnxhr,
        "proxy_output": from_dnxhr_proxy,
        "output_dir": dir.join("dnxhr_stems"),
        "codec": "h264",
        "rate_control": "crf",
        "crf": 20,
        "proxy_scale": "half",
    }));
    assert_eq!(report["output_frames"], json!(17));
    assert_eq!(video_track(&from_dnxhr).codec, "avc1");
    assert_eq!(video_track(&from_dnxhr).sizes.len(), 17);
    assert_eq!(video_track(&from_dnxhr_proxy).width, (WIDTH / 2) as u32);
    assert_eq!(audio_tracks(&from_dnxhr).len(), 2);

    // Production proxy from 10-bit DNxHR HQX input.
    let from_hqx_proxy = dir.join("from_dnxhr_hqx_proxy.mov");
    let hqx_proxy = run(json!({
        "action": "proxy",
        "input": dnxhr_hqx,
        "output": from_hqx_proxy,
        "proxy_scale": "half",
    }));
    assert_eq!(hqx_proxy["output_frames"], json!(17));
    assert_eq!(video_track(&from_hqx_proxy).width, (WIDTH / 2) as u32);

    // Production render from ProRes 422 input to DNxHR SQ.
    let from_prores = dir.join("from_prores_to_dnxhr.mov");
    let prores_rt = run(json!({
        "action": "render",
        "input": prores_422,
        "output": from_prores,
        "codec": "dnxhr_sq",
    }));
    assert_eq!(prores_rt["output_frames"], json!(17));
    assert_eq!(video_track(&from_prores).codec, "AVdh");
    let decoded = decode_dnxhr_frame(&first_sample(&from_prores, &video_track(&from_prores)))
        .expect("DNxHR SQ frame from ProRes input decodes");
    assert_eq!((decoded.width, decoded.height, decoded.cid), (WIDTH, HEIGHT, 1273));
}

#[test]
fn performance_mode_scales_past_eight_cores_and_workers_are_runtime_configurable() {
    use disc_library::memory_budget::ResourceMode;

    // Performance scales to full host CPU capacity with no 8-worker cap.
    assert_eq!(premiere_ingest::worker_count_for_cores(ResourceMode::Standard, 1), 1);
    assert_eq!(premiere_ingest::worker_count_for_cores(ResourceMode::Standard, 16), 8);
    assert_eq!(premiere_ingest::worker_count_for_cores(ResourceMode::Performance, 1), 1);
    assert_eq!(premiere_ingest::worker_count_for_cores(ResourceMode::Performance, 16), 16);
    assert_eq!(premiere_ingest::worker_count_for_cores(ResourceMode::Performance, 32), 32);
    assert_eq!(premiere_ingest::worker_count_for_cores(ResourceMode::Performance, 64), 64);
    assert_eq!(premiere_ingest::worker_count_for_cores(ResourceMode::Yolo, 32), 32);

    // Explicit runtime worker overrides work across Standard, Performance, and YOLO.
    for mode in [ResourceMode::Standard, ResourceMode::Performance, ResourceMode::Yolo] {
        assert_eq!(
            premiere_ingest::resolve_worker_count_for_cores(mode, 16, Some(12)),
            12
        );
        assert_eq!(
            premiere_ingest::resolve_worker_count_for_cores(mode, 16, Some(0)),
            premiere_ingest::worker_count_for_cores(mode, 16)
        );
        assert_eq!(
            premiere_ingest::resolve_worker_count_for_cores(mode, 16, None),
            premiere_ingest::worker_count_for_cores(mode, 16)
        );
    }

    let status = run(json!({
        "action": "status",
        "resource_mode": "performance",
        "workers": 12,
    }));
    assert_eq!(status["workers"], json!(12));

    let dir = scratch("f5-workers");
    let source = dir.join("source.mov");
    build_source(&source);
    let one = dir.join("w1.mov");
    let three = dir.join("w3.mov");
    let r1 = run(json!({
        "action": "render",
        "input": source,
        "output": one,
        "codec": "prores_422",
        "resource_mode": "standard",
        "workers": 1,
    }));
    let r3 = run(json!({
        "action": "render",
        "input": source,
        "output": three,
        "codec": "prores_422",
        "resource_mode": "performance",
        "workers": 3,
    }));
    assert_eq!(r1["workers"], json!(1));
    assert_eq!(r3["workers"], json!(3));
    assert_eq!(digest_of(&one), digest_of(&three));
}

#[test]
fn sub_millisecond_edit_list_delays_preserve_exact_sample_precision() {
    use premiere_ingest::stems::exact_offset_samples;

    // 1. Exact rational tick math without integer-millisecond rounding.
    assert_eq!(
        exact_offset_samples(35, 48_000, 0, 48_000, 17, 48_000, 48_000),
        18,
        "35/48000 - 17/48000 must be exactly 18 samples, not 48 from ms rounding"
    );
    assert_eq!(
        exact_offset_samples(45, 90_000, 0, 48_000, 0, 90_000, 48_000),
        24,
        "0.5 ms on 90 kHz clock must be exactly 24 samples at 48 kHz"
    );
    assert_eq!(
        exact_offset_samples(0, 48_000, 13, 48_000, 0, 48_000, 48_000),
        -13,
        "elst media_start trim must preserve exact sample count"
    );
    assert_eq!(
        exact_offset_samples(0, 24_000, 0, 48_000, 1001, 24_000, 48_000),
        -2002,
        "one 23.976 fps frame delay must be exactly -2002 samples at 48 kHz"
    );

    // 2. End-to-end QuickTime file with mvhd timescale = 48_000, video elst empty
    // edit = 17 ticks (0.354 ms -> rounds to 0 ms), audio elst empty edit = 35 ticks
    // (0.729 ms -> rounds to 1 ms). True relative offset is 18 samples, NOT 48.
    let dir = scratch("f6-subms");
    let source = dir.join("subms.mov");
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, 24, 2_000);
    config.keyframe_interval = 24;
    let mut encoder = RealH264Encoder::with_config(config);

    let mut writer = Mp4Writer::create(
        &source,
        WIDTH as u32,
        HEIGHT as u32,
        24,
        &MediaTags::default(),
        &[],
    )
    .expect("writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_config(encoder.avcc_record());
    writer.set_picture_rate(24, 1).expect("picture rate");
    writer.set_video_delay_ms(17).expect("video delay placeholder");
    let audio_idx = writer.add_audio(AudioTrackSpec::pcm(
        "Impulse",
        *b"eng",
        SAMPLE_RATE,
        1,
        PcmDepth::Bits24,
    ));
    writer.set_audio_lead_ms(audio_idx, 35);

    for i in 0..4usize {
        let (y, u, v) = picture(i);
        let (coded, _) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, i as u64 * 1_000_000 / 24, i == 0);
        writer
            .write_video_sample(&coded.avcc_sample, coded.keyframe)
            .expect("video frame");
    }
    let mut impulse = vec![0.0f32; 8_000];
    impulse[0] = 0.5;
    writer.write_pcm_samples(audio_idx, &impulse).expect("audio");
    writer.finish().expect("finish");

    // Patch mvhd timescale from 1_000 to 48_000 so the written elst empty-edit
    // durations (17 and 35) represent exact 1/48000s ticks instead of ms.
    let mut bytes = fs::read(&source).expect("read mov");
    let mvhd_at = bytes
        .windows(4)
        .position(|w| w == b"mvhd")
        .expect("mvhd box present");
    // mvhd version 0: 4 (type) + 4 (ver/flags) + 4 (creation) + 4 (mod) = +16 for timescale.
    assert_eq!(bytes[mvhd_at + 4], 0, "mvhd version 0");
    assert_eq!(
        u32::from_be_bytes(bytes[mvhd_at + 16..mvhd_at + 20].try_into().unwrap()),
        1_000
    );
    bytes[mvhd_at + 16..mvhd_at + 20].copy_from_slice(&48_000u32.to_be_bytes());
    fs::write(&source, &bytes).expect("write patched mov");

    let tracks = read_tracks(&source).expect("tracks parse");
    let vid = tracks.iter().find(|t| t.is_video()).unwrap();
    let aud = tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!((vid.start_delay_ticks, vid.start_delay_timescale), (17, 48_000));
    assert_eq!((aud.start_delay_ticks, aud.start_delay_timescale), (35, 48_000));

    let split_dir = dir.join("stems");
    let split = run(json!({
        "action": "split",
        "input": source,
        "output_dir": split_dir,
        "stem_layout": "track",
    }));
    let file_entry = &split["files"][0];
    assert_eq!(file_entry["offset_samples"], json!(18));
    let (_, _, _, bits, wav_data) = read_wav(Path::new(file_entry["file"].as_str().unwrap()));
    assert_eq!(bits, 24);
    for sample_idx in 0..18usize {
        assert_eq!(
            &wav_data[sample_idx * 3..sample_idx * 3 + 3],
            &[0, 0, 0],
            "sample {sample_idx} before exact offset 18 must be silent"
        );
    }
    let expected_impulse = PcmDepth::Bits24.quantize(0.5).to_le_bytes();
    assert_eq!(
        &wav_data[18 * 3..18 * 3 + 3],
        &expected_impulse[..3],
        "impulse must land at exact sample 18, not ms-rounded sample 48"
    );

    // Linked render also places the impulse at exact sample 18 in the MOV audio track.
    let rendered = dir.join("rendered.mov");
    run(json!({
        "action": "render",
        "input": source,
        "output": rendered,
        "codec": "prores_422",
    }));
    let out_audio = audio_tracks(&rendered);
    let mut f = fs::File::open(&rendered).expect("open rendered");
    let samples = out_audio[0].read_pcm_samples(&mut f).expect("read rendered pcm");
    assert!(samples[..18].iter().all(|&s| s == 0.0));
    assert!(
        (samples[18] - 0.5).abs() < 1e-4,
        "expected impulse 0.5 at sample 18, got {}",
        samples[18]
    );
}

/// Build a smooth, gradual-motion constant-rate source of `frame_count` pictures
/// at `SOURCE_RATE` (25 fps) so temporal MAD stays well below the scene-cut
/// threshold and H.264 GOP boundaries are driven strictly by keyframe cadence.
fn build_smooth_source(path: &Path, width: usize, height: usize, frame_count: usize) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(width, height, SOURCE_RATE, 2_000);
    config.keyframe_interval = SOURCE_RATE;
    let mut encoder = RealH264Encoder::with_config(config);

    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        SOURCE_RATE,
        &MediaTags::default(),
        &[],
    )
    .expect("smooth source writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_config(encoder.avcc_record());
    writer
        .set_picture_rate(SOURCE_RATE, 1)
        .expect("smooth source rate sets");

    let uv = vec![128u8; (width / 2) * (height / 2)];
    for index in 0..frame_count {
        let phase = index % 80;
        let shift = if phase < 40 { phase } else { 80 - phase };
        let mut y = vec![0u8; width * height];
        for row in 0..height {
            for col in 0..width {
                y[row * width + col] = (24 + ((row * 3 + col * 5) % 150) + shift) as u8;
            }
        }
        let (coded, _) = encoder.encode_yuv420p(
            &topology,
            &y,
            &uv,
            &uv,
            index as u64 * 1_000_000 / u64::from(SOURCE_RATE),
            index == 0,
        );
        writer
            .write_video_sample(&coded.avcc_sample, coded.keyframe)
            .expect("smooth source frame writes");
    }
    writer.finish().expect("smooth source finishes");
}

#[test]
fn ntsc_rational_frame_rates_preserve_h264_timing_bitrate_and_keyframe_cadence() {
    use disc_library::media_pipeline::h264::{parse_avcc_timing_info, BaselineH264Decoder};

    let dir = scratch("ntsc-rational-h264");
    let source = dir.join("smooth_2200ms.mov");
    let (test_w, test_h) = (128usize, 96usize);
    // 55 frames at 25 fps = exact 2.200 seconds, spanning > 2 seconds at 23.976, 29.97, and 59.94 fps.
    build_smooth_source(&source, test_w, test_h, 55);

    for (rate_label, num, den, expected_frames, expected_sync_samples) in [
        ("23.976", 24_000u32, 1_001u32, 53usize, vec![1u32, 25, 49]),
        ("29.97", 30_000u32, 1_001u32, 66usize, vec![1u32, 31, 61]),
        ("59.94", 60_000u32, 1_001u32, 132usize, vec![1u32, 61, 121]),
    ] {
        for rc_mode in ["vbr_1pass", "vbr_2pass"] {
            let out = dir.join(format!("out_{rate_label}_{rc_mode}.mov"));
            let report = run(json!({
                "action": "render",
                "input": source,
                "output": out,
                "codec": "h264",
                "frame_rate": rate_label,
                "rate_control": rc_mode,
                "target_bitrate": 2_000,
                "max_bitrate": 3_000,
            }));
            assert_eq!(report["codec"], json!("h264"));
            assert_eq!(report["frame_rate"], json!(format!("{num}/{den}")));
            assert_eq!(report["output_frames"], json!(expected_frames));

            let track = video_track(&out);
            assert_eq!(track.codec, "avc1");
            assert_eq!(track.timescale, num, "{rate_label} {rc_mode} container timescale");
            assert_eq!(track.sample_delta, den, "{rate_label} {rc_mode} container sample_delta");
            assert_eq!(track.sizes.len(), expected_frames);
            assert!(
                track.sample_durations.iter().all(|&d| d == den),
                "{rate_label} {rc_mode} container sample durations must all be {den}"
            );

            // H.264 SPS VUI timing must match the MP4 container's exact rational rate
            // (num_units_in_tick = 1001, time_scale = 2 * num), not 24000/30000/60000 fps.
            let timing = parse_avcc_timing_info(&track.avcc_record)
                .unwrap_or_else(|| panic!("{rate_label} {rc_mode} avcC must carry VUI timing"));
            assert!(timing.timing_info_present);
            assert!(timing.fixed_frame_rate);
            assert_eq!(timing.num_units_in_tick, den, "{rate_label} {rc_mode} VUI num_units_in_tick");
            assert_eq!(timing.time_scale, num * 2, "{rate_label} {rc_mode} VUI time_scale");
            assert_eq!(
                timing.frame_rate(),
                Some((num, den)),
                "{rate_label} {rc_mode} H.264 stream rate must agree with MP4 container {num}/{den}"
            );

            // 1-second GOP cadence: keyframes at 24 / 30 / 60 frame intervals, not 24000 / 30000 / 60000.
            assert_eq!(
                track.sync_samples, expected_sync_samples,
                "{rate_label} {rc_mode} sync_samples must follow 1-second GOP cadence"
            );

            // Every coded picture decodes cleanly through the product's H.264 decoder.
            let mut dec = BaselineH264Decoder::from_avcc(&track.avcc_record)
                .unwrap_or_else(|e| panic!("{rate_label} {rc_mode} avcC decode init failed: {e}"));
            let mut file = fs::File::open(&out).expect("rendered output opens");
            for sample_idx in 0..track.sizes.len() {
                let sample = read_sample(&mut file, &track, sample_idx)
                    .unwrap_or_else(|e| panic!("{rate_label} {rc_mode} sample {sample_idx} read: {e}"));
                let decoded = dec
                    .decode_avcc_sample(&sample)
                    .unwrap_or_else(|e| panic!("{rate_label} {rc_mode} sample {sample_idx} decode: {e}"));
                assert_eq!((decoded.width, decoded.height), (test_w, test_h));
            }
        }
    }

    // Verify bitrate control actually honors the requested target/max bitrate at 23.976 fps
    // instead of dividing by 24,000 fps and starving every frame by 1000x.
    let low_out = dir.join("ntsc_low.mov");
    let low_report = run(json!({
        "action": "render",
        "input": source,
        "output": low_out,
        "codec": "h264",
        "frame_rate": "23.976",
        "rate_control": "vbr_1pass",
        "target_bitrate": 60,
        "max_bitrate": 100,
    }));
    let high_out = dir.join("ntsc_high.mov");
    let high_report = run(json!({
        "action": "render",
        "input": source,
        "output": high_out,
        "codec": "h264",
        "frame_rate": "23.976",
        "rate_control": "vbr_1pass",
        "target_bitrate": 4_000,
        "max_bitrate": 6_000,
    }));
    assert!(
        high_report["bytes"].as_u64().unwrap_or(0) > low_report["bytes"].as_u64().unwrap_or(0),
        "23.976 fps high bitrate must spend more bits than low bitrate: {} vs {}",
        high_report["bytes"],
        low_report["bytes"]
    );
    assert!(
        high_report["bitrate_kbps"].as_u64().unwrap_or(0)
            > low_report["bitrate_kbps"].as_u64().unwrap_or(0),
        "23.976 fps measured bitrate must follow target: {} vs {}",
        high_report["bitrate_kbps"],
        low_report["bitrate_kbps"]
    );

    // Every 24-frame (1.001 s) sliding window of the constrained low-bitrate 23.976 stream
    // must remain within the 100 kbps ceiling (100_000 * 24 * 1001 / 24_000 = 100_100 bits).
    let low_track = video_track(&low_out);
    let max_window_bits = 100u64 * 1_001;
    for start in 0..=(low_track.sizes.len() - 24) {
        let win_bits: u64 = low_track.sizes[start..start + 24]
            .iter()
            .map(|&s| u64::from(s) * 8)
            .sum();
        assert!(
            win_bits <= max_window_bits,
            "23.976 fps constrained window [{start}..{}] hit {win_bits} bits > {max_window_bits} bits",
            start + 24
        );
    }
}
