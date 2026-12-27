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
