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
            y[row * WIDTH + column] = ((index * 23 + row * 7 + column * 3) % 200 + 20) as u8;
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

    let mut writer = Mp4Writer::create(
        path,
        WIDTH as u32,
        HEIGHT as u32,
        SOURCE_RATE,
        &MediaTags::default(),
        &[],
    )
    .expect("the source writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_config(encoder.avcc_record());
    writer
        .set_picture_rate(SOURCE_RATE, 1)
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
        .into_iter()
        .flat_map(|sample| [sample, -sample])
        .collect();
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
    tracks
        .into_iter()
        .filter(|track| track.is_audio())
        .collect()
}

/// The first picture of a written file.
fn first_sample(path: &Path, track: &disc_library::media_pipeline::mp4::Mp4Track) -> Vec<u8> {
    let mut file = fs::File::open(path).expect("the written file opens");
    read_sample(&mut file, track, 0).expect("the first picture reads")
}

/// The header of a wave file, read back from the bytes.
fn read_wav(path: &Path) -> (u16, u16, u32, u16, Vec<u8>) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{} reads: {e}", path.display()));
    assert_eq!(
        &bytes[0..4],
        b"RIFF",
        "{} is not a wave file",
        path.display()
    );
    assert_eq!(
        &bytes[8..12],
        b"WAVE",
        "{} is not a wave file",
        path.display()
    );
    assert_eq!(
        &bytes[12..16],
        b"fmt ",
        "{} has no format chunk",
        path.display()
    );
    let format = u16::from_le_bytes([bytes[20], bytes[21]]);
    let channels = u16::from_le_bytes([bytes[22], bytes[23]]);
    let rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let bits = u16::from_le_bytes([bytes[34], bytes[35]]);
    assert_eq!(
        &bytes[36..40],
        b"data",
        "{} has no data chunk",
        path.display()
    );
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
    assert_eq!(
        low_report["rate_control"]["target_bitrate_kbps"],
        json!(120)
    );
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
            track.codec,
            "avc1",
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
    let files = report["files"]
        .as_array()
        .expect("the split names its files");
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
    let files = report["files"]
        .as_array()
        .expect("the split names its files");
    assert_eq!(
        files.len(),
        3,
        "two channels of the first track and one of the second"
    );
    for file in files {
        let (_, channels, _, _, _) =
            read_wav(PathBuf::from(file["file"].as_str().unwrap()).as_path());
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
        .expect("a preset frame rate is accepted");
    for valid in [
        json!("12.5"),
        json!(12.5),
        json!("24000/1001"),
        json!("0.5"),
        json!("144"),
    ] {
        premiere_ingest::validate_default_field("frame_rate", valid.clone())
            .unwrap_or_else(|e| panic!("valid rational frame rate {valid} must be accepted: {e}"));
    }
    for invalid in [
        json!("0"),
        json!(0),
        json!("-12.5"),
        json!(-12.5),
        json!("nan"),
        json!("inf"),
        json!("-inf"),
        json!("24/0"),
        json!("0/1"),
        json!("-24/1"),
        json!("4294967296"),
        json!("1/4294967296"),
        json!("1e20"),
        json!("1e-20"),
        json!("twelve"),
    ] {
        let refused = premiere_ingest::validate_default_field("frame_rate", invalid.clone())
            .expect_err(&format!("invalid frame rate {invalid} must be refused"));
        assert!(refused.contains("frame rate"), "{invalid}: {refused}");
    }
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
    assert!(
        exe.is_file(),
        "the product binary is built at {}",
        exe.display()
    );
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
                })
                .to_string(),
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
        assert_eq!(
            report["codec"],
            json!(codec),
            "the preset {preset} names its codec: {report}"
        );
        if mode.is_empty() {
            assert!(
                report["rate_control"].is_null(),
                "the preset {preset} codes every picture on its own"
            );
        } else {
            assert_eq!(
                report["rate_control"]["mode"],
                json!(mode),
                "the preset {preset} names its rate control"
            );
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
            })
            .to_string(),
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
    wait_for_mcp_ready(port, &key, &mut server.0);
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
    let direct = &schema["oneOf"][1]["properties"]["input"]["anyOf"][0];
    assert_eq!(
        schema["properties"]["input"]["type"],
        json!(["string", "object"])
    );
    assert_eq!(direct["properties"]["input"]["type"], json!("string"));
    assert_eq!(
        schema["properties"]["action"]["enum"],
        json!(premiere_ingest::ACTIONS)
    );
    for (field, definition) in premiere_ingest::IngestRequest::properties()
        .as_object()
        .unwrap()
    {
        assert_eq!(&direct["properties"][field], definition, "direct.{field}");
        if field != "input" {
            assert_eq!(&schema["properties"][field], definition, "top.{field}");
        }
    }
    let analyze = json!({"action": "analyze", "input": source});
    for args in [
        analyze.clone(),
        json!({"input":source}),
        json!({"input":analyze}),
        json!({"input":analyze.to_string()}),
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
    for (rate_arg, expected_key, expected_frames) in [
        (json!("12.5"), "25/2", 9),
        (json!(12.5), "25/2", 9),
        (json!("24000/1001"), "24000/1001", 17),
    ] {
        let custom_plan = call(
            port,
            &key,
            "premiere_ingest",
            json!({"input":source, "action":"plan", "frame_rate":rate_arg}),
        );
        assert_eq!(custom_plan["result"]["isError"], false, "{custom_plan}");
        assert_eq!(
            custom_plan["result"]["structuredContent"]["frame_rate"],
            json!(expected_key),
            "{custom_plan}"
        );
        assert_eq!(
            custom_plan["result"]["structuredContent"]["output_frames"],
            json!(expected_frames),
            "{custom_plan}"
        );
    }
    for bad_rate in [
        json!("0"),
        json!(0),
        json!("-12.5"),
        json!(-12.5),
        json!("nan"),
        json!("inf"),
        json!("24/0"),
        json!("4294967296"),
    ] {
        let bad = call(
            port,
            &key,
            "premiere_ingest",
            json!({"input":source, "action":"plan", "frame_rate":bad_rate}),
        );
        assert_eq!(bad["result"]["isError"], true, "{bad_rate}: {bad}");
    }
    // Scoped frame-rate errors leave the MCP server and other operations healthy.
    let status_after = call(port, &key, "premiere_ingest", json!({"action":"status"}));
    assert_eq!(status_after["result"]["isError"], false, "{status_after}");
    let health_after = call(port, &key, "stream_health", json!({"action":"status"}));
    assert_eq!(health_after["result"]["isError"], false, "{health_after}");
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
        json!({"input":"{\"action\":\"status\"}","action":"analyze"}),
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

/// Wait until the TCP listener is bound and answering authenticated MCP calls.
fn wait_for_mcp_ready(port: u16, key: &str, server: &mut Child) {
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut last_err = String::new();
    while Instant::now() < deadline {
        if let Ok(Some(status)) = server.try_wait() {
            panic!("the server stopped before the MCP listener became ready: {status}");
        }
        match try_rpc(port, key, "tools/list", json!({})) {
            Ok(reply) if reply.pointer("/result/tools").is_some() => return,
            Ok(reply) => last_err = format!("unexpected probe reply: {reply}"),
            Err(err) => last_err = err,
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("the MCP listener on port {port} never became ready: {last_err}");
}

/// One JSON-RPC call to the served product.
fn call(port: u16, key: &str, tool: &str, input: Value) -> Value {
    rpc(
        port,
        key,
        "tools/call",
        json!({"name": tool, "arguments": input}),
    )
}

fn try_rpc(port: u16, key: &str, method: &str, params: Value) -> Result<Value, String> {
    let body = json!({"jsonrpc":"2.0", "id":1, "method":method, "params":params}).to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| format!("connect 127.0.0.1:{port}: {e}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .map_err(|e| format!("set_read_timeout: {e}"))?;
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .map_err(|e| format!("write request: {e}"))?;
    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("read reply: {e}"))?;
    let text = String::from_utf8_lossy(&raw).to_string();
    let (_, payload) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| format!("the reply has no body: {text}"))?;
    serde_json::from_str(payload.trim())
        .map_err(|e| format!("the reply is not JSON: {e} ({payload})"))
}

fn rpc(port: u16, key: &str, method: &str, params: Value) -> Value {
    try_rpc(port, key, method, params).unwrap_or_else(|e| panic!("MCP RPC {method} failed: {e}"))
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
    assert!(
        fields.iter().any(|field| *field == "frame_rate:text"),
        "the panel must allow arbitrary rational frame_rate entry via frame_rate:text"
    );
    let mut named = BTreeSet::new();
    for field in &fields {
        let (name, rest) = field.split_once(':').expect("the field names a type");
        named.insert(name.to_owned());
        if let Some(choices) = rest.strip_prefix("choice:") {
            let offered = choices.split('|').collect::<Vec<&str>>();
            let accepted: Vec<&str> = match name {
                "codec" => premiere_ingest::CODEC_CHOICES.to_vec(),
                "preset" => premiere_ingest::PRESET_CHOICES.to_vec(),
                "rate_control" => premiere_ingest::RATE_CONTROL_CHOICES.to_vec(),
                "stem_layout" => premiere_ingest::STEM_LAYOUT_CHOICES.to_vec(),
                "proxy_scale" => premiere_ingest::PROXY_SCALE_CHOICES.to_vec(),
                "resource_mode" => premiere_ingest::RESOURCE_MODE_CHOICES.to_vec(),
                other => {
                    panic!("the control offers a choice field the operation does not read: {other}")
                }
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
        "mkv_metadata_limit_bytes",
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
        premiere_ingest::validate_default_field(field, ok_val.clone()).unwrap_or_else(|e| {
            panic!("validate_default_field should accept {field}={ok_val}: {e}")
        });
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

    // 2. Plan — preserve full 680 ms segment duration (do not lose final 40 ms).
    let plan = run(json!({"action": "plan", "input": source, "frame_rate": "24"}));
    assert_eq!(plan["output_frames"], json!(17));
    assert_eq!(plan["output_duration_ms"], json!(709));
    let native_plan = run(json!({"action": "plan", "input": source, "frame_rate": "25"}));
    assert_eq!(native_plan["output_frames"], json!(17));
    assert_eq!(native_plan["output_duration_ms"], json!(680));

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

    // Production render from ProRes 422 input to DNxHR SQ uses standard AVdh FourCC.
    let from_prores = dir.join("from_prores_to_dnxhr.mov");
    let prores_rt = run(json!({
        "action": "render",
        "input": prores_422,
        "output": from_prores,
        "codec": "dnxhr_sq",
    }));
    assert_eq!(prores_rt["output_frames"], json!(17));
    assert_eq!(prores_rt["fourcc"], json!("AVdh"));
    assert_eq!(video_track(&from_prores).codec, "AVdh");
    let decoded = decode_dnxhr_frame(&first_sample(&from_prores, &video_track(&from_prores)))
        .expect("DNxHR SQ frame from ProRes input decodes");
    assert_eq!(
        (decoded.width, decoded.height, decoded.cid),
        (WIDTH, HEIGHT, 1273)
    );

    // Compatibility: legacy AVds-tagged DNxHR SQ files still decode cleanly, and
    // prores_422_hq input alias still resolves to ProRes 422 HQ (apch / prores_hq).
    let legacy_avds = dir.join("legacy_avds.mov");
    let mut avds_bytes = fs::read(&from_prores).expect("read dnxhr_sq");
    let avdh_pos = avds_bytes
        .windows(4)
        .position(|w| w == b"AVdh")
        .expect("AVdh sample entry present");
    avds_bytes[avdh_pos..avdh_pos + 4].copy_from_slice(b"AVds");
    fs::write(&legacy_avds, &avds_bytes).expect("write legacy AVds");
    let from_avds = dir.join("from_avds_prores_hq.mov");
    let avds_report = run(json!({
        "action": "render",
        "input": legacy_avds,
        "output": from_avds,
        "codec": "prores_422_hq",
    }));
    assert_eq!(avds_report["codec"], json!("prores_hq"));
    assert_eq!(avds_report["fourcc"], json!("apch"));
    assert_eq!(avds_report["output_frames"], json!(17));
}

#[test]
fn performance_mode_scales_past_eight_cores_and_workers_are_runtime_configurable() {
    use disc_library::memory_budget::ResourceMode;

    // All modes default to multicore CPU execution when >1 core is available,
    // scaling to full host capacity with no artificial half-core or 8-core cap.
    assert_eq!(
        premiere_ingest::worker_count_for_cores(ResourceMode::Standard, 1),
        1
    );
    assert_eq!(
        premiere_ingest::worker_count_for_cores(ResourceMode::Standard, 2),
        2
    );
    assert_eq!(
        premiere_ingest::worker_count_for_cores(ResourceMode::Standard, 16),
        16
    );
    assert_eq!(
        premiere_ingest::worker_count_for_cores(ResourceMode::Performance, 1),
        1
    );
    assert_eq!(
        premiere_ingest::worker_count_for_cores(ResourceMode::Performance, 16),
        16
    );
    assert_eq!(
        premiere_ingest::worker_count_for_cores(ResourceMode::Performance, 32),
        32
    );
    assert_eq!(
        premiere_ingest::worker_count_for_cores(ResourceMode::Performance, 64),
        64
    );
    assert_eq!(
        premiere_ingest::worker_count_for_cores(ResourceMode::Yolo, 32),
        32
    );

    // Explicit runtime worker overrides work across Standard, Performance, and YOLO.
    for mode in [
        ResourceMode::Standard,
        ResourceMode::Performance,
        ResourceMode::Yolo,
    ] {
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
    let huge = dir.join("whuge.mov");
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
    // Huge explicit worker count must not over-allocate worker storage beyond the
    // actual work (12 unique source frames) and must produce identical output.
    let rhuge = run(json!({
        "action": "render",
        "input": source,
        "output": huge,
        "codec": "prores_422",
        "resource_mode": "yolo",
        "workers": u32::MAX,
    }));
    assert_eq!(r1["workers"], json!(1));
    assert_eq!(r3["workers"], json!(3));
    assert!(
        rhuge["workers"].as_u64().unwrap_or(0) <= FRAMES as u64,
        "workers must be bounded to actual work, got {}",
        rhuge["workers"]
    );
    assert_eq!(digest_of(&one), digest_of(&three));
    assert_eq!(digest_of(&one), digest_of(&huge));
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
    // Set video delay before locking picture_rate to 24/1 so 17 * 24 % 1000 != 0
    // and Mp4Writer emits an explicit ISO BMFF edts/elst empty edit of 17 ticks
    // on the movie clock (mvhd timescale) rather than folding into ctts.
    writer
        .set_video_delay_ms(17)
        .expect("video delay placeholder");
    writer.set_picture_rate(24, 1).expect("picture rate");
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
    writer
        .write_pcm_samples(audio_idx, &impulse)
        .expect("audio");
    writer.finish().expect("finish");

    // Patch mvhd timescale from 1_000 to 48_000 so the written elst empty-edit
    // durations (17 and 35) represent exact 1/48000s ticks instead of ms.
    let mut bytes = fs::read(&source).expect("read mov");
    let mvhd_type_at = bytes
        .windows(4)
        .position(|w| w == b"mvhd")
        .expect("mvhd box present");
    let mvhd_box_start = mvhd_type_at - 4;
    // mvhd version 0 from box start: 4 (size) + 4 (type) + 4 (ver/flags) + 4 (creation) + 4 (mod) = +20 for timescale.
    assert_eq!(bytes[mvhd_box_start + 8], 0, "mvhd version 0");
    assert_eq!(
        u32::from_be_bytes(
            bytes[mvhd_box_start + 20..mvhd_box_start + 24]
                .try_into()
                .unwrap()
        ),
        1_000
    );
    bytes[mvhd_box_start + 20..mvhd_box_start + 24].copy_from_slice(&48_000u32.to_be_bytes());
    fs::write(&source, &bytes).expect("write patched mov");

    let tracks = read_tracks(&source).expect("tracks parse");
    let vid = tracks.iter().find(|t| t.is_video()).unwrap();
    let aud = tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(
        (vid.start_delay_ticks, vid.start_delay_timescale),
        (17, 48_000)
    );
    assert_eq!(
        (aud.start_delay_ticks, aud.start_delay_timescale),
        (35, 48_000)
    );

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
    let samples = out_audio[0]
        .read_pcm_samples(&mut f)
        .expect("read rendered pcm");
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
            assert_eq!(
                track.timescale, num,
                "{rate_label} {rc_mode} container timescale"
            );
            assert_eq!(
                track.sample_delta, den,
                "{rate_label} {rc_mode} container sample_delta"
            );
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
            assert_eq!(
                timing.num_units_in_tick, den,
                "{rate_label} {rc_mode} VUI num_units_in_tick"
            );
            assert_eq!(
                timing.time_scale,
                num * 2,
                "{rate_label} {rc_mode} VUI time_scale"
            );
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
                let sample = read_sample(&mut file, &track, sample_idx).unwrap_or_else(|e| {
                    panic!("{rate_label} {rc_mode} sample {sample_idx} read: {e}")
                });
                let decoded = dec.decode_avcc_sample(&sample).unwrap_or_else(|e| {
                    panic!("{rate_label} {rc_mode} sample {sample_idx} decode: {e}")
                });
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

#[test]
fn large_stems_automatically_promote_to_rf64_without_32bit_riff_refusal() {
    use premiere_ingest::stems::{build_wav_header, StreamingWavWriter, MAX_RIFF_DATA_BYTES};

    // 1. Small stems stay classic 44-byte RIFF WAVE.
    let (riff_hdr, riff_total, is_rf64) =
        build_wav_header(48_000, 2, 1_000).expect("classic RIFF header builds");
    assert!(!is_rf64);
    assert_eq!(riff_hdr.len(), 44);
    assert_eq!(&riff_hdr[0..4], b"RIFF");
    assert_eq!(&riff_hdr[8..12], b"WAVE");
    assert_eq!(riff_total, 44 + 1_000 * 2 * 3);

    // 2. Stems exceeding the 32-bit RIFF size limit automatically promote to
    //    EBU Tech 3306 RF64 with exact 64-bit sizes in the ds64 chunk.
    let large_samples: u64 = 1_500_000_000; // 9,000,000,000 bytes stereo 24-bit (> 4 GiB)
    let expected_data: u64 = large_samples * 2 * 3;
    assert!(expected_data > MAX_RIFF_DATA_BYTES);
    let (rf64_hdr, rf64_total, is_rf64) =
        build_wav_header(48_000, 2, large_samples).expect("RF64 header builds beyond 4 GiB");
    assert!(is_rf64);
    assert_eq!(rf64_hdr.len(), 80);
    assert_eq!(&rf64_hdr[0..4], b"RF64");
    assert_eq!(
        u32::from_le_bytes(rf64_hdr[4..8].try_into().unwrap()),
        u32::MAX
    );
    assert_eq!(&rf64_hdr[8..12], b"WAVE");
    assert_eq!(&rf64_hdr[12..16], b"ds64");
    assert_eq!(u32::from_le_bytes(rf64_hdr[16..20].try_into().unwrap()), 28);
    assert_eq!(
        u64::from_le_bytes(rf64_hdr[20..28].try_into().unwrap()),
        72 + expected_data
    );
    assert_eq!(
        u64::from_le_bytes(rf64_hdr[28..36].try_into().unwrap()),
        expected_data
    );
    assert_eq!(
        u64::from_le_bytes(rf64_hdr[36..44].try_into().unwrap()),
        large_samples
    );
    assert_eq!(u32::from_le_bytes(rf64_hdr[44..48].try_into().unwrap()), 0);
    assert_eq!(&rf64_hdr[48..52], b"fmt ");
    assert_eq!(u16::from_le_bytes(rf64_hdr[56..58].try_into().unwrap()), 1);
    assert_eq!(u16::from_le_bytes(rf64_hdr[58..60].try_into().unwrap()), 2);
    assert_eq!(
        u32::from_le_bytes(rf64_hdr[60..64].try_into().unwrap()),
        48_000
    );
    assert_eq!(u16::from_le_bytes(rf64_hdr[70..72].try_into().unwrap()), 24);
    assert_eq!(&rf64_hdr[72..76], b"data");
    assert_eq!(
        u32::from_le_bytes(rf64_hdr[76..80].try_into().unwrap()),
        u32::MAX
    );
    assert_eq!(rf64_total, 80 + expected_data);

    // 3. Write a real RF64 file using a low promotion threshold and verify the
    //    persisted RF64 chunks and 24-bit PCM payload bytes on disk.
    let dir = scratch("rf64");
    let rf64_path = dir.join("large_stem.wav");
    let samples = [0.5f32, -0.5f32, 0.25f32, -0.25f32]; // 2 stereo frames = 12 bytes
    let mut writer = StreamingWavWriter::create_with_riff_limit(
        rf64_path.clone(),
        48_000,
        2,
        2,
        8, // force RF64 promotion since 12 > 8
    )
    .expect("RF64 writer opens");
    writer
        .write_interleaved(&samples)
        .expect("RF64 samples write");
    let (written_path, written_bytes, promoted) = writer.finish().expect("RF64 writer finishes");
    assert!(promoted);
    assert_eq!(written_path, rf64_path);
    assert_eq!(written_bytes, 80 + 12);

    let raw = fs::read(&rf64_path).expect("RF64 file reads");
    assert_eq!(raw.len(), 92);
    assert_eq!(&raw[0..4], b"RF64");
    assert_eq!(&raw[12..16], b"ds64");
    assert_eq!(u64::from_le_bytes(raw[28..36].try_into().unwrap()), 12);
    assert_eq!(u64::from_le_bytes(raw[36..44].try_into().unwrap()), 2);
    assert_eq!(&raw[72..76], b"data");
    let expected_first = PcmDepth::Bits24.quantize(0.5).to_le_bytes();
    assert_eq!(&raw[80..83], &expected_first[..3]);
}

#[test]
fn post_finish_output_verification_refuses_missing_or_empty_files() {
    use premiere_ingest::mezzanine::verified_output_bytes;

    let dir = scratch("verify-output");
    let missing = dir.join("does_not_exist.mov");
    let err = verified_output_bytes(&missing, "output")
        .expect_err("missing output after finish must not report bytes: 0 as success");
    assert!(err.contains("cannot verify"), "unexpected error: {err}");

    let empty = dir.join("empty.mov");
    fs::write(&empty, b"").expect("create empty file");
    let err = verified_output_bytes(&empty, "output")
        .expect_err("zero-byte output after finish must be refused");
    assert!(err.contains("empty"), "unexpected error: {err}");

    let real = dir.join("real.mov");
    fs::write(&real, b"real-media-bytes").expect("create non-empty file");
    assert_eq!(verified_output_bytes(&real, "output").unwrap(), 16);
}

fn build_avi_i420_pcm(path: &Path, width: usize, height: usize, frame_count: usize, fps: u32) {
    let mut movi_body = Vec::new();
    movi_body.extend_from_slice(b"movi");
    let ylen = width * height;
    let clen = (width / 2) * (height / 2);
    let mut all_pcm_bytes = Vec::new();
    let samples_per_frame = (SAMPLE_RATE / fps) as usize;
    for i in 0..frame_count {
        let mut frame = Vec::with_capacity(ylen + 2 * clen);
        for row in 0..height {
            for col in 0..width {
                frame.push(((i * 19 + row * 5 + col * 3) % 180 + 24) as u8);
            }
        }
        frame.resize(ylen + clen, 110);
        frame.resize(ylen + 2 * clen, 150);
        movi_body.extend_from_slice(b"00dc");
        movi_body.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        movi_body.extend_from_slice(&frame);
        if frame.len() % 2 == 1 {
            movi_body.push(0);
        }

        let mut pcm_chunk = Vec::with_capacity(samples_per_frame * 2 * 2);
        for s in 0..samples_per_frame {
            let t = ((i * samples_per_frame + s) as f32) / SAMPLE_RATE as f32;
            let val = ((t * 440.0 * std::f32::consts::TAU).sin() * 16_000.0).round() as i16;
            pcm_chunk.extend_from_slice(&val.to_le_bytes());
            pcm_chunk.extend_from_slice(&(-val).to_le_bytes());
        }
        all_pcm_bytes.extend_from_slice(&pcm_chunk);
        movi_body.extend_from_slice(b"01wb");
        movi_body.extend_from_slice(&(pcm_chunk.len() as u32).to_le_bytes());
        movi_body.extend_from_slice(&pcm_chunk);
        if pcm_chunk.len() % 2 == 1 {
            movi_body.push(0);
        }
    }

    let mut avih = vec![0u8; 56];
    avih[0..4].copy_from_slice(&(1_000_000u32 / fps).to_le_bytes());
    avih[16..20].copy_from_slice(&(frame_count as u32).to_le_bytes());
    avih[24..28].copy_from_slice(&2u32.to_le_bytes());
    avih[32..36].copy_from_slice(&(width as u32).to_le_bytes());
    avih[36..40].copy_from_slice(&(height as u32).to_le_bytes());

    let mut v_strh = vec![0u8; 56];
    v_strh[0..4].copy_from_slice(b"vids");
    v_strh[4..8].copy_from_slice(b"I420");
    v_strh[20..24].copy_from_slice(&1u32.to_le_bytes());
    v_strh[24..28].copy_from_slice(&fps.to_le_bytes());
    v_strh[32..36].copy_from_slice(&(frame_count as u32).to_le_bytes());

    let mut v_strf = vec![0u8; 40];
    v_strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    v_strf[4..8].copy_from_slice(&(width as u32).to_le_bytes());
    v_strf[8..12].copy_from_slice(&(height as u32).to_le_bytes());
    v_strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    v_strf[14..16].copy_from_slice(&12u16.to_le_bytes());
    v_strf[16..20].copy_from_slice(b"I420");

    let mut v_strl = Vec::new();
    v_strl.extend_from_slice(b"strl");
    v_strl.extend_from_slice(b"strh");
    v_strl.extend_from_slice(&(v_strh.len() as u32).to_le_bytes());
    v_strl.extend_from_slice(&v_strh);
    v_strl.extend_from_slice(b"strf");
    v_strl.extend_from_slice(&(v_strf.len() as u32).to_le_bytes());
    v_strl.extend_from_slice(&v_strf);

    let mut a_strh = vec![0u8; 56];
    a_strh[0..4].copy_from_slice(b"auds");
    a_strh[20..24].copy_from_slice(&1u32.to_le_bytes());
    a_strh[24..28].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
    a_strh[32..36].copy_from_slice(&((all_pcm_bytes.len() / 4) as u32).to_le_bytes());

    let mut a_strf = vec![0u8; 16];
    a_strf[0..2].copy_from_slice(&1u16.to_le_bytes()); // PCM
    a_strf[2..4].copy_from_slice(&2u16.to_le_bytes()); // stereo
    a_strf[4..8].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
    a_strf[8..12].copy_from_slice(&(SAMPLE_RATE * 4).to_le_bytes());
    a_strf[12..14].copy_from_slice(&4u16.to_le_bytes());
    a_strf[14..16].copy_from_slice(&16u16.to_le_bytes());

    let mut a_strl = Vec::new();
    a_strl.extend_from_slice(b"strl");
    a_strl.extend_from_slice(b"strh");
    a_strl.extend_from_slice(&(a_strh.len() as u32).to_le_bytes());
    a_strl.extend_from_slice(&a_strh);
    a_strl.extend_from_slice(b"strf");
    a_strl.extend_from_slice(&(a_strf.len() as u32).to_le_bytes());
    a_strl.extend_from_slice(&a_strf);

    let mut hdrl = Vec::new();
    hdrl.extend_from_slice(b"hdrl");
    hdrl.extend_from_slice(b"avih");
    hdrl.extend_from_slice(&(avih.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&avih);
    hdrl.extend_from_slice(b"LIST");
    hdrl.extend_from_slice(&(v_strl.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&v_strl);
    hdrl.extend_from_slice(b"LIST");
    hdrl.extend_from_slice(&(a_strl.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&a_strl);

    let mut riff = Vec::new();
    riff.extend_from_slice(b"RIFF");
    riff.extend_from_slice(&0u32.to_le_bytes());
    riff.extend_from_slice(b"AVI ");
    riff.extend_from_slice(b"LIST");
    riff.extend_from_slice(&(hdrl.len() as u32).to_le_bytes());
    riff.extend_from_slice(&hdrl);
    riff.extend_from_slice(b"LIST");
    riff.extend_from_slice(&(movi_body.len() as u32).to_le_bytes());
    riff.extend_from_slice(&movi_body);
    let riff_size = (riff.len() - 8) as u32;
    riff[4..8].copy_from_slice(&riff_size.to_le_bytes());
    fs::write(path, &riff).expect("write AVI");
}

fn build_flv_h264_aac(path: &Path) {
    use disc_library::media_pipeline::aac_lc::encode_aac_lc_frame;

    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, 25, 2_000);
    config.keyframe_interval = 25;
    let mut encoder = RealH264Encoder::with_config(config);

    let mut out = Vec::new();
    out.extend_from_slice(b"FLV");
    out.push(1);
    out.push(0x05); // video + audio
    out.extend_from_slice(&9u32.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());

    let push_tag = |out: &mut Vec<u8>, tag_type: u8, ts_ms: u32, payload: &[u8]| {
        out.push(tag_type);
        let sz = payload.len() as u32;
        out.push(((sz >> 16) & 0xFF) as u8);
        out.push(((sz >> 8) & 0xFF) as u8);
        out.push((sz & 0xFF) as u8);
        out.push(((ts_ms >> 16) & 0xFF) as u8);
        out.push(((ts_ms >> 8) & 0xFF) as u8);
        out.push((ts_ms & 0xFF) as u8);
        out.push(((ts_ms >> 24) & 0xFF) as u8);
        out.extend_from_slice(&[0, 0, 0]);
        out.extend_from_slice(payload);
        out.extend_from_slice(&((11 + payload.len()) as u32).to_be_bytes());
    };

    // AVC sequence header (avcC)
    let mut seq_body = vec![0x17, 0x00, 0x00, 0x00, 0x00];
    seq_body.extend_from_slice(&encoder.avcc_record());
    push_tag(&mut out, 9, 0, &seq_body);

    // AAC sequence header (48 kHz stereo AAC-LC = 0x11 0x90)
    push_tag(&mut out, 8, 0, &[0xAF, 0x00, 0x11, 0x90]);

    // Variable-frame-rate video tags: 6 frames at [0, 40, 80, 160, 200, 280] ms.
    let pts_list = [0u32, 40, 80, 160, 200, 280];
    for (idx, &ts_ms) in pts_list.iter().enumerate() {
        let (y, u, v) = picture(idx);
        let (coded, _) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, u64::from(ts_ms) * 1_000, idx == 0);
        let mut body = Vec::with_capacity(5 + coded.avcc_sample.len());
        body.push(if coded.keyframe { 0x17 } else { 0x27 });
        body.push(0x01); // NALU
        body.extend_from_slice(&[0, 0, 0]); // CTS = 0
        body.extend_from_slice(&coded.avcc_sample);
        push_tag(&mut out, 9, ts_ms, &body);
    }

    let aac_pcm: Vec<i16> = tone(SAMPLE_RATE, 320, 440.0, 0.0)
        .into_iter()
        .flat_map(|s| {
            let v = (s * 24_000.0).round() as i16;
            [v, -v]
        })
        .collect();
    let mut history = vec![[0.0; 1024]; 2];
    for (idx, chunk) in aac_pcm.chunks_exact(1024 * 2).enumerate() {
        let au = encode_aac_lc_frame(chunk, &mut history, 2, SAMPLE_RATE, 192);
        let mut body = Vec::with_capacity(2 + au.len());
        body.extend_from_slice(&[0xAF, 0x01]);
        body.extend_from_slice(&au);
        let ts_ms = (idx as u64 * 1024 * 1_000 / u64::from(SAMPLE_RATE)) as u32;
        push_tag(&mut out, 8, ts_ms, &body);
    }

    fs::write(path, &out).expect("write FLV");
}

fn build_mpeg_ps_vob(path: &Path) {
    use disc_library::media_pipeline::ac3::{generate_ac3_stream, Ac3Role};
    use disc_library::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

    let video_es = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 160,
        height: 128,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 6,
        telecined: false,
        letterboxed: false,
        luma_level: 3,
    });
    let audio_ac3 = generate_ac3_stream(8, Ac3Role::Main);
    let mut dvd_audio = vec![0x80, 0x01, 0x00, 0x01];
    dvd_audio.extend_from_slice(&audio_ac3);

    let mut ps = vec![
        0x00, 0x00, 0x01, 0xBA, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x89, 0xC3, 0xF8,
    ];
    for (stream_id, payload) in [
        (0xE0u8, video_es.as_slice()),
        (0xBDu8, dvd_audio.as_slice()),
    ] {
        for chunk in payload.chunks(32_768) {
            ps.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
            ps.extend_from_slice(&((chunk.len() + 3) as u16).to_be_bytes());
            ps.extend_from_slice(&[0x80, 0x00, 0x00]);
            ps.extend_from_slice(chunk);
        }
    }
    fs::write(path, &ps).expect("write MPEG-2 PS VOB");
}

fn build_disctape(path: &Path, width: usize, height: usize, frames: usize) {
    let mut out = Vec::new();
    out.extend_from_slice(b"DISCTAPE1");
    out.extend_from_slice(&1u32.to_le_bytes()); // version
    out.extend_from_slice(&(width as u32).to_le_bytes());
    out.extend_from_slice(&(height as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // progressive
    out.extend_from_slice(&(frames as u64).to_le_bytes());
    let sound_frames = 8_000u64;
    out.extend_from_slice(&2u32.to_le_bytes()); // stereo
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&sound_frames.to_le_bytes());
    let ylen = width * height;
    let clen = (width / 2) * (height / 2);
    for i in 0..frames {
        out.resize(out.len() + ylen, (40 + i * 15) as u8);
        out.resize(out.len() + clen, 120);
        out.resize(out.len() + clen, 140);
    }
    for s in 0..sound_frames as usize {
        let t = s as f32 / SAMPLE_RATE as f32;
        let v = (t * 440.0 * std::f32::consts::TAU).sin() * 0.4;
        out.extend_from_slice(&v.to_le_bytes());
        out.extend_from_slice(&(-v).to_le_bytes());
    }
    fs::write(path, &out).expect("write DISCTAPE1");
}

#[test]
fn legacy_intake_formats_work_end_to_end_in_premiere_ingest() {
    use disc_library::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

    let dir = scratch("legacy-intake");

    // 1. RIFF AVI (I420 video + 16-bit PCM stereo audio)
    let avi = dir.join("clip.avi");
    build_avi_i420_pcm(&avi, WIDTH, HEIGHT, 8, 25);
    let avi_info = run(json!({"action": "analyze", "input": avi}));
    assert_eq!(avi_info["container"], json!("avi"));
    assert_eq!(avi_info["frames"], json!(8));
    assert_eq!(avi_info["audio_tracks"].as_array().map(Vec::len), Some(1));
    let avi_out = dir.join("avi_master.mov");
    let avi_proxy = dir.join("avi_proxy.mov");
    let avi_render = run(json!({
        "action": "render",
        "input": avi,
        "output": avi_out,
        "proxy_output": avi_proxy,
        "output_dir": dir.join("avi_stems"),
        "codec": "prores_422",
        "frame_rate": "25",
        "proxy_scale": "half",
    }));
    assert_eq!(avi_render["output_frames"], json!(8));
    assert_eq!(video_track(&avi_out).sizes.len(), 8);
    assert_eq!(video_track(&avi_proxy).width, (WIDTH / 2) as u32);
    assert_eq!(audio_tracks(&avi_out).len(), 1);
    assert_eq!(
        avi_render["stems"]["files"].as_array().map(Vec::len),
        Some(1)
    );

    // 2. Flash Video FLV (VFR H.264/AVC + AAC-LC audio)
    let flv = dir.join("clip.flv");
    build_flv_h264_aac(&flv);
    let flv_info = run(json!({"action": "analyze", "input": flv}));
    assert_eq!(flv_info["container"], json!("flv"));
    assert_eq!(flv_info["frames"], json!(6));
    assert_eq!(flv_info["variable_frame_rate"], json!(true));
    let flv_out = dir.join("flv_master.mov");
    let flv_render = run(json!({
        "action": "render",
        "input": flv,
        "output": flv_out,
        "output_dir": dir.join("flv_stems"),
        "codec": "prores_422",
        "frame_rate": "25",
    }));
    assert!(flv_render["output_frames"].as_u64().unwrap_or(0) >= 6);
    assert_eq!(audio_tracks(&flv_out).len(), 1);
    assert_eq!(
        flv_render["stems"]["files"].as_array().map(Vec::len),
        Some(1)
    );

    // 3. MPEG-2 Program Stream / DVD VOB (MPEG-2 video + AC-3 audio)
    let vob = dir.join("clip.vob");
    build_mpeg_ps_vob(&vob);
    let vob_info = run(json!({"action": "analyze", "input": vob}));
    assert_eq!(vob_info["container"], json!("mpeg-ps"));
    assert_eq!(vob_info["frames"], json!(6));
    let vob_out = dir.join("vob_master.mov");
    let vob_render = run(json!({
        "action": "render",
        "input": vob,
        "output": vob_out,
        "output_dir": dir.join("vob_stems"),
        "codec": "prores_422",
        "frame_rate": "30",
    }));
    assert!(vob_render["output_frames"].as_u64().unwrap_or(0) >= 6);
    assert_eq!(audio_tracks(&vob_out).len(), 1);
    assert_eq!(
        vob_render["stems"]["files"].as_array().map(Vec::len),
        Some(1)
    );

    // 4. Bare MPEG-2 Elementary Video Stream (.m2v)
    let m2v = dir.join("clip.m2v");
    let es = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 160,
        height: 128,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 5,
        telecined: false,
        letterboxed: false,
        luma_level: 4,
    });
    fs::write(&m2v, &es).expect("write m2v");
    let m2v_info = run(json!({"action": "analyze", "input": m2v}));
    assert_eq!(m2v_info["container"], json!("mpeg2-es"));
    assert_eq!(m2v_info["frames"], json!(5));
    let m2v_out = dir.join("m2v_master.mov");
    let m2v_render = run(json!({
        "action": "render",
        "input": m2v,
        "output": m2v_out,
        "codec": "dnxhr_sq",
    }));
    assert_eq!(m2v_render["output_frames"], json!(5));
    assert_eq!(video_track(&m2v_out).codec, "AVdh");

    // 5. Native Tape Capture (DISCTAPE1)
    let tape = dir.join("capture.tape");
    build_disctape(&tape, WIDTH, HEIGHT, 4);
    let tape_info = run(json!({"action": "analyze", "input": tape}));
    assert_eq!(tape_info["container"], json!("disctape"));
    assert_eq!(tape_info["frames"], json!(4));
    let tape_out = dir.join("tape_master.mov");
    let tape_render = run(json!({
        "action": "render",
        "input": tape,
        "output": tape_out,
        "output_dir": dir.join("tape_stems"),
        "codec": "prores_422",
    }));
    assert_eq!(tape_render["output_frames"], json!(4));
    assert_eq!(audio_tracks(&tape_out).len(), 1);
    assert_eq!(
        tape_render["stems"]["files"].as_array().map(Vec::len),
        Some(1)
    );

    // 6. Probe-only legacy format (Bink): analyze succeeds truthfully, render refuses truthfully.
    let bik = dir.join("clip.bik");
    let mut header = Vec::new();
    header.extend_from_slice(b"BIKf");
    header.extend_from_slice(&40u32.to_le_bytes());
    header.extend_from_slice(&48u32.to_le_bytes());
    header.extend_from_slice(&320u32.to_le_bytes());
    header.extend_from_slice(&240u32.to_le_bytes());
    header.extend_from_slice(&24u32.to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    fs::write(&bik, &header).expect("write bik");
    let bik_info = run(json!({"action": "analyze", "input": bik}));
    assert_eq!(bik_info["container"], json!("bink"));
    assert_eq!(bik_info["width"], json!(320));
    assert_eq!(bik_info["height"], json!(240));
    let bik_refused = premiere_ingest::operation(&json!({
        "action": "render",
        "input": bik,
        "output": dir.join("bik.mov"),
    }))
    .expect_err("probe-only Bink refuses render truthfully");
    assert!(
        bik_refused.contains("no built-in picture decoder"),
        "{bik_refused}"
    );
}

// ---------------------------------------------------------------------------
// Regression tests for TS/M2TS streaming, cadence/PTS/offset, MKV final frame
// duration, and AVI uncompressed DIB orientation & bit depth.
// ---------------------------------------------------------------------------

fn encode_pes_pts(pts_90k: u64) -> [u8; 5] {
    let p = pts_90k & ((1u64 << 33) - 1);
    [
        0x21 | (((p >> 30) as u8 & 0x07) << 1),
        ((p >> 22) & 0xFF) as u8,
        0x01 | (((p >> 15) as u8 & 0x7F) << 1),
        ((p >> 7) & 0xFF) as u8,
        0x01 | (((p as u8) & 0x7F) << 1),
    ]
}

fn push_ts_packets(
    out: &mut Vec<u8>,
    m2ts: bool,
    pid: u16,
    cc: &mut u8,
    mut payload: &[u8],
    first_pusi: bool,
) {
    let mut is_first = first_pusi;
    while !payload.is_empty() || is_first {
        let mut pkt = [0xFFu8; 188];
        pkt[0] = 0x47;
        pkt[1] = ((pid >> 8) as u8 & 0x1F) | if is_first { 0x40 } else { 0 };
        pkt[2] = (pid & 0xFF) as u8;
        let take = payload.len().min(184);
        if take == 184 {
            pkt[3] = 0x10 | (*cc & 0x0F);
            pkt[4..188].copy_from_slice(&payload[..184]);
            payload = &payload[184..];
        } else {
            let pad = 184 - take;
            pkt[3] = 0x30 | (*cc & 0x0F);
            pkt[4] = (pad - 1) as u8;
            if pad >= 2 {
                pkt[5] = 0x00;
            }
            let start = 4 + pad;
            pkt[start..start + take].copy_from_slice(&payload[..take]);
            payload = &payload[take..];
        }
        *cc = (*cc + 1) & 0x0F;
        is_first = false;
        if m2ts {
            out.extend_from_slice(&[0, 0, 0, 0]);
        }
        out.extend_from_slice(&pkt);
    }
}

fn build_mpeg_ts_file(
    path: &Path,
    m2ts: bool,
    video_stream_type: u8,
    video_units: &[(Option<u64>, Vec<u8>)],
    audio_stream_type: u8,
    audio_units: &[(Option<u64>, Vec<u8>)],
) {
    let mut out = Vec::new();
    let mut cc_pat = 0u8;
    let mut cc_pmt = 0u8;
    let mut cc_vid = 0u8;
    let mut cc_aud = 0u8;

    // PAT: program 1 -> PMT PID 0x0100
    let pat = [
        0x00, // pointer_field
        0x00, 0xB0, 0x0D, // table_id=0, section_len=13
        0x00, 0x01, 0xC1, 0x00, 0x00, // tsid=1, current=1
        0x00, 0x01, 0xE1, 0x00, // prog=1 -> PID 0x0100
        0x00, 0x00, 0x00, 0x00, // CRC placeholder
    ];
    push_ts_packets(&mut out, m2ts, 0x0000, &mut cc_pat, &pat, true);

    // PMT: PCR=0x0101, video PID=0x0101, optional audio PID=0x0102 with ISO 639 lang "eng"
    let mut pmt_body = vec![
        0x00,
        0x01,
        0xC1,
        0x00,
        0x00, // prog=1, current=1
        0xE1,
        0x01, // PCR PID 0x0101
        0xF0,
        0x00, // program_info_len=0
        video_stream_type,
        0xE1,
        0x01,
        0xF0,
        0x00,
    ];
    if !audio_units.is_empty() {
        pmt_body.extend_from_slice(&[
            audio_stream_type,
            0xE1,
            0x02,
            0xF0,
            0x06,
            0x0A,
            0x04,
            b'e',
            b'n',
            b'g',
            0x00,
        ]);
    }
    pmt_body.extend_from_slice(&[0, 0, 0, 0]); // CRC placeholder
    let sec_len = pmt_body.len() as u16;
    let mut pmt = vec![
        0x00, // pointer_field
        0x02,
        0xB0 | ((sec_len >> 8) as u8 & 0x0F),
        (sec_len & 0xFF) as u8,
    ];
    pmt.extend_from_slice(&pmt_body);
    push_ts_packets(&mut out, m2ts, 0x0100, &mut cc_pmt, &pmt, true);

    let emit_pes =
        |out: &mut Vec<u8>, pid: u16, stream_id: u8, cc: &mut u8, pts: Option<u64>, data: &[u8]| {
            let mut pes = Vec::with_capacity(14 + data.len());
            pes.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
            let opt_len = if pts.is_some() { 5usize } else { 0 };
            let body_len = 3 + opt_len + data.len();
            let pes_len = if body_len <= 0xFFFF {
                body_len as u16
            } else {
                0
            };
            pes.extend_from_slice(&pes_len.to_be_bytes());
            pes.push(0x80);
            pes.push(if pts.is_some() { 0x80 } else { 0x00 });
            pes.push(opt_len as u8);
            if let Some(p) = pts {
                pes.extend_from_slice(&encode_pes_pts(p));
            }
            pes.extend_from_slice(data);
            push_ts_packets(out, m2ts, pid, cc, &pes, true);
        };

    let max_len = video_units.len().max(audio_units.len());
    for i in 0..max_len {
        if let Some((pts, data)) = video_units.get(i) {
            emit_pes(&mut out, 0x0101, 0xE0, &mut cc_vid, *pts, data);
        }
        if let Some((pts, data)) = audio_units.get(i) {
            let sid = if audio_stream_type == 0x81 {
                0xBD
            } else {
                0xC0
            };
            emit_pes(&mut out, 0x0102, sid, &mut cc_aud, *pts, data);
        }
    }
    fs::write(path, &out).expect("write MPEG-TS");
}

fn avcc_sample_to_annexb(sample: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len() + 16);
    let mut pos = 0usize;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes(sample[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + len > sample.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&sample[pos..pos + len]);
        pos += len;
    }
    out
}

fn wrap_adts_frame(raw_aac: &[u8], sample_rate_idx: u8, channels: u8) -> Vec<u8> {
    let frame_len = raw_aac.len() + 7;
    let mut out = Vec::with_capacity(frame_len);
    out.push(0xFF);
    out.push(0xF1); // MPEG-4, Layer 0, no CRC
    out.push(((1u8) << 6) | ((sample_rate_idx & 0x0F) << 2) | ((channels >> 2) & 0x01));
    out.push(((channels & 0x03) << 6) | (((frame_len >> 11) & 0x03) as u8));
    out.push(((frame_len >> 3) & 0xFF) as u8);
    out.push((((frame_len & 0x07) as u8) << 5) | 0x1F);
    out.push(0xFC);
    out.extend_from_slice(raw_aac);
    out
}

#[test]
fn h264_transport_stream_preserves_frame_cadence_pts_and_audio_offset() {
    use disc_library::media_pipeline::aac_lc::encode_aac_lc_frame;

    let dir = scratch("ts-cadence-pts-offset");
    let ts_path = dir.join("ntsc_2997_delayed_audio.ts");

    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new_rational(WIDTH, HEIGHT, 30_000, 1_001, 2_000);
    config.keyframe_interval = 30;
    let mut encoder = RealH264Encoder::with_config(config);

    // 10 frames at 29.97 fps (3003 ticks/frame in 90 kHz), starting at PTS = 90_000 (1000 ms).
    let base_video_pts = 90_000u64;
    let mut video_units = Vec::new();
    for i in 0..10usize {
        let (y, u, v) = picture(i);
        let pts_90k = base_video_pts + (i as u64 * 90_000 * 1_001 + 15_000) / 30_000;
        let pts_us = (pts_90k * 1_000_000) / 90_000;
        let (coded, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, i == 0);
        let mut au = Vec::new();
        if i == 0 {
            au.extend_from_slice(&[0, 0, 0, 1]);
            au.extend_from_slice(encoder.sps_nal());
            au.extend_from_slice(&[0, 0, 0, 1]);
            au.extend_from_slice(encoder.pps_nal());
        }
        au.extend_from_slice(&avcc_sample_to_annexb(&coded.avcc_sample));
        video_units.push((Some(pts_90k), au));
    }

    // Audio starts 100 ms AFTER video: PTS = 99_000 (1100 ms -> +4800 samples leading silence).
    let base_audio_pts = base_video_pts + 9_000;
    let aac_pcm: Vec<i16> = tone(SAMPLE_RATE, 400, 440.0, 0.0)
        .into_iter()
        .flat_map(|s| {
            let v = (s * 24_000.0).round() as i16;
            [v, -v]
        })
        .collect();
    let mut history = vec![[0.0; 1024]; 2];
    let mut audio_units = Vec::new();
    for (idx, chunk) in aac_pcm.chunks_exact(1024 * 2).enumerate() {
        let raw = encode_aac_lc_frame(chunk, &mut history, 2, SAMPLE_RATE, 192);
        let adts = wrap_adts_frame(&raw, 3, 2); // freq_idx=3 => 48000 Hz, 2ch
        let pts_90k = base_audio_pts + (idx as u64 * 1024 * 90_000) / u64::from(SAMPLE_RATE);
        audio_units.push((Some(pts_90k), adts));
    }

    build_mpeg_ts_file(&ts_path, false, 0x1B, &video_units, 0x0F, &audio_units);

    let analysis = run(json!({"action": "analyze", "input": ts_path}));
    assert_eq!(analysis["container"], json!("mpeg-ts"));
    assert_eq!(analysis["frames"], json!(10));
    assert_eq!(
        analysis["nominal_frame_rate"],
        json!("30000/1001"),
        "H.264 TS must preserve 29.97 fps cadence, not hardcode 25 fps: {analysis}"
    );
    assert_eq!(
        analysis["average_frame_rate"],
        json!("30000/1001"),
        "{analysis}"
    );
    assert_eq!(analysis["variable_frame_rate"], json!(false), "{analysis}");
    assert_eq!(analysis["start_delay_ms"], json!(1000), "{analysis}");
    assert_eq!(
        analysis["audio_tracks"][0]["start_delay_ms"],
        json!(1100),
        "TS audio start delay must reflect PES PTS offset, not zero: {analysis}"
    );

    let out_mov = dir.join("ntsc_out.mov");
    let stems_dir = dir.join("ntsc_stems");
    let rendered = run(json!({
        "action": "render",
        "input": ts_path,
        "output": out_mov,
        "output_dir": stems_dir,
        "codec": "prores_422",
    }));
    assert_eq!(rendered["frame_rate"], json!("30000/1001"));
    assert_eq!(rendered["output_frames"], json!(10));
    assert_eq!(video_track(&out_mov).sizes.len(), 10);

    // Check WAV stem carries ~100 ms (4800 samples) of leading silence before the tone starts.
    let stem_path = PathBuf::from(rendered["stems"]["files"][0]["file"].as_str().unwrap());
    let wav = fs::read(&stem_path).expect("read TS WAV stem");
    let data_pos = wav
        .windows(4)
        .position(|w| w == b"data")
        .expect("WAV data chunk")
        + 8;
    let pcm = &wav[data_pos..];
    let sample_at = |frame: usize| -> f32 {
        let off = frame * 2 * 3;
        let b = &pcm[off..off + 3];
        let v = ((i32::from(b[2] as i8)) << 16) | (i32::from(b[1]) << 8) | i32::from(b[0]);
        v as f32 / 8_388_608.0
    };
    let leading_peak = (0..4_500)
        .map(|i| sample_at(i).abs())
        .fold(0.0f32, f32::max);
    let tone_peak = (5_500..10_000)
        .map(|i| sample_at(i).abs())
        .fold(0.0f32, f32::max);
    assert!(
        leading_peak < 1e-4,
        "first ~100 ms of delayed audio stem must be silent, got peak {leading_peak}"
    );
    assert!(
        tone_peak > 0.05,
        "delayed audio tone must arrive after the +100 ms offset, got peak {tone_peak}"
    );

    // 2. Variable-frame-rate H.264 TS with audio starting BEFORE video (negative A/V offset).
    let vfr_ts = dir.join("vfr_early_audio.ts");
    let mut vfr_cfg = H264EncoderConfig::new(WIDTH, HEIGHT, 30, 2_000);
    vfr_cfg.keyframe_interval = 30;
    let mut vfr_enc = RealH264Encoder::with_config(vfr_cfg);
    // 6 frames at 90 kHz PTS: [90000, 93000, 99000, 102000, 108000, 111000] (alternating 33ms / 67ms).
    let vfr_pts = [90_000u64, 93_000, 99_000, 102_000, 108_000, 111_000];
    let mut vfr_video_units = Vec::new();
    for (i, &pts_90k) in vfr_pts.iter().enumerate() {
        let (y, u, v) = picture(i);
        let (coded, _) =
            vfr_enc.encode_yuv420p(&topology, &y, &u, &v, pts_90k * 1_000 / 90, i == 0);
        let mut au = Vec::new();
        if i == 0 {
            au.extend_from_slice(&[0, 0, 0, 1]);
            au.extend_from_slice(vfr_enc.sps_nal());
            au.extend_from_slice(&[0, 0, 0, 1]);
            au.extend_from_slice(vfr_enc.pps_nal());
        }
        au.extend_from_slice(&avcc_sample_to_annexb(&coded.avcc_sample));
        vfr_video_units.push((Some(pts_90k), au));
    }
    // Audio starts 50 ms BEFORE video (PTS = 85_500 = 950 ms).
    let early_audio_pts = 85_500u64;
    let mut early_history = vec![[0.0; 1024]; 2];
    let mut early_audio_units = Vec::new();
    for (idx, chunk) in aac_pcm.chunks_exact(1024 * 2).enumerate() {
        let raw = encode_aac_lc_frame(chunk, &mut early_history, 2, SAMPLE_RATE, 192);
        let adts = wrap_adts_frame(&raw, 3, 2);
        let pts_90k = early_audio_pts + (idx as u64 * 1024 * 90_000) / u64::from(SAMPLE_RATE);
        early_audio_units.push((Some(pts_90k), adts));
    }
    build_mpeg_ts_file(
        &vfr_ts,
        false,
        0x1B,
        &vfr_video_units,
        0x0F,
        &early_audio_units,
    );
    let vfr_info = run(json!({"action": "analyze", "input": vfr_ts}));
    assert_eq!(vfr_info["frames"], json!(6));
    assert_eq!(vfr_info["variable_frame_rate"], json!(true), "{vfr_info}");
    assert_eq!(vfr_info["start_delay_ms"], json!(1000), "{vfr_info}");
    assert_eq!(
        vfr_info["audio_tracks"][0]["start_delay_ms"],
        json!(950),
        "{vfr_info}"
    );
    let vfr_out = dir.join("vfr_locked.mov");
    let vfr_rendered = run(json!({
        "action": "render",
        "input": vfr_ts,
        "output": vfr_out,
        "codec": "prores_422",
        "frame_rate": "30",
    }));
    assert!(
        vfr_rendered["output_frames"].as_u64().unwrap_or(0) >= 8,
        "VFR TS locked to 30 fps should duplicate held 67ms frames: {vfr_rendered}"
    );
    assert_eq!(audio_tracks(&vfr_out).len(), 1);
}

#[test]
fn transport_stream_streams_m2ts_and_reserves_budget_before_decoding() {
    use disc_library::media_pipeline::ac3::{generate_ac3_stream, Ac3Role};
    use disc_library::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

    let dir = scratch("ts-stream-budget");
    let data = dir.join("data");
    fs::create_dir_all(&data).expect("isolated data dir");
    let exe = binary();
    let m2ts_path = dir.join("clip.m2ts");
    let video_es = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 160,
        height: 128,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 8,
        telecined: false,
        letterboxed: false,
        luma_level: 4,
    });
    let audio_ac3 = generate_ac3_stream(12, Ac3Role::Main);
    let video_units: Vec<(Option<u64>, Vec<u8>)> = video_es
        .chunks(4096)
        .enumerate()
        .map(|(i, c)| (if i == 0 { Some(90_000) } else { None }, c.to_vec()))
        .collect();
    let audio_units: Vec<(Option<u64>, Vec<u8>)> = audio_ac3
        .chunks(2048)
        .enumerate()
        .map(|(i, c)| (if i == 0 { Some(90_000) } else { None }, c.to_vec()))
        .collect();
    build_mpeg_ts_file(&m2ts_path, true, 0x02, &video_units, 0x81, &audio_units);

    // 1. Analyze + render M2TS end-to-end
    let analysis = run(json!({"action": "analyze", "input": m2ts_path}));
    assert_eq!(analysis["container"], json!("m2ts"));
    assert_eq!(analysis["frames"], json!(8));
    let out_mov = dir.join("m2ts_out.mov");
    let rendered = run(json!({
        "action": "render",
        "input": m2ts_path,
        "output": out_mov,
        "codec": "prores_422",
        "workers": 2,
    }));
    assert_eq!(rendered["output_frames"], json!(8));
    assert_eq!(audio_tracks(&out_mov).len(), 1);

    // 2. Verify resource budget reservation runs BEFORE opening/decoding video
    //    in an isolated child process (using an impossibly tiny Standard
    //    ceiling via DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES so parallel tests
    //    in this process never see a mutated global budget).
    let tiny_out = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .env("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", "1024")
        .args([
            "--premiere-ingest",
            "render",
            &json!({
                "input": m2ts_path,
                "output": dir.join("should_refuse.mov"),
                "codec": "prores_422",
                "resource_mode": "standard",
            })
            .to_string(),
        ])
        .output()
        .expect("isolated tiny-budget CLI runs");
    assert!(
        !tiny_out.status.success(),
        "tiny Standard budget must refuse before decoding"
    );
    let err_msg = String::from_utf8_lossy(&tiny_out.stderr);
    assert!(
        err_msg.contains("memory ceiling") || err_msg.contains("memory budget"),
        "unexpected budget error: {err_msg}"
    );
    assert!(
        !dir.join("should_refuse.mov").exists(),
        "refused render must not create an output file before budget check"
    );

    // YOLO mode must still succeed uncapped even when Standard limit is tiny!
    let yolo_out = dir.join("yolo_m2ts.mov");
    let yolo_cli = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .env("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", "1024")
        .args([
            "--premiere-ingest",
            "render",
            &json!({
                "input": m2ts_path,
                "output": yolo_out,
                "codec": "prores_422",
                "resource_mode": "yolo",
                "workers": 3,
            })
            .to_string(),
        ])
        .output()
        .expect("isolated YOLO CLI runs");
    assert!(
        yolo_cli.status.success(),
        "YOLO mode remains uncapped: {}",
        String::from_utf8_lossy(&yolo_cli.stderr)
    );
    let yolo_report: Value = serde_json::from_slice(&yolo_cli.stdout).expect("YOLO report JSON");
    assert_eq!(yolo_report["output_frames"], json!(8));
    assert_eq!(yolo_report["workers"], json!(3));

    // 3. Prove H.264 TS indexing does NOT decode pixels and render reserves
    //    the frame budget BEFORE decoding: construct an H.264 TS whose SPS/PPS
    //    and frame 0 are real, while frame 1 has a valid VCL NAL header (first_mb=0)
    //    followed by intentionally corrupt slice payload bytes. Under a tiny
    //    Standard ceiling, `analyze` succeeds via streaming NAL/PTS scan and
    //    `render` refuses at budget reservation (not with a video decode error).
    let corrupt_ts = dir.join("h264_budget_before_decode.ts");
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new_rational(WIDTH, HEIGHT, 24_000, 1_001, 2_000);
    cfg.keyframe_interval = 24;
    let mut enc = RealH264Encoder::with_config(cfg);
    let (y0, u0, v0) = picture(0);
    let (coded0, _) = enc.encode_yuv420p(&topology, &y0, &u0, &v0, 0, true);
    let mut au0 = Vec::new();
    au0.extend_from_slice(&[0, 0, 0, 1]);
    au0.extend_from_slice(enc.sps_nal());
    au0.extend_from_slice(&[0, 0, 0, 1]);
    au0.extend_from_slice(enc.pps_nal());
    au0.extend_from_slice(&avcc_sample_to_annexb(&coded0.avcc_sample));
    // Frame 1: Annex-B start code + non-IDR VCL header (0x41) + first_mb=0 (0x80...) + corrupt tail
    let au1 = vec![0, 0, 0, 1, 0x41, 0x9A, 0x00, 0x00, 0xFF, 0xFF, 0xFF];
    build_mpeg_ts_file(
        &corrupt_ts,
        false,
        0x1B,
        &[(Some(90_000), au0), (Some(93_754), au1)],
        0x0F,
        &[],
    );
    let corrupt_info = run(json!({"action": "analyze", "input": corrupt_ts}));
    assert_eq!(corrupt_info["frames"], json!(2));
    assert_eq!(corrupt_info["nominal_frame_rate"], json!("24000/1001"));

    let budget_first_cli = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .env("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", "1024")
        .args([
            "--premiere-ingest",
            "render",
            &json!({
                "input": corrupt_ts,
                "output": dir.join("corrupt_refused.mov"),
                "codec": "prores_422",
                "resource_mode": "standard",
            })
            .to_string(),
        ])
        .output()
        .expect("isolated H.264 tiny-budget CLI runs");
    assert!(
        !budget_first_cli.status.success(),
        "tiny Standard budget must refuse BEFORE decoding H.264 TS"
    );
    let budget_first_err = String::from_utf8_lossy(&budget_first_cli.stderr);
    assert!(
        budget_first_err.contains("memory ceiling") || budget_first_err.contains("memory budget"),
        "expected budget refusal before H.264 decode, got: {budget_first_err}"
    );
    assert!(!dir.join("corrupt_refused.mov").exists());
}

#[test]
fn matroska_final_video_frame_without_duration_does_not_freeze_to_audio_end() {
    use disc_library::media_pipeline::mkv::{write_mkv, MkvAudioTrack, MkvPacket, MkvVideoTrack};

    let dir = scratch("mkv-longer-audio");
    let source = dir.join("short_video_long_audio.mkv");

    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, 25, 2_000);
    config.keyframe_interval = 25;
    let mut encoder = RealH264Encoder::with_config(config);

    // 10 CFR video frames at 25 fps = 400 ms total (pts 0..=360 ms).
    let mut video_packets = Vec::new();
    for i in 0..10usize {
        let (y, u, v) = picture(i);
        let ts_ms = i as u64 * 40;
        let (coded, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, ts_ms * 1_000, i == 0);
        video_packets.push(MkvPacket {
            timestamp_ms: ts_ms,
            duration_ms: 40,
            keyframe: coded.keyframe,
            data: coded.avcc_sample,
        });
    }

    // Audio is 2000 ms (5x longer than video!), so Segment Duration = 2000 ms.
    let pcm_samples = tone(SAMPLE_RATE, 2_000, 440.0, 0.0);
    let mut pcm_bytes = Vec::with_capacity(pcm_samples.len() * 4);
    for s in &pcm_samples {
        let q = (*s * 30_000.0).round() as i16;
        pcm_bytes.extend_from_slice(&q.to_le_bytes());
        pcm_bytes.extend_from_slice(&(-q).to_le_bytes());
    }
    let audio_track = MkvAudioTrack {
        codec_id: "A_PCM/INT/LIT".to_owned(),
        codec_private: Vec::new(),
        sample_rate: SAMPLE_RATE,
        channels: 2,
        bit_depth: 16,
        language: *b"eng",
        name: "Long Audio".to_owned(),
        default_track: true,
        codec_delay_ns: 0,
        packets: vec![MkvPacket {
            timestamp_ms: 0,
            duration_ms: 2_000,
            keyframe: true,
            data: pcm_bytes,
        }],
    };
    let video_track_spec = MkvVideoTrack {
        codec_id: "V_MPEG4/ISO/AVC".to_owned(),
        codec_private: encoder.avcc_record(),
        width: WIDTH as u32,
        height: HEIGHT as u32,
        fps: (25, 1),
        packets: video_packets,
    };
    write_mkv(&source, Some(&video_track_spec), &[audio_track]).expect("write mkv");

    let analysis = run(json!({"action": "analyze", "input": source}));
    assert_eq!(analysis["frames"], json!(10));
    assert_eq!(
        analysis["variable_frame_rate"],
        json!(false),
        "CFR video with longer audio must not become VFR with a 1640 ms final frame: {analysis}"
    );
    assert_eq!(
        analysis["longest_frame_ms"],
        json!(40),
        "final video frame must infer 40 ms, not stretch to audio end: {analysis}"
    );
    assert_eq!(analysis["duration_ms"], json!(400), "{analysis}");

    let plan = run(json!({"action": "plan", "input": source, "frame_rate": "25"}));
    assert_eq!(
        plan["output_frames"],
        json!(10),
        "CFR plan must not emit a 1.6s frozen tail: {plan}"
    );
    assert_eq!(plan["duplicated_frames"], json!(0), "{plan}");

    let out_mov = dir.join("no_frozen_tail.mov");
    let rendered = run(json!({
        "action": "render",
        "input": source,
        "output": out_mov,
        "codec": "prores_422",
        "frame_rate": "25",
    }));
    assert_eq!(rendered["output_frames"], json!(10));
    assert_eq!(video_track(&out_mov).sizes.len(), 10);

    // Also test a Matroska file WITHOUT TrackEntry DefaultDuration (fps=(0,0))
    // and with longer audio (2000 ms), ensuring median inter-frame video delta
    // is inferred rather than stretching the final video frame to audio end.
    let no_default_mkv = dir.join("no_default_dur_long_audio.mkv");
    let mut enc2 = RealH264Encoder::with_config(H264EncoderConfig::new(WIDTH, HEIGHT, 30, 2_000));
    let mut vpkts2 = Vec::new();
    for i in 0..8usize {
        let (y, u, v) = picture(i);
        let ts_ms = i as u64 * 33;
        let (coded, _) = enc2.encode_yuv420p(&topology, &y, &u, &v, ts_ms * 1_000, i == 0);
        vpkts2.push(MkvPacket {
            timestamp_ms: ts_ms,
            duration_ms: 0, // omit explicit BlockDuration on final frame
            keyframe: coded.keyframe,
            data: coded.avcc_sample,
        });
    }
    let long_audio2 = MkvAudioTrack {
        codec_id: "A_PCM/INT/LIT".to_owned(),
        codec_private: Vec::new(),
        sample_rate: SAMPLE_RATE,
        channels: 2,
        bit_depth: 16,
        language: *b"eng",
        name: "Long Audio 2".to_owned(),
        default_track: true,
        codec_delay_ns: 0,
        packets: vec![MkvPacket {
            timestamp_ms: 0,
            duration_ms: 2_000,
            keyframe: true,
            data: vec![0u8; (SAMPLE_RATE as usize * 2) * 4],
        }],
    };
    let vtrack2 = MkvVideoTrack {
        codec_id: "V_MPEG4/ISO/AVC".to_owned(),
        codec_private: enc2.avcc_record(),
        width: WIDTH as u32,
        height: HEIGHT as u32,
        fps: (0, 0), // omit DefaultDuration
        packets: vpkts2,
    };
    write_mkv(&no_default_mkv, Some(&vtrack2), &[long_audio2])
        .expect("write mkv without DefaultDuration");
    let info2 = run(json!({"action": "analyze", "input": no_default_mkv}));
    assert_eq!(info2["frames"], json!(8));
    assert_eq!(
        info2["longest_frame_ms"],
        json!(33),
        "MKV without DefaultDuration must infer final frame from video cadence, not 2000ms audio end: {info2}"
    );
    assert_eq!(info2["duration_ms"], json!(264), "{info2}");
}

fn build_avi_uncompressed_dib(
    path: &Path,
    width: usize,
    height: usize,
    top_down: bool,
    bit_count: u16,
    bitfields: Option<[u32; 3]>,
) {
    let bytes_per_pixel = usize::from(bit_count / 8);
    let stride = (width * bytes_per_pixel + 3) & !3;
    // Top half of the picture is bright white/yellow (R=248, G=248, B=248),
    // bottom half is dark blue (R=0, G=0, B=32) so orientation flips luma by >180.
    let mut frame = vec![0u8; stride * height];
    for visual_y in 0..height {
        let is_top = visual_y < height / 2;
        let (r, g, b) = if is_top {
            (248u8, 248u8, 248u8)
        } else {
            (0u8, 0u8, 32u8)
        };
        let stored_row = if top_down {
            visual_y
        } else {
            height - 1 - visual_y
        };
        let row_off = stored_row * stride;
        for x in 0..width {
            let p = row_off + x * bytes_per_pixel;
            match bit_count {
                16 => {
                    let word: u16 = if bitfields == Some([0xF800, 0x07E0, 0x001F]) {
                        (((u16::from(r) >> 3) & 0x1F) << 11)
                            | (((u16::from(g) >> 2) & 0x3F) << 5)
                            | ((u16::from(b) >> 3) & 0x1F)
                    } else {
                        // Standard BI_RGB 16-bit is RGB555
                        (((u16::from(r) >> 3) & 0x1F) << 10)
                            | (((u16::from(g) >> 3) & 0x1F) << 5)
                            | ((u16::from(b) >> 3) & 0x1F)
                    };
                    frame[p..p + 2].copy_from_slice(&word.to_le_bytes());
                }
                24 => {
                    frame[p] = b;
                    frame[p + 1] = g;
                    frame[p + 2] = r;
                }
                32 => {
                    frame[p] = b;
                    frame[p + 1] = g;
                    frame[p + 2] = r;
                    frame[p + 3] = 255;
                }
                _ => panic!("unsupported bit_count {bit_count}"),
            }
        }
    }

    let mut movi_body = Vec::new();
    movi_body.extend_from_slice(b"movi");
    for _ in 0..2 {
        movi_body.extend_from_slice(b"00db");
        movi_body.extend_from_slice(&(frame.len() as u32).to_le_bytes());
        movi_body.extend_from_slice(&frame);
        if frame.len() % 2 == 1 {
            movi_body.push(0);
        }
    }

    let mut avih = vec![0u8; 56];
    avih[0..4].copy_from_slice(&40_000u32.to_le_bytes());
    avih[16..20].copy_from_slice(&2u32.to_le_bytes());
    avih[24..28].copy_from_slice(&1u32.to_le_bytes());
    avih[32..36].copy_from_slice(&(width as u32).to_le_bytes());
    avih[36..40].copy_from_slice(&(height as u32).to_le_bytes());

    let mut v_strh = vec![0u8; 56];
    v_strh[0..4].copy_from_slice(b"vids");
    v_strh[4..8].copy_from_slice(b"DIB ");
    v_strh[20..24].copy_from_slice(&1u32.to_le_bytes());
    v_strh[24..28].copy_from_slice(&25u32.to_le_bytes());
    v_strh[32..36].copy_from_slice(&2u32.to_le_bytes());

    let mut v_strf = vec![0u8; 40];
    v_strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    v_strf[4..8].copy_from_slice(&(width as u32).to_le_bytes());
    let signed_h: i32 = if top_down {
        -(height as i32)
    } else {
        height as i32
    };
    v_strf[8..12].copy_from_slice(&signed_h.to_le_bytes());
    v_strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    v_strf[14..16].copy_from_slice(&bit_count.to_le_bytes());
    let bi_compression: u32 = if bitfields.is_some() { 3 } else { 0 };
    v_strf[16..20].copy_from_slice(&bi_compression.to_le_bytes());
    if let Some(masks) = bitfields {
        for m in masks {
            v_strf.extend_from_slice(&m.to_le_bytes());
        }
    }

    let mut v_strl = Vec::new();
    v_strl.extend_from_slice(b"strl");
    v_strl.extend_from_slice(b"strh");
    v_strl.extend_from_slice(&(v_strh.len() as u32).to_le_bytes());
    v_strl.extend_from_slice(&v_strh);
    v_strl.extend_from_slice(b"strf");
    v_strl.extend_from_slice(&(v_strf.len() as u32).to_le_bytes());
    v_strl.extend_from_slice(&v_strf);

    let mut hdrl = Vec::new();
    hdrl.extend_from_slice(b"hdrl");
    hdrl.extend_from_slice(b"avih");
    hdrl.extend_from_slice(&(avih.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&avih);
    hdrl.extend_from_slice(b"LIST");
    hdrl.extend_from_slice(&(v_strl.len() as u32).to_le_bytes());
    hdrl.extend_from_slice(&v_strl);

    let mut riff = Vec::new();
    riff.extend_from_slice(b"RIFF");
    riff.extend_from_slice(&0u32.to_le_bytes());
    riff.extend_from_slice(b"AVI ");
    riff.extend_from_slice(b"LIST");
    riff.extend_from_slice(&(hdrl.len() as u32).to_le_bytes());
    riff.extend_from_slice(&hdrl);
    riff.extend_from_slice(b"LIST");
    riff.extend_from_slice(&(movi_body.len() as u32).to_le_bytes());
    riff.extend_from_slice(&movi_body);
    let riff_size = (riff.len() - 8) as u32;
    riff[4..8].copy_from_slice(&riff_size.to_le_bytes());
    fs::write(path, &riff).expect("write DIB AVI");
}

#[test]
fn avi_uncompressed_dib_decodes_top_down_bottom_up_and_16_24_32_bit() {
    let dir = scratch("avi-dib-variants");
    let cases: &[(&str, bool, u16, Option<[u32; 3]>)] = &[
        ("bottom_up_24", false, 24, None),
        ("top_down_24", true, 24, None),
        ("bottom_up_32", false, 32, None),
        ("top_down_32", true, 32, None),
        ("bottom_up_16_rgb555", false, 16, None),
        (
            "top_down_16_rgb565",
            true,
            16,
            Some([0xF800, 0x07E0, 0x001F]),
        ),
    ];

    for &(label, top_down, bit_count, bitfields) in cases {
        let avi = dir.join(format!("{label}.avi"));
        let mov = dir.join(format!("{label}.mov"));
        build_avi_uncompressed_dib(&avi, 64, 64, top_down, bit_count, bitfields);
        let report = run(json!({
            "action": "render",
            "input": avi,
            "output": mov,
            "codec": "prores_422",
            "frame_rate": "25",
        }));
        assert_eq!(report["output_frames"], json!(2), "{label}");

        let frame_bytes = first_sample(&mov, &video_track(&mov));
        let dec = decode_prores_frame(&frame_bytes)
            .unwrap_or_else(|e| panic!("{label}: ProRes decode failed: {e}"));
        let (y, _, _) = dec.to_yuv420p_8bit();
        let ys = y.as_slice();
        let top_avg: f64 = (4..24)
            .flat_map(|r| (8..56).map(move |c| f64::from(ys[r * 64 + c])))
            .sum::<f64>()
            / (20.0 * 48.0);
        let bot_avg: f64 = (40..60)
            .flat_map(|r| (8..56).map(move |c| f64::from(ys[r * 64 + c])))
            .sum::<f64>()
            / (20.0 * 48.0);
        assert!(
            top_avg > 190.0 && bot_avg < 60.0,
            "{label}: expected bright top (>190) and dark bottom (<60), got top={top_avg:.1}, bottom={bot_avg:.1}"
        );
    }
}

struct Mpeg2BitWriter {
    out: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl Mpeg2BitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, val: u32, count: u8) {
        for i in (0..count).rev() {
            let bit = ((val >> i) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.bits += 1;
            if self.bits == 8 {
                self.out.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn align_byte(&mut self) {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.out.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn write_start_code(&mut self, code: u8) {
        self.align_byte();
        self.out.extend_from_slice(&[0x00, 0x00, 0x01, code]);
    }

    fn finish(mut self) -> Vec<u8> {
        self.align_byte();
        self.out
    }
}

fn write_mpeg2_dc(bw: &mut Mpeg2BitWriter, diff: i32, luma: bool) {
    const LUMA: [(u32, u8); 12] = [
        (0b100, 3),
        (0b00, 2),
        (0b01, 2),
        (0b101, 3),
        (0b110, 3),
        (0b1110, 4),
        (0b11110, 5),
        (0b111110, 6),
        (0b1111110, 7),
        (0b11111110, 8),
        (0b111111110, 9),
        (0b111111111, 9),
    ];
    const CHROMA: [(u32, u8); 12] = [
        (0b00, 2),
        (0b01, 2),
        (0b10, 2),
        (0b110, 3),
        (0b1110, 4),
        (0b11110, 5),
        (0b111110, 6),
        (0b1111110, 7),
        (0b11111110, 8),
        (0b111111110, 9),
        (0b1111111110, 10),
        (0b1111111111, 10),
    ];
    let a = diff.unsigned_abs();
    let mut size = 0u8;
    while (1u32 << size) <= a {
        size += 1;
    }
    let (code, bits) = if luma {
        LUMA[size as usize]
    } else {
        CHROMA[size as usize]
    };
    bw.write_bits(code, bits);
    if size > 0 {
        let value = if diff > 0 {
            diff as u32
        } else {
            (diff + (1 << size) - 1) as u32
        };
        bw.write_bits(value, size);
    }
}

fn build_field_coded_mpeg2_units(width: u16, height: u16) -> Vec<(Option<u64>, Vec<u8>)> {
    assert_eq!(width % 16, 0);
    assert_eq!(height % 32, 0);
    let cols = u32::from(width / 16);
    let field_rows = u32::from(height / 32);

    let write_seq = |bw: &mut Mpeg2BitWriter| {
        bw.write_start_code(0xB3);
        bw.write_bits(u32::from(width) & 0xFFF, 12);
        bw.write_bits(u32::from(height) & 0xFFF, 12);
        bw.write_bits(2, 4); // 4:3
        bw.write_bits(4, 4); // 29.97 fps (30000/1001)
        bw.write_bits(15_000, 18);
        bw.write_bits(1, 1);
        bw.write_bits(112, 10);
        bw.write_bits(0, 3);
        bw.align_byte();

        // Sequence extension: progressive_sequence = 0 (interlaced), 4:2:0
        bw.write_start_code(0xB5);
        bw.write_bits(1, 4);
        bw.write_bits(0x48, 8);
        bw.write_bits(0, 1); // progressive_sequence = 0
        bw.write_bits(1, 2); // chroma_format = 4:2:0
        bw.write_bits(u32::from(width) >> 12, 2);
        bw.write_bits(u32::from(height) >> 12, 2);
        bw.write_bits(0, 12);
        bw.write_bits(1, 1);
        bw.write_bits(0, 8);
        bw.write_bits(0, 1);
        bw.write_bits(0, 2);
        bw.write_bits(0, 5);
        bw.align_byte();
    };

    let write_field_pic = |bw: &mut Mpeg2BitWriter,
                           coding_type: u32,
                           temporal_ref: u32,
                           structure: u32,
                           y_val: i32,
                           predict_from_field: Option<u32>| {
        bw.write_start_code(0x00);
        bw.write_bits(temporal_ref & 0x3FF, 10);
        bw.write_bits(coding_type, 3);
        bw.write_bits(0xFFFF, 16);
        for _ in 1..coding_type {
            bw.write_bits(0, 1);
            bw.write_bits(7, 3);
        }
        bw.write_bits(0, 1);
        bw.align_byte();

        // Picture coding extension: structure = 1 (top field) or 2 (bottom field)
        bw.write_start_code(0xB5);
        bw.write_bits(8, 4);
        bw.write_bits(0x1111, 16);
        bw.write_bits(0, 2); // intra_dc_precision = 8-bit
        bw.write_bits(structure, 2);
        bw.write_bits(0, 10);
        bw.align_byte();

        for row in 0..field_rows {
            bw.write_start_code((row + 1) as u8);
            bw.write_bits(8, 5); // quantiser_scale_code
            bw.write_bits(0, 1); // extra_bit_slice
            if let Some(ref_field_structure) = predict_from_field {
                for _col in 0..cols {
                    // macroblock_address_increment=1 ('1'), P MB type MC not coded ('001'),
                    // field_motion_type=field ('01') -> 0b100101 (6 bits)
                    bw.write_bits(0b100101, 6);
                    bw.write_bits(ref_field_structure - 1, 1); // motion_vertical_field_select
                    bw.write_bits(0b11, 2); // zero horizontal & vertical motion_code
                }
            } else {
                let mut pred = [128i32; 3];
                for _col in 0..cols {
                    bw.write_bits(1, 1); // address increment 1
                    bw.write_bits(1, 1); // intra MB
                    for _ in 0..4 {
                        write_mpeg2_dc(bw, y_val - pred[0], true);
                        pred[0] = y_val;
                        bw.write_bits(0b10, 2); // EOB
                    }
                    write_mpeg2_dc(bw, 128 - pred[1], false);
                    pred[1] = 128;
                    bw.write_bits(0b10, 2);
                    write_mpeg2_dc(bw, 128 - pred[2], false);
                    pred[2] = 128;
                    bw.write_bits(0b10, 2);
                }
            }
            bw.align_byte();
        }
    };

    // 4 displayed frames = 8 field pictures:
    //   Frame 0 (TFF, I+I): top=48, bottom=180
    //   Frame 1 (TFF, I+P): top=72, bottom predicted from top (=72)
    //   Frame 2 (BFF, I+I): bottom=196, top=88
    //   Frame 3 (TFF, I+I): top=104, bottom=212
    let base_pts = 90_000u64;
    let specs: [(u32, u32, u32, i32, u32, u32, i32, bool); 4] = [
        (0, 1, 1, 48, 2, 1, 180, false),
        (1, 1, 1, 72, 2, 2, 0, true),
        (2, 2, 1, 196, 1, 1, 88, false),
        (3, 1, 1, 104, 2, 1, 212, false),
    ];

    let mut units = Vec::with_capacity(8);
    for (idx, &(tref, s1, k1, y1, s2, k2, y2, second_predicted)) in specs.iter().enumerate() {
        let frame_pts = base_pts + (idx as u64) * 3_003;
        let mut bw1 = Mpeg2BitWriter::new();
        if idx == 0 {
            write_seq(&mut bw1);
        }
        write_field_pic(&mut bw1, k1, tref, s1, y1, None);
        units.push((Some(frame_pts), bw1.finish()));

        let mut bw2 = Mpeg2BitWriter::new();
        write_field_pic(&mut bw2, k2, tref, s2, y2, second_predicted.then_some(s1));
        if idx + 1 == specs.len() {
            bw2.write_start_code(0xB7);
        }
        units.push((Some(frame_pts + 1_501), bw2.finish()));
    }
    units
}

#[test]
fn field_coded_mpeg2_ts_indexes_displayed_frames_and_renders_cleanly() {
    use disc_library::media_pipeline::ac3::{generate_ac3_stream, Ac3Role};
    use disc_library::media_pipeline::mpeg2::decode_mpeg2;

    let dir = scratch("mpeg2-field-coded-ts");
    let field_units = build_field_coded_mpeg2_units(64, 64);
    assert_eq!(
        field_units.len(),
        8,
        "4 displayed frames = 8 field pictures"
    );

    // Verify our real MPEG-2 field-coded elementary stream decodes to exactly 4 woven frames.
    let mut full_es = Vec::new();
    for (_, bytes) in &field_units {
        full_es.extend_from_slice(bytes);
    }
    let decoded = decode_mpeg2(&full_es).expect("field-coded MPEG-2 must decode cleanly");
    assert_eq!(
        decoded.len(),
        4,
        "8 paired fields must decode to 4 displayed frames"
    );
    assert_eq!(decoded[0].y[0], 48);
    assert_eq!(decoded[0].y[64], 180);
    assert_eq!(decoded[1].y[0], 72);
    assert_eq!(decoded[1].y[64], 72);
    assert_eq!(decoded[2].y[0], 88);
    assert_eq!(decoded[2].y[64], 196);

    // 1. Field-coded MPEG-2 in MPEG-TS (with per-field PES packets + PTS and AC-3 audio).
    let ts_path = dir.join("field_coded.ts");
    let audio_ac3 = generate_ac3_stream(6, Ac3Role::Main);
    let audio_units: Vec<(Option<u64>, Vec<u8>)> = audio_ac3
        .chunks(2048)
        .enumerate()
        .map(|(i, c)| (if i == 0 { Some(90_000) } else { None }, c.to_vec()))
        .collect();
    build_mpeg_ts_file(&ts_path, false, 0x02, &field_units, 0x81, &audio_units);

    let analysis = run(json!({"action": "analyze", "input": ts_path}));
    assert_eq!(analysis["container"], json!("mpeg-ts"));
    assert_eq!(
        analysis["frames"],
        json!(4),
        "field-coded MPEG-2 TS must index 4 displayed frames, not 8 field pictures: {analysis}"
    );
    assert_eq!(
        analysis["nominal_frame_rate"],
        json!("30000/1001"),
        "{analysis}"
    );
    assert_eq!(
        analysis["average_frame_rate"],
        json!("30000/1001"),
        "{analysis}"
    );
    assert_eq!(analysis["variable_frame_rate"], json!(false), "{analysis}");
    assert_eq!(analysis["duration_ms"], json!(133), "{analysis}");
    assert_eq!(analysis["start_delay_ms"], json!(1000), "{analysis}");

    let out_mov = dir.join("field_coded_out.mov");
    let rendered = run(json!({
        "action": "render",
        "input": ts_path,
        "output": out_mov,
        "codec": "prores_422",
        "workers": 2,
    }));
    assert_eq!(rendered["source_frames"], json!(4), "{rendered}");
    assert_eq!(rendered["output_frames"], json!(4), "{rendered}");
    assert_eq!(rendered["duration_ms"], json!(134), "{rendered}");
    assert_eq!(video_track(&out_mov).sizes.len(), 4);
    assert_eq!(audio_tracks(&out_mov).len(), 1);

    // Confirm the woven top/bottom fields survived render into ProRes.
    let first_prores = decode_prores_frame(&first_sample(&out_mov, &video_track(&out_mov)))
        .expect("decode rendered ProRes frame");
    let (py, _, _) = first_prores.to_yuv420p_8bit();
    let even_avg: f64 = (0..64)
        .step_by(2)
        .map(|r| f64::from(py[r * 64 + 32]))
        .sum::<f64>()
        / 32.0;
    let odd_avg: f64 = (1..64)
        .step_by(2)
        .map(|r| f64::from(py[r * 64 + 32]))
        .sum::<f64>()
        / 32.0;
    assert!(
        (even_avg - 48.0).abs() < 12.0 && (odd_avg - 180.0).abs() < 12.0,
        "expected woven top (~48) and bottom (~180) fields, got even={even_avg:.1}, odd={odd_avg:.1}"
    );

    // 2. Field-coded MPEG-2 in M2TS with PTS only on the first PES packet and
    //    arbitrary small chunks splitting picture headers and 0xB5 extensions.
    let m2ts_path = dir.join("field_coded_chunked.m2ts");
    let chunked_units: Vec<(Option<u64>, Vec<u8>)> = full_es
        .chunks(13)
        .enumerate()
        .map(|(i, c)| (if i == 0 { Some(90_000) } else { None }, c.to_vec()))
        .collect();
    build_mpeg_ts_file(&m2ts_path, true, 0x02, &chunked_units, 0x81, &audio_units);
    let m2ts_analysis = run(json!({"action": "analyze", "input": m2ts_path}));
    assert_eq!(m2ts_analysis["container"], json!("m2ts"));
    assert_eq!(m2ts_analysis["frames"], json!(4), "{m2ts_analysis}");
    assert_eq!(m2ts_analysis["duration_ms"], json!(133), "{m2ts_analysis}");
    let m2ts_mov = dir.join("field_coded_m2ts.mov");
    let m2ts_rendered = run(json!({
        "action": "render",
        "input": m2ts_path,
        "output": m2ts_mov,
        "codec": "prores_422",
    }));
    assert_eq!(m2ts_rendered["output_frames"], json!(4), "{m2ts_rendered}");

    // 3. Field-coded MPEG-2 in bare elementary stream (.m2v) also indexes displayed frames.
    let m2v_path = dir.join("field_coded.m2v");
    fs::write(&m2v_path, &full_es).expect("write field-coded .m2v");
    let es_analysis = run(json!({"action": "analyze", "input": m2v_path}));
    assert_eq!(es_analysis["frames"], json!(4), "{es_analysis}");
    assert_eq!(es_analysis["duration_ms"], json!(133), "{es_analysis}");
    let es_mov = dir.join("field_coded_es.mov");
    let es_rendered = run(json!({
        "action": "render",
        "input": m2v_path,
        "output": es_mov,
        "codec": "prores_422",
    }));
    assert_eq!(es_rendered["output_frames"], json!(4), "{es_rendered}");
}

#[test]
fn arbitrary_valid_rational_target_frame_rates_work_across_core_cli_and_settings_on_real_media() {
    use disc_library::media_pipeline::h264::{parse_avcc_timing_info, BaselineH264Decoder};

    let dir = scratch("custom-rational-rates");
    let data = dir.join("data");
    fs::create_dir_all(&data).expect("the data directory is created");
    let source = dir.join("source.mov");
    // Real VFR + stereo PCM QuickTime source (~700 ms duration).
    build_source(&source);

    // 1. Plan, ProRes render, H.264 render, proxy, and split at non-catalog
    //    decimal, fractional, sub-1-fps, and high-fps rational rates.
    for (rate_json, expected_key, expected_num, expected_den, expected_frames) in [
        (json!("12.5"), "25/2", 25u32, 2u32, 9usize),
        (json!(12.5), "25/2", 25u32, 2u32, 9usize),
        (
            json!("24000/1001"),
            "24000/1001",
            24_000u32,
            1_001u32,
            17usize,
        ),
        (
            json!("15000/1001"),
            "15000/1001",
            15_000u32,
            1_001u32,
            11usize,
        ),
        (json!("0.5"), "1/2", 1u32, 2u32, 1usize),
        (json!("144"), "144", 144u32, 1u32, 98usize),
    ] {
        let planned = run(json!({
            "action": "plan",
            "input": source,
            "frame_rate": rate_json,
        }));
        assert_eq!(planned["frame_rate"], json!(expected_key), "{planned}");
        assert_eq!(
            planned["output_frames"],
            json!(expected_frames),
            "{planned}"
        );

        let tag = expected_key.replace('/', "_");
        let prores_out = dir.join(format!("prores_{tag}.mov"));
        let proxy_out = dir.join(format!("proxy_{tag}.mov"));
        let stem_dir = dir.join(format!("stems_{tag}"));
        let rendered = run(json!({
            "action": "render",
            "input": source,
            "output": prores_out,
            "proxy_output": proxy_out,
            "proxy_scale": "half",
            "output_dir": stem_dir,
            "codec": "prores_422",
            "frame_rate": rate_json,
        }));
        assert_eq!(rendered["frame_rate"], json!(expected_key), "{rendered}");
        assert_eq!(
            rendered["output_frames"],
            json!(expected_frames),
            "{rendered}"
        );
        assert_eq!(
            rendered["proxy"]["frame_rate"],
            json!(expected_key),
            "{rendered}"
        );
        assert_eq!(
            rendered["proxy"]["output_frames"],
            json!(expected_frames),
            "{rendered}"
        );

        for file in [&prores_out, &proxy_out] {
            let track = video_track(file);
            assert_eq!(
                track.timescale,
                expected_num,
                "{} timescale",
                file.display()
            );
            assert_eq!(
                track.sample_delta,
                expected_den,
                "{} sample_delta",
                file.display()
            );
            assert_eq!(
                track.sizes.len(),
                expected_frames,
                "{} frame count",
                file.display()
            );
            assert!(
                track.sample_durations.iter().all(|&d| d == expected_den),
                "{} sample durations must all be {expected_den}",
                file.display()
            );
        }
    }

    // 2. H.264 encode at 12.5 fps (25/2) preserves container rational clock,
    //    SPS VUI timing info, and decodes cleanly through the in-product decoder.
    let h264_12_5 = dir.join("h264_12_5.mov");
    let h264_report = run(json!({
        "action": "render",
        "input": source,
        "output": h264_12_5,
        "codec": "h264",
        "rate_control": "vbr_1pass",
        "target_bitrate": 1_500,
        "frame_rate": "12.5",
    }));
    assert_eq!(h264_report["frame_rate"], json!("25/2"), "{h264_report}");
    assert_eq!(h264_report["output_frames"], json!(9), "{h264_report}");
    let h264_track = video_track(&h264_12_5);
    assert_eq!(h264_track.timescale, 25);
    assert_eq!(h264_track.sample_delta, 2);
    assert_eq!(h264_track.sizes.len(), 9);
    let vui = parse_avcc_timing_info(&h264_track.avcc_record)
        .expect("12.5 fps H.264 stream must carry VUI timing");
    assert_eq!(vui.frame_rate(), Some((25, 2)));
    let mut dec = BaselineH264Decoder::from_avcc(&h264_track.avcc_record)
        .expect("12.5 fps H.264 decoder initializes");
    let mut f = fs::File::open(&h264_12_5).expect("12.5 fps H.264 file opens");
    for idx in 0..h264_track.sizes.len() {
        let sample = read_sample(&mut f, &h264_track, idx).expect("sample reads");
        let pic = dec.decode_avcc_sample(&sample).expect("sample decodes");
        assert_eq!((pic.width, pic.height), (WIDTH as usize, HEIGHT as usize));
    }

    // 3. Standalone split and proxy actions accept custom rational rates.
    let split_dir = dir.join("split_12_5");
    let split_report = run(json!({
        "action": "split",
        "input": source,
        "output_dir": split_dir,
        "frame_rate": "12.5",
    }));
    assert_eq!(split_report["frame_rate"], json!("25/2"), "{split_report}");
    let standalone_proxy = dir.join("standalone_proxy_12_5.mov");
    let proxy_report = run(json!({
        "action": "proxy",
        "input": source,
        "output": standalone_proxy,
        "proxy_scale": "half",
        "frame_rate": "12.5",
    }));
    assert_eq!(proxy_report["frame_rate"], json!("25/2"), "{proxy_report}");
    assert_eq!(video_track(&standalone_proxy).timescale, 25);
    assert_eq!(video_track(&standalone_proxy).sample_delta, 2);

    // 4. Real CLI binary: saved setting + direct CLI render/plan accept 12.5 and 24000/1001,
    //    and reject invalid rates cleanly with a scoped error.
    let exe = binary();
    for valid_setting in ["12.5", "24000/1001"] {
        let out = Command::new(&exe)
            .env("DISC_LIBRARY_DATA", &data)
            .args([
                "--settings-set",
                &format!("premiere_ingest.frame_rate={valid_setting}"),
            ])
            .output()
            .expect("settings-set runs");
        assert!(
            out.status.success(),
            "settings-set {valid_setting} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    // Setting saved to 12.5 flows into a CLI plan that omits frame_rate.
    let set_12_5 = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .args(["--settings-set", "premiere_ingest.frame_rate=12.5"])
        .output()
        .expect("settings-set 12.5 runs");
    assert!(set_12_5.status.success());
    let cli_plan_inherited = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--premiere-ingest",
            "plan",
            &json!({"input": source}).to_string(),
        ])
        .output()
        .expect("CLI plan runs");
    assert!(
        cli_plan_inherited.status.success(),
        "CLI inherited 12.5 plan failed: {}",
        String::from_utf8_lossy(&cli_plan_inherited.stderr)
    );
    let inherited_json: Value =
        serde_json::from_slice(&cli_plan_inherited.stdout).expect("CLI JSON");
    assert_eq!(
        inherited_json["frame_rate"],
        json!("25/2"),
        "{inherited_json}"
    );
    assert_eq!(
        inherited_json["output_frames"],
        json!(9),
        "{inherited_json}"
    );

    // Explicit CLI numeric & fraction overrides and scoped rejection of invalid rates.
    let cli_plan_frac = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--premiere-ingest",
            "plan",
            &json!({"input": source, "frame_rate": "24000/1001"}).to_string(),
        ])
        .output()
        .expect("CLI fraction plan runs");
    assert!(cli_plan_frac.status.success());
    let frac_json: Value = serde_json::from_slice(&cli_plan_frac.stdout).expect("CLI JSON");
    assert_eq!(frac_json["frame_rate"], json!("24000/1001"), "{frac_json}");

    for invalid_setting in ["0", "-5", "nan", "inf", "24/0", "4294967296"] {
        let bad = Command::new(&exe)
            .env("DISC_LIBRARY_DATA", &data)
            .args([
                "--settings-set",
                &format!("premiere_ingest.frame_rate={invalid_setting}"),
            ])
            .output()
            .expect("settings-set invalid runs");
        assert!(
            !bad.status.success(),
            "settings-set must reject invalid rate {invalid_setting}"
        );
    }
    for invalid_rate in [
        json!("0"),
        json!("-12.5"),
        json!("nan"),
        json!("inf"),
        json!("24/0"),
        json!("4294967296"),
        json!("1/4294967296"),
        json!("1e20"),
    ] {
        let refused = premiere_ingest::operation(&json!({
            "action": "plan",
            "input": source,
            "frame_rate": invalid_rate,
        }))
        .expect_err(&format!("invalid rate {invalid_rate} must be refused"));
        assert!(refused.contains("frame rate"), "{invalid_rate}: {refused}");
    }
}

#[test]
fn matroska_metadata_limit_is_configurable_across_core_cli_mcp_settings_and_lifted_in_yolo() {
    use disc_library::media_pipeline::mkv::{write_mkv, MkvAudioTrack, MkvPacket, MkvVideoTrack};
    use disc_library::memory_budget::ResourceMode;

    let dir = scratch("mkv-meta-limit");
    let data = dir.join("data");
    fs::create_dir_all(&data).expect("isolated data dir");
    let exe = binary();
    let source = dir.join("real_meta.mkv");

    // Build a real H.264 + 16-bit PCM Matroska clip whose Tracks metadata
    // element is well above 64 bytes (using a realistic multi-track header).
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(WIDTH, HEIGHT, SOURCE_RATE, 2_000);
    cfg.keyframe_interval = SOURCE_RATE;
    let mut enc = RealH264Encoder::with_config(cfg);
    let mut video_packets = Vec::with_capacity(4);
    for i in 0..4usize {
        let (y, u, v) = picture(i);
        let ts_ms = i as u64 * 40;
        let (coded, _) = enc.encode_yuv420p(&topology, &y, &u, &v, ts_ms * 1_000, i == 0);
        video_packets.push(MkvPacket {
            timestamp_ms: ts_ms,
            duration_ms: 40,
            keyframe: coded.keyframe,
            data: coded.avcc_sample,
        });
    }
    let pcm_samples = tone(SAMPLE_RATE, 160, 440.0, 0.0);
    let mut pcm_bytes = Vec::with_capacity(pcm_samples.len() * 2);
    for s in &pcm_samples {
        let q = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        pcm_bytes.extend_from_slice(&q.to_le_bytes());
    }
    let audio_track = MkvAudioTrack {
        codec_id: "A_PCM/INT/LIT".to_owned(),
        codec_private: Vec::new(),
        sample_rate: SAMPLE_RATE,
        channels: 1,
        bit_depth: 16,
        language: *b"eng",
        name: format!("Studio Dialogue {}", "A".repeat(256)),
        default_track: true,
        codec_delay_ns: 0,
        packets: vec![MkvPacket {
            timestamp_ms: 0,
            duration_ms: 160,
            keyframe: true,
            data: pcm_bytes,
        }],
    };
    let video_track_spec = MkvVideoTrack {
        codec_id: "V_MPEG4/ISO/AVC".to_owned(),
        codec_private: enc.avcc_record(),
        width: WIDTH as u32,
        height: HEIGHT as u32,
        fps: (SOURCE_RATE, 1),
        packets: video_packets,
    };
    write_mkv(&source, Some(&video_track_spec), &[audio_track]).expect("write real mkv");

    // 1. Core resolution semantics (default 64 MiB, custom uncapped, 0 = lifted, YOLO = lifted).
    assert_eq!(
        premiere_ingest::resolve_mkv_metadata_limit(ResourceMode::Standard, None),
        Some(premiere_ingest::DEFAULT_MKV_METADATA_LIMIT_BYTES)
    );
    assert_eq!(
        premiere_ingest::resolve_mkv_metadata_limit(ResourceMode::Standard, Some(0)),
        None
    );
    assert_eq!(
        premiere_ingest::resolve_mkv_metadata_limit(
            ResourceMode::Standard,
            Some(256 * 1024 * 1024)
        ),
        Some(256 * 1024 * 1024)
    );
    assert_eq!(
        premiere_ingest::resolve_mkv_metadata_limit(ResourceMode::Yolo, Some(64)),
        None
    );

    let status_default = run(json!({"action": "status", "resource_mode": "standard"}));
    assert_eq!(
        status_default["mkv_metadata_limit_bytes"],
        json!(premiere_ingest::DEFAULT_MKV_METADATA_LIMIT_BYTES)
    );
    assert_eq!(status_default["mkv_metadata_limit_lifted"], json!(false));

    let status_yolo = run(json!({
        "action": "status",
        "resource_mode": "yolo",
        "mkv_metadata_limit_bytes": 64
    }));
    assert_eq!(status_yolo["mkv_metadata_limit_bytes"], json!(0));
    assert_eq!(status_yolo["mkv_metadata_limit_lifted"], json!(true));

    // 2. Core actions enforce configured limit in Standard mode and lift it when
    //    raised, set to 0, or run in YOLO mode.
    for (action, extra) in [
        ("analyze", json!({})),
        ("plan", json!({"frame_rate": "25"})),
        (
            "render",
            json!({"output": dir.join("refused_render.mov"), "codec": "prores_422"}),
        ),
        (
            "proxy",
            json!({"output": dir.join("refused_proxy.mov"), "proxy_scale": "half"}),
        ),
        ("split", json!({"output_dir": dir.join("refused_stems")})),
    ] {
        let mut req = extra;
        req["action"] = json!(action);
        req["input"] = json!(source);
        req["resource_mode"] = json!("standard");
        req["mkv_metadata_limit_bytes"] = json!(64);
        let err = premiere_ingest::operation(&req)
            .expect_err(&format!("{action} must refuse 64-byte limit on real MKV"));
        assert!(
            err.contains("64-byte limit") && err.contains("mkv_metadata_limit_bytes"),
            "{action} unexpected error: {err}"
        );
    }
    assert!(!dir.join("refused_render.mov").exists());
    assert!(!dir.join("refused_proxy.mov").exists());

    // Raising the limit or setting 0 succeeds on the exact same real Matroska file.
    let ok_raised = run(json!({
        "action": "analyze",
        "input": source,
        "resource_mode": "standard",
        "mkv_metadata_limit_bytes": 65_536,
    }));
    assert_eq!(ok_raised["frames"], json!(4));
    let ok_zero = run(json!({
        "action": "analyze",
        "input": source,
        "resource_mode": "standard",
        "mkv_metadata_limit_bytes": 0,
    }));
    assert_eq!(ok_zero["frames"], json!(4));

    // YOLO mode lifts even a 64-byte configured limit across analyze, render, and split.
    let ok_yolo_analyze = run(json!({
        "action": "analyze",
        "input": source,
        "resource_mode": "yolo",
        "mkv_metadata_limit_bytes": 64,
    }));
    assert_eq!(ok_yolo_analyze["frames"], json!(4));
    let yolo_render_out = dir.join("yolo_lifted.mov");
    let ok_yolo_render = run(json!({
        "action": "render",
        "input": source,
        "output": yolo_render_out,
        "codec": "prores_422",
        "resource_mode": "yolo",
        "mkv_metadata_limit_bytes": 64,
    }));
    assert_eq!(ok_yolo_render["output_frames"], json!(4));
    assert!(yolo_render_out.is_file());

    // 3. CLI + persisted settings: setting premiere_ingest.mkv_metadata_limit_bytes=64
    //    is enforced by CLI, lifted by setting 0, and lifted by global memory_budget.mode=yolo.
    let set_64 = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--settings-set",
            "premiere_ingest.mkv_metadata_limit_bytes=64",
        ])
        .output()
        .expect("settings-set 64 runs");
    assert!(
        set_64.status.success(),
        "{}",
        String::from_utf8_lossy(&set_64.stderr)
    );

    let cli_refused = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--premiere-ingest",
            "analyze",
            &json!({"input": source}).to_string(),
        ])
        .output()
        .expect("CLI analyze with 64-byte setting runs");
    assert!(!cli_refused.status.success());
    assert!(
        String::from_utf8_lossy(&cli_refused.stderr).contains("64-byte limit"),
        "{}",
        String::from_utf8_lossy(&cli_refused.stderr)
    );

    // Global YOLO mode via settings lifts the saved 64-byte limit automatically.
    let cli_global_yolo = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .env("DISC_LIBRARY_MEMORY_BUDGET_MODE", "yolo")
        .args([
            "--premiere-ingest",
            "analyze",
            &json!({"input": source}).to_string(),
        ])
        .output()
        .expect("CLI analyze in global YOLO mode runs");
    assert!(
        cli_global_yolo.status.success(),
        "global YOLO must lift saved MKV limit: {}",
        String::from_utf8_lossy(&cli_global_yolo.stderr)
    );
    let global_yolo_json: Value =
        serde_json::from_slice(&cli_global_yolo.stdout).expect("CLI JSON");
    assert_eq!(global_yolo_json["frames"], json!(4));

    // Setting 0 via CLI lifts the limit in Standard mode too.
    let set_0 = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--settings-set",
            "premiere_ingest.mkv_metadata_limit_bytes=0",
        ])
        .output()
        .expect("settings-set 0 runs");
    assert!(set_0.status.success());
    let cli_zero = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--premiere-ingest",
            "analyze",
            &json!({"input": source}).to_string(),
        ])
        .output()
        .expect("CLI analyze with 0 setting runs");
    assert!(
        cli_zero.status.success(),
        "{}",
        String::from_utf8_lossy(&cli_zero.stderr)
    );

    // Negative values are rejected by settings-set.
    let set_neg = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &data)
        .args([
            "--settings-set",
            "premiere_ingest.mkv_metadata_limit_bytes=-1",
        ])
        .output()
        .expect("settings-set -1 runs");
    assert!(!set_neg.status.success());

    // 4. MCP server: advertises mkv_metadata_limit_bytes, refuses scoped 64-byte
    //    limit without breaking server health, and lifts it via 0 or YOLO mode.
    let mcp_data = dir.join("mcp-data");
    fs::create_dir_all(&mcp_data).expect("mcp data dir");
    let port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("free port");
        listener.local_addr().expect("local addr").port()
    };
    fs::write(
        mcp_data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\nnormal\noff\n",
    )
    .expect("settings written");
    let server = Command::new(&exe)
        .env("DISC_LIBRARY_DATA", &mcp_data)
        .args(["--serve", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("mcp server starts");
    struct ServerGuard(Child);
    impl Drop for ServerGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let mut server = ServerGuard(server);
    let key = wait_for_key(&mcp_data, &mut server.0);
    wait_for_mcp_ready(port, &key, &mut server.0);

    let mcp_refused = call(
        port,
        &key,
        "premiere_ingest",
        json!({
            "action": "analyze",
            "input": source,
            "resource_mode": "standard",
            "mkv_metadata_limit_bytes": 64
        }),
    );
    assert_eq!(mcp_refused["result"]["isError"], true, "{mcp_refused}");
    // Scoped failure leaves unrelated operations healthy.
    let health_after = call(port, &key, "stream_health", json!({"action": "status"}));
    assert_eq!(health_after["result"]["isError"], false, "{health_after}");

    let mcp_zero = call(
        port,
        &key,
        "premiere_ingest",
        json!({
            "action": "analyze",
            "input": source,
            "resource_mode": "standard",
            "mkv_metadata_limit_bytes": 0
        }),
    );
    assert_eq!(mcp_zero["result"]["isError"], false, "{mcp_zero}");
    assert_eq!(mcp_zero["result"]["structuredContent"]["frames"], json!(4));

    let mcp_yolo = call(
        port,
        &key,
        "premiere_ingest",
        json!({
            "action": "analyze",
            "input": source,
            "resource_mode": "yolo",
            "mkv_metadata_limit_bytes": 64
        }),
    );
    assert_eq!(mcp_yolo["result"]["isError"], false, "{mcp_yolo}");
    assert_eq!(mcp_yolo["result"]["structuredContent"]["frames"], json!(4));
}

#[test]
fn per_request_yolo_lifts_mp4_writer_budget_under_tight_standard_ceiling() {
    let dir = scratch("per-request-yolo-writer");
    let data = dir.join("data");
    fs::create_dir_all(&data).expect("isolated data dir");
    let exe = binary();
    let source = dir.join("source.mov");
    build_source(&source);

    // Tight process-wide Standard ceiling (1 KiB) is strictly below Mp4Writer's
    // internal sample tables, moov_tables, and 64 KiB mdat copy buffer, as well
    // as mezzanine/stem reservations.
    let tight_env = [
        ("DISC_LIBRARY_MEMORY_BUDGET_MODE", "standard"),
        ("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", "1024"),
    ];

    // 1. Standard mode under the 1 KiB ceiling must refuse cleanly without output.
    let refused_out = dir.join("standard_refused.mov");
    let mut cmd_std = Command::new(&exe);
    cmd_std.env("DISC_LIBRARY_DATA", &data);
    for (k, v) in tight_env {
        cmd_std.env(k, v);
    }
    let std_run = cmd_std
        .args([
            "--premiere-ingest",
            "render",
            &json!({
                "input": source,
                "output": refused_out,
                "codec": "prores_422",
                "resource_mode": "standard",
            })
            .to_string(),
        ])
        .output()
        .expect("CLI Standard render runs");
    assert!(
        !std_run.status.success(),
        "Standard mode must be refused under a 1 KiB ceiling"
    );
    let std_err = String::from_utf8_lossy(&std_run.stderr);
    assert!(
        std_err.contains("memory budget") || std_err.contains("ceiling"),
        "expected truthful memory budget refusal, got: {std_err}"
    );
    assert!(
        !refused_out.exists(),
        "refused Standard render must not leave an output file"
    );

    // 2. Per-request YOLO render with linked proxy companion must propagate YOLO
    //    to both primary and linked Mp4Writer instances and produce real decodable
    //    movies with audio tracks intact even while process-wide mode is Standard
    //    with a 1 KiB ceiling.
    let yolo_master = dir.join("yolo_master.mov");
    let yolo_proxy = dir.join("yolo_proxy.mov");
    let mut cmd_yolo = Command::new(&exe);
    cmd_yolo.env("DISC_LIBRARY_DATA", &data);
    for (k, v) in tight_env {
        cmd_yolo.env(k, v);
    }
    let yolo_run = cmd_yolo
        .args([
            "--premiere-ingest",
            "render",
            &json!({
                "input": source,
                "output": yolo_master,
                "proxy_output": yolo_proxy,
                "proxy_scale": "half",
                "codec": "prores_422",
                "frame_rate": "24",
                "resource_mode": "yolo",
            })
            .to_string(),
        ])
        .output()
        .expect("CLI per-request YOLO linked render runs");
    assert!(
        yolo_run.status.success(),
        "per-request YOLO render must pass YOLO to Mp4Writer: {}",
        String::from_utf8_lossy(&yolo_run.stderr)
    );
    let yolo_report: Value = serde_json::from_slice(&yolo_run.stdout).expect("YOLO render JSON");
    assert_eq!(yolo_report["resource_mode"], json!("yolo"));
    assert!(yolo_master.is_file());
    assert!(yolo_proxy.is_file());

    let master_video = video_track(&yolo_master);
    assert_eq!(master_video.codec, "apcn");
    assert_eq!(audio_tracks(&yolo_master).len(), 2);
    let master_frame = first_sample(&yolo_master, &master_video);
    let master_decoded =
        decode_prores_frame(&master_frame).expect("YOLO master first frame decodes");
    assert_eq!(
        (master_decoded.width, master_decoded.height),
        (WIDTH, HEIGHT)
    );

    let proxy_video = video_track(&yolo_proxy);
    assert_eq!(proxy_video.codec, "apco");
    assert_eq!(audio_tracks(&yolo_proxy).len(), 2);
    let proxy_frame = first_sample(&yolo_proxy, &proxy_video);
    let proxy_decoded = decode_prores_frame(&proxy_frame).expect("YOLO proxy first frame decodes");
    assert_eq!(
        (proxy_decoded.width, proxy_decoded.height),
        (WIDTH / 2, HEIGHT / 2)
    );

    // 3. Per-request YOLO standalone proxy and H.264 render also succeed under the
    //    same tight process-wide Standard ceiling.
    let standalone_proxy = dir.join("yolo_standalone_proxy.mov");
    let mut cmd_proxy = Command::new(&exe);
    cmd_proxy.env("DISC_LIBRARY_DATA", &data);
    for (k, v) in tight_env {
        cmd_proxy.env(k, v);
    }
    let proxy_run = cmd_proxy
        .args([
            "--premiere-ingest",
            "proxy",
            &json!({
                "input": source,
                "output": standalone_proxy,
                "proxy_scale": "half",
                "resource_mode": "yolo",
            })
            .to_string(),
        ])
        .output()
        .expect("CLI per-request YOLO proxy runs");
    assert!(
        proxy_run.status.success(),
        "per-request YOLO proxy must pass YOLO to Mp4Writer: {}",
        String::from_utf8_lossy(&proxy_run.stderr)
    );
    assert_eq!(video_track(&standalone_proxy).codec, "apco");

    let yolo_h264 = dir.join("yolo_h264.mov");
    let mut cmd_h264 = Command::new(&exe);
    cmd_h264.env("DISC_LIBRARY_DATA", &data);
    for (k, v) in tight_env {
        cmd_h264.env(k, v);
    }
    let h264_run = cmd_h264
        .args([
            "--premiere-ingest",
            "render",
            &json!({
                "input": source,
                "output": yolo_h264,
                "codec": "h264",
                "rate_control": "vbr_1pass",
                "target_bitrate": 2000,
                "resource_mode": "yolo",
            })
            .to_string(),
        ])
        .output()
        .expect("CLI per-request YOLO H.264 render runs");
    assert!(
        h264_run.status.success(),
        "per-request YOLO H.264 render must pass YOLO to Mp4Writer: {}",
        String::from_utf8_lossy(&h264_run.stderr)
    );
    assert_eq!(video_track(&yolo_h264).codec, "avc1");
}
