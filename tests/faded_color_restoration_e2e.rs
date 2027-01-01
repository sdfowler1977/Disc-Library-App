//! Decode both sides of the public operation. Test media is authored with
//! the product codecs, including real variable-duration pictures and audio.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;
use disc_library::media_pipeline::{
    aac::AacEncoder,
    aac_lc::decode_audio_with_rate,
    active_topology,
    h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
    hevc::{decode_hvcc_precision, HevcPrecisionIntraEncoder},
    mp4::{read_sample, read_tracks, AudioTrackSpec, Mp4Writer, PcmDepth},
};
use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const NAME: &str = "faded_color_restoration";
const WIDTH: usize = 96;
const HEIGHT: usize = 64;
const DELTAS: [u32; 12] = [
    1001, 1001, 2002, 1001, 1001, 2002, 1001, 1001, 1001, 1001, 1001, 1001,
];

fn scratch(label: &str) -> PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("color-{label}-{stamp}"));
    fs::create_dir_all(&path).unwrap();
    path
}

fn command(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir).current_dir(dir);
    command
}

fn success(output: Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn cli(dir: &Path, request: Value) -> Output {
    command(dir)
        .args(["--faded-color-restoration", &request.to_string()])
        .output()
        .unwrap()
}

fn recording(path: &Path) {
    let mut movie = Mp4Writer::create(
        path,
        WIDTH as u32,
        HEIGHT as u32,
        30,
        &Default::default(),
        &[],
    )
    .unwrap();
    movie.set_picture_rate(30000, 1001).unwrap();
    movie.set_video_delay_ms(40).unwrap();
    movie.set_field_order(2, 9);
    movie.set_color_info(6, 6, 6, false);
    let mut cfg = H264EncoderConfig::new_rational(WIDTH, HEIGHT, 30000, 1001, 0);
    cfg.rate_control = RateControlMode::Lossless;
    cfg.color_primaries = Some(6);
    cfg.transfer_characteristics = Some(6);
    cfg.matrix_coefficients = Some(6);
    let mut encoder = RealH264Encoder::with_config(cfg);
    movie.set_video_config(encoder.avcc_record());
    let aac = AacEncoder::new(48000, 2, 192);
    let sound = movie.add_audio(AudioTrackSpec::aac(
        "Main",
        *b"eng",
        48000,
        2,
        aac.audio_specific_config(),
    ));
    let alternate = movie.add_audio(AudioTrackSpec::pcm(
        "Other",
        *b"fra",
        48000,
        1,
        PcmDepth::Bits16,
    ));
    movie.set_audio_default(alternate, false);
    movie.set_audio_lead_ms(alternate, 30);
    movie.set_audio_media_start(sound, 64).unwrap();
    let topology = active_topology(false);
    for i in 0..DELTAS.len() {
        // A faded grayscale ramp, coloured patches, moving object and mild
        // blue drift. An edit reverses the ramp. The last shot has red light.
        let mut y = vec![0; WIDTH * HEIGHT];
        for (j, v) in y.iter_mut().enumerate() {
            let x = j % WIDTH;
            let x = if (4..8).contains(&i) {
                WIDTH - 1 - x
            } else {
                x
            };
            *v = if (25..32).contains(&(j / WIDTH)) && (i * 3..i * 3 + 7).contains(&x) {
                131
            } else {
                (46 + x * 154 / (WIDTH - 1)) as u8
            };
        }
        let mut u = vec![0; WIDTH * HEIGHT / 4];
        let mut v = u.clone();
        for j in 0..u.len() {
            let patch = match j / (WIDTH / 2) {
                0..=4 => -10,
                27..=31 => 10,
                _ => 0,
            };
            u[j] = if i >= 8 {
                92
            } else {
                (132 + i as i32 / 2 + patch) as u8
            };
            v[j] = if i >= 8 { 192 } else { (122 - patch) as u8 };
        }
        let time = DELTAS[..i].iter().sum::<u32>() as u64 * 1_000_000 / 30000;
        let (packet, _) = encoder
            .encode_yuv420p_checked(&topology, &y, &u, &v, time, true)
            .unwrap();
        movie.write_video_sample(&packet.avcc_sample, true).unwrap();
    }
    movie.set_video_durations(&DELTAS).unwrap();
    let pcm: Vec<i16> = (0..22 * 1024)
        .flat_map(|i| {
            let sample = ((i as f64 * 0.06).sin() * 16000.0) as i16;
            [sample, -sample]
        })
        .collect();
    for packet in aac.encode_pcm(&pcm, 0) {
        movie
            .write_audio_sample_with_duration(sound, &packet.data, packet.samples_per_channel)
            .unwrap();
    }
    movie
        .write_pcm_samples(
            alternate,
            &pcm.iter().map(|n| *n as f32 / 32768.0).collect::<Vec<_>>(),
        )
        .unwrap();
    movie.finish().unwrap();
}

type Planes = (Vec<u8>, Vec<u8>, Vec<u8>);

fn pictures(path: &Path) -> Vec<Planes> {
    let tracks = read_tracks(path).unwrap();
    let track = tracks.iter().find(|t| t.is_video()).unwrap();
    let mut reader = File::open(path).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&track.avcc_record).unwrap();
    (0..track.sizes.len())
        .map(|i| {
            let packet = read_sample(&mut reader, track, i).unwrap();
            let frame = decoder.decode_avcc_sample(&packet).unwrap();
            assert_eq!((frame.width, frame.height), (WIDTH, HEIGHT));
            (frame.y, frame.u, frame.v)
        })
        .collect()
}

// The 48 kHz fixture peaks at 16000/32768. PCM >0.1 and decoded compressed
// audio >0.01 detect silence. Exact packet and sample comparisons check fidelity.
fn verify(source: &Path, restored: &Path) {
    let original = read_tracks(source).unwrap();
    let output = read_tracks(restored).unwrap();
    assert_eq!(original.len(), 3);
    assert_eq!(output.len(), original.len());
    let mut input = File::open(source).unwrap();
    let mut file = File::open(restored).unwrap();
    for (a, b) in original.iter().zip(&output) {
        assert_eq!(a.handler, b.handler);
        assert_eq!(a.timescale, b.timescale);
        assert_eq!(a.sample_durations, b.sample_durations);
        assert_eq!(a.media_start, b.media_start);
        assert_eq!(a.start_delay_ticks, b.start_delay_ticks);
        assert_eq!(a.start_delay_timescale, b.start_delay_timescale);
        assert_eq!(a.enabled, b.enabled);
        assert_eq!(a.language, b.language);
        if a.is_video() {
            assert!(a.start_delay_ticks > 0);
            assert_eq!(a.field_order, Some((2, 9)));
            assert_eq!(a.field_order, b.field_order);
            assert_eq!(a.color_nclx, Some((6, 6, 6, false)));
            assert_eq!(a.color_nclx, b.color_nclx);
            assert_eq!(
                a.presentation_timeline().unwrap().samples,
                b.presentation_timeline().unwrap().samples
            );
            assert_eq!(b.sample_durations, DELTAS);
        } else {
            assert_eq!(a.codec, b.codec);
            assert_eq!(a.channels, b.channels);
            assert_eq!(a.sample_rate, b.sample_rate);
            assert_eq!(a.sizes, b.sizes);
            if b.pcm.is_some() {
                let samples = b.read_pcm_samples(&mut file).unwrap();
                assert_eq!(samples, a.read_pcm_samples(&mut input).unwrap());
                assert!(samples.iter().any(|v| v.abs() > 0.1));
            } else {
                let packets: Vec<_> = (0..b.sizes.len())
                    .map(|i| {
                        let sample = read_sample(&mut file, b, i).unwrap();
                        assert_eq!(sample, read_sample(&mut input, a, i).unwrap());
                        sample
                    })
                    .collect();
                assert!(decode_audio_with_rate(&packets, 2, 48000)
                    .unwrap()
                    .iter()
                    .any(|v| v.abs() > 0.01));
            }
        }
    }
    let before = pictures(source);
    let after = pictures(restored);
    assert_eq!(after.len(), DELTAS.len());
    for (i, (a, b)) in before.iter().zip(&after).enumerate() {
        if i >= 8 {
            assert_eq!(a, b, "Red lighting changed");
            continue;
        }
        assert!(b.0.iter().min() < a.0.iter().min());
        assert!(b.0.iter().max() > a.0.iter().max());
        let neutral = WIDTH * HEIGHT / 8;
        assert!(b.1[neutral].abs_diff(128) < a.1[neutral].abs_diff(128));
        assert!(b.2[neutral].abs_diff(128) < a.2[neutral].abs_diff(128));
        assert!(b.1.last().unwrap() - b.1[0] > a.1.last().unwrap() - a.1[0]);
    }
}

#[test]
fn cli_restores_three_shots_and_retains_timeline_audio_and_lighting() {
    let dir = scratch("movie");
    let source = dir.join("transfer.mp4");
    let output = dir.join("restored.mp4");
    recording(&source);
    let analysis = success(
        command(&dir)
            .args([
                "--faded-color-restoration",
                "analyze",
                &json!({"source":source}).to_string(),
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(analysis["shot_count"], 3, "{analysis}");
    assert_eq!(analysis["shots"][1]["start_frame"], 4);
    assert_eq!(analysis["shots"][2]["confidence"], 0.0);
    assert_eq!(analysis["shots"][0]["black_point"], 30.0 / 219.0);
    // The first ramp has ±10-code patches in 10 of 32 chroma rows.
    // At the 0.09 target its normalized deficit exceeds 0.3.
    assert!(analysis["shots"][0]["color_fade"].as_f64().unwrap() > 0.3);
    let report = success(cli(
        &dir,
        json!({"source":source,"output":output,"workers":3}),
    ));
    assert_eq!(report["threads_used"], 3);
    assert_eq!(report["shots"], analysis["shots"]);
    verify(&source, &output);
    let untouched = dir.join("untouched.mov");
    success(cli(
        &dir,
        json!({"source":source,"output":untouched,"strength":0.0,"workers":1}),
    ));
    assert_eq!(pictures(&source), pictures(&untouched));
}

#[test]
fn separate_balance_contrast_and_color_controls_reach_encoded_pictures() {
    let dir = scratch("controls");
    let source = dir.join("transfer.mp4");
    recording(&source);
    let before = pictures(&source);
    let balance = dir.join("balance.mp4");
    success(cli(
        &dir,
        json!({"source":source,"output":balance,"contrast_strength":0,"color_strength":0}),
    ));
    let after = pictures(&balance);
    assert_eq!(before[0].0, after[0].0);
    assert_ne!(before[0].1, after[0].1);
    let contrast = dir.join("contrast.mp4");
    success(cli(
        &dir,
        json!({"source":source,"output":contrast,"balance_strength":0,"color_strength":0}),
    ));
    let after = pictures(&contrast);
    assert_ne!(before[0].0, after[0].0);
    assert_eq!(before[0].1, after[0].1);
    assert_eq!(before[0].2, after[0].2);
    let variable = dir.join("variable.mp4");
    let result = success(cli(
        &dir,
        json!({"source":source,"output":variable,"bitrate_kbps":1500,"workers":2}),
    ));
    assert_eq!(result["settings"]["bitrate_kbps"], 1500);
    assert_eq!(pictures(&variable).len(), DELTAS.len());
    assert_eq!(read_tracks(&variable).unwrap()[0].sample_durations, DELTAS);
}

#[test]
fn chroma_tile_cli_defaults_overrides_and_invalid_values_preserve_output() {
    let dir = scratch("tile");
    let source = dir.join("source.mp4");
    let output = dir.join("restored.mov");
    recording(&source);
    let analyze = json!({"source":source,"action":"analyze"});
    assert_eq!(success(cli(&dir, analyze.clone()))["min_chroma_tile"], 16);
    let assignment = format!(r#"{NAME}={{"min_chroma_tile":33}}"#);
    assert!(command(&dir)
        .args(["--settings-set", &assignment])
        .output()
        .unwrap()
        .status
        .success());
    // The transfer's 96×64 luma yields 48×32 chroma. Only height is below 33.
    let restored = success(cli(&dir, json!({"source":source,"output":output})));
    assert_eq!(restored["min_chroma_tile"], 33);
    assert_eq!(restored["compute"]["gpu_npu_dispatches"], 0);
    assert_eq!(restored["compute"]["fallback_used"], true);
    assert!(restored["compute"]["fallback_reason"]
        .as_str()
        .unwrap()
        .contains("33 samples"));
    verify(&source, &output);
    let before = fs::read(&output).unwrap();
    for invalid in [
        json!(0),
        json!(-1),
        json!(1.5),
        json!(u64::from(u32::MAX) + 1),
    ] {
        let refused = cli(
            &dir,
            json!({"source":source,"output":output,"overwrite":true,"min_chroma_tile":invalid}),
        );
        assert!(!refused.status.success());
        assert!(String::from_utf8_lossy(&refused.stderr).contains("min_chroma_tile"));
        assert_eq!(fs::read(&output).unwrap(), before);
    }
    let explicit = success(cli(
        &dir,
        json!({"source":source,"action":"analyze","min_chroma_tile":1}),
    ));
    assert_eq!(explicit["min_chroma_tile"], 1);
    assert_eq!(success(cli(&dir, analyze))["min_chroma_tile"], 33);
}

#[test]
fn served_rpc_exposes_controls_and_recovers_after_a_missing_source() {
    let dir = scratch("rpc");
    let source = dir.join("transfer.mp4");
    let output = dir.join("movie.mov");
    recording(&source);
    movie_rpc::enable_mcp_settings(&dir);
    let (_server, port, key) = movie_rpc::start_serve(&dir);
    let listed = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let entry = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == NAME)
        .unwrap();
    let properties = &entry["inputSchema"]["properties"];
    for field in [
        "action",
        "source",
        "output",
        "overwrite",
        "strength",
        "contrast_strength",
        "color_strength",
        "balance_strength",
        "cut_threshold",
        "black_percentile",
        "white_percentile",
        "target_black",
        "target_white",
        "target_chroma",
        "neutral_radius",
        "lighting_protection",
        "drift_tracking",
        "temporal_smoothing",
        "workers",
        "read_cache_frames",
        "min_chroma_tile",
        "accelerator",
        "bitrate_kbps",
    ] {
        assert!(properties[field].is_object(), "missing {field}");
    }
    assert!(properties["workers"].get("maximum").is_none());
    assert!(properties["read_cache_frames"].get("maximum").is_none());
    assert_eq!(properties["min_chroma_tile"]["minimum"], 1);
    assert_eq!(properties["min_chroma_tile"]["maximum"], u32::MAX);
    assert_eq!(properties["min_chroma_tile"]["default"], 16);
    let result = movie_rpc::tool_call(
        port,
        &key,
        NAME,
        json!({"source":source,"output":output,"action":"restore","min_chroma_tile":24,"workers":2,"read_cache_frames":6,"accelerator":"auto"}),
    );
    assert_eq!(result["shot_count"], 3);
    assert_eq!(result["read_cache_frames"], 6);
    assert_eq!(result["min_chroma_tile"], 24);
    assert_eq!(result["accelerator"], "auto");
    assert_eq!(result["compute"]["accelerators_enabled"], true);
    verify(&source, &output);
    let before = fs::read(&output).unwrap();
    let failed = movie_rpc::rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name":NAME,"arguments":{
            "source":dir.join("missing.mp4"),"output":output,"overwrite":true
        }}),
    );
    assert_eq!(failed["isError"], true, "{failed}");
    assert!(failed["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("source"));
    assert_eq!(fs::read(&output).unwrap(), before);
    let again = movie_rpc::tool_call(
        port,
        &key,
        NAME,
        json!({"input":{"source":source,"action":"analyze","strength":0.6}}),
    );
    assert_eq!(again["settings"]["strength"], 0.6);
    assert_eq!(again["frames"], 12);
    let unrelated = movie_rpc::tool_call(port, &key, "memory_budget", json!({"action":"status"}));
    assert!(unrelated.is_object());

    // Exercise the studio command's method allowlist on the same live server.
    let connection = dir.join("connection");
    fs::write(&connection, format!("127.0.0.1:{port}\n{key}\n")).unwrap();
    let studio = success(
        command(&dir)
            .arg("--studio")
            .arg(&connection)
            .arg(NAME)
            .arg(json!({"source":source,"action":"analyze","min_chroma_tile":7}).to_string())
            .output()
            .unwrap(),
    );
    assert_eq!(studio["min_chroma_tile"], 7);
    assert_eq!(studio["shot_count"], result["shot_count"]);
}

#[test]
fn settings_precedence_automatic_and_explicit_workers_and_safe_refusals() {
    let dir = scratch("settings");
    let source = dir.join("source.mp4");
    let output = dir.join("existing.mp4");
    recording(&source);
    fs::write(&output, b"previous bytes").unwrap();
    let assignment = format!(
        r#"{NAME}={{"strength":0.65,"workers":1,"black_percentile":0.2,"white_percentile":99.8,"temporal_smoothing":1.2}}"#
    );
    let saved = command(&dir)
        .args(["--settings-set", &assignment])
        .output()
        .unwrap();
    assert!(
        saved.status.success(),
        "{}",
        String::from_utf8_lossy(&saved.stderr)
    );
    let explicit = active_topology(false).cpu_cores + 3;
    let run = |flags: &[&str], workers| {
        success(
            command(&dir)
                .args(flags)
                .arg("--faded_color_restoration")
                .arg(
                    json!({"action":"analyze","source":source,"workers":workers,"strength":0.75})
                        .to_string(),
                )
                .output()
                .unwrap(),
        )
    };
    let saved = success(cli(&dir, json!({"action":"analyze","source":source})));
    assert_eq!(saved["settings"]["strength"], 0.65);
    assert_eq!(saved["threads_used"], 1);
    let custom = run(&[], explicit);
    assert_eq!(custom["threads_used"], explicit);
    assert_eq!(custom["settings"]["strength"], 0.75);
    assert_eq!(custom["settings"]["temporal_smoothing"], 1.2);
    assert_eq!(custom["settings"]["black_percentile"], 0.2);
    assert_eq!(custom["settings"]["white_percentile"], 99.8);
    let auto = run(&["--yolo"], 0);
    assert_eq!(auto["resource_mode"], "yolo");
    assert_eq!(auto["threads_used"], active_topology(false).cpu_cores);
    assert_eq!(run(&["--yolo"], explicit)["threads_used"], explicit);
    let bad = dir.join("broken.mp4");
    fs::write(&bad, b"broken capture").unwrap();
    for request in [
        json!({"source":source,"output":output}),
        json!({"source":source,"output":source,"overwrite":true}),
        json!({"source":bad,"output":output,"overwrite":true}),
        json!({"source":dir.join("missing.mov"),"output":output,"overwrite":true}),
        json!({"source":source,"output":output,"overwrite":true,"black_percentile":95,"white_percentile":5}),
        json!({"source":source,"output":output,"overwrite":true,"strength":-1}),
        json!({"source":source,"output":output,"overwrite":true,"unexpected":false}),
    ] {
        let refused = cli(&dir, request);
        assert!(!refused.status.success());
        assert_ne!(
            refused.status.code(),
            Some(101),
            "{}",
            String::from_utf8_lossy(&refused.stderr)
        );
        assert_eq!(fs::read(&output).unwrap(), b"previous bytes");
    }
    let alias = dir.join("linked.mp4");
    fs::hard_link(&source, &alias).unwrap();
    assert!(!cli(
        &dir,
        json!({"source":source,"output":alias,"overwrite":true})
    )
    .status
    .success());
    success(cli(
        &dir,
        json!({"source":source,"output":output,"overwrite":true}),
    ));
    assert_eq!(pictures(&output).len(), 12);
    assert!(!fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .any(|e| e.file_name().to_string_lossy().contains(".tmp-")));
}

#[test]
fn ten_bit_full_range_material_retains_chroma_and_precision() {
    let dir = scratch("precision");
    let source = dir.join("source.mp4");
    let output = dir.join("color.mp4");
    let color = ColorMetadata {
        full_range: true,
        ..ColorMetadata::bt709()
    };
    let mut writer = Mp4Writer::create(&source, 64, 48, 25, &Default::default(), &[]).unwrap();
    let mut encoder =
        HevcPrecisionIntraEncoder::new(64, 48, (25, 1), 10, ChromaSubsampling::Yuv422, color)
            .unwrap();
    writer.set_video_codec(*b"hvc1", *b"hvcC", encoder.hvcc());
    writer.set_color_info(1, 1, 1, true);
    for i in 0..3 {
        let pic = YuvPicture::new(
            64,
            48,
            10,
            ChromaSubsampling::Yuv422,
            color,
            (0..64 * 48).map(|j| 150 + (j % 64) * 11).collect(),
            vec![535 + i; 32 * 48],
            vec![499; 32 * 48],
            None,
        )
        .unwrap();
        writer
            .write_video_sample(&encoder.encode_idr_hvcc_rc(&pic).unwrap().0, true)
            .unwrap();
    }
    writer.finish().unwrap();
    let report = success(cli(&dir, json!({"source":source,"output":output})));
    assert_eq!(report["video"]["bit_depth"], 10);
    let tracks = read_tracks(&output).unwrap();
    let track = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(track.color_nclx, Some((1, 1, 1, true)));
    let mut file = File::open(&output).unwrap();
    for i in 0..3 {
        let sample = read_sample(&mut file, track, i).unwrap();
        let (w, h, frames) = decode_hvcc_precision(&track.avcc_record, &[sample]).unwrap();
        assert_eq!((w, h), (64, 48));
        assert_eq!(frames[0].bit_depth, 10);
        assert_eq!(frames[0].chroma, ChromaSubsampling::Yuv422);
        // Input Y spans 150..=150+63*11 (843), Cb starts at 535. Codes above
        // 255 off the four-code grid distinguish 10-bit from upscaled 8-bit.
        assert!(frames[0].y[0] < 150 && frames[0].y[63] > 843);
        assert!(frames[0].y.iter().any(|v| *v > 255 && *v % 4 != 0));
        assert!(frames[0].cb[0] < 535);
    }
}

#[test]
fn tape_capture_keeps_pcm_and_fractional_frame_rate() {
    use disc_library::vhs_restore::{write_container, Container, FieldOrder};
    let dir = scratch("tape");
    let source = dir.join("family.tape");
    let output = dir.join("color.mov");
    let mut tape = Container::new(64, 48, FieldOrder::BottomFieldFirst);
    tape.channels = 2;
    tape.sample_rate = 48000;
    tape.samples = (0..6400).map(|i| (i as f32 * 0.01).sin() * 0.25).collect();
    tape.frames[0].luma = (0..64 * 48).map(|i| 56 + (i % 64) as u8 * 2).collect();
    tape.frames[0].cb.fill(134);
    tape.frames[0].cr.fill(122);
    tape.frames.push(tape.frames[0].clone());
    write_container(&source, &tape).unwrap();
    let result = success(cli(&dir, json!({"source":source,"output":output})));
    assert_eq!(result["frames"], 2);
    let tracks = read_tracks(&output).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!((video.timescale, video.sample_delta), (30000, 1001));
    assert_eq!(video.field_order, Some((2, 14)));
    let mut file = File::open(&output).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    let frame = decoder
        .decode_avcc_sample(&read_sample(&mut file, video, 0).unwrap())
        .unwrap();
    // The tape starts at Y/Cb/Cr 56/134/122. Chroma should approach 128.
    assert!(frame.y[0] < 56);
    assert!(frame.u[0] < 134 && frame.v[0] > 122);
    let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(audio.channels, 2);
    assert_eq!(audio.read_pcm_samples(&mut file).unwrap(), tape.samples);
}

#[test]
fn accelerators_and_read_cache_frames_follow_resource_modes_and_explicit_overrides() {
    let dir = scratch("accel-cache");
    let source = dir.join("transfer.mp4");
    recording(&source);

    // 1. Automatic read_cache_frames scales across Standard, Performance, and uncapped YOLO,
    //    and R20 accelerators are enabled by default in auto mode.
    let std_run = success(cli(&dir, json!({"action":"analyze","source":source})));
    assert_eq!(std_run["resource_mode"], "standard");
    assert_eq!(std_run["read_cache_frames"], 4);
    assert_eq!(std_run["accelerator"], "auto");
    assert_eq!(std_run["compute"]["accelerators_enabled"], true);
    assert!(!std_run["compute"]["cpu_isa"].as_array().unwrap().is_empty());

    let perf_run = success(
        command(&dir)
            .args([
                "--memory-budget-mode",
                "performance",
                "--faded-color-restoration",
                "analyze",
                &json!({"source":source}).to_string(),
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(perf_run["resource_mode"], "performance");
    assert_eq!(perf_run["read_cache_frames"], 16);

    let yolo_run = success(
        command(&dir)
            .args([
                "--yolo",
                "--faded-color-restoration",
                "analyze",
                &json!({"source":source}).to_string(),
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(yolo_run["resource_mode"], "yolo");
    let yolo_cache = yolo_run["read_cache_frames"].as_u64().unwrap();
    assert!(
        yolo_cache >= 32 && yolo_cache > perf_run["read_cache_frames"].as_u64().unwrap(),
        "expected uncapped YOLO cache > performance, got {yolo_run}"
    );

    // 2. Explicit read_cache_frames and saved defaults are honored without artificial clamping.
    let saved = command(&dir)
        .args([
            "--settings-set",
            &format!(r#"{NAME}={{"read_cache_frames":10,"accelerator":"simd"}}"#),
        ])
        .output()
        .unwrap();
    assert!(
        saved.status.success(),
        "{}",
        String::from_utf8_lossy(&saved.stderr)
    );
    let from_saved = success(cli(&dir, json!({"action":"analyze","source":source})));
    assert_eq!(from_saved["read_cache_frames"], 10);
    assert_eq!(from_saved["accelerator"], "simd");
    assert_eq!(from_saved["compute"]["accelerators_enabled"], false);

    let explicit_large = success(cli(
        &dir,
        json!({"action":"analyze","source":source,"read_cache_frames":48,"accelerator":"auto"}),
    ));
    assert_eq!(explicit_large["read_cache_frames"], 48);
    assert_eq!(explicit_large["accelerator"], "auto");
    assert_eq!(explicit_large["compute"]["accelerators_enabled"], true);

    // 3. Explicit accelerator modes produce bit-identical restored frames and truthful receipts.
    let out_auto = dir.join("out_auto.mp4");
    let out_auto_masked = dir.join("out_auto_masked.mp4");
    let out_simd = dir.join("out_simd.mp4");
    let out_cpu = dir.join("out_cpu.mp4");
    let out_gpu_masked = dir.join("out_gpu_masked.mp4");

    let r_auto = success(cli(
        &dir,
        json!({"source":source,"output":out_auto,"accelerator":"auto","read_cache_frames":9}),
    ));
    assert_eq!(r_auto["read_cache_frames"], 9);
    assert_eq!(r_auto["compute"]["accelerators_enabled"], true);
    assert_eq!(r_auto["compute"]["media_encoder"], "owned-h264");

    let r_auto_masked = success(
        command(&dir)
            .env("CUDA_VISIBLE_DEVICES", "")
            .args([
                "--faded-color-restoration",
                &json!({"source":source,"output":out_auto_masked,"accelerator":"auto","read_cache_frames":9}).to_string(),
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(r_auto_masked["compute"]["accelerators_enabled"], true);
    assert_eq!(r_auto_masked["compute"]["gpu_npu_dispatches"], 0);

    let r_simd = success(cli(
        &dir,
        json!({"source":source,"output":out_simd,"accelerator":"simd","read_cache_frames":6}),
    ));
    assert_eq!(r_simd["read_cache_frames"], 6);
    assert_eq!(r_simd["compute"]["accelerators_enabled"], false);

    let r_cpu = success(cli(
        &dir,
        json!({"source":source,"output":out_cpu,"accelerator":"cpu","read_cache_frames":5}),
    ));
    assert_eq!(r_cpu["read_cache_frames"], 5);
    assert_eq!(r_cpu["compute"]["accelerators_enabled"], false);
    assert_eq!(r_cpu["compute"]["selected_backend"], "cpu_scalar");

    let r_gpu = success(
        command(&dir)
            .env("CUDA_VISIBLE_DEVICES", "")
            .args([
                "--faded-color-restoration",
                &json!({"source":source,"output":out_gpu_masked,"accelerator":"gpu","bitrate_kbps":1500}).to_string(),
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(r_gpu["compute"]["accelerators_enabled"], true);
    assert_eq!(r_gpu["compute"]["fallback_used"], true);
    assert!(r_gpu["compute"]["fallback_reason"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    let pics_cpu = pictures(&out_cpu);
    let pics_simd = pictures(&out_simd);
    let pics_auto_masked = pictures(&out_auto_masked);
    let pics_auto = pictures(&out_auto);
    assert_eq!(pics_simd, pics_cpu);
    assert_eq!(pics_auto_masked, pics_cpu);
    if r_auto["compute"]["gpu_npu_dispatches"]
        .as_u64()
        .unwrap_or(0)
        > 0
    {
        assert_eq!(pics_auto.len(), pics_cpu.len());
        for (a, b) in pics_auto.iter().zip(&pics_cpu) {
            assert_eq!(a.0, b.0);
            // Allow one code for final rounding after binary32 device balance.
            assert!(a.1.iter().zip(&b.1).all(|(x, y)| x.abs_diff(*y) <= 1));
            assert!(a.2.iter().zip(&b.2).all(|(x, y)| x.abs_diff(*y) <= 1));
        }
    } else {
        assert_eq!(pics_auto, pics_cpu);
    }
    verify(&source, &out_auto);
    assert_eq!(pictures(&out_gpu_masked).len(), DELTAS.len());

    // 4. Scoped failure isolation for invalid accelerator or read_cache_frames.
    let protected = dir.join("protected.mp4");
    fs::write(&protected, b"keep-me").unwrap();
    for bad in [
        json!({"source":source,"output":protected,"overwrite":true,"accelerator":"quantum"}),
        json!({"source":source,"output":protected,"overwrite":true,"read_cache_frames":-3}),
    ] {
        let refused = cli(&dir, bad);
        assert!(!refused.status.success());
        assert_eq!(fs::read(&protected).unwrap(), b"keep-me");
    }
}
