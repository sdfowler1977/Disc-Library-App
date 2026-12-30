//! The application itself is the only executable used by these tests.
//! All movies are encoded, muxed and independently read back in process.
#[path = "support/generation_movie.rs"]
mod generation_movie;
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::media_pipeline::{
    aac::AacEncoder,
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Writer},
    mpeg2::{self, Mpeg2ClipSpec, VideoAspect},
    types::{MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

const OP: &str = "generation_loss_detection";
const FLAG: &str = "--generation-loss-detection";
static SEQUENCE: AtomicUsize = AtomicUsize::new(0);

struct Files(PathBuf);
impl Files {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "generation-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn mpeg(&self) -> PathBuf {
        let path = self.0.join("disc.m2v");
        let data = mpeg2::generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 96,
            height: 64,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 26,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        });
        assert_eq!(mpeg2::decode_mpeg2(&data).unwrap().len(), 26);
        fs::write(&path, data).unwrap();
        path
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args(args)
            .output()
            .unwrap()
    }
    fn ok(&self, args: &[&str]) -> Value {
        let out = self.run(args);
        assert!(
            out.status.success(),
            "{args:?} {} {}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn reject(&self, args: &[&str]) {
        let out = self.run(args);
        assert!(
            !out.status.success(),
            "Unexpected success for {args:?}: {}",
            String::from_utf8_lossy(&out.stdout)
        );
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Two shots with alternating 36/44 ms sample durations and an AAC soundtrack.
fn movie(path: &Path) {
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(96, 64, 25, 0);
    cfg.rate_control = RateControlMode::Cqp { qp: 26 };
    cfg.qp_min = 26;
    cfg.qp_max = 26;
    cfg.keyframe_interval = 4;
    cfg.use_cabac = false;
    let mut encoder = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(path, 96, 64, 25, &MediaTags::default(), &[]).unwrap();
    writer.set_video_config(encoder.avcc_record());
    writer.set_picture_rate(25000, 1000).unwrap();
    writer.set_color_info(1, 1, 1, true);
    let audio = AacEncoder::new(48000, 2, 128);
    let track = writer.add_audio(AudioTrackSpec::aac(
        "Sound",
        *b"eng",
        48000,
        2,
        audio.audio_specific_config(),
    ));
    let c = vec![128; 96 * 64 / 4];
    for n in 0..16 {
        let y: Vec<u8> = (0..96 * 64)
            .map(|i| {
                if n < 8 {
                    28
                } else {
                    let x = i % 96;
                    let row = i / 96;
                    150 + ((x / 8 + row / 8) % 2 * 52 + (x * row + n * 7) % 19) as u8
                }
            })
            .collect();
        let (coded, _) = encoder
            .try_encode_yuv420p(&topo, &y, &c, &c, n as u64 * 40000, n % 4 == 0)
            .unwrap();
        writer
            .write_video_sample(&coded.avcc_sample, coded.keyframe)
            .unwrap();
    }
    writer.set_video_durations(&[900, 1100].repeat(8)).unwrap();
    let pcm: Vec<i16> = (0..16 * 1920 * 2)
        .map(|i| ((i / 2) % 100) as i16 * 64 - 3200)
        .collect();
    for packet in audio.encode_pcm(&pcm, 0) {
        writer.write_audio_sample(track, &packet.data).unwrap();
    }
    writer.finish().unwrap();
}

fn readback(path: &Path) {
    let tracks = mp4::read_tracks(path).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
    assert!(!audio.sizes.is_empty());
    assert_eq!(video.color_nclx, Some((1, 1, 1, true)));
    assert_eq!(video.sample_durations, [900, 1100].repeat(8));
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    let mut file = fs::File::open(path).unwrap();
    for i in 0..16 {
        let coded = mp4::read_sample(&mut file, video, i).unwrap();
        let raw = decoder.decode_avcc_sample(&coded).unwrap();
        assert_eq!((raw.width, raw.height), (96, 64));
    }
}

#[test]
fn presentation_range_and_affected_shots_preserve_playable_picture_sound_and_tags() {
    let files = Files::new();
    let input = files.0.join("movie.mp4");
    movie(&input);
    let before = fs::read(&input).unwrap();
    let output = files.0.join("shots.json");
    let mut request = json!({"source":input,"output":output,"frame_start":1,"frame_count":14,"workers":3,"sensitivity":85.5});
    let report = files.ok(&[FLAG, "analyze", &request.to_string()]);
    println!("{report}");
    assert_eq!(report["operation"], OP);
    assert_eq!(report["frames"], 14);
    assert_eq!(report["shot_count"], 2);
    assert_eq!(report["workers"], 3);
    assert_eq!(report["timescale"], 25000);
    let clean = &report["shots"][0];
    let damaged = &report["shots"][1];
    assert_eq!(clean["start_tick"], 900);
    assert_eq!(clean["end_frame"], 8);
    assert_eq!(damaged["start_tick"], 8000);
    assert_eq!(damaged["end_tick"], 14900);
    assert_eq!(damaged["end_frame"], 15);
    assert_eq!(clean["recommendation"]["mode"], "stream_copy");
    assert_eq!(damaged["recommendation"]["mode"], "restoration_preview");
    assert_eq!(report["affected_shots"], json!([1]));
    assert!(damaged["severity"].as_f64().unwrap() > clean["severity"].as_f64().unwrap());
    assert!(damaged["artifacts"]["block_excess_8"].as_f64().unwrap() > 0.0);
    assert_eq!(damaged["quantization"]["mean"], 26.0);
    assert!(
        damaged["quantization"]["coded_ac_samples"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(damaged["gop"]["keyframes"]
        .as_array()
        .unwrap()
        .contains(&json!(8)));
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(&output).unwrap()).unwrap(),
        report
    );
    request["overwrite"] = json!(true);
    request["workers"] = json!(1);
    let one = files.ok(&[FLAG, &request.to_string()]);
    assert_eq!(one["shots"], report["shots"]);
    assert_eq!(fs::read(&input).unwrap(), before);
    readback(&input);
}

#[test]
fn matched_transcode_is_distinct_from_coarse_single_pass_in_cli_and_served_report() {
    use movie_rpc::*;
    let files = Files::new();
    let source = files.0.join("motion.mp4");
    let mut request = json!({"source":source,"workers":2});
    let scan = |x: &Value| files.ok(&[FLAG, "analyze", &x.to_string()]);
    generation_movie::encode(&source, None, 30);
    let coarse = scan(&request);
    assert_eq!(coarse["suspected_double_compression"], false);
    assert_eq!(coarse["shots"][0]["quantization"]["mean"], 30.0);
    // Changing sensitivity moves the decision boundary, leaving the
    // measurements on this very same single-pass file unchanged.
    request["sensitivity"] = json!(0);
    let strict = scan(&request);
    request["sensitivity"] = json!(100);
    let sensitive = scan(&request);
    assert_eq!(strict["maximum_severity"], sensitive["maximum_severity"]);
    assert_eq!(strict["affected_shots"], json!([]));
    assert_eq!(sensitive["affected_shots"], json!([0]));
    fs::remove_file(&source).unwrap();
    request["sensitivity"] = json!(50);
    generation_movie::encode(&source, Some(30), 18);
    let twice = scan(&request);
    assert_eq!(twice["double_compression_shots"], 1);
    assert_eq!(twice["affected_shots"], json!([0]));
    let shot = &twice["shots"][0];
    assert_eq!(shot["suspected_double_compression"], true);
    assert_eq!(shot["quantization"]["mean"], 18.0);
    assert_eq!(shot["quantization"]["coded_period"], 4);
    assert_eq!(shot["recommendation"]["preserve_original"], "stream_copy");
    enable_mcp_settings(&files.0);
    let (_child, port, key) = start_serve(&files.0);
    assert_eq!(tool_call(port, &key, OP, request), twice);
}

#[test]
fn live_rpc_discards_a_bad_source_and_keeps_this_operation_and_unrelated_tools_available() {
    use movie_rpc::*;
    let files = Files::new();
    let source = files.mpeg();
    let output = files.0.join("report.json");
    fs::write(&output, b"original").unwrap();
    enable_mcp_settings(&files.0);
    let (_child, port, key) = start_serve(&files.0);
    let list = rpc_call(port, &key, "tools/list", json!({}));
    let tool = list["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == OP)
        .unwrap();
    let schema = &tool["inputSchema"]["properties"];
    assert_eq!(schema["sensitivity"]["maximum"], 100);
    assert_eq!(schema["min_repetitions"]["minimum"], 3);
    for field in [
        "source",
        "output",
        "overwrite",
        "frame_start",
        "frame_count",
        "workers",
        "cut_threshold",
        "yolo",
    ] {
        assert!(schema[field].is_object(), "{field}");
    }
    let request = json!({"source":source,"workers":2,"action":"analyze"});
    let normal = tool_call(port, &key, OP, request.clone());
    assert_eq!(normal["frames"], 26);
    assert_eq!(normal["quantizer_unit"], "macroblock_quantizer_scale");
    assert_eq!(normal["suspected_double_compression"], false);
    assert_eq!(normal["shots"][0]["quantization"]["mean"], 16.0);
    assert_eq!(normal["shots"][0]["gop"]["intervals"][0], 12);
    for invalid in [
        json!({"source":files.0.join("missing.mp4"),"output":output,"overwrite":true}),
        json!({"source":source,"frame_start":26}),
        json!({"source":source,"sensitivity":-1}),
        json!({"source":source,"extra":true}),
        json!({"source":source,"action":"convert"}),
    ] {
        let error = rpc_reply(
            port,
            &key,
            "tools/call",
            json!({"name":OP,"arguments":invalid}),
        );
        assert!(
            error["error"].is_object() || error["result"]["isError"] == true,
            "{error}"
        );
        assert_eq!(fs::read(&output).unwrap(), b"original");
    }
    assert_eq!(tool_call(port, &key, OP, json!({"input":request})), normal);
    let other = tool_call(
        port,
        &key,
        "scene_cut",
        json!({"action":"analyze","source":source}),
    );
    assert_eq!(other["frames"], 26);
}

#[test]
fn saved_preferences_and_explicit_overrides_do_not_limit_workers() {
    let files = Files::new();
    let source = files.mpeg();
    for invalid in [
        "generation_loss_detection.sensitivity=101",
        "generation_loss_detection.cut_threshold=-1",
        "generation_loss_detection.workers=-1",
        "generation_loss_detection.min_repetitions=2",
        r#"generation_loss_detection={"output":"a.json"}"#,
        r#"generation_loss_detection={"overwrite":true}"#,
        r#"generation_loss_detection={"source":"old"}"#,
        r#"generation_loss_detection={"action":"analyze"}"#,
    ] {
        files.reject(&["--settings-set", invalid]);
    }
    files.ok(&[
        "--settings-set",
        r#"generation_loss_detection={"sensitivity":16,"frame_start":2,"frame_count":3}"#,
    ]);
    files.ok(&[
        "--settings-set",
        "generation_loss_detection.sensitivity=24.5",
    ]);
    let auto = files.ok(&[FLAG, &json!({"source":source}).to_string()]);
    assert_eq!(auto["sensitivity"], 24.5);
    assert_eq!(auto["start_frame"], 2);
    assert_eq!(auto["frames"], 3);
    let cores = std::thread::available_parallelism().unwrap().get();
    assert_eq!(auto["workers"], cores.min(96 * 64));
    let mut request = json!({"source":source,"frame_start":0,"frame_count":2,"workers":cores+1,"sensitivity":97.5,"min_repetitions":5});
    let explicit = files.ok(&[FLAG, &request.to_string()]);
    assert_eq!(explicit["workers"], cores + 1);
    assert_eq!(explicit["sensitivity"], 97.5);
    assert_eq!(explicit["frames"], 2);
    assert_eq!(explicit["min_repetitions"], 5);
    request["yolo"] = json!(true);
    request["workers"] = json!(1);
    let one = files.ok(&[FLAG, &request.to_string()]);
    assert_eq!(one["workers"], 1);
    assert_eq!(one["shots"], explicit["shots"]);
    request["workers"] = json!(0);
    let unlimited = files.ok(&[FLAG, &request.to_string()]);
    assert_eq!(unlimited["workers"], cores.min(96 * 64));
    assert_eq!(unlimited["yolo"], true);
}

#[test]
fn scoped_failures_do_not_replace_or_alias_source_and_report() {
    let files = Files::new();
    let source = files.mpeg();
    let before = fs::read(&source).unwrap();
    let output = files.0.join("existing.json");
    let broken = files.0.join("truncated.m2v");
    fs::write(&broken, &before[..28]).unwrap();
    fs::write(&output, b"unchanged").unwrap();
    let alias = files.0.join("alias.json");
    fs::hard_link(&source, &alias).unwrap();
    for request in [
        json!({"source":source,"output":output}),
        json!({"source":source,"output":alias,"overwrite":true}),
        json!({"source":source,"output":source,"overwrite":true}),
        json!({"source":broken,"output":output,"overwrite":true}),
        json!({"source":source,"frame_start":200,"output":output,"overwrite":true}),
        json!({"source":source,"workers":-1}),
        json!({"source":source,"sensitivity":"high"}),
        json!({"source":source,"min_repetitions":1}),
        json!({"source":source,"unknown":1}),
    ] {
        files.reject(&[FLAG, &request.to_string()]);
        assert_eq!(fs::read(&source).unwrap(), before);
        assert_eq!(fs::read(&alias).unwrap(), before);
        assert_eq!(fs::read(&output).unwrap(), b"unchanged");
    }
    let ok = files.ok(&[
        FLAG,
        &json!({"source":source,"output":output,"overwrite":true,"frame_count":1}).to_string(),
    ]);
    assert_eq!(ok["frames"], 1);
    assert_eq!(ok["suspected_double_compression"], false);
    assert_eq!(fs::read(&source).unwrap(), before);
}

#[test]
fn matroska_remux_preserves_measurements() {
    let files = Files::new();
    let source = files.0.join("source.mp4");
    let copy = files.0.join("stream-copy.mkv");
    movie(&source);
    disc_library::media_pipeline::mkv::remux_mp4_to_mkv(
        &source,
        &copy,
        "",
        &Default::default(),
        |_| Ok(()),
    )
    .unwrap();
    let scan = |path: &Path| files.ok(&[FLAG, &json!({"source":path,"workers":2}).to_string()]);
    let original = scan(&source);
    let remux = scan(&copy);
    assert_eq!(remux["frames"], original["frames"]);
    assert_eq!(remux["shot_count"], 2);
    for i in 0..2 {
        for key in [
            "severity",
            "artifacts",
            "quantization",
            "gop",
            "recommendation",
        ] {
            assert_eq!(original["shots"][i][key], remux["shots"][i][key], "{key}");
        }
    }
}

#[test]
fn analysis_clock_distinguishes_repeated_frames_and_pulldown_fields() {
    let files = Files::new();
    for telecined in [true, false] {
        let source = files.0.join("repeat.m2v");
        let mut data = mpeg2::generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 96,
            height: 64,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 4,
            telecined,
            letterboxed: false,
            luma_level: 95,
        });
        if !telecined {
            // In a progressive sequence repeat_first_field calls for whole
            // repeats. top_field_first selects three displays instead of two.
            let headers: Vec<_> = data
                .windows(5)
                .enumerate()
                .filter(|(_, w)| w[..4] == [0, 0, 1, 0xb5] && w[4] >> 4 == 8)
                .map(|(index, _)| index + 7)
                .collect();
            assert_eq!(headers.len(), 4);
            data[headers[0]] |= 0x82;
            data[headers[1]] |= 0x02;
        }
        assert_eq!(mpeg2::decode_mpeg2(&data).unwrap().len(), 4);
        fs::write(&source, data).unwrap();
        let result = files.ok(&[
            FLAG,
            &json!({"source":source,"frame_start":1,"workers":2}).to_string(),
        ]);
        assert_eq!(result["timescale"], 60000);
        assert_eq!(result["frames"], 3);
        let shot = &result["shots"][0];
        assert_eq!(shot["start_tick"], if telecined { 2002 } else { 6006 });
        assert_eq!(shot["end_tick"], if telecined { 10010 } else { 14014 });
    }
}

#[test]
fn ten_bit_movies_retain_native_samples_and_codec_quantizer_units() {
    use disc_library::media_pipeline::{
        av1_cpu::Av1SoftwareEncoder, hevc::HevcPrecisionIntraEncoder,
    };
    use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
    let files = Files::new();
    let color = ColorMetadata::default();
    let chroma = ChromaSubsampling::Yuv420;
    let hevc = HevcPrecisionIntraEncoder::new(64, 64, (25, 1), 10, chroma, color).unwrap();
    let mut av1 = Av1SoftwareEncoder::new(64, 64, 10, 48, 1, 1).unwrap();
    for codec in ["HEVC", "AV1"] {
        let source = files.0.join(format!("{codec}.mp4"));
        let mut writer =
            Mp4Writer::create(&source, 64, 64, 25, &MediaTags::default(), &[]).unwrap();
        if codec == "AV1" {
            writer.set_video_codec(*b"av01", *b"av1C", av1.av1c_record().to_vec());
        } else {
            writer.set_video_codec(*b"hvc1", *b"hvcC", hevc.hvcc());
        }
        for n in 0..3 {
            let y: Vec<u16> = (0..64 * 64)
                .map(|i| if i % 16 < 8 { 400 + n } else { 405 + n })
                .collect();
            let c = vec![512; 64 * 64 / 4];
            let sample = if codec == "AV1" {
                av1.encode_yuv420p_u16(&y, &c, &c, true).unwrap().0
            } else {
                let picture =
                    YuvPicture::new(64, 64, 10, chroma, color, y, c.clone(), c, None).unwrap();
                hevc.encode_idr_hvcc(&picture).unwrap()
            };
            writer.write_video_sample(&sample, true).unwrap();
        }
        writer.finish().unwrap();
        let result = files.ok(&[FLAG, &json!({"source":source,"workers":2}).to_string()]);
        assert_eq!(result["codec"], codec);
        assert_eq!(result["frames"], 3);
        let s = &result["shots"][0];
        assert_eq!(s["bit_depth"], 10);
        assert_eq!(s["gop"]["keyframes"], json!([0, 1, 2]));
        assert_eq!(s["gop"]["b_frames"], 0);
        assert!(s["quantization"]["mean"].is_number());
        if codec == "AV1" {
            assert_eq!(result["quantizer_unit"], "displayed_base_qindex");
            assert_eq!(s["quantization"]["mean"], 48.0);
        } else {
            assert_eq!(result["quantizer_unit"], "minimum_coding_block_qp");
            assert_eq!(s["artifacts"]["block_excess_8"], 1.25);
        }
    }
}

#[test]
fn live_rpc_cancellation_never_publishes_a_partial_report() {
    use movie_rpc::*;
    use std::{
        io::{Read, Write},
        net::TcpStream,
        thread,
        time::Duration,
    };
    let files = Files::new();
    let source = files.0.join("long.m2v");
    let report = files.0.join("existing.json");
    fs::write(
        &source,
        mpeg2::generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 320,
            height: 192,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 600,
            telecined: false,
            letterboxed: false,
            luma_level: 80,
        }),
    )
    .unwrap();
    fs::write(&report, b"complete earlier report").unwrap();
    enable_mcp_settings(&files.0);
    let (_child, port, key) = start_serve(&files.0);
    let request = json!({"name":OP,"arguments":{"source":source,"workers":1,"output":report,"overwrite":true}});
    let peer = key.clone();
    let call = thread::spawn(move || rpc_reply(port, &peer, "tools/call", request));
    // Repeat until the server has registered this request. Notifications
    // have no id of their own and are acknowledged with an empty HTTP body.
    let body = json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})
        .to_string();
    while !call.is_finished() {
        thread::sleep(Duration::from_millis(40));
        if call.is_finished() {
            break;
        }
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
        let mut reply = String::new();
        stream.read_to_string(&mut reply).unwrap();
        assert!(reply.starts_with("HTTP/1.1 202"), "{reply}");
    }
    let reply = call.join().unwrap();
    assert!(
        reply.to_string().to_lowercase().contains("cancel"),
        "{reply}"
    );
    assert_eq!(fs::read(&report).unwrap(), b"complete earlier report");
    let retry = tool_call(
        port,
        &key,
        OP,
        json!({"source":source,"frame_count":2,"workers":2}),
    );
    assert_eq!(retry["frames"], 2);
}
