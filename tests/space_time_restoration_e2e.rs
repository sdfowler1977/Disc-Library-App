//! Exercise the shipped command and a live loopback server. Both the source
//! and the playback checks use the same in-process codecs as the application.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::media_pipeline::{
    aac::AacEncoder,
    aac_lc,
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, EncoderPreference, H264EncoderConfig, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Track, Mp4Writer, PcmDepth},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

const OP: &str = "space_time_restoration";
const CLI: &str = "--space-time-restoration";
const W: usize = 80;
const H: usize = 48;

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("restoration-{}-{nonce}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn call(&self, args: &[&str]) -> Result<Value, String> {
        let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .current_dir(&self.0)
            .env("DISC_LIBRARY_DATA", &self.0)
            .env("DISC_LIBRARY_DISABLE_ACCELERATORS", "1")
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("LIBVA_DRIVERS_PATH", "/nonexistent")
            .args(args)
            .output()
            .unwrap();
        if !result.status.success() {
            return Err(String::from_utf8_lossy(&result.stderr).into_owned());
        }
        Ok(serde_json::from_slice(&result.stdout).unwrap())
    }
    fn run(&self, fields: Value) -> Result<Value, String> {
        self.call(&[CLI, &fields.to_string()])
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn packets(path: &Path, t: &Mp4Track) -> Vec<Vec<u8>> {
    let mut file = File::open(path).unwrap();
    (0..t.sizes.len())
        .map(|i| mp4::read_sample(&mut file, t, i).unwrap())
        .collect()
}

fn pictures(path: &Path) -> Vec<Vec<u8>> {
    let tracks = mp4::read_tracks(path).unwrap();
    let v = tracks.iter().find(|t| t.is_video()).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&v.avcc_record).unwrap();
    packets(path, v)
        .iter()
        .map(|sample| {
            let frame = decoder.decode_avcc_sample(sample).unwrap();
            assert_eq!(
                (frame.width, frame.height),
                (v.width as usize, v.height as usize)
            );
            frame.y
        })
        .collect()
}

// Eight pictures at 25 fps and fifteen stereo AAC access units both run for
// exactly 320 ms. The first shot pans a textured card. The second is white.
fn movie(work: &Work) -> PathBuf {
    let path = work.file("card.mp4");
    let cpu = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(W, H, 25, 1200);
    cfg.encoder_preference = EncoderPreference::ForceSoftware;
    let mut encoder = RealH264Encoder::with_config(cfg);
    let markers = [MarkerSpan {
        start_ms: 160,
        end_ms: 320,
        kind: MarkerKind::Chapter,
        label: "White".into(),
    }];
    let mut writer = Mp4Writer::create(
        &path,
        W as u32,
        H as u32,
        25,
        &MediaTags::default(),
        &markers,
    )
    .unwrap();
    writer.set_video_config(encoder.avcc_record());
    writer.set_color_info(1, 1, 1, false);
    writer.set_picture_rate(25, 1).unwrap();
    let audio = AacEncoder::new(48000, 2, 160);
    let sound = writer.add_audio(AudioTrackSpec::aac(
        "Stereo tone",
        *b"fra",
        48000,
        2,
        audio.audio_specific_config(),
    ));
    let chroma = vec![128; W * H / 4];
    for i in 0..8 {
        let luma = (0..W * H)
            .map(|j| {
                let (x, y) = (j % W, j / W);
                if i >= 4 {
                    232
                } else if (12 + i * 4..32 + i * 4).contains(&x) && (10..36).contains(&y) {
                    166 + ((x - i * 4 + y) % 4) as u8 * 12
                } else {
                    26
                }
            })
            .collect::<Vec<_>>();
        let (sample, _) = encoder
            .encode_yuv420p_checked(&cpu, &luma, &chroma, &chroma, i as u64 * 40000, true)
            .unwrap();
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    let pcm: Vec<i16> = (0..15360)
        .flat_map(|i| {
            let v = ((i as f64 * 0.06).sin() * 8000.) as i16;
            [v, -v]
        })
        .collect();
    for sample in audio.encode_pcm(&pcm, 0) {
        writer
            .write_audio_sample_with_duration(sound, &sample.data, 1024)
            .unwrap();
    }
    writer.finish().unwrap();
    assert_eq!(pictures(&path).len(), 8);
    path
}

fn check_sound(source: &Path, output: &Path) {
    let track = |path: &Path| {
        mp4::read_tracks(path)
            .unwrap()
            .into_iter()
            .find(|t| t.is_audio())
            .unwrap()
    };
    let (a, b) = (track(source), track(output));
    assert_eq!(
        (b.language, b.enabled, b.channels, b.sample_rate),
        (a.language, a.enabled, 2, 48000)
    );
    assert_eq!(a.name, b.name);
    assert_eq!(a.sample_durations, b.sample_durations);
    assert_eq!(a.duration_ticks, 15360);
    let data = packets(output, &b);
    assert_eq!(packets(source, &a), data);
    let pcm = aac_lc::decode_audio(&data, 2).unwrap();
    assert!(pcm.iter().any(|s| s.abs() > 0.01));
}

#[test]
fn cli_restores_motion_and_detail_without_cut_bleed_or_audio_drift() {
    let work = Work::new();
    let source = movie(&work);
    let output = work.file("larger.mp4");
    let req = json!({"source":source,"output":output,"output_width":160,"output_height":96,
        "target_fps":"50/1","detail_strength":0.9,"scene_cut_threshold":0.25,
        "occlusion_threshold":0.1,"block_size":8,"search_radius":6,"workers":3,
        "video_codec":"h264","bitrate_kbps":2000,"keyframe_interval":12});
    let receipt = work.run(req.clone()).unwrap();
    assert_eq!(receipt["motion_pairs"], 7);
    assert_eq!(receipt["workers"], 3);
    assert_eq!(receipt["scene_cuts"], 1, "{receipt}");
    assert!(receipt["occluded_samples"].as_u64().unwrap() > 0);
    assert_eq!(receipt["duration_ns"], 320_000_000);
    assert_eq!(receipt["audio_passthrough"], true);
    let tracks = mp4::read_tracks(&output).unwrap();
    let v = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(
        (v.width, v.height, v.timescale, v.sample_delta),
        (160, 96, 50, 1)
    );
    assert_eq!(v.color_nclx, Some((1, 1, 1, false)));
    let images = pictures(&output);
    assert_eq!(images.len(), 16);
    let centre = |i: usize| {
        let row = &images[i][48 * 160..49 * 160];
        let card: Vec<usize> = row
            .iter()
            .enumerate()
            .filter(|(_, v)| **v > 100)
            .map(|(x, _)| x)
            .collect();
        card.iter().sum::<usize>() as f64 / card.len() as f64
    };
    assert!(
        centre(0) < centre(1) && centre(1) < centre(2),
        "{:?}",
        (centre(0), centre(1), centre(2))
    );
    for i in [6, 7] {
        assert!(images[i][0] < 50, "cut blended at {i}");
    }
    assert!(images[8].iter().all(|&v| v > 205));
    assert_eq!(
        mp4::read_chapters(&source).unwrap(),
        mp4::read_chapters(&output).unwrap()
    );
    check_sound(&source, &output);
    let bytes = fs::read(&output).unwrap();
    assert!(work.run(req).unwrap_err().contains("already exists"));
    assert_eq!(fs::read(output).unwrap(), bytes);
}

#[test]
fn served_failure_is_local_and_the_same_server_restores_playable_media() {
    let work = Work::new();
    let source = movie(&work);
    movie_rpc::enable_mcp_settings(&work.0);
    let (_server, port, key) = movie_rpc::start_serve(&work.0);
    let catalog = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let entry = catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == OP)
        .unwrap();
    let schema = &entry["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    for field in [
        "output_width",
        "output_height",
        "target_fps",
        "detail_strength",
        "workers",
        "occlusion_threshold",
    ] {
        assert!(schema["properties"][field].is_object(), "{field}");
    }
    let output = work.file("served.mp4");
    let failure = movie_rpc::rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name":OP,"arguments":{
        "source":work.file("missing.mp4"),"output":output}}),
    );
    assert_eq!(failure["isError"], true, "{failure}");
    assert!(failure["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("missing.mp4"));
    assert!(!output.exists());
    let reply = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"input":{"source_path":source,
        "output":output,"target_fps":50,"output_width":120,"workers":2}}),
    );
    assert_eq!(reply["height"], 72);
    assert_eq!(reply["video_frames"], 16);
    assert_eq!(reply["execution"]["accelerator_policy_enabled"], false);
    assert_eq!(reply["execution"]["hardware_accelerated"], false);
    assert_eq!(reply["execution"]["fallback_used"], false);
    assert_eq!(reply["execution"]["device_id"], "cpu:0");
    assert_ne!(reply["execution"]["cpu_vector_isa"], "");
    assert_eq!(reply["execution"]["host_bytes_submitted"], 0);
    assert_eq!(pictures(&output).len(), 16);
    check_sound(&source, &output);
    let next = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    assert_eq!(
        catalog["tools"].as_array().unwrap().len(),
        next["tools"].as_array().unwrap().len()
    );
}

#[test]
fn settings_precedence_worker_override_and_unbounded_automatic_mode() {
    let work = Work::new();
    let source = movie(&work);
    for s in [
        "space_time_restoration.target_fps=60",
        "space_time_restoration.detail_strength=0.2",
        "space_time_restoration.output_height=72",
    ] {
        work.call(&["--settings-set", s]).unwrap();
    }
    let cores = std::thread::available_parallelism().unwrap().get();
    let output = work.file("custom.mp4");
    let response = work
        .run(json!({"source":source,"output":output,"workers":cores+1,"detail_strength":0.8}))
        .unwrap();
    assert_eq!(response["workers"], cores + 1);
    assert_eq!(response["target_fps_num"], 60);
    assert_eq!(response["settings"]["detail_strength"], 0.8);
    assert_eq!(response["width"], 120);
    assert_eq!(pictures(&output).len(), 20);
    let auto = work
        .call(&[
            "--memory-budget-mode",
            "yolo",
            CLI,
            &json!({"source":source,"output":work.file("auto.mp4")}).to_string(),
        ])
        .unwrap();
    assert_eq!(auto["execution"]["resource_mode"], "yolo", "{auto}");
    assert_eq!(auto["workers"], cores);
    assert_eq!(auto["settings"]["detail_strength"], 0.2);
}

#[test]
fn alpha_precision_and_variable_timing_survive_joint_reconstruction() {
    let work = Work::new();
    let source = work.file("precision.mov");
    let output = work.file("double.mov");
    let mut writer = Mp4Writer::create(&source, 32, 24, 25, &MediaTags::default(), &[]).unwrap();
    writer.set_video_codec(*b"b64a", [0; 4], vec![]);
    writer.set_picture_rate(1000, 40).unwrap();
    writer.set_color_info(9, 16, 9, true);
    let audio = writer.add_audio(AudioTrackSpec::pcm(
        "Cues",
        *b"eng",
        48000,
        1,
        PcmDepth::Bits24,
    ));
    writer.set_audio_lead_ms(audio, 10);
    writer.write_pcm_samples(audio, &vec![0.25; 5280]).unwrap();
    let mut first = vec![];
    for p in [43210u16, 12345, 32100, 54321] {
        first.extend_from_slice(&p.to_be_bytes());
    }
    for _ in 0..3 {
        writer
            .write_video_sample(&first.repeat(32 * 24), true)
            .unwrap();
    }
    writer.set_video_durations(&[20, 40, 60]).unwrap();
    writer.finish().unwrap();
    let receipt = work.run(json!({"source":source,"output":output})).unwrap();
    assert_eq!(receipt["video_frames"], 6);
    let tracks = mp4::read_tracks(&output).unwrap();
    let v = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!((v.width, v.height, v.codec.as_str()), (64, 48, "b64a"));
    assert_eq!(v.color_nclx, Some((9, 16, 9, true)));
    let lengths: Vec<u64> = v
        .sample_durations
        .iter()
        .map(|&d| u64::from(d) * 1000 / u64::from(v.timescale))
        .collect();
    assert_eq!(lengths, [10, 10, 20, 20, 30, 30]);
    for sample in packets(&output, v) {
        assert_eq!(sample, first.repeat(64 * 48));
    }
    let a = tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(a.start_delay_ms, 10);
    assert_eq!(a.pcm.unwrap().depth, PcmDepth::Bits24);
    assert_eq!(
        a.read_pcm_samples(&mut File::open(output).unwrap())
            .unwrap(),
        vec![0.25; 5280]
    );
}

#[test]
fn invalid_fields_and_damaged_video_never_leave_a_partial_destination() {
    let work = Work::new();
    let source = movie(&work);
    let output = work.file("refused.mp4");
    for (key, value) in [
        ("target_fps", json!("24/0")),
        ("workers", json!(-2)),
        ("detail_strength", json!(1.1)),
        ("extra_field", json!(1)),
        ("block_size", json!(0)),
    ] {
        let err = work
            .run(json!({"source":source,"output":output,(key):value}))
            .unwrap_err();
        assert!(err.contains(key), "{err}");
        assert!(!output.exists());
    }
    let mut data = fs::read(&source).unwrap();
    let tracks = mp4::read_tracks(&source).unwrap();
    let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
    let end = *audio.offsets.last().unwrap() + u64::from(*audio.sizes.last().unwrap());
    let short = work.file("truncated-audio.mp4");
    fs::write(&short, &data[..end as usize - 1]).unwrap();
    assert!(work.run(json!({"source":short, "output":output})).is_err());
    assert!(!output.exists());
    let v = tracks.iter().find(|t| t.is_video()).unwrap();
    let at = v.offsets[5] as usize;
    data[at..at + v.sizes[5] as usize].fill(0);
    fs::write(&source, data).unwrap();
    assert!(work.run(json!({"source":source,"output":output})).is_err());
    assert!(!output.exists());
    assert!(!fs::read_dir(&work.0)
        .unwrap()
        .flatten()
        .any(|f| f.file_name().to_string_lossy().contains(".tmp-")));
}

#[test]
fn served_cancellation_protects_a_concurrent_destination_and_allows_retry() {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::thread;
    use std::time::{Duration, Instant};

    let work = Work::new();
    let source = movie(&work);
    let output = work.file("occupied.mp4");
    movie_rpc::enable_mcp_settings(&work.0);
    let (_server, port, key) = movie_rpc::start_serve(&work.0);
    let staged = || {
        fs::read_dir(&work.0).unwrap().flatten().any(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with(".occupied.mp4.tmp-")
        })
    };
    let result = thread::scope(|scope| {
        let call = scope.spawn(|| {
            movie_rpc::rpc_call(
                port,
                &key,
                "tools/call",
                json!({"name":OP,"arguments":{"source":source, "output":output,
                "output_width":640, "target_fps":100, "workers":2}}),
            )
        });
        // Wait for the writer, so a fast or slow machine exercises the
        // same race against a file created after the initial path check.
        let until = Instant::now() + Duration::from_secs(30);
        while !staged() && !call.is_finished() && Instant::now() < until {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(staged(), "restoration never reached the movie writer");
        File::create_new(&output)
            .unwrap()
            .write_all(b"other movie")
            .unwrap();
        let notification = json!({"jsonrpc":"2.0","method":"notifications/cancelled",
            "params":{"requestId":1}})
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        write!(stream, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{notification}", notification.len()).unwrap();
        let mut reply = String::new();
        stream.read_to_string(&mut reply).unwrap();
        assert!(reply.starts_with("HTTP/1.1 202"), "{reply}");
        call.join().unwrap()
    });
    assert_eq!(result["isError"], true);
    assert!(
        result["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("cancelled"),
        "{result}"
    );
    assert_eq!(fs::read(&output).unwrap(), b"other movie");
    assert!(!staged());
    let next = work.file("retry.mp4");
    let response = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({
            "source":source, "output":next, "target_fps":"source", "workers":1
        }),
    );
    assert_eq!(response["workers"], 1);
    assert_eq!(pictures(&next).len(), 8);
    check_sound(&source, &next);
}

#[test]
fn full_chroma_odd_raster_keeps_captions_title_and_a_cut_in_the_last_interval() {
    let work = Work::new();
    let source = work.file("shots.mov");
    let output = work.file("shots-large.mov");
    let tags = MediaTags {
        title: "Two shots".into(),
        ..MediaTags::default()
    };
    let mut writer = Mp4Writer::create(&source, 32, 24, 25, &tags, &[]).unwrap();
    writer.set_video_codec(*b"Y416", [0; 4], vec![]);
    writer.set_picture_rate(25, 1).unwrap();
    writer.set_color_info(9, 16, 9, false);
    let text = writer.add_text_subtitle(mp4::SubtitleTrackSpec {
        name: "Cues".into(),
        language_iso639_2: *b"eng",
        width: 32,
        height: 24,
        palette_yuv: [0; 64],
        enabled: true,
    });
    let picture = |y: u16, count| {
        [y, 31071, 33123]
            .into_iter()
            .flat_map(|v| v.to_le_bytes().repeat(count))
            .collect::<Vec<_>>()
    };
    for (i, y) in [4607, 57243].into_iter().enumerate() {
        writer
            .write_video_sample(&picture(y, 32 * 24), true)
            .unwrap();
        writer
            .write_subtitle_sample(text, i as u64 * 40, 40, &[0, 1, b'A' + i as u8])
            .unwrap();
    }
    writer.finish().unwrap();
    let receipt = work
        .run(json!({"source":source,"output":output,"output_width":49,
        "output_height":37,"target_fps":30,"workers":2}))
        .unwrap();
    assert_eq!(receipt["scene_cuts"], 1);
    assert_eq!(receipt["motion_pairs"], 1);
    assert_eq!(receipt["duration_ns"], 80_000_000);
    assert_eq!(
        mp4::read_mp4_title(&output).unwrap(),
        Some("Two shots".into())
    );
    let tracks = mp4::read_tracks(&output).unwrap();
    let v = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!((v.width, v.height, v.codec.as_str()), (49, 37, "Y416"));
    assert_eq!(v.color_nclx, Some((9, 16, 9, false)));
    let frames = packets(&output, v);
    assert_eq!(frames.len(), 3);
    for (frame, y) in frames.iter().zip([4607, 4607, 57243]) {
        assert!(
            frame == &picture(y, 49 * 37),
            "unexpected pixels in 16-bit shot"
        );
    }
    assert_eq!(v.sample_durations[0], v.sample_durations[1]);
    assert!(v.sample_durations[2] < v.sample_durations[1]);
    assert!((v.duration_ticks as f64 / v.timescale as f64 - 0.08).abs() < 1e-8);
    use disc_library::preview_media_io::{read_source_frame, FrameSelector};
    let preview = |frame| {
        let select = FrameSelector {
            frame: Some(frame),
            ..Default::default()
        };
        let decoded = read_source_frame(&output, &select, 0).unwrap();
        assert_eq!(
            (decoded.width, decoded.height, decoded.bit_depth),
            (49, 37, 16)
        );
        decoded.rgba16[1]
    };
    assert!(preview(1) < 4000);
    assert!(preview(2) > 57000);
    let sub = tracks.iter().find(|t| t.is_subtitle()).unwrap();
    assert_eq!(sub.language, *b"eng");
    assert_eq!(sub.sample_durations, [40, 40]);
    assert_eq!(packets(&output, sub), [vec![0, 1, b'A'], vec![0, 1, b'B']]);
}

#[test]
fn render_queue_respects_the_restoration_raster_codec_and_soundtrack() {
    let work = Work::new();
    let source = movie(&work);
    let output = work.file("queue.mov");
    let steps = json!([{"operation":OP, "output_width":121, "output_height":71,
        "target_fps":"50/1", "video_codec":"yuv16", "workers":3}]);
    work.call(&["--settings-set", &format!("pipeline.steps={steps}")])
        .unwrap();
    let saved = work.call(&["--settings-get", "pipeline.steps"]).unwrap();
    let stored: Value = serde_json::from_str(saved["value"].as_str().unwrap()).unwrap();
    assert_eq!(stored, steps);
    let job = json!({"action":"render","source":source,"output":output,"workers":1,
        "steps":stored,"height":0,"bitrate_kbps":600});
    let receipt = work.call(&["--render-queue", &job.to_string()]).unwrap();
    assert_eq!(receipt["state"], "completed", "{receipt}");
    assert_eq!(receipt["frames"], 16);
    let tracks = mp4::read_tracks(&output).unwrap();
    let v = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!((v.width, v.height, v.codec.as_str()), (121, 71, "Y416"));
    assert_eq!(v.sizes.len(), 16);
    assert!(packets(&output, v).iter().all(|p| p.len() == 121 * 71 * 6));
    check_sound(&source, &output);
    let before = fs::read(&output).unwrap();
    assert!(work.call(&["--render-queue", &job.to_string()]).is_err());
    assert_eq!(before, fs::read(output).unwrap());
}
