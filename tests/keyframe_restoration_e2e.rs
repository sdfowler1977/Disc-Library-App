//! Exercise the installed command path and paired loopback API against a
//! lossless VFR movie. All samples are encoded and decoded by this product.
#[path = "support/movie_server.rs"]
mod server;

use disc_library::{
    hdr_replay_widgets::{canonical_json, parse_json, Json},
    media_pipeline::{
        aac::AacEncoder,
        compute::ComputeTopology,
        h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::{self, AudioTrackSpec, Mp4Writer},
        types::{MediaTags, MemoryPolicy},
    },
    memory_budget::host_cpu_cores,
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const FLAG: &str = "--keyframe-restoration";
const WIDTH: usize = 64;
const HEIGHT: usize = 48;
const DURATIONS: [u32; 10] = [900, 1100, 900, 1100, 900, 1100, 900, 1100, 900, 1100];
const EDIT: &str = r#""denoise":0,"sharpen":0,"keyframes":[{"frame":2,"brightness":0.25,"x":20,"y":18,"width":6,"height":8}]"#;
static NEXT: AtomicUsize = AtomicUsize::new(0);

fn path(p: &Path) -> String {
    canonical_json(&Json::Str(p.to_string_lossy().into_owned()))
}

fn check_workers(reply: &str, requested: usize) {
    let Json::Object(fields) = parse_json(reply).unwrap() else {
        panic!("{reply}")
    };
    let used = if requested == 0 {
        host_cpu_cores()
    } else {
        requested
    };
    assert_eq!(fields["workers_requested"], Json::Int(requested as i64));
    assert_eq!(fields["workers"], Json::Int(used as i64));
    assert_eq!(fields["workers_used"], Json::Int(used as i64));
}

struct Movie(PathBuf);
impl Drop for Movie {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Movie {
    fn directory() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "restoration-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn new() -> Self {
        let movie = Self::directory();
        let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, 25, 0);
        config.rate_control = RateControlMode::Lossless;
        config.full_range = true;
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealH264Encoder::with_config(config);
        let mut writer = Mp4Writer::create(
            &movie.0.join("source.mp4"),
            WIDTH as u32,
            HEIGHT as u32,
            25,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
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
        let uv = vec![128; WIDTH * HEIGHT / 4];
        for i in 0..DURATIONS.len() {
            let mut y = vec![if i < 6 { 32 } else { 180 }; WIDTH * HEIGHT];
            if i < 6 {
                for row in 12..36 {
                    for column in 10..30 {
                        y[row * WIDTH + column + 2 * i] =
                            (75 + (column * 41 + row * 37 + column * row * 13) % 72) as u8;
                    }
                }
            }
            let (frame, _) = encoder
                .try_encode_yuv420p(&topology, &y, &uv, &uv, i as u64 * 40000, true)
                .unwrap();
            writer.write_video_sample(&frame.avcc_sample, true).unwrap();
        }
        writer.set_video_durations(&DURATIONS).unwrap();
        let pcm: Vec<i16> = (0..DURATIONS.len() * 1920 * 2)
            .map(|n| ((n / 2) % 100) as i16 * 80 - 4000)
            .collect();
        for sample in audio.encode_pcm(&pcm, 0) {
            writer
                .write_audio_sample_with_duration(track, &sample.data, sample.samples_per_channel)
                .unwrap();
        }
        writer.finish().unwrap();
        movie
    }

    fn request(&self, output: &str, fields: &str) -> String {
        format!(
            r#"{{"source":{},"output":{},{fields}}}"#,
            path(&self.0.join("source.mp4")),
            path(&self.0.join(output))
        )
    }

    fn cli(&self, args: &[&str], success: bool) -> String {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .env("DISC_LIBRARY_DATA", &self.0)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.success(), success, "{args:?} {stdout} {stderr}");
        if success {
            canonical_json(&parse_json(&stdout).unwrap())
        } else {
            format!("{stdout}{stderr}")
        }
    }

    fn verify(&self, output: &str, edited: std::ops::Range<usize>) {
        let decode = |name: &str| {
            let file = self.0.join(name);
            let tracks = mp4::read_tracks(&file).unwrap();
            let video = tracks.iter().find(|t| t.is_video()).unwrap();
            let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
            assert_eq!(tracks.len(), 2);
            assert_eq!(
                (video.width as usize, video.height as usize),
                (WIDTH, HEIGHT)
            );
            assert_eq!(video.sample_durations, DURATIONS);
            assert_eq!(video.timescale, 25000);
            assert_eq!(video.color_nclx, Some((1, 1, 1, true)));
            assert!(!audio.sizes.is_empty());
            assert_eq!(audio.timescale, 48000);
            assert!(audio.sample_durations.iter().all(|&n| n == 1024));
            let mut file = fs::File::open(file).unwrap();
            let sound: Vec<_> = (0..audio.sizes.len())
                .map(|i| mp4::read_sample(&mut file, audio, i).unwrap())
                .collect();
            let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
            let pictures: Vec<_> = (0..video.sizes.len())
                .map(|i| {
                    let sample = mp4::read_sample(&mut file, video, i).unwrap();
                    let frame = decoder.decode_avcc_sample(&sample).unwrap();
                    (frame.y, frame.u, frame.v)
                })
                .collect();
            assert_eq!(pictures.len(), DURATIONS.len());
            (
                (sound, audio.timescale, audio.sample_durations.clone()),
                pictures,
            )
        };
        let (audio, source) = decode("source.mp4");
        let (restored, frames) = decode(output);
        assert_eq!(audio, restored, "Audio timing and packets must be exact");
        for (i, (a, b)) in source.iter().zip(frames.iter()).enumerate() {
            if edited.contains(&i) {
                let p = 22 * WIDTH + 18 + i * 2;
                assert!(
                    b.0[p] > a.0[p] + 30,
                    "frame {i} at {p}: {} -> {}",
                    a.0[p],
                    b.0[p]
                );
                assert_eq!(b.0[0], a.0[0]);
                if i == 5 {
                    assert_eq!(
                        b.0[22 * WIDTH + 20],
                        a.0[22 * WIDTH + 20],
                        "patch must leave its old position"
                    );
                }
            } else {
                assert!(a == b, "unexpected change on frame {i}");
            }
        }
    }
}

#[test]
fn motion_audio_cuts_and_explicit_workers() {
    let m = Movie::new();
    let workers = host_cpu_cores() + 1;
    let request = m.request("edit.mp4", &format!(r#"{EDIT},"workers":{workers}"#));
    let reply = m.cli(&[FLAG, &request], true);
    check_workers(&reply, workers);
    assert!(
        reply.contains(r#""cuts":[6]"#) && reply.contains(r#""propagated_frames":5"#),
        "{reply}"
    );
    m.verify("edit.mp4", 0..6);
    let request = m.request("neutral.mov", &format!(r#"{EDIT},"correction_strength":0"#));
    let reply = m.cli(&["--memory-budget-mode", "yolo", FLAG, &request], true);
    check_workers(&reply, 0);
    m.verify("neutral.mov", 0..0);
}

#[test]
fn accelerator_choice_is_configurable_and_reports_the_executed_route() {
    let movie = Movie::new();
    let request = movie.request("cpu-route.mp4", &format!(r#"{EDIT},"accelerator":"cpu""#));
    let reply = movie.cli(&[FLAG, &request], true);
    let Json::Object(fields) = parse_json(&reply).unwrap() else {
        panic!("{reply}");
    };
    let Json::Object(compute) = &fields["compute"] else {
        panic!("missing compute receipt: {reply}");
    };
    assert_eq!(compute["requested"], Json::Str("cpu".into()));
    assert_eq!(compute["selected"], Json::Str("cpu".into()));
    assert_eq!(compute["fallback_used"], Json::Bool(false));
    assert_eq!(compute["dispatches"], Json::Int(0));
    assert!(matches!(compute["discovered_devices"], Json::Array(_)));
    assert!(matches!(compute["executed_devices"], Json::Array(_)));
    movie.verify("cpu-route.mp4", 0..6);
}

#[test]
fn automatic_accelerator_route_reports_discovery_and_truthful_fallback() {
    let movie = Movie::new();
    let request = movie.request("auto-route.mp4", &format!(r#"{EDIT},"accelerator":"auto""#));
    let reply = movie.cli(&[FLAG, &request], true);
    let Json::Object(fields) = parse_json(&reply).unwrap() else {
        panic!("{reply}");
    };
    let Json::Object(compute) = &fields["compute"] else {
        panic!("missing compute receipt: {reply}");
    };
    assert_eq!(compute["requested"], Json::Str("auto".into()));
    assert!(matches!(compute["discovered_devices"], Json::Array(_)));
    assert!(matches!(compute["executed_devices"], Json::Array(_)));
    let Json::Int(dispatches) = compute["dispatches"] else {
        panic!("dispatch count is missing: {reply}");
    };
    assert!(dispatches >= 0);
    let Json::Int(fallback_dispatches) = compute["fallback_dispatches"] else {
        panic!("fallback count is missing: {reply}");
    };
    assert!(fallback_dispatches >= 0);
    assert_eq!(
        compute["fallback_used"],
        Json::Bool(fallback_dispatches > 0 || dispatches == 0)
    );
    if dispatches == 0 {
        assert_eq!(compute["selected"], Json::Str("cpu".into()));
        assert!(matches!(compute["fallback_reason"], Json::Str(_)));
    }
    movie.verify("auto-route.mp4", 0..6);
}

#[test]
fn automatic_shot_restoration_and_damaged_sample_recovery() {
    let m = Movie::new();
    let source = m.0.join("source.mp4");
    let output = m.0.join("automatic.mp4");
    let request = format!(
        r#"{{"source":{},"output":{}}}"#,
        path(&source),
        path(&output)
    );
    let reply = m.cli(&[FLAG, &request], true);
    assert!(reply.contains(r#""keyframes":[0,6]"#), "{reply}");
    assert!(reply.contains(r#""propagated_frames":8"#), "{reply}");
    check_workers(&reply, 0);
    let decode_first = |path: &Path| {
        let tracks = mp4::read_tracks(path).unwrap();
        let video = tracks.iter().find(|t| t.is_video()).unwrap();
        let mut file = fs::File::open(path).unwrap();
        let sample = mp4::read_sample(&mut file, video, 0).unwrap();
        BaselineH264Decoder::from_avcc(&video.avcc_record)
            .unwrap()
            .decode_avcc_sample(&sample)
            .unwrap()
            .y
    };
    assert_ne!(decode_first(&source), decode_first(&output));

    // Leave headers and the initial sample valid. A decode failure later in
    // the shot must discard both scratch files and keep the finished movie.
    let before = fs::read(&output).unwrap();
    let mut damaged = fs::read(&source).unwrap();
    let tracks = mp4::read_tracks(&source).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let offset = video.offsets[4] as usize;
    damaged[offset..offset + video.sizes[4] as usize].fill(0);
    fs::write(m.0.join("damaged.mp4"), damaged).unwrap();
    let retry = m
        .request("automatic.mp4", r#""overwrite":true"#)
        .replace("source.mp4", "damaged.mp4");
    m.cli(&[FLAG, &retry], false);
    assert_eq!(fs::read(&output).unwrap(), before);
    assert!(!fs::read_dir(&m.0).unwrap().flatten().any(|e| e
        .file_name()
        .to_string_lossy()
        .starts_with(".automatic.mp4.tmp-")));
}

#[test]
fn saved_settings_and_manual_overrides() {
    let m = Movie::new();
    for invalid in [
        "keyframe_restoration.decay=1.1",
        r#"keyframe_restoration={"cuts":[3]}"#,
        r#"keyframe_restoration={"overwrite":true}"#,
    ] {
        m.cli(&["--settings-set", invalid], false);
    }
    m.cli(
        &[
            "--settings-set",
            r#"keyframe_restoration={"propagation":"forward","workers":3}"#,
        ],
        true,
    );
    m.cli(
        &["--settings-set", "keyframe_restoration.max_distance=1"],
        true,
    );
    let reply = m.cli(&[FLAG, &m.request("saved.mp4", EDIT)], true);
    check_workers(&reply, 3);
    m.verify("saved.mp4", 2..4);
    let request = m.request(
        "custom.mp4",
        &format!(r#"{EDIT},"propagation":"backward","max_distance":0,"cuts":[{{"frame":1}}]"#),
    );
    m.cli(&[FLAG, &request], true);
    m.verify("custom.mp4", 1..3);
}

#[test]
fn matroska_display_times_and_audio_packets_survive_export() {
    use disc_library::media_pipeline::{mkv, profile::Colour};
    let m = Movie::new();
    let path = m.0.join("reel.mkv");
    let color = Colour {
        transfer: Some("bt709".into()),
        primaries: Some("bt709".into()),
        space: Some("bt709".into()),
        range: Some("pc".into()),
    };
    mkv::remux_mp4_to_mkv(&m.0.join("source.mp4"), &path, "", &color, |_| Ok(())).unwrap();
    let request = m
        .request("reel.mov", &format!(r#"{EDIT},"workers":2"#))
        .replace("source.mp4", "reel.mkv");
    let reply = m.cli(&[FLAG, &request], true);
    assert!(reply.contains(r#""cuts":[6]"#), "{reply}");
    let index = mkv::index_mkv_media(&path).unwrap();
    let mut input = fs::File::open(path).unwrap();
    let destination = m.0.join("reel.mov");
    let tracks = mp4::read_tracks(&destination).unwrap();
    let mut file = fs::File::open(destination).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    let mut ticks = 0u64;
    let mut audio_ticks = 0u64;
    let mut frames = 0;
    let mut packets = 0;
    for span in &index.blocks {
        if span.track_number == 1 {
            assert_eq!(ticks * 1000, span.pts_ms * u64::from(video.timescale));
            let sample = mp4::read_sample(&mut file, video, frames).unwrap();
            let frame = decoder.decode_avcc_sample(&sample).unwrap();
            if frames == 2 {
                assert!(frame.y[22 * WIDTH + 22] > 135);
            }
            ticks += u64::from(video.sample_durations[frames]);
            frames += 1;
        } else {
            assert_eq!(audio_ticks * 1000 / u64::from(audio.timescale), span.pts_ms);
            audio_ticks += u64::from(audio.sample_durations[packets]);
            let mut source = Vec::new();
            mkv::read_mkv_block_span(&mut input, span, &mut source).unwrap();
            assert_eq!(mp4::read_sample(&mut file, audio, packets).unwrap(), source);
            packets += 1;
        }
    }
    assert_eq!(frames, DURATIONS.len());
    assert!(packets > 0);
    assert_eq!(packets, audio.sizes.len());
}

#[test]
fn ten_bit_movie_preserves_low_bits_outside_the_selected_keyframe() {
    use disc_library::media_pipeline::hevc::{decode_hvcc_precision, HevcPrecisionIntraEncoder};
    use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
    let m = Movie::directory();
    let color = ColorMetadata::bt709();
    let chroma = ChromaSubsampling::Yuv420;
    let codec = HevcPrecisionIntraEncoder::new(64, 48, (30000, 1001), 10, chroma, color).unwrap();
    let mut writer = Mp4Writer::create(
        &m.0.join("source.mp4"),
        64,
        48,
        30,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_video_codec(*b"hvc1", *b"hvcC", codec.hvcc());
    writer.set_picture_rate(30000, 1001).unwrap();
    writer.set_color_info(
        color.primaries,
        color.transfer_characteristics,
        color.matrix_coefficients,
        color.full_range,
    );
    for i in 0..3 {
        let picture = YuvPicture::new(
            64,
            48,
            10,
            chroma,
            color,
            vec![321 + i; 64 * 48],
            vec![512; 32 * 24],
            vec![512; 32 * 24],
            None,
        )
        .unwrap();
        writer
            .write_video_sample(&codec.encode_idr_hvcc(&picture).unwrap(), true)
            .unwrap();
    }
    writer.finish().unwrap();
    let request = m.request("depth.mp4", r#""keyframes":[1],"brightness":0.125,"propagation":"none","read_cache_frames":3,"workers":2"#);
    m.cli(&[FLAG, &request], true);
    let path = m.0.join("depth.mp4");
    let tracks = mp4::read_tracks(&path).unwrap();
    let video = &tracks[0];
    assert_eq!(video.timescale, 30000);
    assert_eq!(video.sample_durations, [1001; 3]);
    let mut file = fs::File::open(path).unwrap();
    let samples: Vec<_> = (0..3)
        .map(|i| mp4::read_sample(&mut file, video, i).unwrap())
        .collect();
    let (_, _, pictures) = decode_hvcc_precision(&video.avcc_record, &samples).unwrap();
    assert_eq!(pictures.len(), 3);
    assert!(pictures.iter().all(|p| p.bit_depth == 10));
    assert!(pictures[0].y.iter().all(|&x| x == 321));
    assert!(pictures[1].y.iter().all(|&x| x > 420));
    assert!(pictures[2].y.iter().all(|&x| x == 323));
}

#[test]
fn invalid_edits_and_source_alias_protect_files() {
    let m = Movie::new();
    let output = m.0.join("existing.mp4");
    fs::write(&output, b"previous").unwrap();
    for invalid in [
        r#""keyframes":[1,1]"#,
        r#""keyframes":[{"frame":2,"x":1}]"#,
        r#""keyframes":[{"frame":3,"bogus":1}]"#,
        r#""cuts":[15]"#,
        r#""keyframes":[10]"#,
    ] {
        m.cli(
            &[
                FLAG,
                &m.request("existing.mp4", &format!(r#""overwrite":true,{invalid}"#)),
            ],
            false,
        );
        assert_eq!(fs::read(&output).unwrap(), b"previous");
    }
    m.cli(&[FLAG, &m.request("existing.mp4", EDIT)], false);
    assert_eq!(fs::read(&output).unwrap(), b"previous");
    let source = m.0.join("source.mp4");
    let before = fs::read(&source).unwrap();
    fs::hard_link(&source, m.0.join("same.mov")).unwrap();
    m.cli(
        &[FLAG, &m.request("same.mov", r#""overwrite":true"#)],
        false,
    );
    assert_eq!(fs::read(&source).unwrap(), before);
}

#[test]
fn served_cancellation_after_encoding_starts_keeps_existing_output() {
    use std::{
        thread,
        time::{Duration, Instant},
    };
    let m = Movie::new();
    let source = m.0.join("long.mov");
    let mut writer = Mp4Writer::create(&source, 128, 80, 24, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(mp4::Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    for i in 0..48u16 {
        let mut bytes = Vec::with_capacity(128 * 80 * 8);
        for n in 0..128 * 80u16 {
            let v = 10000 + ((n + i) % 67) * 80;
            for c in [u16::MAX, v, v, v] {
                bytes.extend_from_slice(&c.to_be_bytes());
            }
        }
        writer.write_video_sample(&bytes, true).unwrap();
    }
    writer.finish().unwrap();
    let output = m.0.join("kept.mov");
    fs::write(&output, b"previous").unwrap();
    server::enable_mcp_settings(&m.0);
    let (_guard, port, key) = server::start_serve(&m.0);
    let staged = || {
        fs::read_dir(&m.0)
            .unwrap()
            .flatten()
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".kept.mov.tmp-")
            })
            .map(|entry| entry.path())
            .collect::<Vec<_>>()
    };
    let request = format!(
        r#"{{"jsonrpc":"2.0","id":43,"method":"tools/call","params":{{"name":"keyframe_restoration","arguments":{{"source":{},"output":{},"overwrite":true,"workers":1,"brightness":0.1}}}}}}"#,
        path(&source),
        path(&output)
    );
    thread::scope(|scope| {
        let call = scope.spawn(|| server::post(port, &key, &request));
        let deadline = Instant::now() + Duration::from_secs(30);
        while !staged()
            .iter()
            .any(|p| p.metadata().is_ok_and(|info| info.len() > 128 * 80 * 8))
        {
            if call.is_finished() {
                panic!("export ended before cancellation: {}", call.join().unwrap());
            }
            assert!(Instant::now() < deadline, "first sample was not staged");
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(fs::read(&output).unwrap(), b"previous");
        server::post(
            port,
            &key,
            r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":43}}"#,
        );
        let reply = call.join().unwrap();
        assert!(
            reply.contains(r#""isError":true"#) && reply.contains("cancelled"),
            "{reply}"
        );
    });
    assert!(staged().is_empty(), "leftovers: {:?}", staged());
    assert_eq!(fs::read(&output).unwrap(), b"previous");
    let args = m.request("recovery.mp4", &format!(r#"{EDIT},"workers":2"#));
    let reply = server::post(
        port,
        &key,
        &format!(r#"{{"jsonrpc":"2.0","id":44,"method":"keyframe_restoration","params":{args}}}"#),
    );
    assert!(reply.contains(r#""propagated_frames":5"#), "{reply}");
    m.verify("recovery.mp4", 0..6);
}

#[test]
fn served_rpc_failure_is_scoped_and_recovery_preserves_the_movie() {
    let m = Movie::new();
    server::enable_mcp_settings(&m.0);
    let (_guard, port, key) = server::start_serve(&m.0);
    let rpc = |method: &str, params: &str| {
        let body = format!(r#"{{"jsonrpc":"2.0","id":1,"method":"{method}","params":{params}}}"#);
        server::post(port, &key, &body)
    };
    let list = rpc("tools/list", "{}");
    assert!(
        list.contains(r#""name":"keyframe_restoration""#)
            && list.contains("color_tolerance")
            && list.contains("accelerator")
    );
    let call = |name: &str, args: &str| {
        rpc(
            "tools/call",
            &format!(r#"{{"name":"{name}","arguments":{args}}}"#),
        )
    };
    let output = m.0.join("served.mp4");
    fs::write(&output, b"previous").unwrap();
    let args = m.request(
        "served.mp4",
        &format!(r#"{EDIT},"workers":2,"overwrite":true"#),
    );
    let refused = call(
        "keyframe_restoration",
        &args.replace("source.mp4", "absent.mp4"),
    );
    assert!(refused.contains("Source movie not found"), "{refused}");
    assert_eq!(fs::read(&output).unwrap(), b"previous");
    let scan = call(
        "scene_cut",
        &format!(
            r#"{{"action":"analyze","source":{}}}"#,
            path(&m.0.join("source.mp4"))
        ),
    );
    assert!(
        scan.contains(r#""isError":false"#) && scan.contains(r#""frames":10"#),
        "{scan}"
    );
    let result = call("keyframe_restoration", &format!(r#"{{"input":{args}}}"#));
    assert!(
        result.contains(r#""isError":false"#) && result.contains(r#""cuts":[6]"#),
        "{result}"
    );
    m.verify("served.mp4", 0..6);
}
