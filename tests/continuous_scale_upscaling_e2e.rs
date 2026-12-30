//! Real image and timed movie round trips through the shipped entry points.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::media_pipeline::{
    aac_lc,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Writer, PcmDepth},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use disc_library::preview_media_io::{read_source_frame, FrameData, FrameSelector};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

const NAME: &str = "continuous_scale_upscaling";
const FLAG: &str = "--continuous-scale-upscaling";
struct Work(PathBuf);

impl Work {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("scaling-{}-{tag}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn run(&self, flag: &str, arg: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args([flag, arg])
            .output()
            .unwrap()
    }

    fn cli(&self, request: Value) -> Value {
        let out = self.run(FLAG, &request.to_string());
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }

    fn fail(&self, request: Value) -> String {
        let out = self.run(FLAG, &request.to_string());
        assert!(!out.status.success(), "unexpected success for {request}");
        String::from_utf8(out.stderr).unwrap()
    }

    fn image(&self) -> PathBuf {
        let source = self.0.join("alpha.png");
        let mut pixels = vec![];
        for y in 0..6 {
            for x in 0..9 {
                // A saturated hidden colour against translucent green.
                let pixel = if x == 0 {
                    [65535, 0, 0, 0]
                } else {
                    [0, 30001, 511, 37000 + y * 13]
                };
                pixels.extend_from_slice(&pixel);
            }
        }
        fs::write(
            &source,
            disc_library::snapshot_png::encode_rgba16(9, 6, &pixels),
        )
        .unwrap();
        source
    }

    fn server(&self) -> (movie_rpc::ChildGuard, u16, String) {
        movie_rpc::enable_mcp_settings(&self.0);
        movie_rpc::start_serve(&self.0)
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn read(path: &Path, index: u64) -> FrameData {
    read_source_frame(
        path,
        &FrameSelector {
            frame: Some(index),
            ..Default::default()
        },
        0,
    )
    .unwrap()
}

#[test]
fn cli_keeps_alpha_low_bits_and_splits_large_png_scanlines() {
    let work = Work::new("alpha");
    let source = work.image();
    let out = work.0.join("wide.png");
    let report = work.cli(json!({"source":source,"output":out,"width":8203,"height":3,
        "workers":5,"detail_strength":0.31,"antialiasing":true}));
    assert_eq!(report["workers"], 5);
    let frame = read(&out, 0);
    assert_eq!(
        (frame.width, frame.height, frame.bit_depth, frame.has_alpha),
        (8203, 3, 16, true)
    );
    assert!(frame
        .rgba16
        .chunks_exact(4)
        .any(|p| p[3] > 0 && p[3] < 32000));
    for px in frame.rgba16.chunks_exact(4).filter(|p| p[3] > 0) {
        assert_eq!(px[..3], [0, 30001, 511]);
    }
    let ppm = work.0.join("alpha.ppm");
    assert!(work
        .fail(json!({"source":source,"output":ppm,"width":19,"height":11}))
        .contains("alpha"));
    assert!(!ppm.exists());
}

#[test]
fn settings_supply_missing_parameters_and_explicit_values_win() {
    let work = Work::new("settings");
    for setting in [
        "width=27",
        "height=14",
        "workers=2",
        "detail_strength=0.37",
        "antialiasing=false",
        "accelerator=simd",
    ] {
        let out = work.run("--settings-set", &format!("{NAME}.{setting}"));
        assert!(
            out.status.success(),
            "{setting} {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    for invalid in [
        "detail_strength=1.01",
        "width=-1",
        "height=4294967296",
        "workers=-1",
        "accelerator=tpu",
    ] {
        assert!(!work
            .run("--settings-set", &format!("{NAME}.{invalid}"))
            .status
            .success());
    }
    let source = work.image();
    let out = work.0.join("settings.png");
    let result = work.cli(json!({"source":source, "output":out}));
    assert_eq!(result["width"], 27);
    assert_eq!(result["height"], 14);
    assert_eq!(result["antialiasing"], false);
    assert_eq!(result["detail_strength"], 0.37);
    assert_eq!(result["accelerator"], "simd");
    assert_eq!(result["execution"]["requested"], "simd");
    let result = work.cli(
        json!({"source":source, "output":out,"width":22, "overwrite":true,
        "workers":4, "detail_strength":0.8,"antialiasing":true,"accelerator":"cpu"}),
    );
    assert_eq!(result["workers"], 4);
    assert_eq!(result["detail_strength"], 0.8);
    assert_eq!(result["antialiasing"], true);
    assert_eq!(result["accelerator"], "cpu");
    assert_eq!(result["execution"]["requested"], "cpu");
    assert_eq!(result["execution"]["selected"], "cpu_scalar");
    assert_eq!(read(&out, 0).width, 22);
}

// Two distinct production codecs exercise the ordinary AVC reader and
// the high-depth ARGB reader, with a variable picture clock and two tracks.
fn movie(path: &Path, alpha: bool) {
    let chapters = [MarkerSpan {
        start_ms: 0,
        end_ms: 200,
        kind: MarkerKind::Chapter,
        label: "Scene".into(),
    }];
    let mut writer =
        Mp4Writer::create_exclusive(path, 32, 16, 25, &MediaTags::default(), &chapters).unwrap();
    writer.set_picture_rate(24000, 1001).unwrap();
    if alpha {
        writer.set_video_delay_ticks(1201).unwrap();
    } else {
        writer.set_video_delay_ms(50).unwrap();
    }
    writer.set_spherical_boxes(b"\x00\x00\x00\x10pasp\x00\x00\x00\x04\x00\x00\x00\x03".to_vec());
    writer.set_color_info(1, 1, if alpha { 0 } else { 1 }, alpha);
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new_rational(32, 16, 24000, 1001, 500);
    cfg.rate_control = RateControlMode::Lossless;
    let mut encoder = RealH264Encoder::with_config(cfg);
    if alpha {
        writer.set_video_codec(*b"b64a", [0; 4], vec![]);
        writer.set_video_sample_depth(64);
    } else {
        writer.set_video_config(encoder.avcc_record());
    }
    let sound = writer.add_audio(AudioTrackSpec::aac("Mono", *b"eng", 48000, 1, [0x11, 0x88]));
    writer.set_audio_lead_ms(sound, 20);
    writer.set_audio_media_start(sound, 32).unwrap();
    let pcm = writer.add_audio(AudioTrackSpec::pcm(
        "Stereo",
        *b"fra",
        48000,
        2,
        PcmDepth::Bits24,
    ));
    writer.set_audio_default(pcm, false);
    let captions = writer.add_text_subtitle(mp4::SubtitleTrackSpec {
        name: "Captions".into(),
        language_iso639_2: *b"eng",
        width: 32,
        height: 16,
        palette_yuv: [0; 64],
        enabled: true,
    });
    writer
        .write_subtitle_sample(captions, 0, 75, b"\0\x05First")
        .unwrap();
    writer
        .write_subtitle_sample(captions, 100, 80, b"\0\x04Last")
        .unwrap();
    for f in 0..5u16 {
        let data = if alpha {
            let mut bytes = vec![];
            for i in 0..512u16 {
                for v in [23456 + i * 17, 10012 + f * 5000, i * 66, 20003] {
                    bytes.extend_from_slice(&v.to_be_bytes());
                }
            }
            bytes
        } else {
            let y: Vec<_> = (0..512).map(|i| (30 + i % 64 + 28 * f) as u8).collect();
            encoder
                .try_encode_yuv420p(
                    &topo,
                    &y,
                    &[128; 128],
                    &[128; 128],
                    u64::from(f) * 41708,
                    true,
                )
                .unwrap()
                .0
                .avcc_sample
        };
        writer.write_video_sample(&data, true).unwrap();
    }
    writer
        .set_video_durations(&[1001, 851, 1121, 1031, 1001])
        .unwrap();
    let mut prev = [[0.0; 1024]];
    for n in 0..10 {
        let tone: Vec<_> = (0..1024)
            .map(|i| {
                let phase = ((n * 1024 + i) as f64) * std::f64::consts::TAU * 440.0 / 48000.0;
                (phase.sin() * 11000.0) as i16
            })
            .collect();
        let packet = aac_lc::encode_aac_lc_frame(&tone, &mut prev, 1, 48000, 64);
        writer
            .write_audio_sample_with_duration(sound, &packet, 1024)
            .unwrap();
        let samples: Vec<_> = tone
            .iter()
            .flat_map(|&s| [s as f32 / 32768.0, -s as f32 / 32768.0])
            .collect();
        writer.write_pcm_samples(pcm, &samples).unwrap();
    }
    writer.finish().unwrap();
    // A quarter turn requires translating the picture by the source height.
    let mut bytes = fs::read(path).unwrap();
    let offset = track_matrix(&bytes).as_ptr() as usize - bytes.as_ptr() as usize;
    bytes[offset..offset + 36].copy_from_slice(&rotation(16));
    fs::write(path, bytes).unwrap();
}

fn rotation(height: i32) -> Vec<u8> {
    [0, 1 << 16, 0, -(1 << 16), 0, 0, height << 16, 0, 1 << 30]
        .into_iter()
        .flat_map(i32::to_be_bytes)
        .collect()
}

fn track_matrix(bytes: &[u8]) -> &[u8] {
    let moov = mp4::find_box(bytes, b"moov").unwrap();
    let track = mp4::find_box(moov, b"trak").unwrap();
    &mp4::find_box(track, b"tkhd").unwrap()[40..76]
}

fn compare_movie(input: &Path, output: &Path, alpha: bool) {
    let src = mp4::read_tracks(input).unwrap();
    let dst = mp4::read_tracks(output).unwrap();
    assert_eq!(src.len(), 4);
    assert_eq!(dst.len(), 4);
    assert_eq!(track_matrix(&fs::read(output).unwrap()), rotation(23));
    let captions = |path: &Path, tracks: &[mp4::Mp4Track]| {
        let track = tracks.iter().find(|t| t.is_subtitle()).unwrap();
        let mut file = File::open(path).unwrap();
        let cues: Vec<_> = (0..track.sizes.len())
            .map(|i| mp4::read_sample(&mut file, track, i).unwrap())
            .collect();
        (
            track.language,
            track.enabled,
            track.sample_durations.clone(),
            cues,
        )
    };
    assert_eq!(captions(input, &src), captions(output, &dst));
    assert_eq!(
        mp4::read_chapters(input).unwrap(),
        mp4::read_chapters(output).unwrap()
    );
    let before = src.iter().find(|t| t.is_video()).unwrap();
    let after = dst.iter().find(|t| t.is_video()).unwrap();
    assert_eq!((after.width, after.height), (57, 23));
    assert_eq!(before.start_delay_ticks, after.start_delay_ticks);
    assert_eq!(
        before.presentation_timeline().unwrap().samples,
        after.presentation_timeline().unwrap().samples
    );
    assert_eq!(
        (before.timescale, before.start_delay_ms),
        (after.timescale, after.start_delay_ms)
    );
    assert_eq!(after.color_nclx, Some((1, 1, 0, true)));
    for (from, to) in src
        .iter()
        .filter(|t| t.is_audio())
        .zip(dst.iter().filter(|t| t.is_audio()))
    {
        assert_eq!(
            (
                &from.codec,
                from.language,
                from.enabled,
                from.sample_rate,
                from.channels
            ),
            (
                &to.codec,
                to.language,
                to.enabled,
                to.sample_rate,
                to.channels
            )
        );
        assert_eq!(from.sample_durations, to.sample_durations);
        assert_eq!(
            (from.media_start, from.start_delay_ms),
            (to.media_start, to.start_delay_ms)
        );
        let mut a = File::open(input).unwrap();
        let mut b = File::open(output).unwrap();
        let mut sound = vec![];
        for i in 0..from.sizes.len() {
            let packet = mp4::read_sample(&mut b, to, i).unwrap();
            assert_eq!(mp4::read_sample(&mut a, from, i).unwrap(), packet);
            sound.push(packet);
        }
        if to.codec == "mp4a" {
            let decoded = aac_lc::decode_audio(&sound, 1).unwrap();
            assert!(decoded.iter().any(|v| v.abs() > 0.01));
        }
    }
    let mut levels = Vec::new();
    for index in 0..5 {
        let frame = read(output, index);
        assert_eq!(frame.media.pixel_aspect, (4, 3));
        assert_eq!(
            (frame.width, frame.height, frame.media.frame_count),
            (57, 23, 5)
        );
        assert_eq!(frame.has_alpha, alpha);
        if alpha {
            assert_eq!(frame.bit_depth, 16);
            assert_eq!(frame.rgba16[0], 10012 + index as u16 * 5000);
            assert_eq!(frame.rgba16[3], 23456);
            assert!(frame.rgba16.chunks_exact(4).any(|p| p[3] % 257 != 0));
        }
        levels.push(frame.rgba16[0]);
    }
    assert!(levels.windows(2).all(|p| p[1] > p[0]), "{levels:?}");
}

#[test]
fn cli_streams_avc_movie_and_preserves_timed_sound_and_chapters() {
    let work = Work::new("avc");
    let source = work.0.join("clip.mp4");
    let out = work.0.join("scaled.mp4");
    movie(&source, false);
    let report = work.cli(json!({"source":source,"output":out,"width":57,"height":23}));
    assert_eq!(report["audio_tracks"], 2);
    if std::thread::available_parallelism().unwrap().get() > 1 {
        assert!(report["workers"].as_u64().unwrap() > 1);
    }
    compare_movie(&source, &out, false);
}

#[test]
fn served_movie_survives_a_scoped_failure_and_matches_the_cli() {
    let work = Work::new("rpc");
    let source = work.0.join("clip.mov");
    let out = work.0.join("scaled.mov");
    movie(&source, true);
    let (_server, port, key) = work.server();
    let list = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let schema = &list["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == NAME)
        .unwrap()["inputSchema"];
    for name in [
        "source",
        "output",
        "width",
        "height",
        "workers",
        "detail_strength",
        "antialiasing",
        "accelerator",
        "overwrite",
    ] {
        assert!(!schema["properties"][name].is_null(), "{name} absent");
    }
    assert_eq!(
        schema["properties"]["accelerator"]["enum"],
        json!(["auto", "gpu", "npu", "simd", "cpu"])
    );
    let request = json!({"source":source,"output":out,"width":57,"height":23,"workers":2,
        "antialiasing":false,"detail_strength":0.75});
    fs::write(&out, b"existing movie").unwrap();
    let mut missing = request.clone();
    missing["source"] = json!(work.0.join("missing.mov"));
    missing["overwrite"] = json!(true);
    let failure = movie_rpc::rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name":NAME,"arguments":missing}),
    );
    assert_eq!(failure["isError"], true, "{failure}");
    assert!(failure.to_string().contains("missing.mov"));
    assert_eq!(fs::read(&out).unwrap(), b"existing movie");
    let mut replace = request.clone();
    replace["overwrite"] = json!(true);
    let report = movie_rpc::tool_call(port, &key, NAME, json!({"input":replace}));
    assert_eq!(report["workers"], 2);
    compare_movie(&source, &out, true);
    let second = work.0.join("same.mov");
    let mut cli = request;
    cli["output"] = json!(second);
    cli["workers"] = json!(1);
    work.cli(cli);
    assert_eq!(fs::read(second).unwrap(), fs::read(out).unwrap());
    let unrelated = movie_rpc::rpc_call(port, &key, "initialize", json!({}));
    assert!(unrelated["capabilities"].is_object(), "{unrelated}");
}

#[test]
fn invalid_requests_and_late_corruption_preserve_existing_destination() {
    let work = Work::new("failure");
    let source = work.image();
    let output = work.0.join("saved.png");
    fs::write(&output, b"previous").unwrap();
    let request = json!({"source":source,"output":output,"width":31,"height":18,"overwrite":true});
    for (name, value) in [
        ("height", json!(0)),
        ("workers", json!(-3)),
        ("width", json!(1.5)),
        ("detail_strength", json!(1.1)),
        ("antialiasing", json!("yes")),
        ("accelerator", json!("tpu")),
        ("unknown", json!(true)),
        ("overwrite", json!(false)),
    ] {
        let mut bad = request.clone();
        bad[name] = value;
        work.fail(bad);
        assert_eq!(fs::read(&output).unwrap(), b"previous");
    }
    let broken = work.0.join("broken.mov");
    movie(&broken, true);
    let tracks = mp4::read_tracks(&broken).unwrap();
    let last = *tracks
        .iter()
        .find(|t| t.is_video())
        .unwrap()
        .offsets
        .last()
        .unwrap();
    File::options()
        .write(true)
        .open(&broken)
        .unwrap()
        .set_len(last + 40)
        .unwrap();
    let previous = work.0.join("saved.mov");
    fs::write(&previous, b"keep").unwrap();
    work.fail(json!({"source":broken,"output":previous,"width":55,"height":33,"overwrite":true}));
    assert_eq!(fs::read(previous).unwrap(), b"keep");
    assert!(!fs::read_dir(&work.0).unwrap().any(|e| e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .contains(".tmp-")));
}

#[test]
fn served_cancellation_discards_staged_rows_and_next_call_succeeds() {
    let work = Work::new("cancel");
    let source = work.image();
    let out = work.0.join("cancel.png");
    fs::write(&out, b"previous").unwrap();
    let (_server, port, key) = work.server();
    let req = json!({"source":source,"output":out,"width":4096,"height":4096,"workers":1,"overwrite":true});
    let auth = key.clone();
    let running = std::thread::spawn(move || {
        movie_rpc::rpc_call(
            port,
            &auth,
            "tools/call",
            json!({"name":NAME,"arguments":req}),
        )
    });
    let deadline = Instant::now() + Duration::from_secs(20);
    while !fs::read_dir(&work.0).unwrap().any(|p| {
        let p = p.unwrap();
        p.file_name()
            .to_string_lossy()
            .starts_with(".cancel.png.tmp-")
            && p.metadata().unwrap().len() > 0
    }) {
        assert!(
            Instant::now() < deadline && !running.is_finished(),
            "no rows were staged"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let message =
        json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})
            .to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(20)))
        .unwrap();
    write!(stream, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{message}", message.len()).unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).unwrap();
    let reply = running.join().unwrap();
    assert_eq!(reply["isError"], true, "{reply}");
    assert!(reply.to_string().to_lowercase().contains("cancel"));
    assert_eq!(fs::read(&out).unwrap(), b"previous");
    assert!(!fs::read_dir(&work.0).unwrap().any(|p| p
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".cancel.png.tmp-")));
    movie_rpc::tool_call(
        port,
        &key,
        NAME,
        json!({"source":source,"output":out,
        "width":13,"height":11,"overwrite":true}),
    );
    assert_eq!(read(&out, 0).width, 13);
}

#[test]
fn hdr_image_preserves_display_metadata_and_integrates_light() {
    let work = Work::new("hdr");
    let source = work.0.join("ramp.png");
    let output = work.0.join("hdr.png");
    for (display, levels) in [(b"mDCV", b"cLLI"), (b"mDCv", b"cLLi")] {
        let mut encoded = disc_library::snapshot_png::encode_rgba16(
            2,
            1,
            &[0, 0, 0, 65535, 65535, 65535, 65535, 65535],
        );
        let mut metadata = Vec::new();
        let mut chunk = |name: &[u8; 4], data: &[u8]| {
            metadata.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let start = metadata.len();
            metadata.extend_from_slice(name);
            metadata.extend_from_slice(data);
            let crc = disc_library::png_encoder::crc32(&metadata[start..]);
            metadata.extend_from_slice(&crc.to_be_bytes());
        };
        chunk(b"cICP", &[9, 16, 0, 1]);
        let mut volume = [0; 24];
        volume[16..20].copy_from_slice(&10_000_000u32.to_be_bytes());
        chunk(display, &volume);
        chunk(
            levels,
            &[9_000_000u32.to_be_bytes(), 2_500_000u32.to_be_bytes()].concat(),
        );
        chunk(b"pHYs", &[0, 0, 0, 1, 0, 0, 0, 1, 0]);
        let end = 33 + metadata.len();
        encoded.splice(33..33, metadata.iter().copied());
        fs::write(&source, encoded).unwrap();
        work.cli(json!({"source":source,"output":output,"width":3,"height":1,"overwrite":true,"workers":2}));
        assert_eq!(&fs::read(&output).unwrap()[33..end], metadata);
        let frame = read(&output, 0);
        assert_eq!(frame.color.transfer, "pq");
        assert_eq!(frame.color.mastering_max_nits, Some(1000.0));
        assert_eq!(frame.color.max_cll, Some(900));
        assert_eq!(frame.color.max_fall, Some(250));
        // The symmetric footprint averages black and white to half of
        // reference light (5000 nits), encoded near 0.92655 on the PQ curve.
        assert!(frame.rgba16[4].abs_diff(60721) <= 2, "{}", frame.rgba16[4]);
    }
}

#[test]
fn automatic_and_explicit_workers_follow_the_active_budget() {
    let work = Work::new("workers");
    let source = work.image();
    let output = work.0.join("workers.png");
    let saved = work.run("--settings-set", "memory_budget.mode=yolo");
    assert!(
        saved.status.success(),
        "{}",
        String::from_utf8_lossy(&saved.stderr)
    );
    let mut request =
        json!({"source":source,"output":output,"width":41,"height":29,"overwrite":true});
    let first = work.cli(request.clone());
    assert_eq!(first["resource_mode"], "YOLO");
    assert_eq!(
        first["workers"],
        std::thread::available_parallelism().unwrap().get()
    );
    let bytes = fs::read(&output).unwrap();
    for count in [1, 73] {
        request["workers"] = json!(count);
        assert_eq!(work.cli(request.clone())["workers"], count);
        assert_eq!(fs::read(&output).unwrap(), bytes);
    }
}

#[test]
fn matroska_video_intervals_chapters_and_audio_reach_the_movie() {
    use disc_library::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
    let work = Work::new("matroska");
    let original = work.0.join("source.mp4");
    let source = work.0.join("source.mkv");
    let output = work.0.join("larger.mov");
    movie(&original, false);
    let tracks = mp4::read_tracks(&original).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let audio = tracks.iter().find(|t| t.codec == "mp4a").unwrap();
    let specs = [
        MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".into(),
            codec_private: video.avcc_record.clone(),
            language: *b"und",
            name: "Picture".into(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: 32,
                height: 16,
                default_duration_ns: 40_000_000,
                colour: Default::default(),
                bits_per_channel: 8,
            },
        },
        MkvTrackSpec {
            track_number: 2,
            codec_id: "A_AAC".into(),
            codec_private: audio.aac_config().to_vec(),
            language: *b"eng",
            name: "Sound".into(),
            default_track: true,
            kind: MkvTrackKind::Audio {
                sample_rate: 48000,
                channels: 1,
            },
        },
    ];
    let mut writer = MkvWriter::create(&source, "", &specs).unwrap();
    let mut file = File::open(&original).unwrap();
    let mut packets = Vec::new();
    for (i, t) in [0, 41, 74, 119, 160].into_iter().enumerate() {
        packets.push((t, 1, mp4::read_sample(&mut file, video, i).unwrap()));
    }
    for i in 0..audio.sizes.len() {
        packets.push((
            7 + i as u64 * 1024 / 48,
            2,
            mp4::read_sample(&mut file, audio, i).unwrap(),
        ));
    }
    packets.sort_by_key(|packet| packet.0);
    for (t, number, sample) in packets {
        writer.write_block(number, t, true, &sample).unwrap();
    }
    let chapters = [MarkerSpan {
        start_ms: 0,
        end_ms: 200,
        kind: MarkerKind::Chapter,
        label: "Opening".into(),
    }];
    writer.finish_with_chapters(Some(200), &chapters).unwrap();
    work.cli(json!({"source":source,"output":output,"width":47,"height":29,"workers":3}));
    let dest = mp4::read_tracks(&output).unwrap();
    let picture = dest.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(picture.timescale, 1_000_000_000);
    assert_eq!(
        picture.sample_durations,
        [41, 33, 45, 41, 40].map(|v| v * 1_000_000)
    );
    assert_eq!(mp4::read_chapters(&output).unwrap()[0].label, "Opening");
    let sound = dest.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!((sound.language, sound.start_delay_ms), (*b"eng", 7));
    assert_eq!(sound.sample_durations, audio.sample_durations);
    let mut larger = File::open(&output).unwrap();
    for i in 0..audio.sizes.len() {
        assert_eq!(
            mp4::read_sample(&mut file, audio, i).unwrap(),
            mp4::read_sample(&mut larger, sound, i).unwrap()
        );
    }
    let levels: Vec<_> = (0..5).map(|n| read(&output, n).rgba16[0]).collect();
    assert!(levels.windows(2).all(|p| p[0] < p[1]));
}

#[test]
fn accelerator_routes_report_measured_execution_and_fallback_with_equivalent_output() {
    let work = Work::new("accel");
    let source = work.0.join("pattern.png");
    let mut pixels = Vec::with_capacity(24 * 20 * 4);
    for y in 0..20u16 {
        for x in 0..24u16 {
            pixels.extend_from_slice(&[
                x * 2600 + y * 200,
                y * 3100 + x * 100,
                ((x * 5 + y * 3) % 13) * 5000,
                if x == 0 && y == 0 { 0 } else { 40000 + x * 800 },
            ]);
        }
    }
    fs::write(
        &source,
        disc_library::snapshot_png::encode_rgba16(24, 20, &pixels),
    )
    .unwrap();

    let cpu_out = work.0.join("cpu.png");
    let cpu_report = work.cli(json!({
        "source": source,
        "output": cpu_out,
        "width": 39,
        "height": 31,
        "workers": 2,
        "accelerator": "cpu",
    }));
    assert_eq!(cpu_report["accelerator"], "cpu");
    let cpu_exec = &cpu_report["execution"];
    assert_eq!(cpu_exec["requested"], "cpu");
    assert_eq!(cpu_exec["selected"], "cpu_scalar");
    assert_eq!(cpu_exec["device_class"], "cpu");
    assert_eq!(cpu_exec["precision"], "rgba16_f64");
    assert_eq!(cpu_exec["workers"], 2);
    assert_eq!(cpu_exec["transfer_bytes"], 0);
    assert!(cpu_exec["resident_bytes"].as_u64().unwrap() > 0);
    assert!(!cpu_exec["cpu_isa"].as_array().unwrap().is_empty());
    assert!(cpu_exec["fallback"].is_null());
    let cpu_bytes = fs::read(&cpu_out).unwrap();

    let simd_out = work.0.join("simd.png");
    let simd_report = work.cli(json!({
        "source": source,
        "output": simd_out,
        "width": 39,
        "height": 31,
        "workers": 2,
        "accelerator": "simd",
    }));
    assert_eq!(simd_report["accelerator"], "simd");
    let expected_simd = disc_os_ffi::simd_kernels::continuous_scale_vector_backend(true);
    assert_eq!(simd_report["execution"]["requested"], "simd");
    assert_eq!(simd_report["execution"]["selected"], expected_simd);
    assert_eq!(
        simd_report["execution"]["device_class"],
        if expected_simd == "cpu_scalar" {
            "cpu"
        } else {
            "cpu_vector"
        }
    );
    assert!(simd_report["execution"]["fallback"].is_null());
    assert_eq!(fs::read(&simd_out).unwrap(), cpu_bytes);

    for route in ["auto", "gpu", "npu"] {
        let out = work.0.join(format!("{route}.png"));
        let report = work.cli(json!({
            "source": source,
            "output": out,
            "width": 39,
            "height": 31,
            "workers": 2,
            "accelerator": route,
        }));
        assert_eq!(report["accelerator"], route);
        let exec = &report["execution"];
        assert_eq!(exec["requested"], route);
        assert!(exec["resident_bytes"].as_u64().unwrap() > 0);
        assert!(exec["elapsed_us"].is_u64());
        assert!(exec["discovered_accelerators"].is_array());
        assert!(exec["selected"]
            .as_str()
            .is_some_and(|value| !value.is_empty()));
        if exec["selected"] == expected_simd {
            assert_eq!(exec["selected"], expected_simd);
            if matches!(route, "gpu" | "npu") {
                assert_eq!(exec["fallback"]["from"], route);
                assert!(!exec["fallback"]["reason"].as_str().unwrap_or("").is_empty());
            }
            assert_eq!(fs::read(&out).unwrap(), cpu_bytes);
        } else {
            assert!(matches!(exec["device_class"].as_str(), Some("gpu" | "npu")));
            assert!(exec["fallback"].is_null());
        }
    }

    // Verify widget.disc-library.operations.dzv3 declares accelerator and valid digest.
    let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let mut doc: Value = serde_json::from_str(raw).expect("operations.dzv3 parses");
    let fields: Vec<&str> = doc["controls"]["continuous_scale_upscaling"]["fields"]
        .as_array()
        .expect("continuous_scale_upscaling fields")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        fields.contains(&"accelerator:choice:auto|gpu|npu|simd|cpu"),
        "operations.dzv3 missing accelerator field: {fields:?}"
    );
    let declared = doc["content_digest"].as_str().unwrap().to_owned();
    doc.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&doc).unwrap();
    use sha2::Digest as _;
    let computed = format!("sha256:{:x}", sha2::Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest mismatch"
    );
}
