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
    let result = work.cli(
        json!({"source":source, "output":out,"width":22, "overwrite":true,
        "workers":4, "detail_strength":0.8,"antialiasing":true}),
    );
    assert_eq!(result["workers"], 4);
    assert_eq!(result["detail_strength"], 0.8);
    assert_eq!(result["antialiasing"], true);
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
    writer.set_video_delay_ms(50).unwrap();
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
}

fn compare_movie(input: &Path, output: &Path, alpha: bool) {
    let src = mp4::read_tracks(input).unwrap();
    let dst = mp4::read_tracks(output).unwrap();
    assert_eq!(src.len(), 3);
    assert_eq!(dst.len(), 3);
    assert_eq!(
        mp4::read_chapters(input).unwrap(),
        mp4::read_chapters(output).unwrap()
    );
    let before = src.iter().find(|t| t.is_video()).unwrap();
    let after = dst.iter().find(|t| t.is_video()).unwrap();
    assert_eq!((after.width, after.height), (57, 23));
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
        "overwrite",
    ] {
        assert!(!schema["properties"][name].is_null(), "{name} absent");
    }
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
