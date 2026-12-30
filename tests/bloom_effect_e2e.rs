//! Exercise the shipped command and the loopback service on files which are
//! subsequently opened, demuxed and decoded by the library's media readers.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::media_pipeline::{
    aac::AacEncoder,
    aac_lc,
    hevc::{self, HevcPrecisionIntraEncoder},
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Track, Mp4Writer, SubtitleTrackSpec},
};
use disc_library::radiance_hdr;
use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

struct Scratch(PathBuf);
impl Scratch {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::current_dir()
            .unwrap()
            .join("bloat/tmp")
            .join(format!("bloom-{label}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .current_dir(&self.0)
            .env("DISC_LIBRARY_DATA", &self.0)
            .args(args)
            .output()
            .unwrap()
    }

    fn cli(&self, request: Value) -> Value {
        success(self.run(&["--bloom-effect", &request.to_string()]))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn success(output: Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn still(path: &Path) {
    let mut bytes = b"P6\n32 18\n65535\n".to_vec();
    for j in 0..32 * 18 {
        let rgb: [u16; 3] = if j == 9 * 32 + 16 {
            [65000, 58000, 55001]
        } else {
            [1151, 1149, 1150]
        };
        for x in rgb {
            bytes.extend(x.to_be_bytes());
        }
    }
    fs::write(path, bytes).unwrap();
}

#[test]
fn photos_retain_sixteen_bits_and_runtime_settings_are_overridable() {
    let dir = Scratch::new("settings");
    let src = dir.file("photo.ppm");
    let dst = dir.file("result.ppm");
    still(&src);
    let saved=dir.run(&["--settings-set",r##"bloom_effect={"threshold":0.4,"softness":0.1,"radius":5.5,"intensity":1.75,"tint":"#ff0000","blend":0.8,"workers":1}"##]);
    assert!(
        saved.status.success(),
        "{}",
        String::from_utf8_lossy(&saved.stderr)
    );
    let settings = fs::read(dir.file("studio.json")).unwrap();
    for bad in [
        json!({"output":dst}),
        json!({"tint":"#zxy"}),
        json!({"blend":1.01}),
        json!({"workers":2.5}),
        json!({"radius":-1}),
        json!({"softnes":0.5}),
    ] {
        let run = dir.run(&["--settings-set", &format!("bloom_effect={bad}")]);
        assert!(!run.status.success(), "{bad}");
        assert_eq!(fs::read(dir.file("studio.json")).unwrap(), settings);
    }
    let result = dir.cli(json!({"source":src,"output":dst,"workers":4}));
    assert_eq!(result["bit_depth"], 16);
    let report = &result["bloom_effect"];
    assert_eq!(report["workers"], 4);
    assert_eq!(report["highlight_pixels"], 1);
    assert_eq!(report["radius"], 5.5);
    let bytes = fs::read(&dst).unwrap();
    let rgb = bytes.strip_prefix(b"P6\n32 18\n65535\n").unwrap();
    let offset = 6 * (9 * 32 + 17);
    let (_, halo) = rgb.split_at(offset);
    assert!(u16::from_be_bytes([halo[0], halo[1]]) > 1151);
    assert_eq!(u16::from_be_bytes([halo[2], halo[3]]), 1149);
    assert_eq!(u16::from_be_bytes([halo[4], halo[5]]), 1150);
    let disable = dir.file("original.ppm");
    dir.cli(json!({"source":src,"output":disable,"blend":0}));
    assert_eq!(fs::read(disable).unwrap(), fs::read(src).unwrap());
}

#[test]
fn yolo_and_standard_keep_explicit_counts_and_failures_are_local() {
    let dir = Scratch::new("workers");
    let src = dir.file("light.ppm");
    still(&src);
    let automatic = disc_library::memory_budget::host_cpu_cores();
    let mut previous = None;
    for mode in ["standard", "performance", "yolo"] {
        for workers in [None, Some(automatic + 2)] {
            let output = dir.file(&format!("{mode}-{workers:?}.ppm"));
            let mut args = json!({"source":src,"output":output,"radius":1.75});
            if let Some(n) = workers {
                args["workers"] = json!(n);
            }
            let value = success(dir.run(&[
                "--memory-budget-mode",
                mode,
                "--bloom-effect",
                &args.to_string(),
            ]));
            assert_eq!(
                value["bloom_effect"]["workers"],
                workers.unwrap_or(automatic)
            );
            let bytes = fs::read(output).unwrap();
            if let Some(old) = previous.replace(bytes.clone()) {
                assert_eq!(old, bytes);
            }
        }
    }
    let target = dir.file("result.png");
    for (name, value) in [
        ("threshold", json!(-1.0)),
        ("radius", json!("5")),
        ("workers", json!(-1)),
        ("softness", json!(-0.25)),
        ("intensity", json!(-1)),
        ("blend", json!(2)),
        ("tint", json!("ééé")),
        ("extra", json!(true)),
    ] {
        let mut input = json!({"source":src,"output":target});
        input[name] = value;
        let run = dir.run(&["--bloom-effect", &input.to_string()]);
        assert!(!run.status.success() && !target.exists(), "{input}");
        assert_ne!(run.status.code(), Some(101));
    }
    fs::write(&target, b"keep this file").unwrap();
    for source in [&src, &dir.file("missing.ppm")] {
        let run = dir.run(&[
            "--bloom-effect",
            &json!({"source":source,"output":target}).to_string(),
        ]);
        assert!(!run.status.success());
        assert_eq!(fs::read(&target).unwrap(), b"keep this file");
    }
    let missing = dir.run(&[
        "--bloom-effect",
        &json!({"source":dir.file("missing.ppm"),"output":dir.file("absent.png")}).to_string(),
    ]);
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("missing.ppm"));
    assert!(!dir.file("absent.png").exists());
}

#[test]
fn radiance_values_above_white_and_scanline_order_survive() {
    let dir = Scratch::new("radiance");
    let src = dir.file("scene.hdr");
    let dst = dir.file("diffusion.hdr");
    let mut rgb = vec![[0.0; 3]; 17 * 9];
    rgb[17 + 8] = [12.0, 6.0, 3.0];
    let primaries = radiance_hdr::primaries_for_name("bt2020");
    let data = radiance_hdr::try_encode_frame(&rgb, 17, 9, true, 1.5, false, primaries).unwrap();
    fs::write(&src, data.as_bytes()).unwrap();
    let response = dir.cli(
        json!({"source":src,"output":dst,"threshold":2.0,"softness":0.5,
        "radius":3.0,"intensity":2.0,"blend":0.75,"workers":2}),
    );
    assert_eq!(response["bloom_effect"]["highlight_pixels"], 1);
    let decoded = radiance_hdr::decode(&fs::read(&dst).unwrap()).unwrap();
    assert_eq!(
        (
            decoded.width,
            decoded.height,
            decoded.top_down,
            decoded.exposure
        ),
        (17, 9, false, 1.5)
    );
    assert_eq!(decoded.primaries, primaries);
    assert!(decoded.pixels[17 * 7 + 8][0] > 12.0);
    assert!(decoded.pixels[17 * 7 + 7][0] > 0.0);
    assert!(decoded.pixels[17 * 7 + 7][0] > decoded.pixels[17 + 7][0]);
}

fn packets(path: &Path, track: &Mp4Track) -> Vec<Vec<u8>> {
    let mut file = File::open(path).unwrap();
    (0..track.sizes.len())
        .map(|i| mp4::read_sample(&mut file, track, i).unwrap())
        .collect()
}

fn movie(path: &Path, captions: bool) {
    movie_with_sound(path, captions, 48000, 0);
}

fn movie_with_sound(path: &Path, captions: bool, sample_rate: u32, delay_ms: u64) {
    let color = ColorMetadata {
        primaries: 9,
        transfer_characteristics: 16,
        matrix_coefficients: 9,
        full_range: false,
    };
    let chroma = ChromaSubsampling::Yuv420;
    let encoder = HevcPrecisionIntraEncoder::new(48, 32, (30000, 1001), 10, chroma, color).unwrap();
    let mut writer = Mp4Writer::create(path, 48, 32, 30, &Default::default(), &[]).unwrap();
    writer.set_picture_rate(30000, 1001).unwrap();
    writer.set_video_codec(*b"hvc1", *b"hvcC", encoder.hvcc());
    writer.set_color_info(9, 16, 9, false);
    writer.set_hdr_boxes(vec![(*b"clli", vec![3, 232, 1, 144])]);
    let sound = AacEncoder::new(sample_rate, 2, 128);
    let id = writer.add_audio(AudioTrackSpec::aac(
        "Sound",
        *b"eng",
        sample_rate,
        2,
        sound.audio_specific_config(),
    ));
    writer.set_audio_lead_ms(id, delay_ms);
    let text = captions.then(|| {
        writer.add_text_subtitle(SubtitleTrackSpec {
            name: "English".into(),
            language_iso639_2: *b"eng",
            width: 48,
            height: 32,
            palette_yuv: [0; 64],
            enabled: true,
        })
    });
    for x in [10, 20, 30, 40] {
        let mut y = vec![128; 48 * 32];
        for row in 14..19 {
            y[row * 48 + x - 2..row * 48 + x + 3].fill(793);
        }
        let frame = YuvPicture::new(
            48,
            32,
            10,
            chroma,
            color,
            y,
            vec![512; 24 * 16],
            vec![512; 24 * 16],
            None,
        )
        .unwrap();
        writer
            .write_video_sample(&encoder.encode_idr_hvcc(&frame).unwrap(), true)
            .unwrap();
    }
    writer
        .set_video_durations(&[1001, 1500, 502, 1001])
        .unwrap();
    let pcm: Vec<i16> = (0..7 * 1024)
        .flat_map(|i| {
            let v = (((i * 113) % 16384) as i16) - 8192;
            [v, -v]
        })
        .collect();
    for frame in sound.encode_pcm(&pcm, 0) {
        writer
            .write_audio_sample_with_duration(id, &frame.data, frame.samples_per_channel)
            .unwrap();
    }
    if let Some(text) = text {
        writer
            .write_subtitle_sample(text, 0, 120, b"\x00\x05Light")
            .unwrap();
    }
    writer.finish().unwrap();
}

fn check_movie(src: &Path, dst: &Path) {
    let original = mp4::read_tracks(src).unwrap();
    let result = mp4::read_tracks(dst).unwrap();
    assert_eq!(original.len(), result.len());
    for (a, b) in original.iter().zip(&result) {
        assert_eq!(b.handler, a.handler);
        assert_eq!(b.timescale, a.timescale);
        assert_eq!(b.sample_durations, a.sample_durations);
        assert_eq!(b.media_start, a.media_start);
        assert_eq!(b.start_delay_ticks, a.start_delay_ticks);
        if b.is_video() {
            assert_eq!((b.width, b.height), (48, 32));
            assert_eq!(b.color_nclx, Some((9, 16, 9, false)));
            assert!(b
                .hdr_boxes
                .iter()
                .any(|(k, v)| k == b"clli" && v == &[3, 232, 1, 144]));
            let (w, h, pictures) =
                hevc::decode_hvcc_precision(&b.avcc_record, &packets(dst, b)).unwrap();
            assert_eq!((w, h, pictures.len()), (48, 32, 4));
            for (frame, x) in pictures.iter().zip([10, 20, 30, 40]) {
                assert_eq!(frame.bit_depth, 10);
                assert!(frame.y[16 * 48 + x + 4] > 128, "no halo at {x}");
                assert!(frame.y[16 * 48 + x] >= 793);
            }
        } else {
            assert_eq!(a.language, b.language);
            let data = packets(dst, b);
            assert_eq!(data, packets(src, a));
            if b.is_audio() {
                assert_eq!(b.sample_durations, vec![1024; 7]);
                let pcm =
                    aac_lc::decode_audio_with_rate(&data, usize::from(b.channels), b.sample_rate)
                        .unwrap();
                assert!(pcm.iter().any(|v| v.abs() > 0.001));
            }
        }
    }
}

#[test]
fn pq_movie_reopens_with_variable_timing_captions_and_original_sound() {
    let dir = Scratch::new("movie");
    let src = dir.file("source.mp4");
    let dst = dir.file("light.mov");
    movie(&src, true);
    let reply =
        dir.cli(json!({"source":src,"output":dst,"workers":3,"threshold":1.0,"radius":4.0}));
    assert_eq!(reply["bit_depth"], 10);
    assert_eq!(reply["audio_preserved"], true);
    assert_eq!(reply["hdr"], true);
    check_movie(&src, &dst);
}

#[test]
fn damaged_later_picture_cannot_publish_a_short_movie() {
    let dir = Scratch::new("damaged");
    let source = dir.file("damaged.mp4");
    movie(&source, false);
    let tracks = mp4::read_tracks(&source).unwrap();
    let video = tracks.iter().find(|t| t.handler == *b"vide").unwrap();
    let mut bytes = fs::read(&source).unwrap();
    let offset = video.offsets[2] as usize;
    bytes[offset..offset + video.sizes[2] as usize].fill(0);
    fs::write(&source, &bytes).unwrap();
    let output = dir.file("partial.mov");
    let request = json!({"source":source,"output":output,"workers":2});
    let result = dir.run(&["--bloom-effect", &request.to_string()]);
    assert!(!result.status.success(), "{result:?}");
    assert!(!output.exists());
    assert_eq!(fs::read(source).unwrap(), bytes);
    assert!(fs::read_dir(&dir.0).unwrap().all(|f| f
        .unwrap()
        .path()
        .extension()
        .is_none_or(|ext| ext != "part")));
}

#[test]
fn movie_alpha_and_every_untinted_sixteen_bit_code_survive() {
    let dir = Scratch::new("alpha");
    let src = dir.file("source.mov");
    let dst = dir.file("light.mov");
    let mut writer = Mp4Writer::create(&src, 32, 16, 25, &Default::default(), &[]).unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    writer.set_video_sample_depth(64);
    writer.set_color_info(9, 18, 0, true);
    let mut original = Vec::new();
    for frame in 0..3 {
        let mut data = Vec::new();
        for i in 0..512u16 {
            let v = if i == 250 + frame { 57003 } else { 913 };
            for channel in [i * 123, v, 1177 + i, 2451 - i] {
                data.extend(channel.to_be_bytes());
            }
        }
        writer.write_video_sample(&data, true).unwrap();
        original.push(data);
    }
    writer.finish().unwrap();
    let response=dir.cli(json!({"source":src,"output":dst,"workers":2,"threshold":0.5,"radius":2.0,"tint":"#ff0000"}));
    assert_eq!(response["alpha"], true);
    let track = mp4::read_tracks(&dst).unwrap().remove(0);
    assert_eq!(track.codec, "b64a");
    assert_eq!(track.color_nclx, Some((9, 18, 0, true)));
    let frames = packets(&dst, &track);
    assert_eq!(frames.len(), 3);
    for (start, end) in original.iter().zip(&frames) {
        assert_ne!(start, end);
        for (a, b) in start.chunks_exact(8).zip(end.chunks_exact(8)) {
            assert_eq!(&a[..2], &b[..2]);
            assert_eq!(&a[4..], &b[4..]);
            if a[..2] == [0, 0] {
                assert_eq!(a, b);
            }
        }
    }
}

#[test]
fn served_rpc_failure_is_scoped_and_the_next_video_and_photo_complete() {
    use movie_rpc::*;
    let dir = Scratch::new("rpc");
    let src = dir.file("scene.mp4");
    let dst = dir.file("bloom.mp4");
    movie(&src, false);
    enable_mcp_settings(&dir.0);
    let (_server, port, key) = start_serve(&dir.0);
    let list = rpc_call(port, &key, "tools/list", json!({}));
    let tool = list["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "bloom_effect")
        .unwrap();
    for field in [
        "source",
        "output",
        "threshold",
        "softness",
        "radius",
        "intensity",
        "tint",
        "blend",
        "workers",
    ] {
        assert!(
            tool["inputSchema"]["properties"].get(field).is_some(),
            "{field}"
        );
    }
    let bad = rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name":"bloom_effect",
        "arguments":{"source":dir.file("absent.mov"),"output":dst}}),
    );
    assert_eq!(bad["isError"], true, "{bad}");
    assert!(bad.to_string().contains("absent.mov"));
    assert!(!dst.exists());
    assert!(
        !tool_call(port, &key, "settings_get", json!({"key":"capture.mode"}))["value"].is_null()
    );
    let done = tool_call(
        port,
        &key,
        "bloom_effect",
        json!({"input":{"source":src,"output":dst,
        "threshold":1.0,"radius":4.0,"workers":2}}),
    );
    assert_eq!(done["frames"], 4);
    check_movie(&src, &dst);
    let photo = dir.file("light.ppm");
    still(&photo);
    let mut request = json!({"source":photo,"output":dir.file("cli.png"),"threshold":0.5,"softness":0.3,
        "radius":2.5,"intensity":1.5,"tint":"#ff9933","blend":0.8,"workers":3});
    let direct = dir.cli(request.clone());
    request["output"] = json!(dir.file("served.png"));
    let served = tool_call(port, &key, "bloom_effect", request);
    assert_eq!(direct["bloom_effect"], served["bloom_effect"]);
    assert_eq!(
        fs::read(dir.file("cli.png")).unwrap(),
        fs::read(dir.file("served.png")).unwrap()
    );
}

#[test]
fn served_cancellation_during_bloom_discards_the_stage_and_allows_retry() {
    use movie_rpc::*;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::{Duration, Instant};

    let dir = Scratch::new("cancel");
    let source = dir.file("light.ppm");
    let mut pixels = b"P6\n1024 768\n255\n".to_vec();
    pixels.resize(pixels.len() + 1024 * 768 * 3, 240);
    fs::write(&source, pixels).unwrap();
    let exports = dir.file("exports");
    fs::create_dir(&exports).unwrap();
    let output = exports.join("result.png");
    enable_mcp_settings(&dir.0);
    let (_server, port, key) = start_serve(&dir.0);
    let args = json!({"source":source,"output":output,"workers":1});
    let empty = || fs::read_dir(&exports).unwrap().next().is_none();
    std::thread::scope(|scope| {
        let render = scope.spawn(|| {
            rpc_call(
                port,
                &key,
                "tools/call",
                json!({"name":"bloom_effect","arguments":args}),
            )
        });
        // Wait until the writer is open so this exercises in-flight cancellation.
        let start = Instant::now();
        while empty() && !render.is_finished() && start.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            !empty() && !output.exists(),
            "expected an in-progress export"
        );
        let body = json!({"jsonrpc":"2.0","method":"notifications/cancelled",
            "params":{"requestId":1}})
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        write!(stream, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut reply = String::new();
        stream.read_to_string(&mut reply).unwrap();
        assert!(reply.lines().next().unwrap().contains(" 202 "), "{reply}");
        let result = render.join().unwrap();
        assert_eq!(result["isError"], true, "{result}");
        assert!(result.to_string().contains("cancelled"), "{result}");
    });
    assert!(empty());
    still(&source);
    assert_eq!(tool_call(port, &key, "bloom_effect", args)["frames"], 1);
    assert!(fs::read(output).unwrap().starts_with(b"\x89PNG\r\n\x1a\n"));
}

#[test]
fn daylight_avc_movie_reopens_with_the_same_cadence_and_a_moving_halo() {
    use disc_library::media_pipeline::{
        compute::ComputeTopology, h264::RealH264Encoder, types::MemoryPolicy,
    };
    let dir = Scratch::new("avc");
    let src = dir.file("day.mp4");
    let dst = dir.file("bloom.mp4");
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::new(64, 48, 24, 1200);
    let mut writer = Mp4Writer::create(&src, 64, 48, 24, &Default::default(), &[]).unwrap();
    writer.set_video_config(encoder.avcc_record());
    writer.set_picture_rate(24000, 1001).unwrap();
    let chroma = vec![128; 32 * 24];
    for (index, x) in [8, 24, 40].into_iter().enumerate() {
        let mut y = vec![39; 64 * 48];
        for row in 16..32 {
            y[row * 64 + x..row * 64 + x + 8].fill(228);
        }
        let mut frames =
            encoder.encode_picture(&topology, &y, &chroma, &chroma, index as u64 * 41708, true);
        frames.extend(encoder.flush_pictures(&topology));
        for (sample, _) in frames {
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .unwrap();
        }
    }
    writer.finish().unwrap();
    let result=dir.cli(json!({"source":src,"output":dst,"threshold":0.45,"softness":0.2,"radius":6.0,"intensity":1.2}));
    assert_eq!(result["frames"], 3);
    let original = mp4::read_tracks(&src).unwrap().remove(0);
    let processed = mp4::read_tracks(&dst).unwrap().remove(0);
    assert_eq!(processed.sample_durations, original.sample_durations);
    assert_eq!(processed.timescale, original.timescale);
    let (w, h, frames) =
        hevc::decode_hvcc_precision(&processed.avcc_record, &packets(&dst, &processed)).unwrap();
    assert_eq!((w, h, frames.len()), (64, 48, 3));
    for (frame, x) in frames.iter().zip([8, 24, 40]) {
        assert!(frame.y[24 * 64 + x + 9] > 50);
        assert!(frame.y[24 * 64 + x + 3] >= 220);
    }
}

#[test]
fn matroska_video_and_audio_can_be_read_back_for_another_export() {
    let dir = Scratch::new("matroska");
    let src = dir.file("source.mp4");
    let mkv = dir.file("highlight.mkv");
    let dst = dir.file("roundtrip.mov");
    movie(&src, false);
    dir.cli(json!({"source":src,"output":mkv,"workers":2}));
    let info = dir.cli(json!({"source":mkv,"output":dst,"workers":2,"blend":0.0}));
    assert_eq!(info["frames"], 4);
    assert_eq!(info["audio_preserved"], true);
    let target = mp4::read_tracks(&dst).unwrap();
    let original = mp4::read_tracks(&src).unwrap();
    let track = target.iter().find(|t| t.is_video()).unwrap();
    let (w, h, pictures) =
        hevc::decode_hvcc_precision(&track.avcc_record, &packets(&dst, track)).unwrap();
    assert_eq!(
        (w, h, pictures.len(), pictures[0].bit_depth),
        (48, 32, 4, 10)
    );
    assert_eq!(track.color_nclx, Some((9, 16, 9, false)));
    let audio = target.iter().find(|t| t.is_audio()).unwrap();
    let input = original.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(audio.sample_durations, vec![1024; 7]);
    assert_eq!(audio.sample_durations, input.sample_durations);
    let before = original.iter().find(|t| t.is_video()).unwrap();
    for (a, b) in before.sample_durations.iter().zip(&track.sample_durations) {
        let first = f64::from(*a) / f64::from(before.timescale);
        let second = f64::from(*b) / f64::from(track.timescale);
        assert!(
            (first - second).abs() <= 1e-9,
            "interval {first} became {second}"
        );
    }
    assert_eq!(packets(&dst, audio), packets(&src, input));
}

#[test]
fn delayed_aac_keeps_its_clock_and_interleaves_in_playback_order() {
    use disc_library::media_pipeline::mkv::read_mkv_media;
    let dir = Scratch::new("audio-start");
    let src = dir.file("source.mp4");
    let mkv = dir.file("bloom.mkv");
    let dst = dir.file("return.mov");
    movie_with_sound(&src, false, 12000, 25);
    dir.cli(json!({"source":src,"output":mkv,"workers":2}));
    let timeline = read_mkv_media(&mkv).unwrap();
    assert_eq!(timeline.blocks.len(), 11);
    assert!(timeline
        .blocks
        .windows(2)
        .all(|w| w[0].pts_ms <= w[1].pts_ms));
    assert_eq!(timeline.blocks[1].track_number, 2);
    assert_eq!(timeline.tracks[1].sample_rate, 12000);
    dir.cli(json!({"source":mkv,"output":dst,"workers":2}));
    let source = mp4::read_tracks(&src).unwrap();
    let target = mp4::read_tracks(&dst).unwrap();
    let input = source.iter().find(|t| t.is_audio()).unwrap();
    let audio = target.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(input.start_delay_ms, 25);
    assert_eq!(audio.start_delay_ms, input.start_delay_ms);
    assert_eq!(audio.sample_rate, input.sample_rate);
    assert_eq!(packets(&dst, audio), packets(&src, input));
}

#[test]
fn matroska_pcm_includes_the_final_short_block_and_original_sample_words() {
    use disc_library::media_pipeline::{mkv::read_mkv_media, mp4::PcmDepth};
    let dir = Scratch::new("pcm");
    let src = dir.file("audio.mov");
    let dst = dir.file("light.mkv");
    let mut writer = Mp4Writer::create(&src, 32, 16, 25, &Default::default(), &[]).unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    writer.set_video_sample_depth(64);
    let id = writer.add_audio(AudioTrackSpec::pcm(
        "Sound",
        *b"eng",
        44100,
        2,
        PcmDepth::Bits16,
    ));
    let mut frame = [0u8; 32 * 16 * 8];
    for pixel in frame.chunks_exact_mut(8) {
        pixel[..2].fill(255);
    }
    frame[8..16].fill(255);
    for _ in 0..3 {
        writer.write_video_sample(&frame, true).unwrap();
    }
    let samples: Vec<f32> = (0..2 * 5021)
        .map(|n| ((n % 1000) as f32 - 500.0) / 512.0)
        .collect();
    writer.write_pcm_samples(id, &samples).unwrap();
    writer.finish().unwrap();
    let source = mp4::read_tracks(&src).unwrap();
    let sound = source.iter().find(|t| t.is_audio()).unwrap();
    let original = packets(&src, sound).concat();
    dir.cli(json!({"source":src,"output":dst,"workers":2}));
    let media = read_mkv_media(&dst).unwrap();
    assert_eq!(media.tracks[1].channels, 2);
    assert_eq!(media.tracks[1].sample_rate, 44100);
    assert!(media.blocks.windows(2).all(|w| w[0].pts_ms <= w[1].pts_ms));
    let pcm: Vec<u8> = media
        .blocks
        .into_iter()
        .filter(|p| p.track_number == 2)
        .flat_map(|p| p.data)
        .collect();
    assert_eq!(pcm.len(), original.len());
    assert!(pcm == original);
}
