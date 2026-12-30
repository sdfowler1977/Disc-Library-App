//! Playback checks use the shipped executable, loopback RPC and in-process
//! media codecs. The source fixtures are playable files created in Rust.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::media_pipeline::{
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer, PcmDepth},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    f64::consts::TAU,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

const OP: &str = "audio_tempo_stretch";
const FLAG: &str = "--audio-tempo-stretch";
const RATE: u32 = 24000;
static SEQUENCE: AtomicUsize = AtomicUsize::new(0);

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "tempo-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .env("DISC_LIBRARY_DATA", &self.0)
            .output()
            .unwrap()
    }
    fn ok(&self, args: &[&str]) -> Value {
        let result = self.run(args);
        assert!(
            result.status.success(),
            "{args:?} {} {}",
            String::from_utf8_lossy(&result.stderr),
            String::from_utf8_lossy(&result.stdout)
        );
        serde_json::from_slice(&result.stdout).unwrap()
    }
    fn apply(&self, request: Value) -> Value {
        self.ok(&[FLAG, &request.to_string()])
    }

    fn wave(&self) -> PathBuf {
        let path = self.file("source.wav");
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&(36 + RATE * 2).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
        bytes.extend_from_slice(&RATE.to_le_bytes());
        bytes.extend_from_slice(&(RATE * 2).to_le_bytes());
        bytes.extend_from_slice(b"\x02\0\x10\0data");
        bytes.extend_from_slice(&(RATE * 2).to_le_bytes());
        for n in 0..RATE {
            bytes.extend_from_slice(&((tone(n, 440.0) * 32767.0).round() as i16).to_le_bytes());
        }
        fs::write(&path, bytes).unwrap();
        path
    }
    fn movie(&self) -> PathBuf {
        let path = self.file("source.mov");
        let mut config = H264EncoderConfig::new(64, 48, 10, 0);
        config.rate_control = RateControlMode::Lossless;
        let mut encoder = RealH264Encoder::with_config(config);
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut writer = Mp4Writer::create(
            &path,
            64,
            48,
            10,
            &MediaTags::default(),
            &[MarkerSpan {
                start_ms: 400,
                end_ms: 800,
                kind: MarkerKind::Chapter,
                label: "Verse".into(),
            }],
        )
        .unwrap();
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_picture_rate(1000, 100).unwrap();
        writer.set_video_config(encoder.avcc_record());
        writer.set_color_info(1, 1, 1, true);
        for (lang, name, channels, freq) in [
            (*b"ita", "Commentary", 1, 330.0),
            (*b"eng", "Main", 6, 440.0),
        ] {
            let index = writer.add_audio(AudioTrackSpec::pcm(
                name,
                lang,
                RATE,
                channels,
                PcmDepth::Float32,
            ));
            writer.set_audio_default(index, index == 1);
            let pcm: Vec<_> = (0..RATE)
                .flat_map(|n| {
                    (0..channels).map(move |c| {
                        let value = tone(n, freq) as f32;
                        match c {
                            0 => value,
                            1 => -value,
                            4 => value / 2.0,
                            _ => 0.0,
                        }
                    })
                })
                .collect();
            writer.write_pcm_samples(index, &pcm).unwrap();
        }
        for n in 0..10 {
            let y: Vec<_> = (0..64 * 48)
                .map(|i| (16 + (i + n * 7) % 200) as u8)
                .collect();
            let (frame, _) = encoder
                .try_encode_yuv420p(&topology, &y, &[105; 768], &[140; 768], n * 100000, true)
                .unwrap();
            writer.write_video_sample(&frame.avcc_sample, true).unwrap();
        }
        writer
            .set_video_durations(&[80, 120, 80, 120, 80, 120, 80, 120, 80, 120])
            .unwrap();
        writer.finish().unwrap();
        path
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tone(n: u32, freq: f64) -> f64 {
    0.45 * (TAU * freq * f64::from(n) / f64::from(RATE)).sin()
}
fn wave_pcm(path: &Path) -> Vec<f32> {
    let data = fs::read(path).unwrap();
    assert_eq!(&data[..4], b"RIFF");
    assert_eq!(&data[8..16], b"WAVEfmt ");
    assert_eq!(&data[20..24], &[3, 0, 1, 0]);
    assert_eq!(&data[24..28], &RATE.to_le_bytes());
    assert_eq!(&data[36..40], b"data");
    assert_eq!(
        u32::from_le_bytes(data[40..44].try_into().unwrap()) as usize,
        data.len() - 44
    );
    data[44..]
        .chunks_exact(4)
        .map(|s| f32::from_le_bytes(s.try_into().unwrap()))
        .collect()
}
fn check_pitch(samples: &[f32], frequency: f64) {
    let mid = &samples[samples.len() / 8..samples.len() * 7 / 8];
    let crossings = mid.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
    let measured = crossings as f64 * f64::from(RATE) / mid.len() as f64;
    assert!(
        (measured - frequency).abs() < 3.0,
        "{measured} vs {frequency} Hz"
    );
    assert!(mid.iter().all(|n| n.is_finite()));
    assert!(mid.iter().map(|x| x * x).sum::<f32>() / mid.len() as f32 > 0.06);
}

#[test]
fn ordinary_mono_speed_pitch_settings_workers_and_formats() {
    let w = Work::new();
    let source = w.wave();
    let fast = w.file("fast.wav");
    let report = w.apply(json!({"source":source,"output":fast,"tempo":1.25}));
    assert_eq!(report["tracks"][0]["output_frames"], 19200);
    let pcm = wave_pcm(&fast);
    assert_eq!(pcm.len(), 19200);
    check_pitch(&pcm, 440.0);
    if std::thread::available_parallelism().unwrap().get() > 1 {
        assert!(report["workers_used"].as_u64().unwrap() > 1);
    }
    w.ok(&[
        "--settings-set",
        r#"audio_tempo_stretch={"tempo":0.8,"preserve_pitch":false}"#,
    ]);
    w.ok(&["--settings-set", "audio_tempo_stretch.workers=3"]);
    let slow = w.file("slow.wav");
    let report = w.apply(json!({"source":source,"output":slow,"resource_mode":"yolo"}));
    assert_eq!(report["workers"], 3);
    assert_eq!(report["workers_used"], 3);
    assert_eq!(report["resource_mode"], "yolo");
    let pcm = wave_pcm(&slow);
    assert_eq!(pcm.len(), 30000);
    check_pitch(&pcm, 352.0);
    let flac = w.file("audio.flac");
    let report = w.apply(json!({"source":source,"output":flac,"tempo":1.25,"preserve_pitch":true,
        "workers":1,"window_ms":38.0,"transient_ms":5.0,"search_ms":11.0,"transient_threshold":6.0}));
    assert_eq!(report["workers"], 1);
    let pcm = disc_library::audio_codecs::flac::decode_flac(&fs::read(flac).unwrap()).unwrap();
    assert_eq!(pcm.frames(), 19200);
    check_pitch(&pcm.samples, 440.0);
    assert!(!w
        .run(&["--settings-set", "audio_tempo_stretch.tempo=0"])
        .status
        .success());
    assert!(!w
        .run(&[
            "--settings-set",
            r#"audio_tempo_stretch={"overwrite":true}"#
        ])
        .status
        .success());
}

#[test]
fn movie_soundtracks_keep_order_layout_default_language_picture_and_clocks() {
    let w = Work::new();
    let source = w.movie();
    let tracks = mp4::read_tracks(&source).unwrap();
    let original = tracks.iter().find(|t| t.is_video()).unwrap();
    let mut original_file = fs::File::open(&source).unwrap();
    for (file, matched) in [
        ("matched.mov", true),
        ("fixed.mov", false),
        ("matched.mp4", true),
    ] {
        let output = w.file(file);
        let report = w.apply(
            json!({"source":source,"output":output,"match_video":matched,"tempo":0.8,"workers":3}),
        );
        assert_eq!(report["audio_tracks"], 2);
        let streams = mp4::read_tracks(&output).unwrap();
        let video = streams.iter().find(|t| t.is_video()).unwrap();
        assert_eq!((video.width, video.height), (64, 48));
        assert_eq!(video.color_nclx, original.color_nclx);
        assert_eq!(video.timescale, if matched { 800 } else { 1000 });
        assert_eq!(video.sample_durations, original.sample_durations);
        assert_eq!(
            mp4::read_chapters(&output).unwrap()[0].start_ms,
            if matched { 500 } else { 400 }
        );
        let mut file = fs::File::open(&output).unwrap();
        let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
        for i in 0..10 {
            let packet = mp4::read_sample(&mut file, video, i).unwrap();
            assert_eq!(
                packet,
                mp4::read_sample(&mut original_file, original, i).unwrap()
            );
            decoder.decode_avcc_sample(&packet).unwrap();
        }
        let audio: Vec<_> = streams.iter().filter(|s| s.is_audio()).collect();
        assert_eq!(audio.len(), 2);
        for (i, t) in audio.iter().enumerate() {
            assert_eq!(t.sample_rate, RATE);
            assert_eq!(t.duration_ticks, 30000);
            assert_eq!(t.channels, if i == 0 { 1 } else { 6 });
            assert_eq!(t.language, if i == 0 { *b"ita" } else { *b"eng" });
            assert_eq!(t.enabled, i == 1);
            assert_eq!(t.name, if i == 0 { "Commentary" } else { "Main" });
            let pcm = if t.codec == "alac" {
                let packets = (0..t.sizes.len())
                    .map(|idx| mp4::read_sample(&mut file, t, idx).unwrap())
                    .collect::<Vec<_>>();
                disc_library::audio_codecs::alac::decode_alac_packets(&t.alac_cookie, &packets)
                    .unwrap()
                    .samples
            } else {
                t.read_pcm_samples(&mut file).unwrap()
            };
            assert_eq!(pcm.len(), 30000 * t.channels as usize);
            let ch: Vec<_> = pcm.iter().copied().step_by(t.channels as usize).collect();
            check_pitch(&ch, if i == 0 { 330.0 } else { 440.0 });
            if i == 1 {
                for frame in pcm.chunks_exact(6) {
                    assert!((frame[0] + frame[1]).abs() < 1e-5);
                    assert_eq!(frame[2], 0.0);
                    assert!((frame[0] / 2.0 - frame[4]).abs() < 1e-5);
                }
            }
        }
    }
}

#[test]
fn invalid_inputs_and_failed_overwrite_keep_existing_files_unchanged() {
    let w = Work::new();
    let source = w.wave();
    let output = w.file("previous.wav");
    let bytes = fs::read(&source).unwrap();
    fs::write(&output, &bytes).unwrap();
    let bad = w.file("broken.wav");
    fs::write(&bad, b"RIFF\x40\0\0\0WAVEfmt ").unwrap();
    for request in [
        json!({"source":bad,"output":output,"overwrite":true}),
        json!({"source":source,"output":source,"overwrite":true}),
        json!({"source":source,"output":output,"tempo":1.5}),
        json!({"source":source,"output":output,"tempo":-1,"overwrite":true}),
        json!({"source":source,"output":output,"workers":0.5,"overwrite":true}),
        json!({"source":source,"output":output,"typo":2,"overwrite":true}),
        json!({"source":source,"output":output,"resource_mode":"unlimited","overwrite":true}),
        json!({"source":source,"output":output,"bitrate_kbps":128,"overwrite":true}),
    ] {
        assert!(
            !w.run(&[FLAG, &request.to_string()]).status.success(),
            "{request}"
        );
        assert_eq!(fs::read(&output).unwrap(), bytes);
        assert_eq!(fs::read(&source).unwrap(), bytes);
    }
    // A failure after processing, when the destination cannot represent all tracks.
    let movie = w.movie();
    let request = json!({"source":movie,"output":output,"tempo":1.2,"overwrite":true});
    assert!(!w.run(&[FLAG, &request.to_string()]).status.success());
    assert_eq!(fs::read(&output).unwrap(), bytes);
    assert!(!fs::read_dir(&w.0).unwrap().any(|e| e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".tempo-")));
    w.apply(json!({"source":source,"output":output,"tempo":1.5,"overwrite":true}));
    assert_eq!(wave_pcm(&output).len(), 16000);
}

#[test]
fn served_rpc_schema_success_missing_source_and_same_server_recovery() {
    let w = Work::new();
    let source = w.wave();
    let output = w.file("served.wav");
    movie_rpc::enable_mcp_settings(&w.0);
    let (_server, port, key) = movie_rpc::start_serve(&w.0);
    let tools = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == OP)
        .unwrap();
    let properties = &tool["inputSchema"]["properties"];
    for name in [
        "tempo",
        "preserve_pitch",
        "preserve_transients",
        "match_video",
        "workers",
        "resource_mode",
        "window_ms",
        "search_ms",
        "transient_ms",
        "transient_threshold",
        "sinc_lobes",
        "bitrate_kbps",
        "overwrite",
    ] {
        assert!(!properties[name].is_null(), "{name}");
    }
    assert!(properties["workers"].get("maximum").is_none());
    let report = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"source":source,"output":output,"tempo":1.5,
        "workers":2,"preserve_transients":false}),
    );
    assert_eq!(report["workers_used"], 2);
    let samples = wave_pcm(&output);
    assert_eq!(samples.len(), 16000);
    check_pitch(&samples, 440.0);
    let failed = movie_rpc::rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name":OP,
        "arguments":{"source":w.file("missing.wav"),"output":output,"overwrite":true}}),
    );
    assert_eq!(failed["isError"], true, "{failed}");
    assert!(failed.to_string().contains("missing.wav"));
    assert_eq!(wave_pcm(&output), samples);
    let after = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    assert_eq!(
        tools["tools"].as_array().unwrap().len(),
        after["tools"].as_array().unwrap().len()
    );
    let recovered = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"input":{"source":source,"output":output,
        "tempo":0.75,"overwrite":true,"resource_mode":"yolo"}}),
    );
    assert_eq!(
        recovered["workers"],
        std::thread::available_parallelism().unwrap().get()
    );
    assert_eq!(wave_pcm(&output).len(), 32000);
}
