//! Real files and loopback requests through the shipped product. All fixture
//! generation, decoding and measurements use in-process Rust.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::audio_codecs::{alac, flac, PcmTrack};
use disc_library::media_pipeline::{
    aac::AacEncoder,
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, RealH264Encoder},
    mkv,
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer, PcmDepth},
    types::{MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    io::{Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

const RATE: u32 = 48000;
struct Work(PathBuf);

impl Work {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp");
        fs::create_dir_all(&base).unwrap();
        let work = base.join(format!(
            "declipping-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&work).unwrap();
        fs::create_dir(work.join("data")).unwrap();
        Self(work)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn cli(&self, args: &[&str]) -> Result<Value, String> {
        let r = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", self.path("data"))
            .args(args)
            .output()
            .unwrap();
        if r.status.success() {
            Ok(serde_json::from_slice(&r.stdout)
                .unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&r.stdout))))
        } else {
            Err(format!(
                "{}{}",
                String::from_utf8_lossy(&r.stdout),
                String::from_utf8_lossy(&r.stderr)
            ))
        }
    }
    fn run(&self, input: Value) -> Result<Value, String> {
        self.cli(&["--audio-declipping", &input.to_string()])
    }
    fn staged(&self) -> bool {
        fs::read_dir(&self.0)
            .unwrap()
            .flatten()
            .any(|p| p.file_name().to_string_lossy().starts_with(".declipping-"))
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tone(i: usize) -> f64 {
    1.23 * (std::f64::consts::TAU * i as f64 / 48.).sin()
}

fn pcm(frames: usize) -> Vec<f32> {
    (0..frames).map(|i| tone(i).clamp(-1., 1.) as f32).collect()
}

// Include an extra RIFF chunk and a speaker mask to detect header replacement.
fn wave(path: &Path, channels: u16, frames: usize, bits: u16) -> Vec<u8> {
    let stride = channels * (bits / 8);
    let data = frames as u32 * u32::from(stride);
    let mut b = b"RIFF".to_vec();
    b.extend((72 + data).to_le_bytes());
    b.extend(b"WAVEfmt ");
    b.extend(40u32.to_le_bytes());
    b.extend(0xfffeu16.to_le_bytes());
    b.extend(channels.to_le_bytes());
    b.extend(RATE.to_le_bytes());
    b.extend((RATE * u32::from(stride)).to_le_bytes());
    b.extend(stride.to_le_bytes());
    b.extend(bits.to_le_bytes());
    b.extend(22u16.to_le_bytes());
    b.extend(bits.to_le_bytes());
    b.extend((if channels == 1 { 4u32 } else { 0x3f }).to_le_bytes());
    b.extend([
        if bits == 64 { 3 } else { 1 },
        0,
        0,
        0,
        0,
        0,
        16,
        0,
        128,
        0,
        0,
        170,
        0,
        56,
        155,
        113,
    ]);
    b.extend(b"JUNK\x04\0\0\0keepdata");
    b.extend(data.to_le_bytes());
    assert_eq!(b.len(), 80);
    b.reserve(data as usize);
    for i in 0..frames {
        for ch in 0..channels {
            let value = if ch == 0 {
                tone(i).clamp(-1., 1.)
            } else {
                0.125 + ch as f64 * 1e-10
            };
            if bits == 64 {
                b.extend(value.to_le_bytes());
            } else {
                let scale = 1i64 << (bits - 1);
                let n = ((value * scale as f64).round() as i64).clamp(-scale, scale - 1);
                b.extend(&n.to_le_bytes()[..usize::from(bits / 8)]);
            }
        }
    }
    fs::write(path, &b).unwrap();
    b
}

#[test]
fn cli_mono_tone_fidelity_ceiling_and_worker_determinism() {
    let work = Work::new();
    let src = work.path("tone.wav");
    let clean_header = wave(&src, 1, 48000, 16);
    let out = work.path("restored.wav");
    let reply = work
        .run(json!({"source":src,"output":out,"threshold":1.0,"headroom_db":3.}))
        .unwrap();
    assert_eq!(reply["positive_runs"], 1000);
    assert_eq!(reply["negative_runs"], 1000);
    assert_eq!(
        reply["tracks"][0]["workers_used"],
        disc_library::memory_budget::host_cpu_cores()
    );
    assert_eq!(reply["tracks"][0]["frames"], 48000);
    let requested = disc_library::memory_budget::host_cpu_cores() + 1;
    let explicit = work
        .run(json!({"action":"analyze","source":src,
        "resource_mode":"yolo","workers":requested}))
        .unwrap();
    assert_eq!(explicit["workers"], requested);
    assert_eq!(explicit["tracks"][0]["workers_used"], requested);
    let bytes = fs::read(&out).unwrap();
    assert_eq!(bytes[..80], clean_header[..80]);
    let mut peak = 0f64;
    let mut error = 0.;
    let mut baseline = 0.;
    let gain = reply["tracks"][0]["gain"].as_f64().unwrap();
    for (i, b) in bytes[80..].chunks_exact(2).enumerate() {
        let x = f64::from(i16::from_le_bytes([b[0], b[1]])) / 32768.;
        peak = peak.max(x.abs());
        error += (x / gain - tone(i)).powi(2);
        baseline += (tone(i).clamp(-1., 1.) - tone(i)).powi(2);
    }
    assert!(error < baseline / 10., "{error} vs {baseline}");
    assert!((20. * peak.log10() + 3.).abs() < 0.001);
    let single = work.path("one.wav");
    let serial = work
        .run(
            json!({"source":src,"output":single,"threshold":1.,"headroom_db":3.,
        "resource_mode":"yolo","workers":1}),
        )
        .unwrap();
    assert_eq!(serial["workers"], 1);
    assert_eq!(serial["tracks"][0]["workers_used"], 1);
    assert_eq!(bytes, fs::read(single).unwrap());
    assert_eq!(fs::read(src).unwrap(), clean_header);
}

#[test]
fn cli_multichannel_depth_mask_clean_identity_and_analysis() {
    let work = Work::new();
    for bits in [16, 24, 32, 64] {
        let source = work.path(&format!("surround-{bits}.wav"));
        let original = wave(&source, 6, 4800, bits);
        let output = work.path(&format!("result-{bits}.wav"));
        let analysis = work
            .run(json!({"action":"analyze","source":source,"resource_mode":"yolo"}))
            .unwrap();
        assert_eq!(analysis["positive_runs"], 100);
        assert_eq!(
            analysis["workers"],
            disc_library::memory_budget::host_cpu_cores()
        );
        assert!(!output.exists());
        let report = work
            .run(json!({"source":source,"output":output,"workers":5,"overwrite":true}))
            .unwrap();
        assert_eq!(report["tracks"][0]["channels"], 6);
        let repaired = fs::read(&output).unwrap();
        assert_eq!(original.len(), repaired.len());
        assert_eq!(&original[..80], &repaired[..80]);
        assert_ne!(&original[80..], &repaired[80..]);
        if bits == 64 {
            let gain = report["tracks"][0]["gain"].as_f64().unwrap();
            for channel in 1..6 {
                let index = 80 + channel * 8;
                let val = f64::from_le_bytes(repaired[index..index + 8].try_into().unwrap());
                assert_eq!(val, (0.125 + channel as f64 * 1e-10) * gain);
            }
        }
        let clean=work.run(json!({"source":source,"output":output,"min_run":4801,"workers":2,"overwrite":true})).unwrap();
        assert_eq!(clean["repaired_samples"], 0);
        assert_eq!(original, fs::read(output).unwrap());
    }
}

#[test]
fn settings_registry_declipping_precedence_and_local_failures_protect_output() {
    let work = Work::new();
    let source = work.path("tone.wav");
    wave(&source, 1, 4800, 16);
    let output = work.path("kept.wav");
    let prior = wave(&output, 1, 96, 24);
    let settings = r#"audio_declipping={"min_run":90,"sensitivity":0.7,"headroom_db":3.5,"workers":3,"resource_mode":"performance"}"#;
    work.cli(&["--settings-set", settings]).unwrap();
    let saved = work
        .run(json!({"source":source,"action":"analyze"}))
        .unwrap();
    assert_eq!(saved["min_run"], 90);
    assert_eq!(saved["workers"], 3);
    assert_eq!(saved["clipped_samples"], 0);
    for value in [
        json!({"source":"wrong"}),
        json!({"overwrite":true}),
        json!({"sensitivity":1.5}),
        json!({"min_run":0}),
        json!({"resource_mode":"outside"}),
        json!({"typo":8}),
        json!({"headroom_db":-1}),
    ] {
        assert!(work
            .cli(&["--settings-set", &format!("audio_declipping={value}")])
            .is_err());
    }
    let invalid = work.path("invalid.wav");
    fs::write(&invalid, b"RIFF\x20\0\0\0WAVE").unwrap();
    let unknown = work.path("unknown.wav");
    let mut wrong_format = wave(&unknown, 1, 96, 24);
    wrong_format[58] ^= 1;
    fs::write(&unknown, wrong_format).unwrap();
    for bad in [
        json!({"source":source,"output":output}),
        json!({"source":invalid,"output":output,"overwrite":true}),
        json!({"source":unknown,"output":output,"overwrite":true}),
        json!({"source":source,"output":output,"track":1,"overwrite":true}),
        json!({"source":source,"output":output,"workers":1.5,"overwrite":true}),
        json!({"source":source,"output":output,"threshold":0,"overwrite":true}),
        json!({"source":source,"output":output,"typo":3,"overwrite":true}),
        json!({"source":source,"output":source,"overwrite":true}),
        json!({"source":work.path("absent.wav"),"output":output,"overwrite":true}),
    ] {
        assert!(work.run(bad.clone()).is_err(), "{bad}");
        assert_eq!(fs::read(&output).unwrap(), prior);
        assert!(!work.staged());
    }
    let reply = work
        .run(json!({"source":source,"output":output,"overwrite":true,"min_run":2,"workers":2}))
        .unwrap();
    assert_eq!(reply["sensitivity"], 0.7);
    assert_eq!(reply["workers"], 2);
    assert_eq!(reply["headroom_db"], 3.5);
    assert_eq!(reply["positive_runs"], 100);
    assert_ne!(fs::read(output).unwrap(), prior);
}

fn picture() -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut encoder = RealH264Encoder::new(32, 32, 25, 350);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let config = encoder.avcc_record();
    let data = (0..4)
        .map(|i| {
            let y: Vec<_> = (0..1024).map(|n| ((n + i * 27) % 190 + 30) as u8).collect();
            encoder
                .encode_yuv420p(
                    &topology,
                    &y,
                    &[120; 256],
                    &[135; 256],
                    i as u64 * 40000,
                    true,
                )
                .0
                .avcc_sample
        })
        .collect();
    (config, data)
}

fn movie(path: &Path, codec: &str) {
    let (config, data) = picture();
    let mut writer = Mp4Writer::create(path, 32, 32, 25, &MediaTags::default(), &[]).unwrap();
    if codec == "pcm" {
        writer.set_brand(Mp4Brand::QuickTime);
    }
    writer.set_picture_rate(90000, 3600).unwrap();
    writer.set_color_info(1, 1, 1, false);
    writer.set_video_config(config);
    for frame in data {
        writer.write_video_sample(&frame, true).unwrap();
    }
    writer
        .set_video_durations(&[3600, 2700, 4500, 3600])
        .unwrap();
    let frames = 8192;
    let samples = pcm(frames);
    let id = match codec {
        "pcm" => {
            let id = writer.add_audio(AudioTrackSpec::pcm(
                "Program",
                *b"fra",
                RATE,
                1,
                PcmDepth::Float64,
            ));
            writer
                .write_pcm_samples_f64(
                    id,
                    &samples.iter().copied().map(f64::from).collect::<Vec<_>>(),
                )
                .unwrap();
            id
        }
        "aac" | "short_clock" => {
            let enc = AacEncoder::new(RATE, 1, 192);
            let id = writer.add_audio(AudioTrackSpec::aac(
                "Program",
                *b"fra",
                RATE,
                1,
                enc.audio_specific_config(),
            ));
            for packet in enc.encode_pcm_f32(&samples, 0) {
                let duration = if codec == "short_clock" { 1 } else { 1024 };
                writer
                    .write_audio_sample_with_duration(id, &packet.data, duration)
                    .unwrap();
            }
            id
        }
        _ => {
            let track = PcmTrack {
                sample_rate: RATE,
                channels: 1,
                samples,
                language: *b"fra",
                name: "Program".into(),
            };
            let (cookie, packets) = alac::encode_alac_packets(&track).unwrap();
            let id = writer.add_audio(AudioTrackSpec::alac("Program", *b"fra", RATE, 1, cookie));
            for (packet, len) in packets {
                writer
                    .write_audio_sample_with_duration(id, &packet, len)
                    .unwrap();
            }
            id
        }
    };
    writer.set_audio_default(id, false);
    writer.set_audio_lead_ms(id, 17);
    let other = writer.add_audio(AudioTrackSpec::pcm(
        "Second",
        *b"eng",
        RATE,
        2,
        PcmDepth::Bits24,
    ));
    writer.set_audio_default(other, true);
    writer
        .write_pcm_samples(other, &vec![0.1875; 2 * frames])
        .unwrap();
    writer.finish().unwrap();
}

#[test]
fn movie_packet_timeline_mismatch_preserves_existing_output() {
    let work = Work::new();
    let input = work.path("truncated-clock.mp4");
    let output = work.path("existing.mp4");
    movie(&input, "short_clock");
    movie(&output, "alac");
    let prior = fs::read(&output).unwrap();
    let error = work
        .run(json!({"source":input,"output":output,"overwrite":true}))
        .unwrap_err();
    assert!(error.contains("timeline"), "{error}");
    assert_eq!(prior, fs::read(&output).unwrap());
    assert!(!work.staged());
}

#[test]
fn movie_pcm_aac_and_lossless_sound_preserve_video_timing_edits_and_other_track() {
    let work = Work::new();
    for codec in ["pcm", "alac", "aac"] {
        let ext = if codec == "pcm" { "mov" } else { "mp4" };
        let src = work.path(&format!("original-{codec}.{ext}"));
        let out = work.path(&format!("output-{codec}.{ext}"));
        movie(&src, codec);
        let input = json!({"source":src,"output":out,"threshold":0.72,"sensitivity":1.,
            "headroom_db":2.,"track":0,"workers":4});
        let response = work.run(input).unwrap_or_else(|e| panic!("{codec} {e}"));
        assert_eq!(response["video"], true);
        assert_eq!(response["audio_tracks"], 2);
        assert!(
            response["positive_runs"].as_u64().unwrap() > 0,
            "{codec} {response}"
        );
        assert!(response["negative_runs"].as_u64().unwrap() > 0);
        let a = mp4::read_tracks(&src).unwrap();
        let b = mp4::read_tracks(&out).unwrap();
        assert_eq!(a.len(), 3);
        assert_eq!(a.len(), b.len());
        let mut before = File::open(src).unwrap();
        let mut after = File::open(out).unwrap();
        let mut decoder = BaselineH264Decoder::from_avcc(&b[0].avcc_record).unwrap();
        for (i, (old, new)) in a.iter().zip(&b).enumerate() {
            assert_eq!(old.language, new.language);
            assert_eq!(old.enabled, new.enabled);
            assert_eq!(old.name, new.name);
            assert_eq!(
                (old.channels, old.sample_rate),
                (new.channels, new.sample_rate)
            );
            assert_eq!(
                (old.duration_ticks, old.timescale),
                (new.duration_ticks, new.timescale)
            );
            assert_eq!(old.start_delay_ticks, new.start_delay_ticks);
            assert_eq!(old.media_start, new.media_start);
            assert_eq!(old.color_description, new.color_description);
            if i != 1 {
                assert_eq!(old.sample_durations, new.sample_durations);
                for j in 0..old.sizes.len() {
                    let payload = mp4::read_sample(&mut after, new, j).unwrap();
                    assert_eq!(mp4::read_sample(&mut before, old, j).unwrap(), payload);
                    if i == 0 {
                        let (_, w, h) = decoder.decode_avcc_sample_luma(&payload).unwrap();
                        assert_eq!((w, h), (32, 32));
                    }
                }
            }
        }
        let tr = &b[1];
        let restored = if codec == "pcm" {
            assert_eq!(tr.codec, "fl64");
            tr.read_pcm_samples(&mut after).unwrap()
        } else {
            assert_eq!(tr.codec, "alac");
            let packets = (0..tr.sizes.len())
                .map(|i| mp4::read_sample(&mut after, tr, i).unwrap())
                .collect::<Vec<_>>();
            alac::decode_alac_packets(&tr.alac_cookie, &packets)
                .unwrap()
                .samples
        };
        assert_eq!(restored.len(), tr.duration_ticks as usize);
        let peak = restored.iter().copied().map(f32::abs).fold(0., f32::max);
        assert!((20. * peak.log10() + 2.).abs() < 0.001, "{codec} {peak}");
        assert_ne!(restored, pcm(restored.len()));
    }
}

#[test]
fn matroska_movie_preserves_block_timestamps_and_decodable_pictures() {
    let work = Work::new();
    let src = work.path("capture.mkv");
    let out = work.path("repaired.mkv");
    let (config, pictures) = picture();
    let controls = [
        mkv::MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".into(),
            codec_private: config.clone(),
            language: *b"und",
            name: "Video".into(),
            default_track: true,
            kind: mkv::MkvTrackKind::Video {
                width: 32,
                height: 32,
                default_duration_ns: 40_000_000,
                colour: Default::default(),
                bits_per_channel: 8,
            },
        },
        mkv::MkvTrackSpec {
            track_number: 2,
            codec_id: "A_PCM/FLOAT/IEEE".into(),
            codec_private: vec![],
            language: *b"spa",
            name: "Live".into(),
            default_track: true,
            kind: mkv::MkvTrackKind::Audio {
                sample_rate: RATE,
                channels: 1,
            },
        },
    ];
    let mut writer = mkv::MkvWriter::create(&src, "Location sound", &controls).unwrap();
    let sound = pcm(1920 * 4);
    for (i, pic) in pictures.iter().enumerate() {
        writer.write_block(1, i as u64 * 40, true, pic).unwrap();
        let bytes = sound[i * 1920..(i + 1) * 1920]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>();
        writer
            .write_block(2, i as u64 * 40 + 5, true, &bytes)
            .unwrap();
    }
    writer.finish(Some(165)).unwrap();
    let reply = work
        .run(json!({"source":src,"output":out,"workers":3}))
        .unwrap();
    assert_eq!(reply["tracks"][0]["frames"], 7680);
    let a = mkv::read_mkv_media(&src).unwrap();
    let b = mkv::read_mkv_media(&out).unwrap();
    assert_eq!(a.title, b.title);
    assert_eq!(a.tracks[1].language, b.tracks[1].language);
    assert_eq!(a.blocks.len(), b.blocks.len());
    let mut decoder = BaselineH264Decoder::from_avcc(&config).unwrap();
    for (old, new) in a.blocks.iter().zip(&b.blocks) {
        assert_eq!(old.pts_ms, new.pts_ms);
        if old.track_number == 1 {
            assert_eq!(old.data, new.data);
            decoder.decode_avcc_sample(&new.data).unwrap();
        } else {
            assert_ne!(old.data, new.data);
            assert_eq!(old.data.len(), new.data.len());
        }
    }
}

#[test]
fn standalone_lossless_audio_round_trip() {
    let work = Work::new();
    let src = work.path("input.flac");
    let out = work.path("restored.flac");
    let original = PcmTrack {
        sample_rate: RATE,
        channels: 1,
        samples: pcm(4800),
        language: *b"eng",
        name: "Main".into(),
    };
    let mut stream = flac::encode_flac(&original).unwrap();
    // Insert a padding block that a gratuitous re-encode would discard.
    stream.splice(42..42, [1, 0, 0, 4, 0, 0, 0, 0]);
    fs::write(&src, &stream).unwrap();
    let clean = work.path("unchanged.flac");
    let analysis = work
        .run(json!({"source":src,"output":clean,"threshold":1.1}))
        .unwrap();
    assert_eq!(analysis["repaired_samples"], 0);
    assert_eq!(fs::read(clean).unwrap(), stream);
    let input = flac::decode_flac(&fs::read(&src).unwrap()).unwrap();
    let reply = work.run(json!({"source":src,"output":out})).unwrap();
    assert_eq!(reply["negative_runs"], 100);
    let actual = flac::decode_flac(&fs::read(&out).unwrap()).unwrap();
    assert_eq!(input.frames(), actual.frames());
    assert_eq!(input.sample_rate, actual.sample_rate);
    assert_eq!(input.channels, actual.channels);
    assert_eq!(input.language, actual.language);
    assert_eq!(input.name, actual.name);
    assert_ne!(input.samples, actual.samples);
}

#[test]
fn served_rpc_schema_real_render_scoped_failure_and_recovery() {
    let work = Work::new();
    let source = work.path("mono.wav");
    let output = work.path("repaired.wav");
    let original = wave(&source, 1, 9600, 24);
    movie_rpc::enable_mcp_settings(&work.path("data"));
    let (_child, port, key) = movie_rpc::start_serve(&work.path("data"));
    let tools = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let schema = &tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "audio_declipping")
        .unwrap()["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    let widget: Value = serde_json::from_str(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .unwrap();
    let controls = &widget["controls"]["audio_declipping"];
    for field in controls["fields"].as_array().unwrap() {
        let name = field.as_str().unwrap().split(':').next().unwrap();
        assert!(schema["properties"][name].is_object(), "{name}");
    }
    assert_eq!(controls["actions"], schema["properties"]["action"]["enum"]);
    let args = json!({"source":source,"output":output,"threshold":0.98,"min_run":2,
        "negative_threshold":0.99,"sensitivity":0.0,"max_lift_db":6.,"workers":3,"headroom_db":2.0});
    let reply = movie_rpc::tool_call(port, &key, "audio_declipping", json!({"input":args}));
    assert_eq!(reply["positive_runs"], 200);
    assert_eq!(reply["negative_runs"], 200);
    assert_eq!(reply["tracks"][0]["workers_used"], 3);
    let repaired = fs::read(&output).unwrap();
    assert_eq!(original.len(), repaired.len());
    assert_ne!(original, repaired);
    let bad = movie_rpc::rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name":"audio_declipping",
        "arguments":{"source":work.path("missing.wav"),"output":output,"overwrite":true}}),
    );
    assert_eq!(bad["result"]["isError"], true, "{bad}");
    assert!(bad.to_string().contains("missing.wav"));
    assert_eq!(fs::read(&output).unwrap(), repaired);
    let again = movie_rpc::rpc_call(
        port,
        &key,
        "audio_declipping",
        json!({"source":source,"action":"analyze"}),
    );
    assert_eq!(again["positive_runs"], 200, "{again}");
    assert!(movie_rpc::rpc_call(port, &key, "resources/list", json!({}))["resources"].is_array());
}

#[test]
fn served_cancellation_preserves_existing_output_and_releases_staging() {
    let work = Work::new();
    let source = work.path("sustained.wav");
    let output = work.path("output.wav");
    let prior = wave(&output, 1, 480, 16);
    wave(&source, 1, 2_400_000, 16);
    movie_rpc::enable_mcp_settings(&work.path("data"));
    let (_child, port, key) = movie_rpc::start_serve(&work.path("data"));
    let args = json!({"name":"audio_declipping","arguments":{"source":source,"output":output,
        "overwrite":true,"workers":1}});
    let auth = key.clone();
    let task = std::thread::spawn(move || movie_rpc::rpc_reply(port, &auth, "tools/call", args));
    let until = Instant::now() + Duration::from_secs(30);
    while !work.staged() {
        assert!(
            !task.is_finished() && Instant::now() < until,
            "No in-flight render"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let body = json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})
        .to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .unwrap();
    write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let result = task.join().unwrap();
    assert!(
        result.to_string().to_lowercase().contains("cancel"),
        "{result}"
    );
    assert_eq!(prior, fs::read(&output).unwrap());
    assert!(!work.staged());
    let retry = movie_rpc::tool_call(
        port,
        &key,
        "audio_declipping",
        json!({"source":output,"action":"analyze"}),
    );
    assert_eq!(retry["positive_runs"], 10);
}
#[test]
fn matroska_compressed_sound_keeps_packet_gaps_and_picture_colour() {
    let work = Work::new();
    let src = work.path("field-recording.mkv");
    let out = work.path("field-repair.mkv");
    let (config, pictures) = picture();
    let encoder = AacEncoder::new(RATE, 1, 192);
    let tracks = [
        mkv::MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".into(),
            codec_private: config.clone(),
            language: *b"und",
            name: "Picture".into(),
            default_track: true,
            kind: mkv::MkvTrackKind::Video {
                width: 32,
                height: 32,
                default_duration_ns: 40_000_000,
                colour: disc_library::media_pipeline::profile::Colour {
                    transfer: Some("bt709".into()),
                    primaries: Some("bt709".into()),
                    space: Some("bt709".into()),
                    range: Some("tv".into()),
                },
                bits_per_channel: 8,
            },
        },
        mkv::MkvTrackSpec {
            track_number: 3,
            codec_id: "A_AAC".into(),
            codec_private: encoder.audio_specific_config().to_vec(),
            language: *b"fra",
            name: "Field".into(),
            default_track: false,
            kind: mkv::MkvTrackKind::Audio {
                sample_rate: RATE,
                channels: 1,
            },
        },
    ];
    let tags = vec![("TITLE".to_owned(), "Field".to_owned())];
    let mut writer = mkv::MkvWriter::create_with_tags(&src, "Capture", &tracks, &tags).unwrap();
    // Three program packets and one encoder overlap flush packet.
    let packets = encoder.encode_pcm_f32(&pcm(3072), 0);
    assert_eq!(packets.len(), 4);
    for (i, picture) in pictures.iter().enumerate() {
        writer.write_block(1, i as u64 * 40, true, picture).unwrap();
        // Sound is intentionally discontinuous. Each packet carries 1024
        // samples regardless of the gap before the next one.
        writer
            .write_block(3, i as u64 * 40 + 7, true, &packets[i].data)
            .unwrap();
    }
    writer.finish(Some(160)).unwrap();
    let reply = work
        .run(json!({"source":src,"output":out,"workers":3,
        "threshold":0.72,"sensitivity":1.0}))
        .unwrap();
    assert_eq!(reply["tracks"][0]["frames"], 4096);
    assert!(reply["repaired_samples"].as_u64().unwrap() > 0);
    let a = mkv::read_mkv_media(&src).unwrap();
    let b = mkv::read_mkv_media(&out).unwrap();
    assert_eq!(a.tags, b.tags);
    assert_eq!(a.title, b.title);
    assert_eq!(b.tracks[1].codec_id, "A_PCM/FLOAT/IEEE");
    assert_eq!(b.tracks[1].bit_depth, 32);
    assert_eq!(a.tracks[1].language, b.tracks[1].language);
    assert_eq!(a.blocks.len(), b.blocks.len());
    let before = fs::read(&src).unwrap();
    let after = fs::read(&out).unwrap();
    let colour = before.windows(2).position(|s| s == [0x55, 0xb0]).unwrap();
    let (len, pos) = mkv::read_vint_size(&before, colour + 2).unwrap();
    let info = &before[colour..pos + len.unwrap() as usize];
    assert!(after.windows(info.len()).any(|span| span == info));
    let mut decoder = BaselineH264Decoder::from_avcc(&config).unwrap();
    for (old, new) in a.blocks.iter().zip(&b.blocks) {
        assert_eq!(old.pts_ms, new.pts_ms);
        assert_eq!(old.track_number, new.track_number);
        if old.track_number == 1 {
            assert_eq!(old.data, new.data);
            decoder.decode_avcc_sample(&new.data).unwrap();
        } else {
            assert_eq!(new.data.len(), 1024 * 4);
            assert!(new
                .data
                .chunks_exact(4)
                .all(|s| f32::from_le_bytes(s.try_into().unwrap()).abs() <= 0.892));
        }
    }
}

#[test]
fn rf64_sizes_and_chunks_survive_and_partial_frames_fail_locally() {
    let work = Work::new();
    let source = work.path("recording.wav");
    let output = work.path("delivery.wav");
    let wave = wave(&source, 1, 4800, 24);
    let mut data = b"RF64\xff\xff\xff\xffWAVEds64".to_vec();
    data.extend(28u32.to_le_bytes());
    data.extend((wave.len() as u64 + 36 - 8).to_le_bytes());
    data.extend((wave.len() as u64 - 80).to_le_bytes());
    data.extend(4800u64.to_le_bytes());
    data.extend(0u32.to_le_bytes());
    data.extend(&wave[12..76]);
    data.extend(u32::MAX.to_le_bytes());
    let header = data.len();
    data.extend(&wave[80..]);
    fs::write(&source, &data).unwrap();
    let request = json!({"source":source,"output":output,"overwrite":true,"workers":2});
    let stats = work.run(request.clone()).unwrap();
    assert_eq!(stats["positive_runs"], 100);
    let restored = fs::read(&output).unwrap();
    assert_eq!(&restored[..header], &data[..header]);
    assert_ne!(&restored[header..], &data[header..]);
    data[28..36].copy_from_slice(&(wave.len() as u64 - 81).to_le_bytes());
    fs::write(&source, &data).unwrap();
    assert!(work.run(request).is_err());
    assert_eq!(restored, fs::read(&output).unwrap());
    assert!(!work.staged());
}

#[test]
fn rf64_ds64_table_supports_additional_oversized_metadata_and_data_chunks() {
    let work = Work::new();
    let reference = work.path("reference.wav");
    let reference_out = work.path("reference-repaired.wav");
    let source = work.path("multi-oversized.wav");
    let output = work.path("multi-repaired.wav");
    let raw = wave(&reference, 1, 4800, 24);
    let fmt_chunk = &raw[12..60];
    let pcm_bytes = &raw[80..];
    let split = 2400 * 3;
    let first_pcm = &pcm_bytes[..split];
    let second_pcm = &pcm_bytes[split..];
    // Odd-length oversized JUNK chunk exercises word-alignment padding after a ds64 table size.
    let junk_one = b"oversized-odd";
    assert_eq!(junk_one.len(), 13);
    let junk_two = b"second-meta-note";
    assert_eq!(junk_two.len(), 16);

    let table_entries: [(&[u8; 4], u64); 3] = [
        (b"JUNK", junk_one.len() as u64),
        (b"LIST", junk_two.len() as u64),
        (b"data", second_pcm.len() as u64),
    ];
    let ds64_len = 28u32 + (table_entries.len() as u32) * 12;

    let mut body = Vec::new();
    body.extend(b"WAVEds64");
    body.extend(ds64_len.to_le_bytes());
    let ds64_riff_pos = body.len();
    body.extend(0u64.to_le_bytes()); // riffSize patched below
    body.extend((first_pcm.len() as u64).to_le_bytes()); // primary dataSize
    body.extend(4800u64.to_le_bytes()); // sampleCount
    body.extend((table_entries.len() as u32).to_le_bytes());
    for (id, len) in table_entries {
        body.extend(*id);
        body.extend(len.to_le_bytes());
    }
    body.extend(b"JUNK");
    body.extend(u32::MAX.to_le_bytes());
    let junk_one_offset = 8 + body.len();
    body.extend(junk_one);
    body.push(0); // pad byte for odd-length chunk
    body.extend(fmt_chunk);
    body.extend(b"data");
    body.extend(u32::MAX.to_le_bytes());
    let first_data_offset = 8 + body.len();
    body.extend(first_pcm);
    body.extend(b"LIST");
    body.extend(u32::MAX.to_le_bytes());
    let list_offset = 8 + body.len();
    body.extend(junk_two);
    body.extend(b"data");
    body.extend(u32::MAX.to_le_bytes());
    let second_data_offset = 8 + body.len();
    body.extend(second_pcm);

    let riff_size = body.len() as u64;
    body[ds64_riff_pos..ds64_riff_pos + 8].copy_from_slice(&riff_size.to_le_bytes());

    let mut rf64 = b"RF64\xff\xff\xff\xff".to_vec();
    rf64.extend(&body);
    fs::write(&source, &rf64).unwrap();

    let ref_stats = work
        .run(json!({"source":reference,"output":reference_out,"workers":2}))
        .unwrap();
    let stats = work
        .run(json!({"source":source,"output":output,"overwrite":true,"workers":2}))
        .unwrap();
    assert_eq!(stats["tracks"][0]["frames"], 4800);
    assert_eq!(stats["positive_runs"], ref_stats["positive_runs"]);
    assert_eq!(stats["negative_runs"], ref_stats["negative_runs"]);
    assert_eq!(stats["repaired_samples"], ref_stats["repaired_samples"]);

    let expected_pcm = &fs::read(&reference_out).unwrap()[80..];
    let repaired = fs::read(&output).unwrap();
    assert_eq!(repaired.len(), rf64.len());
    // Every header, ds64 table entry, oversized metadata chunk, and chunk header stays intact.
    assert_eq!(&repaired[..first_data_offset], &rf64[..first_data_offset]);
    assert_eq!(
        &repaired[junk_one_offset..junk_one_offset + junk_one.len()],
        junk_one
    );
    assert_eq!(
        &repaired[first_data_offset + first_pcm.len()..second_data_offset],
        &rf64[first_data_offset + first_pcm.len()..second_data_offset]
    );
    assert_eq!(
        &repaired[list_offset..list_offset + junk_two.len()],
        junk_two
    );
    // Repaired PCM across both oversized data chunks matches the single-chunk reference bit-for-bit.
    assert_eq!(
        &repaired[first_data_offset..first_data_offset + first_pcm.len()],
        &expected_pcm[..split]
    );
    assert_eq!(
        &repaired[second_data_offset..second_data_offset + second_pcm.len()],
        &expected_pcm[split..]
    );
    assert_ne!(
        &repaired[first_data_offset..first_data_offset + first_pcm.len()],
        first_pcm
    );
    assert_ne!(
        &repaired[second_data_offset..second_data_offset + second_pcm.len()],
        second_pcm
    );

    // Scoped failure: missing table entry for the second oversized data chunk must preserve output.
    let missing_second = work.path("missing-second-data.wav");
    let mut bad_second = rf64.clone();
    // Claim tableLength = 2 (drops the third entry for the second data chunk).
    bad_second[44..48].copy_from_slice(&2u32.to_le_bytes());
    fs::write(&missing_second, &bad_second).unwrap();
    let err = work
        .run(json!({"source":missing_second,"output":output,"overwrite":true}))
        .unwrap_err();
    assert!(err.contains("Missing RF64 data size"), "{err}");
    assert_eq!(fs::read(&output).unwrap(), repaired);
    assert!(!work.staged());

    // Scoped failure: truncated ds64 size table must fail locally and preserve output.
    let truncated_table = work.path("truncated-ds64-table.wav");
    let mut bad_table = rf64.clone();
    bad_table[44..48].copy_from_slice(&4u32.to_le_bytes());
    fs::write(&truncated_table, &bad_table).unwrap();
    let err = work
        .run(json!({"source":truncated_table,"output":output,"overwrite":true}))
        .unwrap_err();
    assert!(err.contains("Truncated RF64 size table"), "{err}");
    assert_eq!(fs::read(&output).unwrap(), repaired);
    assert!(!work.staged());

    // Scoped failure: oversized non-data chunk absent from ds64 table must fail locally.
    let missing_meta = work.path("missing-meta-size.wav");
    let mut bad_meta = rf64.clone();
    // Change the first table entry ID from JUNK to FOO_ so JUNK has no 64-bit size.
    bad_meta[48..52].copy_from_slice(b"FOO_");
    fs::write(&missing_meta, &bad_meta).unwrap();
    let err = work
        .run(json!({"source":missing_meta,"output":output,"overwrite":true}))
        .unwrap_err();
    assert!(err.contains("Missing RF64 chunk size"), "{err}");
    assert_eq!(fs::read(&output).unwrap(), repaired);
    assert!(!work.staged());

    // Scoped failure: RF64 file without a ds64 chunk must fail locally.
    let no_ds64 = work.path("no-ds64.wav");
    let mut bad_header = raw.clone();
    bad_header[..8].copy_from_slice(b"RF64\xff\xff\xff\xff");
    fs::write(&no_ds64, &bad_header).unwrap();
    let err = work
        .run(json!({"source":no_ds64,"output":output,"overwrite":true}))
        .unwrap_err();
    assert!(err.contains("Missing RF64 size chunk"), "{err}");
    assert_eq!(fs::read(&output).unwrap(), repaired);
    assert!(!work.staged());
}
