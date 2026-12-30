//! Exercise the shipping operation, including a paired local server. All
//! media is encoded and decoded here with the product's Rust engines.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::audio_codecs::{alac, flac, PcmTrack};
use disc_library::media_pipeline::{
    aac::AacEncoder,
    aac_lc,
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, RealH264Encoder},
    mkv, mp4,
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const RATE: u32 = 24000;
const NAME: &str = "audio_dereverberation";
const FLAG: &str = "--audio-dereverberation";

struct Studio(PathBuf);

impl Studio {
    fn new() -> Self {
        static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
        let parent = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp");
        fs::create_dir_all(&parent).unwrap();
        let dir = parent.join(format!(
            "room-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn cli(&self, flag: &str, body: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args([flag, body])
            .env("DISC_LIBRARY_DATA", &self.0)
            .output()
            .unwrap()
    }
    fn call(&self, params: Value) -> Value {
        let result = self.cli(FLAG, &params.to_string());
        assert!(
            result.status.success(),
            "{params}: {} {}",
            String::from_utf8_lossy(&result.stderr),
            String::from_utf8_lossy(&result.stdout)
        );
        serde_json::from_slice(&result.stdout).unwrap()
    }
    fn wave(&self) -> PathBuf {
        let path = self.0.join("room.wav");
        let mut data = Vec::new();
        for sample in speech() {
            for x in [sample, -sample * 0.5] {
                data.extend(((x * 32768.0).round() as i16).to_le_bytes());
            }
        }
        let mut bytes = b"RIFF".to_vec();
        bytes.extend((36 + data.len() as u32 + 36).to_le_bytes());
        bytes.extend(b"WAVEfmt ");
        bytes.extend(16u32.to_le_bytes());
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(2u16.to_le_bytes());
        bytes.extend(RATE.to_le_bytes());
        bytes.extend((4 * RATE).to_le_bytes());
        bytes.extend(4u16.to_le_bytes());
        bytes.extend(16u16.to_le_bytes());
        bytes.extend(b"data");
        bytes.extend((data.len() as u32).to_le_bytes());
        bytes.extend(data);
        bytes.extend(b"cue ");
        bytes.extend(28u32.to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(b"data");
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(2400u32.to_le_bytes());
        fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Studio {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// A voiced burst with a diffuse, exponentially decaying reflection field.
// The second onset tests recovery after a free decay.
fn speech() -> Vec<f32> {
    let mut seed = 1u32;
    (0..RATE)
        .map(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let t = (i % (RATE / 2)) as f64 / f64::from(RATE);
            let phase = t * 2.0 * std::f64::consts::PI;
            let voiced = if t < 0.1 {
                0.45 * (250.0 * phase).sin() + 0.22 * (1000.0 * phase).sin()
            } else {
                0.0
            };
            let reflections = if t > 0.045 {
                0.25 * (seed as i32 as f64 / 2147483648.0)
                    * 10.0f64.powf(-3.0 * (t - 0.1).max(0.0) / 0.7)
            } else {
                0.0
            };
            (voiced + reflections) as f32
        })
        .collect()
}

fn samples(wave: &[u8]) -> Vec<f32> {
    assert_eq!(&wave[8..12], b"WAVE");
    assert_eq!(wave.len(), 44 + RATE as usize * 4 + 36);
    wave[44..wave.len() - 36]
        .chunks_exact(4)
        .map(|p| f32::from(i16::from_le_bytes([p[0], p[1]])) / 32768.0)
        .collect()
}

fn verify_sound(before: &[f32], after: &[f32]) {
    assert_eq!(before.len(), after.len());
    let power = |slice: &[f32]| slice.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>();
    for offset in [0, RATE as usize / 2] {
        let direct = offset..offset + 900;
        let tail = offset + 3600..offset + 8000;
        let retention = power(&after[direct.clone()]) / power(&before[direct]);
        let residual = power(&after[tail.clone()]) / power(&before[tail]);
        assert!(
            (0.94..1.02).contains(&retention),
            "direct energy {retention}"
        );
        assert!(residual > 0.0 && residual < 0.42, "late energy {residual}");
    }
}

#[test]
fn cli_suppresses_reflections_and_keeps_wave_precision_timing_and_cues() {
    let studio = Studio::new();
    let source = studio.wave();
    let original = fs::read(&source).unwrap();
    let output = studio.0.join("dry.wav");
    let result = studio.call(json!({"source":source,"output":output}));
    assert_eq!(result["frames"], RATE);
    assert_eq!(result["sample_rate"], RATE);
    assert_eq!(result["channels"], 2);
    assert!(
        (result["estimated_decay_s"].as_f64().unwrap() - 0.7).abs() < 0.1,
        "{result}"
    );
    if std::thread::available_parallelism().unwrap().get() > 1 {
        assert!(result["workers_used"].as_u64().unwrap() > 1);
    }
    let rendered = fs::read(&output).unwrap();
    assert_eq!(original[..44], rendered[..44]);
    assert_eq!(
        original[original.len() - 36..],
        rendered[rendered.len() - 36..]
    );
    verify_sound(&samples(&original), &samples(&rendered));
    let repeated =
        studio.call(json!({"source":source,"output":output,"workers":1,"overwrite":true}));
    assert_eq!(repeated["workers_used"], 1);
    assert_eq!(rendered, fs::read(&output).unwrap());
    let single = studio.0.join("single.wav");
    studio.call(json!({"source":source,"output":single,"mix":0}));
    assert_eq!(original, fs::read(single).unwrap());
    assert_eq!(original, fs::read(source).unwrap());
}

#[test]
fn signed_wave_preserves_low_bits_and_refuses_source_replacement() {
    let studio = Studio::new();
    let source = studio.wave();
    let mut input = fs::read(&source).unwrap();
    // One 32-bit channel uses the same frame stride as the stereo fixture.
    input[22..24].copy_from_slice(&1u16.to_le_bytes());
    input[34..36].copy_from_slice(&32u16.to_le_bytes());
    for (word, x) in input[44..].chunks_exact_mut(4).zip(speech()) {
        let signed = (f64::from(x) * 2147483648.0).round() as i32;
        word.copy_from_slice(&(signed | 1).to_le_bytes());
    }
    fs::write(&source, &input).unwrap();
    let attempt = studio.cli(
        FLAG,
        &json!({
            "source":source,"output":source,"overwrite":true
        })
        .to_string(),
    );
    assert!(!attempt.status.success());
    assert_eq!(fs::read(&source).unwrap(), input);
    let output = studio.0.join("mono.wav");
    studio.call(json!({"source":source,"output":output,"workers":2}));
    let rendered = fs::read(output).unwrap();
    assert_eq!(input.len(), rendered.len());
    assert_eq!(input[..44 + 4 * 900], rendered[..44 + 4 * 900]);
    let pcm: Vec<_> = rendered[44..]
        .chunks_exact(4)
        .take(RATE as usize)
        .map(|s| i32::from_le_bytes(s.try_into().unwrap()) as f32 / 2147483648.0)
        .collect();
    verify_sound(&speech(), &pcm);
}

#[test]
fn recorded_speech_keeps_its_clock_channels_and_direct_signal() {
    let studio = Studio::new();
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spoken_language/english_speech.mp3");
    let render = |name: &str, mix: f64| {
        let path = studio.0.join(name);
        let result = studio.call(json!({
            "source":source,"output":path,"mix":mix,"workers":4,"bands":12
        }));
        let pcm = flac::decode_flac(&fs::read(path).unwrap()).unwrap();
        assert_eq!(result["sample_rate"], pcm.sample_rate);
        assert_eq!(result["frames"], pcm.frames());
        assert_eq!(result["channels"], pcm.channels);
        assert!(pcm.frames() > pcm.sample_rate as usize);
        pcm
    };
    let before = render("original.flac", 0.0);
    let after = render("voice.flac", 1.0);
    assert_eq!(before.sample_rate, after.sample_rate);
    assert_eq!(before.channels, after.channels);
    assert_eq!(before.frames(), after.frames());
    let mut direct = 0.;
    let mut processed = 0.;
    let mut dot = 0.;
    for (&a, &b) in before.samples.iter().zip(&after.samples) {
        direct += f64::from(a).powi(2);
        processed += f64::from(b).powi(2);
        dot += f64::from(a) * f64::from(b);
    }
    assert!(processed > 0.0 && processed < direct);
    assert!(dot / (direct * processed).sqrt() > 0.9);
}

#[test]
fn saved_defaults_yield_to_runtime_parameters_and_scoped_errors_keep_the_file() {
    let studio = Studio::new();
    let source = studio.wave();
    let filename = studio.0.join("saved.flac");
    let set = studio.cli(
        "--settings-set",
        r#"audio_dereverberation={"strength":0.5,"decay_mode":"manual","decay_s":0.7,"workers":1}"#,
    );
    assert!(
        set.status.success(),
        "{}",
        String::from_utf8_lossy(&set.stderr)
    );
    for bad in [
        r#"{"strength":1.1}"#,
        r#"{"typo":true}"#,
        r#"{"overwrite":true}"#,
        r#"{"source_id":"mic"}"#,
    ] {
        assert!(!studio
            .cli("--settings-set", &format!("{NAME}={bad}"))
            .status
            .success());
    }
    let result = studio.call(
        json!({"source":source,"output":filename,"workers":37,"strength":0.95,
        "analysis_ms":8,"smoothing_ms":4,"early_ms":40,"bands":20,"resource_mode":"yolo"}),
    );
    assert_eq!(result["workers"], 37);
    assert_eq!(result["workers_used"], 37);
    assert_eq!(result["settings"]["strength"], 0.95);
    assert_eq!(result["settings"]["decay_mode"], "manual");
    assert_eq!(result["decay_s"], 0.7);
    assert!(result["estimated_decay_s"].is_null());
    let delivered = fs::read(&filename).unwrap();
    let sound = flac::decode_flac(&delivered).unwrap();
    assert_eq!(
        (sound.channels, sound.sample_rate, sound.frames()),
        (2, RATE, RATE as usize)
    );
    verify_sound(
        &samples(&fs::read(&source).unwrap()),
        &sound.samples.iter().step_by(2).copied().collect::<Vec<_>>(),
    );
    let bad = studio.0.join("invalid.wav");
    fs::write(&bad, b"RIFF\x00\x00\x00\x00WAVE").unwrap();
    for params in [
        json!({"source":bad,"overwrite":true}),
        json!({"source":source,"bitrate_kbps":160,"overwrite":true}),
        json!({"source":source,"track":22,"overwrite":true}),
        json!({"source":source,"workers":-4,"overwrite":true}),
        json!({"source":source,"mix":-1.0,"overwrite":true}),
        json!({"source":source,"strength":0.3,"typo":1,"overwrite":true}),
        json!({"source":source,"overwrite":false}),
    ] {
        let mut request = params;
        request["output"] = json!(filename);
        let err = studio.cli(FLAG, &request.to_string());
        assert!(!err.status.success(), "{request}");
        assert_eq!(fs::read(&filename).unwrap(), delivered);
    }
    assert!(!fs::read_dir(&studio.0)
        .unwrap()
        .flatten()
        .any(|e| e.file_name().to_string_lossy().starts_with(".soundtrack-")));
}

#[test]
fn served_rpc_survives_missing_input_and_configures_a_source_without_touching_its_chain() {
    let studio = Studio::new();
    movie_rpc::enable_mcp_settings(&studio.0);
    let set = studio.cli(
        "--settings-set",
        r#"audio.source_filters_json={"mic":{"gain_db":2},"desktop":{"invert_polarity":true}}"#,
    );
    assert!(
        set.status.success(),
        "{}",
        String::from_utf8_lossy(&set.stderr)
    );
    let (_server, port, key) = movie_rpc::start_serve(&studio.0);
    let catalog = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == NAME)
        .unwrap();
    let props = &tool["inputSchema"]["properties"];
    for key in [
        "source_id",
        "strength",
        "mix",
        "decay_s",
        "decay_mode",
        "analysis_ms",
        "early_ms",
        "smoothing_ms",
        "bands",
        "workers",
        "resource_mode",
        "format",
        "overwrite",
    ] {
        assert!(props[key].is_object(), "{key}");
    }
    let source = studio.wave();
    let output = studio.0.join("studio.wav");
    fs::write(&output, b"original recording").unwrap();
    let call = |arguments| {
        movie_rpc::rpc_call(
            port,
            &key,
            "tools/call",
            json!({"name":NAME,"arguments":arguments}),
        )
    };
    let missing =
        call(json!({"source":studio.0.join("missing.wav"),"output":output,"overwrite":true}));
    assert_eq!(missing["isError"], true, "{missing}");
    assert!(missing["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("missing.wav"));
    assert_eq!(fs::read(&output).unwrap(), b"original recording");
    let ok = |args| {
        let result = call(args);
        assert_eq!(result["isError"], false, "{result}");
        serde_json::from_str::<Value>(result["content"][0]["text"].as_str().unwrap()).unwrap()
    };
    let result =
        ok(json!({"input":{"source":source,"output":output,"overwrite":true,"workers":2}}));
    assert_eq!(result["frames"], RATE);
    verify_sound(
        &samples(&fs::read(source).unwrap()),
        &samples(&fs::read(output).unwrap()),
    );
    let live = movie_rpc::tool_call(
        port,
        &key,
        NAME,
        json!({"action":"live","source_id":"mic","strength":0.8,"decay_s":1.15,"mix":0.65}),
    );
    assert_eq!(live["enabled"], true);
    let current = studio.call(json!({"action":"status","source_id":"mic"}));
    assert_eq!(current["settings"]["mix"], 0.65);
    for invalid in [
        json!({"action":"live","source_id":"mic","bands":u64::MAX}),
        json!({"action":"live","source_id":"mic","early_ms":1e40}),
        json!({"action":"live","source_id":"mic","workers":u64::MAX}),
        json!({"action":"live","source_id":"mic","output":"unused.wav"}),
    ] {
        assert_eq!(call(invalid)["isError"], true);
        let unchanged = ok(json!({"action":"status","source_id":"mic"}));
        assert_eq!(unchanged["settings"], current["settings"]);
    }
    assert_eq!(
        ok(json!({"action":"disable","source_id":"mic"}))["enabled"],
        false
    );
    let row = studio.cli("--settings-get", "audio.source_filters_json");
    let doc: Value = serde_json::from_slice(&row.stdout).unwrap();
    let sources: Value = serde_json::from_str(doc["value"].as_str().unwrap()).unwrap();
    assert_eq!(
        sources,
        json!({"mic":{"gain_db":2},"desktop":{"invert_polarity":true}})
    );
    assert!(
        movie_rpc::rpc_call(port, &key, "tools/list", json!({}))["tools"]
            .as_array()
            .unwrap()
            .len()
            > 1
    );
}

fn pictures() -> mkv::MkvVideoTrack {
    let mut encoder = RealH264Encoder::new(64, 32, 10, 500);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let config = encoder.avcc_record();
    let packets = (0..10u64)
        .map(|i| {
            let y: Vec<_> = (0..64 * 32)
                .map(|p| 24 + ((p % 64 + i * 5) % 64) as u8 * 3)
                .collect();
            let uv = vec![128; 32 * 16];
            let (frame, _) = encoder.encode_yuv420p(&topology, &y, &uv, &uv, i * 100000, i == 0);
            mkv::MkvPacket {
                timestamp_ms: i * 100,
                duration_ms: 100,
                keyframe: frame.keyframe,
                data: frame.avcc_sample,
            }
        })
        .collect();
    mkv::MkvVideoTrack {
        codec_id: "V_MPEG4/ISO/AVC".into(),
        codec_private: config,
        width: 64,
        height: 32,
        fps: (10, 1),
        packets,
    }
}

fn packet_data(path: &Path, track: &mp4::Mp4Track) -> Vec<Vec<u8>> {
    let mut file = File::open(path).unwrap();
    (0..track.sizes.len())
        .map(|i| mp4::read_sample(&mut file, track, i).unwrap())
        .collect()
}

#[test]
fn movie_preserves_picture_timing_colour_chapter_and_the_unselected_soundtrack() {
    let studio = Studio::new();
    let video = pictures();
    for mov in [false, true] {
        let ext = if mov { "mov" } else { "mp4" };
        let source = studio.0.join(format!("source.{ext}"));
        let output = studio.0.join(format!("result.{ext}"));
        let chapters = [MarkerSpan {
            start_ms: 0,
            end_ms: 1000,
            kind: MarkerKind::Chapter,
            label: "Dialogue".into(),
        }];
        let mut writer =
            mp4::Mp4Writer::create(&source, 64, 32, 10, &MediaTags::default(), &chapters).unwrap();
        if mov {
            writer.set_brand(mp4::Mp4Brand::QuickTime);
        }
        writer.set_color_info(1, 1, 1, false);
        writer.set_video_config(video.codec_private.clone());
        writer.set_picture_rate(1000, 100).unwrap();
        let captions = writer.add_text_subtitle(mp4::SubtitleTrackSpec {
            name: "Dialogue captions".into(),
            language_iso639_2: *b"eng",
            width: 64,
            height: 32,
            palette_yuv: [0; 64],
            enabled: true,
        });
        writer
            .write_subtitle_sample(captions, 125, 300, b"\0\x05Hello")
            .unwrap();
        writer
            .write_subtitle_sample(captions, 525, 375, b"\0\x05Again")
            .unwrap();
        for (i, (name, language)) in [("Original", *b"fra"), ("Dialogue", *b"eng")]
            .into_iter()
            .enumerate()
        {
            let (cookie, packets) =
                alac::encode_alac_packets(&PcmTrack::new(RATE, 1, speech())).unwrap();
            let audio =
                writer.add_audio(mp4::AudioTrackSpec::alac(name, language, RATE, 1, cookie));
            writer.set_audio_default(audio, i == 1);
            if i == 1 {
                writer.set_audio_lead_ms(audio, 17);
            }
            for (data, n) in packets {
                writer
                    .write_audio_sample_with_duration(audio, &data, n)
                    .unwrap();
            }
        }
        for packet in &video.packets {
            writer
                .write_video_sample(&packet.data, packet.keyframe)
                .unwrap();
        }
        writer
            .set_video_durations(&[80, 120, 80, 120, 80, 120, 80, 120, 80, 120])
            .unwrap();
        writer.finish().unwrap();
        let result = studio.call(json!({"source":source,"output":output,"track":1,"workers":3}));
        assert_eq!(result["video_preserved"], true);
        assert_eq!(result["audio_tracks"], 2);
        let old = mp4::read_tracks(&source).unwrap();
        let new = mp4::read_tracks(&output).unwrap();
        assert_eq!(new.len(), 4);
        assert_eq!(old.len(), new.len());
        assert_eq!(mp4::read_chapters(&output).unwrap()[0].label, "Dialogue");
        let mut audio_count = 0;
        for (a, b) in old.iter().zip(&new) {
            assert_eq!(a.handler, b.handler);
            assert_eq!(a.duration_ticks, b.duration_ticks);
            assert_eq!(a.timescale, b.timescale);
            assert_eq!(a.language, b.language);
            assert_eq!(a.name, b.name);
            assert_eq!(a.enabled, b.enabled);
            assert_eq!(a.start_delay_ms, b.start_delay_ms);
            assert_eq!(a.media_start, b.media_start);
            let data = packet_data(&output, b);
            if a.is_video() {
                assert_eq!(a.sample_durations, b.sample_durations);
                assert_eq!(a.composition_offsets, b.composition_offsets);
                assert_eq!(a.sync_samples, b.sync_samples);
                assert_eq!((b.width, b.height), (64, 32));
                assert_eq!(a.color_nclx, b.color_nclx);
                assert_eq!(a.avcc_record, b.avcc_record);
                let mut decoder = BaselineH264Decoder::from_avcc(&b.avcc_record).unwrap();
                assert_eq!(data, packet_data(&source, a));
                for sample in &data {
                    decoder.decode_avcc_sample(sample).unwrap();
                }
            } else if a.is_subtitle() {
                assert_eq!(b.codec, "tx3g");
                assert_eq!(b.sample_durations, [125, 300, 100, 375]);
                assert_eq!(a.sample_durations, b.sample_durations);
                assert_eq!(packet_data(&source, a), data);
            } else if a.is_audio() {
                audio_count += 1;
                if audio_count == 1 {
                    assert_eq!(packet_data(&source, a), data);
                } else {
                    let dry = alac::decode_alac_packets(&b.alac_cookie, &data).unwrap();
                    verify_sound(&speech(), &dry.samples);
                }
            }
        }
        assert_eq!(audio_count, 2);
    }
}

#[test]
fn compressed_movie_keeps_priming_trim_and_aac_packet_timing() {
    let studio = Studio::new();
    let source = studio.0.join("source.mp4");
    let output = studio.0.join("filtered.mp4");
    let mut writer =
        mp4::Mp4Writer::create(&source, 64, 32, 10, &MediaTags::default(), &[]).unwrap();
    let video = pictures();
    writer.set_video_config(video.codec_private);
    for p in video.packets {
        writer.write_video_sample(&p.data, p.keyframe).unwrap();
    }
    let encoder = AacEncoder::new(RATE, 1, 128);
    let mic = writer.add_audio(mp4::AudioTrackSpec::aac(
        "Microphone",
        *b"eng",
        RATE,
        1,
        encoder.audio_specific_config(),
    ));
    writer.set_audio_media_start(mic, 1024).unwrap();
    let frames = encoder.encode_pcm_f32(&speech(), 0);
    let mut left = RATE + 1024;
    for frame in frames {
        let valid = left.min(1024);
        writer
            .write_audio_sample_with_duration(mic, &frame.data, valid)
            .unwrap();
        left -= valid;
    }
    assert_eq!(left, 0);
    writer.finish().unwrap();
    studio.call(json!({"source":source, "output":output, "bitrate_kbps":128, "workers":2}));
    let read = |path: &Path| {
        let tracks = mp4::read_tracks(path).unwrap();
        let t = tracks.iter().find(|t| t.is_audio()).unwrap();
        assert_eq!(t.codec, "mp4a");
        assert_eq!(t.media_start, 1024);
        assert_eq!(t.duration_ticks, u64::from(RATE) + 1024);
        let pcm = aac_lc::decode_audio_with_rate(&packet_data(path, t), 1, RATE).unwrap();
        (
            t.sample_durations.clone(),
            pcm[1024..1024 + RATE as usize].to_vec(),
        )
    };
    let (clock, dry) = read(&source);
    let (output_clock, wet) = read(&output);
    assert_eq!(clock, output_clock);
    verify_sound(&dry, &wet);
}

#[test]
fn signed_movie_preserves_low_bits_in_both_source_byte_orders() {
    let words: Vec<_> = speech()
        .into_iter()
        .map(|x| ((f64::from(x) * 2147483648.0).round() as i32) | 1)
        .collect();
    for little_endian in [false, true] {
        let studio = Studio::new();
        let source = studio.0.join("signed.mov");
        let output = studio.0.join("filtered.mov");
        let mut writer =
            mp4::Mp4Writer::create(&source, 0, 0, 1, &MediaTags::default(), &[]).unwrap();
        writer.set_brand(mp4::Mp4Brand::QuickTime);
        let mic = writer.add_audio(mp4::AudioTrackSpec::pcm(
            "Mic",
            *b"eng",
            RATE,
            1,
            mp4::PcmDepth::Bits32,
        ));
        for chunk in words.chunks(4096) {
            let bytes: Vec<_> = chunk
                .iter()
                .flat_map(|word| {
                    if little_endian {
                        word.to_le_bytes()
                    } else {
                        word.to_be_bytes()
                    }
                })
                .collect();
            writer
                .write_audio_sample_with_duration(mic, &bytes, chunk.len() as u32)
                .unwrap();
        }
        writer.finish().unwrap();
        if little_endian {
            let mut bytes = fs::read(&source).unwrap();
            let endian = bytes
                .windows(10)
                .position(|b| b == b"\0\0\0\x0aenda\0\0")
                .unwrap();
            bytes[endian + 9] = 1;
            fs::write(&source, bytes).unwrap();
        }
        studio.call(json!({"source":source,"output":output,"workers":2}));
        let tracks = mp4::read_tracks(&output).unwrap();
        let track = tracks.iter().find(|t| t.is_audio()).unwrap();
        assert_eq!(track.codec, "in32");
        assert_eq!(track.duration_ticks, u64::from(RATE));
        let bytes = packet_data(&output, track).concat();
        let actual: Vec<_> = bytes
            .chunks_exact(4)
            .map(|b| i32::from_be_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(actual.len(), words.len());
        assert_eq!(&actual[..900], &words[..900]);
        verify_sound(
            &speech(),
            &actual
                .into_iter()
                .map(|s| s as f32 / 2147483648.0)
                .collect::<Vec<_>>(),
        );
    }
}

#[test]
fn floating_point_movie_keeps_low_bits_and_duration_through_the_last_partial_packet() {
    let studio = Studio::new();
    let source = studio.0.join("speech.mov");
    let output = studio.0.join("filtered.mov");
    let input: Vec<_> = speech()
        .into_iter()
        .map(|x| f64::from(x) + 1.0e-11)
        .collect();
    let mut writer = mp4::Mp4Writer::create(&source, 0, 0, 1, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(mp4::Mp4Brand::QuickTime);
    let mic = writer.add_audio(mp4::AudioTrackSpec::pcm(
        "Mic",
        *b"eng",
        RATE,
        1,
        mp4::PcmDepth::Float64,
    ));
    writer.write_pcm_samples_f64(mic, &input).unwrap();
    writer.finish().unwrap();
    studio.call(json!({"source":source,"output":output,"workers":2}));
    let tracks = mp4::read_tracks(&output).unwrap();
    let track = tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(track.pcm.unwrap().depth, mp4::PcmDepth::Float64);
    assert_eq!(track.duration_ticks, u64::from(RATE));
    let actual = track
        .read_pcm_samples_f64(&mut File::open(output).unwrap())
        .unwrap();
    assert_eq!(actual[..900], input[..900]);
    verify_sound(
        &speech(),
        &actual.into_iter().map(|s| s as f32).collect::<Vec<_>>(),
    );
}

#[test]
fn matroska_preserves_picture_and_source_start_with_playable_pcm() {
    let studio = Studio::new();
    let source = studio.0.join("room.mkv");
    let output = studio.0.join("dry.mkv");
    let video = pictures();
    let audio = mkv::MkvAudioTrack {
        codec_id: "A_PCM/FLOAT/IEEE".into(),
        codec_private: vec![],
        sample_rate: RATE,
        channels: 1,
        bit_depth: 32,
        language: *b"eng",
        name: "Microphone".into(),
        default_track: true,
        codec_delay_ns: 0,
        packets: speech()
            .chunks(600)
            .enumerate()
            .map(|(i, s)| mkv::MkvPacket {
                timestamp_ms: i as u64 * 25 + 13,
                duration_ms: 25,
                keyframe: true,
                data: s.iter().flat_map(|v| v.to_le_bytes()).collect(),
            })
            .collect(),
    };
    mkv::write_mkv(&source, Some(&video), &[audio]).unwrap();
    studio.call(json!({"source":source,"output":output,"workers":2}));
    let old = mkv::read_mkv_media(&source).unwrap();
    let new = mkv::read_mkv_media(&output).unwrap();
    assert_eq!(old.tracks.len(), new.tracks.len());
    assert_eq!(old.blocks.len(), new.blocks.len());
    let mut samples = Vec::new();
    let mut decoder = BaselineH264Decoder::from_avcc(&video.codec_private).unwrap();
    for (a, b) in old.blocks.iter().zip(&new.blocks) {
        assert_eq!(a.pts_ms, b.pts_ms);
        assert_eq!(a.track_number, b.track_number);
        if b.track_number == new.tracks[0].track_number {
            assert_eq!(a.data, b.data);
            decoder.decode_avcc_sample(&b.data).unwrap();
        } else {
            samples.extend(
                b.data
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap())),
            );
        }
    }
    verify_sound(&speech(), &samples);
}

#[test]
fn matroska_keeps_submillisecond_ticks_laced_alternates_and_wide_pcm() {
    let studio = Studio::new();
    let source = studio.0.join("session.mka");
    let output = studio.0.join("speech.mka");
    let wide: Vec<f64> = speech()
        .into_iter()
        .map(|s| f64::from(s) + 1.0e-11)
        .collect();
    let audio = |laced: bool| mkv::MkvAudioTrack {
        codec_id: "A_PCM/FLOAT/IEEE".into(),
        codec_private: vec![],
        sample_rate: RATE,
        channels: 1,
        bit_depth: 64,
        language: *b"eng",
        name: if laced { "Alternate" } else { "Main" }.into(),
        default_track: !laced,
        codec_delay_ns: 0,
        packets: wide
            .chunks(600)
            .enumerate()
            .map(|(i, s)| {
                let mut data = if laced { vec![1] } else { Vec::new() };
                data.extend(s.iter().flat_map(|x| x.to_le_bytes()));
                mkv::MkvPacket {
                    timestamp_ms: i as u64 * 50 + u64::from(!laced),
                    duration_ms: 50,
                    keyframe: true,
                    data,
                }
            })
            .collect(),
    };
    mkv::write_mkv(&source, None, &[audio(true), audio(false)]).unwrap();
    // Each tick is half a millisecond. The alternate packs two equal-length
    // frames in each SimpleBlock. Both changes leave element sizes intact.
    let index = mkv::index_mkv_media(&source).unwrap();
    let mut bytes = fs::read(&source).unwrap();
    let scale = bytes
        .windows(7)
        .position(|p| p == [0x2a, 0xd7, 0xb1, 0x83, 0x0f, 0x42, 0x40])
        .unwrap();
    bytes[scale + 4..scale + 7].copy_from_slice(&500000u32.to_be_bytes()[1..]);
    let flag = bytes.windows(3).position(|p| p == [0x9c, 0x81, 0]).unwrap();
    bytes[flag + 2] = 1;
    for block in index.blocks.iter().filter(|b| b.track_number == 1) {
        bytes[block.payload_offset as usize - 1] |= 0x04;
    }
    fs::write(&source, bytes).unwrap();
    studio.call(json!({"source":source,"output":output,"track":1,"workers":2}));
    let read = |path: &Path| {
        let mut other = Vec::new();
        let mut main = Vec::new();
        let meta = mkv::stream_source_blocks(path, |_, block, raw| {
            if block.track_number == 1 {
                assert_eq!(block.frames.len(), 2);
                other.push((raw.ticks(), block.frames.concat()));
            } else {
                assert_eq!(raw.ticks(), (main.len() / 600) as u64 * 50 + 1);
                main.extend(
                    block.frames[0]
                        .chunks_exact(8)
                        .map(|b| f64::from_le_bytes(b.try_into().unwrap())),
                );
            }
            Ok(true)
        })
        .unwrap();
        assert_eq!(meta.timestamp_scale, 500000);
        assert_eq!(meta.tracks[1].bit_depth, 64);
        assert_eq!(other.len(), 40);
        (other, main, meta.duration_ms)
    };
    let (before, original, duration) = read(&source);
    let (after, filtered, new_duration) = read(&output);
    assert_eq!(before, after);
    assert_eq!(duration, new_duration);
    assert_eq!(original[..900], filtered[..900]);
    verify_sound(
        &speech(),
        &filtered.into_iter().map(|s| s as f32).collect::<Vec<_>>(),
    );
}

#[test]
fn widget_and_schema_have_the_same_runtime_controls() {
    let descriptor: Value = serde_json::from_str(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .unwrap();
    assert_eq!(
        descriptor["content_digest"],
        disc_library::sdi_widgets::canonical_digest(&descriptor)
    );
    let studio = Studio::new();
    movie_rpc::enable_mcp_settings(&studio.0);
    let (_server, port, key) = movie_rpc::start_serve(&studio.0);
    let catalog = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let schema = &catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == NAME)
        .unwrap()["inputSchema"];
    let form = &descriptor["controls"][NAME];
    let keys: std::collections::BTreeSet<_> = form["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.as_str().unwrap().split(':').next().unwrap())
        .collect();
    let props = schema["properties"].as_object().unwrap();
    assert_eq!(
        keys,
        props
            .keys()
            .map(String::as_str)
            .filter(|k| !matches!(*k, "action" | "input"))
            .collect()
    );
    assert_eq!(form["actions"], props["action"]["enum"]);
}
