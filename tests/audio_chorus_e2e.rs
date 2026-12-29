// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Public chorus commands and a live, isolated loopback server. Fixtures are
//! playable PCM, lossless audio and movies made with the product's encoders.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::audio_codecs::{flac, PcmTrack};
use disc_library::media_pipeline::{analysis, mp4};
use movie_rpc::{enable_mcp_settings, rpc_call, start_serve, tool_call};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Session(PathBuf);

impl Session {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("chorus-{name}-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn cli(&self, args: &[&str], ok: bool) -> String {
        let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args(args)
            .output()
            .unwrap();
        let output = String::from_utf8(result.stdout).unwrap();
        let error = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.success(), ok, "{args:?}: {output} {error}");
        if ok {
            output
        } else {
            format!("{output}{error}")
        }
    }
    fn run(&self, args: &[&str]) -> Value {
        let output = self.cli(args, true);
        serde_json::from_str(&output).unwrap_or_else(|e| panic!("{output}: {e}"))
    }
    fn chorus(&self, request: Value) -> Value {
        self.run(&["--audio-chorus", &request.to_string()])
    }
    fn probe(&self, path: &Path) -> Value {
        self.run(&["--audio-master-check", path.to_str().unwrap()])
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn chunk(wave: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    wave.extend(tag);
    wave.extend((data.len() as u32).to_le_bytes());
    wave.extend(data);
    if data.len() % 2 != 0 {
        wave.push(0);
    }
}

fn wave(path: &Path, channels: u16, bits: u16, frames: usize) -> Vec<u8> {
    let stride = channels * (bits / 8);
    let mut fmt = Vec::new();
    fmt.extend(if bits == 64 { 0xfffeu16 } else { 1u16 }.to_le_bytes());
    fmt.extend(channels.to_le_bytes());
    fmt.extend(48000u32.to_le_bytes());
    fmt.extend((48000 * u32::from(stride)).to_le_bytes());
    fmt.extend(stride.to_le_bytes());
    fmt.extend(bits.to_le_bytes());
    if bits == 64 {
        fmt.extend(22u16.to_le_bytes());
        fmt.extend(bits.to_le_bytes());
        fmt.extend(0x60fu32.to_le_bytes());
        fmt.extend([3, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]);
    }
    let mut bytes = b"RIFF\0\0\0\0WAVE".to_vec();
    chunk(&mut bytes, b"fmt ", &fmt);
    let mut cue = vec![0; 28];
    cue[0] = 1;
    cue[4] = 1;
    cue[12..16].copy_from_slice(b"data");
    cue[24..28].copy_from_slice(&1200u32.to_le_bytes());
    chunk(&mut bytes, b"cue ", &cue);
    let mut data = Vec::new();
    for n in 0..frames {
        let tone = 0.19 * (std::f64::consts::TAU * n as f64 * 313.0 / 48_000.0).sin();
        for channel in 0..channels {
            let value = if channel < 2 { tone } else { 0.0 };
            match bits {
                16 => data.extend(((value * 32768.0) as i16).to_le_bytes()),
                32 => data.extend(((value * 2147483648.0) as i32).to_le_bytes()),
                64 => data.extend(value.to_le_bytes()),
                _ => unreachable!(),
            }
        }
    }
    chunk(&mut bytes, b"data", &data);
    let len = (bytes.len() - 8) as u32;
    bytes[4..8].copy_from_slice(&len.to_le_bytes());
    fs::write(path, &bytes).unwrap();
    bytes
}

#[test]
fn positional_cli_mono_matches_json_with_any_worker_count() {
    let dir = Session::new("mono");
    let source = dir.0.join("dry.wav");
    let wet = dir.0.join("chorus.wav");
    let original = wave(&source, 1, 16, 48000);
    let result = dir.run(&[
        "--audio-chorus",
        source.to_str().unwrap(),
        wet.to_str().unwrap(),
        "--voices",
        "5",
        "--delay-ms",
        "14.625",
        "--rate-hz",
        "1.25",
        "--depth-ms",
        "5.5",
        "--stereo-spread",
        "0.625",
        "--feedback",
        "-0.15",
        "--mix",
        "0.375",
        "--format",
        "wav",
        "--track",
        "0",
        "--workers",
        "1",
        "--resource-mode",
        "standard",
    ]);
    assert_eq!(result["workers_used"], 1);
    let output = fs::read(&wet).unwrap();
    assert_eq!(original.len(), output.len());
    assert_ne!(original, output);
    assert_eq!(fs::read(&source).unwrap(), original);
    let decoded = dir.probe(&wet);
    assert_eq!(decoded["channels"], 1);
    assert_eq!(decoded["sample_rate"], 48000);
    assert_eq!(decoded["frames"], 48000);
    assert!(decoded["loudness"]["sample_peak"].as_f64().unwrap() > -45.0);
    let available = std::thread::available_parallelism().unwrap().get();
    for (mode, workers) in [
        ("standard", 0),
        ("performance", 3),
        ("yolo", 0),
        ("yolo", 2),
        ("standard", available + 1),
    ] {
        let other = dir.0.join("other.wav");
        let report = dir.chorus(json!({
            "source":source,"output":other,"voices":5,"delay_ms":14.625,"rate_hz":1.25,
            "depth_ms":5.5,"stereo_spread":0.625,"feedback":-0.15,"mix":0.375,
            "workers":workers,"resource_mode":mode,"overwrite":true
        }));
        assert_eq!(report["resource_mode"], mode);
        if workers != 0 {
            assert_eq!(report["workers_used"], workers);
        } else if mode == "yolo" {
            assert_eq!(report["workers_used"], available);
        } else if available > 1 {
            assert!(report["workers_used"].as_u64().unwrap() > 1);
        }
        assert_eq!(fs::read(other).unwrap(), output);
    }
}

#[test]
fn precision_channel_mask_and_cues_survive_multichannel_chorus() {
    let dir = Session::new("precision");
    for (channels, bits) in [(6, 64), (2, 32)] {
        let source = dir.0.join(format!("track-{bits}.wav"));
        let wet = dir.0.join("output.wav");
        let input = wave(&source, channels, bits, 5003);
        dir.chorus(json!({"source":source,"output":wet,"mix":0,"overwrite":true}));
        assert_eq!(fs::read(&wet).unwrap(), input);
        dir.chorus(
            json!({"source":source,"output":wet,"mix":0.5,"stereo_spread":1,
            "delay_ms":5,"depth_ms":2,"voices":4,"overwrite":true}),
        );
        let output = fs::read(&wet).unwrap();
        let start = input.len() - 5003 * usize::from(channels * bits / 8);
        assert_eq!(input[..start], output[..start]);
        assert_ne!(input[start..], output[start..]);
        if bits == 64 {
            let sample = |off: usize| {
                f64::from_le_bytes(output[start + off..start + off + 8].try_into().unwrap())
            };
            assert_eq!(
                sample(48),
                f64::from_le_bytes(input[start + 48..start + 56].try_into().unwrap()) * 0.5
            );
            let mut distinct = false;
            for frame in 0..5003 {
                distinct |= sample(frame * 48) != sample(frame * 48 + 8);
                for ch in 2..6 {
                    assert_eq!(sample(frame * 48 + ch * 8), 0.0);
                }
            }
            assert!(distinct);
        }
        let probe = dir.probe(&wet);
        assert_eq!(probe["channels"], channels);
        assert_eq!(probe["frames"], 5003);
    }
}

#[test]
fn saved_settings_yield_to_explicit_values_and_never_persist_replacement_consent() {
    let dir = Session::new("settings");
    let source = dir.0.join("source.wav");
    wave(&source, 2, 16, 4800);
    dir.run(&[
        "--settings-set",
        r#"audio_chorus={"voices":7,"delay_ms":12,"feedback":0.12,"mix":0.25}"#,
    ]);
    dir.run(&["--settings-set", "audio_chorus.rate_hz=1.7"]);
    dir.run(&["--settings-set", "audio_chorus.voices=6"]);
    for bad in [
        "audio_chorus.mix=1.1",
        "audio_chorus.feedback=1",
        "audio_chorus.voices=0",
        r#"audio_chorus={"overwrite":true}"#,
        r#"audio_chorus={"track":1}"#,
        r#"audio_chorus={"depth_ms":5,"delay_ms":2}"#,
        r#"audio_chorus={"voice":2}"#,
    ] {
        dir.cli(&["--settings-set", bad], false);
    }
    let output = dir.0.join("mix.flac");
    let result = dir.chorus(json!({"source":source,"output":output,"mix":0.67}));
    assert_eq!(result["mix"], 0.67);
    assert_eq!(result["delay_ms"], 12.0);
    assert_eq!(result["feedback"], 0.12);
    assert_eq!(result["voices"], 6);
    assert_eq!(result["rate_hz"], 1.7);
    let audio = flac::decode_flac(&fs::read(output).unwrap()).unwrap();
    assert_eq!(audio.frames(), 4800);
    assert!(audio.samples.iter().any(|sample| sample.abs() > 0.05));
    let again = dir.chorus(json!({"source":source,"output":dir.0.join("again.wav"),"voices":2}));
    assert_eq!(again["mix"], 0.25);
    assert_eq!(again["voices"], 2);
}

#[test]
fn scoped_failures_leave_source_existing_output_and_budget_intact() {
    let dir = Session::new("failure");
    let source = dir.0.join("dry.wav");
    let dry = wave(&source, 1, 16, 48000);
    let output = dir.0.join("existing.wav");
    let existing = wave(&output, 2, 16, 6000);
    let invalid = dir.0.join("invalid.wav");
    fs::write(&invalid, &dry[..100]).unwrap();
    for mut request in [
        json!({"source":dir.0.join("absent.wav")}),
        json!({"source":invalid}),
        json!({"voices":0}),
        json!({"voices":2.5}),
        json!({"feedback":-1.0}),
        json!({"mix":1.01}),
        json!({"rate_hz":-1}),
        json!({"depth_ms":7,"delay_ms":4}),
        json!({"track":1}),
        json!({"format":"mp3"}),
        json!({"unknown":1}),
        json!({"workers":-1}),
        json!({"bitrate_kbps":160}),
        json!({"overwrite":false}),
        json!({"output":source}),
    ] {
        let obj = request.as_object_mut().unwrap();
        obj.entry("source").or_insert(json!(source));
        obj.entry("output").or_insert(json!(output));
        obj.entry("overwrite").or_insert(json!(true));
        dir.cli(&["--audio-chorus", &request.to_string()], false);
        assert_eq!(fs::read(&output).unwrap(), existing);
        assert_eq!(fs::read(&source).unwrap(), dry);
    }
    let alias = dir.0.join("alias.wav");
    fs::hard_link(&source, &alias).unwrap();
    dir.cli(
        &[
            "--audio-chorus",
            &json!({"source":source,"output":alias,"overwrite":true}).to_string(),
        ],
        false,
    );
    assert_eq!(fs::read(&alias).unwrap(), dry);
    dir.run(&["--settings-set", "memory_budget.ceiling_bytes=65536"]);
    let request = json!({"source":source,"output":output,"overwrite":true});
    let err = dir.cli(&["--audio-chorus", &request.to_string()], false);
    assert!(err.contains("memory budget"), "{err}");
    assert_eq!(fs::read(&output).unwrap(), existing);
    let result = dir.chorus(json!({"source":source,"output":output,"overwrite":true,"workers":2,"resource_mode":"yolo"}));
    assert_eq!(result["workers_used"], 2);
    let finished = fs::read(&output).unwrap();
    assert_ne!(finished, existing);
    dir.cli(&["--audio-chorus", &request.to_string()], false);
    assert_eq!(fs::read(&output).unwrap(), finished);
    assert!(fs::read_dir(&dir.0).unwrap().all(|entry| !entry
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".chorus-")));
}

#[test]
fn served_chorus_exposes_the_contract_and_recovers_on_the_same_connection_endpoint() {
    let dir = Session::new("rpc");
    let source = dir.0.join("programme.flac");
    let output = dir.0.join("chorus.flac");
    let audio = PcmTrack::new(
        44100,
        2,
        (0..44100)
            .flat_map(|i| {
                let sample = (i as f32 * 0.063).sin() * 0.12;
                [sample, sample]
            })
            .collect(),
    );
    fs::write(&source, flac::encode_flac(&audio).unwrap()).unwrap();
    enable_mcp_settings(&dir.0);
    let (_server, port, key) = start_serve(&dir.0);
    let tools = rpc_call(port, &key, "tools/list", json!({}));
    let schema = &tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "audio_chorus")
        .unwrap()["inputSchema"];
    let props = &schema["properties"];
    for name in [
        "source",
        "output",
        "voices",
        "delay_ms",
        "depth_ms",
        "rate_hz",
        "feedback",
        "mix",
        "stereo_spread",
        "track",
        "workers",
        "resource_mode",
        "format",
        "bitrate_kbps",
        "overwrite",
    ] {
        assert!(props[name].is_object(), "{name} missing from {props}");
    }
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(props["voices"]["minimum"], 1);
    assert!(props["voices"].get("maximum").is_none());
    assert!(props["workers"].get("maximum").is_none());
    assert_eq!(props["feedback"]["exclusiveMaximum"], 1);
    let mut request = json!({"source":source, "output":output, "delay_ms":14.25, "depth_ms":2.3,
        "voices":4,"rate_hz":0.65, "feedback":0.2,"stereo_spread":0.8,"mix":0.42,"workers":3});
    let report = tool_call(port, &key, "audio_chorus", request.clone());
    assert_eq!(report["workers_used"], 3);
    let original_result = fs::read(&output).unwrap();
    let processed = flac::decode_flac(&original_result).unwrap();
    assert_eq!(
        (
            processed.frames(),
            processed.channels,
            processed.sample_rate
        ),
        (44100, 2, 44100)
    );
    assert!(processed
        .samples
        .chunks_exact(2)
        .any(|f| (f[0] - f[1]).abs() > 0.01));
    for (bad, key_name) in [
        (json!({"source":dir.0.join("missing.wav")}), "missing.wav"),
        (json!({"voices":0}), "voices"),
        (json!({"feedback":1}), "feedback"),
        (json!({"foo":1}), "foo"),
    ] {
        let mut args = request.clone();
        args.as_object_mut()
            .unwrap()
            .extend(bad.as_object().unwrap().clone());
        args["overwrite"] = json!(true);
        let result = rpc_call(
            port,
            &key,
            "tools/call",
            json!({"name":"audio_chorus","arguments":args}),
        );
        assert_eq!(result["isError"], true, "{result}");
        assert!(
            result["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains(key_name),
            "{result}"
        );
        assert_eq!(fs::read(&output).unwrap(), original_result);
    }
    let other = dir.0.join("independent.wav");
    let measured = tool_call(
        port,
        &key,
        "audio_loudness",
        json!({"source":source,"output":other}),
    );
    assert_eq!(measured["audio_tracks"], 1);
    let retry = dir.0.join("retry.flac");
    request["output"] = json!(retry);
    tool_call(port, &key, "audio_chorus", json!({"input":request.clone()}));
    assert_eq!(fs::read(retry).unwrap(), original_result);
    let local = dir.0.join("local.flac");
    request["output"] = json!(local);
    dir.chorus(request);
    assert_eq!(fs::read(local).unwrap(), original_result);
}

#[test]
fn served_and_cli_movie_soundtracks_retain_playable_video_and_change_the_audio() {
    use disc_library::media_pipeline::{
        aac::AacEncoder,
        compute::ComputeTopology,
        h264::RealH264Encoder,
        mp4::{AudioTrackSpec, Mp4Writer},
        types::{MediaTags, MemoryPolicy},
    };
    let dir = Session::new("movie");
    let movie = dir.0.join("programme.mp4");
    let mut writer = Mp4Writer::create(&movie, 64, 48, 25, &MediaTags::default(), &[]).unwrap();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::new(64, 48, 25, 1000);
    writer.set_video_config(encoder.avcc_record());
    for frame in 0..50 {
        let mut y = [64; 64 * 48];
        for row in y.chunks_exact_mut(64).skip(16).take(16) {
            row[frame..frame + 12].fill(200);
        }
        let (sample, _) = encoder.encode_yuv420p(
            &topology,
            &y,
            &[128; 32 * 24],
            &[128; 32 * 24],
            frame as u64 * 40000,
            frame % 25 == 0,
        );
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    let aac = AacEncoder::new(48000, 2, 192);
    let sound = writer.add_audio(AudioTrackSpec::aac(
        "Main",
        *b"eng",
        48000,
        2,
        aac.audio_specific_config(),
    ));
    writer.set_audio_frame_samples(sound, 1024);
    let pcm: Vec<f32> = (0..96000)
        .flat_map(|i| {
            let v = 0.11 * (i as f32 * 0.045).sin();
            [v, v]
        })
        .collect();
    for packet in aac.encode_pcm_f32(&pcm, 0) {
        writer.write_audio_sample(sound, &packet.data).unwrap();
    }
    writer.finish().unwrap();
    enable_mcp_settings(&dir.0);
    let (_server, port, key) = start_serve(&dir.0);
    let dry = dir.probe(&movie);
    let output = dir.0.join("chorus.mp4");
    let result = tool_call(
        port,
        &key,
        "audio_chorus",
        json!({
            "source":movie,"output":output,"voices":5,"mix":0.6, "depth_ms":3.8,"workers":3
        }),
    );
    assert_eq!(result["video_preserved"], true);
    let input_tracks = mp4::read_tracks(&movie).unwrap();
    let output_tracks = mp4::read_tracks(&output).unwrap();
    let original = input_tracks.iter().find(|t| t.is_video()).unwrap();
    let changed = output_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!((changed.width, changed.height), (64, 48));
    assert_eq!(original.duration_ticks, changed.duration_ticks);
    assert_eq!(original.timescale, changed.timescale);
    assert_eq!(original.composition_offsets, changed.composition_offsets);
    assert_eq!(original.sample_durations, changed.sample_durations);
    assert_eq!(original.avcc_record, changed.avcc_record);
    let mut src = fs::File::open(&movie).unwrap();
    let mut dst = fs::File::open(&output).unwrap();
    assert_eq!(original.sizes.len(), 50);
    for n in 0..original.sizes.len() {
        assert_eq!(
            mp4::read_sample(&mut src, original, n).unwrap(),
            mp4::read_sample(&mut dst, changed, n).unwrap()
        );
    }
    assert_eq!(
        analysis::count_decoded_frames_software_with_progress(&output, None, 0).unwrap() as usize,
        original.sizes.len()
    );
    let processed = dir.probe(&output);
    for field in ["has_video", "frames", "sample_rate", "channels"] {
        assert_eq!(dry[field], processed[field], "{field}");
    }
    assert_ne!(
        dry["loudness"]["sample_peak"],
        processed["loudness"]["sample_peak"]
    );
    let original_audio = input_tracks.iter().find(|t| t.is_audio()).unwrap();
    let bypass = dir.0.join("dry.mp4");
    dir.chorus(json!({"source":movie,"output":bypass,"mix":0}));
    let copy_tracks = mp4::read_tracks(&bypass).unwrap();
    let copy = copy_tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(copy.codec, original_audio.codec);
    assert_eq!(copy.sizes, original_audio.sizes);
    assert_eq!(copy.sample_durations, original_audio.sample_durations);
    let mut bypass_file = fs::File::open(&bypass).unwrap();
    for i in 0..original_audio.sizes.len() {
        assert_eq!(
            mp4::read_sample(&mut src, original_audio, i).unwrap(),
            mp4::read_sample(&mut bypass_file, copy, i).unwrap()
        );
    }
    let delivery = dir.0.join("delivery.mp4");
    let report = dir.run(&[
        "--audio-chorus",
        movie.to_str().unwrap(),
        delivery.to_str().unwrap(),
        "--bitrate-kbps",
        "160",
        "--track",
        "0",
        "--workers",
        "2",
        "--yolo",
    ]);
    assert_eq!(report["bitrate_kbps"], 160);
    assert_eq!(report["workers_used"], 2);
    assert_eq!(report["resource_mode"], "yolo");
    let delivery_tracks = mp4::read_tracks(&delivery).unwrap();
    let audio = delivery_tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(audio.codec, "mp4a");
    assert_eq!(audio.media_start, original_audio.media_start + 1024);
    assert_eq!(
        audio.duration_ticks - audio.media_start,
        original_audio.duration_ticks - original_audio.media_start
    );
    assert_eq!(audio.start_delay_ticks, original_audio.start_delay_ticks);
    assert_ne!(
        dir.probe(&delivery)["loudness"]["sample_peak"],
        dry["loudness"]["sample_peak"]
    );
    let audio_only = dir.0.join("unrelated.wav");
    let original_wave = wave(&audio_only, 2, 16, 5000);
    dir.cli(
        &[
            "--audio-chorus",
            &json!({"source":movie,"output":audio_only,"overwrite":true}).to_string(),
        ],
        false,
    );
    assert_eq!(fs::read(&audio_only).unwrap(), original_wave);
    let mkv = dir.0.join("chorus.mkv");
    dir.chorus(json!({"source":output,"output":mkv,"workers":2,"feedback":0.2}));
    let matroska = dir.probe(&mkv);
    assert_eq!(matroska["has_video"], true);
    assert_eq!(matroska["frames"], processed["frames"]);
    let next = dir.0.join("second.mkv");
    dir.chorus(json!({"source":mkv,"output":next,"workers":3,"mix":0.6}));
    let check = dir.probe(&next);
    assert_eq!(check["has_video"], true);
    assert_eq!(check["frames"], matroska["frames"]);
    assert_ne!(
        check["loudness"]["sample_peak"],
        matroska["loudness"]["sample_peak"]
    );
    let pictures = |file: &Path| {
        disc_library::media_pipeline::mkv::extract_mkv_video(file)
            .unwrap()
            .unwrap()
            .packets
            .into_iter()
            .map(|p| (p.timestamp_ms, p.duration_ms, p.data))
            .collect::<Vec<_>>()
    };
    assert!(pictures(&mkv) == pictures(&next));
    let existing = fs::read(&output).unwrap();
    dir.cli(
        &[
            "--audio-chorus",
            &json!({"source":movie,"output":output,"overwrite":true,"track":19}).to_string(),
        ],
        false,
    );
    assert_eq!(fs::read(output).unwrap(), existing);
}

#[test]
fn matroska_preserves_delayed_tracks_subtitles_and_chapters() {
    use disc_library::media_pipeline::{
        mkv::{self, MkvTrackKind, MkvTrackSpec, MkvWriter},
        types::{MarkerKind, MarkerSpan},
    };
    let dir = Session::new("tracks");
    let original = dir.0.join("original.mkv");
    let processed = dir.0.join("edited.mkv");
    let mut tracks = Vec::new();
    for n in [1, 2, 3] {
        let caption = n == 2;
        tracks.push(MkvTrackSpec {
            track_number: n,
            codec_id: if caption {
                "S_TEXT/UTF8"
            } else {
                "A_PCM/FLOAT/IEEE"
            }
            .into(),
            codec_private: vec![],
            language: if n == 3 { *b"eng" } else { *b"spa" },
            name: ["Ambience", "Captions", "Dialogue"][n as usize - 1].into(),
            default_track: n == 3,
            kind: if caption {
                MkvTrackKind::Subtitle
            } else {
                MkvTrackKind::Audio {
                    sample_rate: 48_000,
                    channels: 1,
                }
            },
        });
    }
    let mut movie = MkvWriter::create(&original, "Harbour", &tracks).unwrap();
    movie.write_subtitle(2, 0, 700, b"Harbour at dusk").unwrap();
    for n in 0..40 {
        let packet = (n * 960..(n + 1) * 960)
            .flat_map(|i| ((i as f32 * 0.03).sin() * 0.2).to_le_bytes())
            .collect::<Vec<_>>();
        movie.write_block(1, n * 20, true, &packet).unwrap();
        movie
            .write_block_with_duration(3, n * 20 + 15, Some(20), true, &packet)
            .unwrap();
    }
    let chapter = MarkerSpan {
        start_ms: 0,
        end_ms: 815,
        kind: MarkerKind::Chapter,
        label: "Evening".into(),
    };
    movie.finish_with_chapters(Some(815), &[chapter]).unwrap();
    let result = dir.chorus(json!({"source":original,"output":processed,"track":1}));
    assert_eq!(result["audio_tracks"], 2);
    assert_eq!(result["tracks"][0]["default"], false);
    assert_eq!(result["tracks"][1]["default"], true);
    let before = mkv::read_mkv_media(&original).unwrap();
    let after = mkv::read_mkv_media(&processed).unwrap();
    assert_eq!(after.tracks.len(), 3);
    assert_eq!(after.duration_ms, before.duration_ms);
    assert_eq!(after.chapters[0].label, "Evening");
    assert_eq!(after.chapters[0].start_ms, before.chapters[0].start_ms);
    assert_eq!(after.chapters[0].end_ms, before.chapters[0].end_ms);
    assert_eq!(after.blocks.len(), 81);
    for (a, b) in before.blocks.iter().zip(&after.blocks) {
        assert_eq!(
            (a.track_number, a.pts_ms, a.duration_ms, a.keyframe),
            (b.track_number, b.pts_ms, b.duration_ms, b.keyframe)
        );
        assert_eq!(a.data.len(), b.data.len());
        assert_eq!(a.data != b.data, a.track_number == 3);
    }
    let dry = dir.0.join("dry.mkv");
    dir.chorus(json!({"source":original,"output":dry,"mix":0}));
    let copy = mkv::read_mkv_media(&dry).unwrap();
    assert_eq!(before.blocks.len(), copy.blocks.len());
    assert!(before
        .blocks
        .iter()
        .zip(copy.blocks)
        .all(|(a, b)| a.data == b.data));
}
