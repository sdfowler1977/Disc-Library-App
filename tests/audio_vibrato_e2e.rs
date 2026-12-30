//! The product binary is the only child process. Media encoding, decoding,
//! pitch measurements and loopback RPC all run in the project.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::media_pipeline::{
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, RealH264Encoder},
    mkv,
    mp4::{self, AudioTrackSpec, Mp4Writer, PcmDepth},
    types::{MarkerKind, MarkerSpan, MemoryPolicy},
};
use serde_json::{json, Value};
use std::f64::consts::TAU;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const RATE: usize = 48000;
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("vibrato-{name}-{}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn cli(&self, args: &[&str], success: bool) -> String {
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args(args)
            .output()
            .unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(
            output.status.success(),
            success,
            "{args:?} {stdout} {stderr}"
        );
        if success {
            stdout
        } else {
            format!("{stdout} {stderr}")
        }
    }

    fn render(&self, request: Value) -> Value {
        serde_json::from_str(&self.cli(&["--audio-vibrato", &request.to_string()], true)).unwrap()
    }

    fn check(&self, file: &Path, channels: usize, video: bool) {
        let info: Value = serde_json::from_str(
            &self.cli(&["--audio-master-check", file.to_str().unwrap()], true),
        )
        .unwrap();
        assert_eq!(info["channels"], channels, "{info}");
        assert_eq!(info["has_video"], video, "{info}");
        assert!(
            info["loudness"]["sample_peak"].as_f64().unwrap() > -45.0,
            "{info}"
        );
    }

    fn staging(&self) -> bool {
        fs::read_dir(&self.0).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".vibrato-")
        })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tone(frame: usize) -> f64 {
    (TAU * 1000.0 * frame as f64 / RATE as f64).sin() * 0.5
}

fn wave(path: &Path, channels: u16, frames: usize, float: bool) -> Vec<u8> {
    let stride: u16 = if float { 8 } else { 2 };
    let align = channels * stride;
    let mut bytes = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
    bytes.extend(40u32.to_le_bytes());
    bytes.extend(0xfffeu16.to_le_bytes());
    bytes.extend(channels.to_le_bytes());
    bytes.extend((RATE as u32).to_le_bytes());
    bytes.extend((RATE as u32 * u32::from(align)).to_le_bytes());
    bytes.extend(align.to_le_bytes());
    bytes.extend((stride * 8).to_le_bytes());
    bytes.extend(22u16.to_le_bytes());
    bytes.extend((stride * 8).to_le_bytes());
    bytes.extend(
        match channels {
            1 => 4u32,
            2 => 3,
            6 => 0x60f,
            _ => 0,
        }
        .to_le_bytes(),
    );
    bytes.extend([
        if float { 3 } else { 1 },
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
    bytes.extend(b"cue ");
    bytes.extend(28u32.to_le_bytes());
    bytes.extend(1u32.to_le_bytes());
    bytes.extend(7u32.to_le_bytes());
    bytes.extend(100u32.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend([0; 8]);
    bytes.extend(100u32.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend((frames as u32 * u32::from(align)).to_le_bytes());
    for frame in 0..frames {
        for channel in 0..channels {
            let sample = if channel == 3 { 0.0 } else { tone(frame) };
            if float {
                bytes.extend(sample.to_le_bytes());
            } else {
                bytes.extend(((sample * 32768.0).round() as i16).to_le_bytes());
            }
        }
    }
    let len = (bytes.len() - 8) as u32;
    bytes[4..8].copy_from_slice(&len.to_le_bytes());
    fs::write(path, &bytes).unwrap();
    bytes
}

const PCM_START: usize = 104;

fn frequency(samples: &[f64], center: usize) -> f64 {
    let mut crossings = Vec::new();
    for i in center - 360..center + 360 {
        if samples[i] <= 0.0 && samples[i + 1] > 0.0 {
            crossings.push(i as f64 - samples[i] / (samples[i + 1] - samples[i]));
        }
    }
    assert!(crossings.len() > 10);
    (crossings.len() - 1) as f64 * RATE as f64 / (crossings.last().unwrap() - crossings[0])
}

#[test]
fn pitch_in_cents_and_phase_are_measurable_in_the_delivered_audio() {
    let dir = Scratch::new("pitch");
    let source = dir.0.join("tone.wav");
    let bytes = wave(&source, 2, RATE, true);
    let output = dir.0.join("modulated.wav");
    let response = dir.render(json!({"source":source,"output":output,"depth_cents":100,
        "phase_deg":90,"rate_hz":5,"stereo_offset_deg":180,"buffer_frames":997}));
    assert_eq!(response["tracks"][0]["frames"], RATE);
    assert_eq!(response["latency_compensated"], true);
    assert!(response["latency_frames"].as_u64().unwrap() > 0);
    if std::thread::available_parallelism().unwrap().get() > 1 {
        assert!(response["workers_used"].as_u64().unwrap() > 1, "{response}");
    }
    let result = fs::read(&output).unwrap();
    assert_eq!(bytes.len(), result.len());
    assert_eq!(bytes[..PCM_START], result[..PCM_START]);
    for channel in 0..2 {
        let samples: Vec<_> = result[PCM_START..]
            .chunks_exact(16)
            .map(|pair| f64::from_le_bytes(pair[channel * 8..channel * 8 + 8].try_into().unwrap()))
            .collect();
        let high = frequency(&samples, RATE / 5);
        let low = frequency(&samples, RATE * 3 / 10);
        let span = 1200.0 * (high / low).log2();
        let expected = if channel == 0 { 200.0 } else { -200.0 };
        assert!(
            (span - expected).abs() < 3.0,
            "{channel} {high} {low} {span}"
        );
        assert!((frequency(&samples, RATE * 2 / 5) - high).abs() < 0.01);
    }
    dir.check(&output, 2, false);
    let other = dir.0.join("serial.wav");
    dir.cli(
        &[
            "--audio-vibrato",
            source.to_str().unwrap(),
            other.to_str().unwrap(),
            "--waveform",
            "sine",
            "--rate-hz",
            "5",
            "--depth-cents",
            "100",
            "--phase-deg",
            "90",
            "--fade-in-ms",
            "0",
            "--mix",
            "1",
            "--stereo-offset-deg",
            "180",
            "--square-smoothing",
            "0.1",
            "--workers",
            "1",
            "--resource-mode",
            "performance",
            "--track",
            "0",
            "--buffer-frames",
            "71",
            "--bitrate-kbps",
            "0",
            "--format",
            "wav",
            "--overwrite",
        ],
        true,
    );
    assert_eq!(fs::read(other).unwrap(), result);
}

#[test]
fn saved_controls_multichannel_dry_identity_and_explicit_workers() {
    let dir = Scratch::new("settings");
    let source = dir.0.join("surround.wav");
    let output = dir.0.join("surround-wet.wav");
    let original = wave(&source, 6, 9000, false);
    dir.cli(
        &[
            "--settings-set",
            r#"audio_vibrato={"waveform":"triangle","rate_hz":4.25,"mix":0.65,"workers":2}"#,
        ],
        true,
    );
    let saved=dir.render(json!({"source":source,"output":output,"phase_deg":60,"fade_in_ms":40,"stereo_offset_deg":180}));
    assert_eq!(saved["waveform"], "triangle");
    assert_eq!(saved["rate_hz"], 4.25);
    assert_eq!(saved["workers_used"], 2);
    dir.check(&output, 6, false);
    let changed = fs::read(&output).unwrap();
    assert_eq!(&changed[..PCM_START], &original[..PCM_START]);
    assert!(changed != original);
    let mut offset = false;
    for frame in changed[PCM_START..].chunks_exact(12) {
        assert_eq!(&frame[..2], &frame[8..10]);
        assert_eq!(&frame[2..4], &frame[10..12]);
        assert_eq!(&frame[6..8], &[0, 0]);
        offset |= frame[..2] != frame[2..4];
    }
    assert!(offset);
    let dry = dir.render(
        json!({"source":source,"output":output,"overwrite":true,"waveform":"sine","mix":0,
        "workers":3,"resource_mode":"yolo","buffer_frames":251}),
    );
    assert_eq!(dry["workers"], 3);
    assert_eq!(dry["workers_used"], 3);
    assert_eq!(dry["latency_frames"], 0);
    assert_eq!(fs::read(output).unwrap(), original);
    let workers = std::thread::available_parallelism().unwrap().get() + 1;
    let explicit = dir.render(json!({"source":source,"output":dir.0.join("parallel.wav"),
        "workers":workers,"resource_mode":"standard","buffer_frames":9000}));
    assert_eq!(explicit["workers"], workers);
    assert_eq!(explicit["workers_used"], workers);
    for setting in [
        r#"{"rate_hz":0}"#,
        r#"{"waveform":"pulse"}"#,
        r#"{"mix":2}"#,
        r#"{"source":"input.wav"}"#,
        r#"{"overwrite":true}"#,
    ] {
        dir.cli(
            &["--settings-set", &format!("audio_vibrato={setting}")],
            false,
        );
    }
}

#[test]
fn wide_wave_preserves_valid_bits_cues_and_alignment() {
    let dir = Scratch::new("rf64");
    let source = dir.0.join("wide.wav");
    let output = dir.0.join("wide-wet.wav");
    let mut bytes = wave(&source, 2, 4800, false);
    bytes[38..40].copy_from_slice(&12u16.to_le_bytes());
    for frame in bytes[PCM_START..].chunks_exact_mut(2) {
        frame[0] &= 0xf0;
    }
    bytes[0..4].copy_from_slice(b"RF64");
    bytes[4..8].fill(255);
    bytes[PCM_START - 4..PCM_START].fill(255);
    let mut ds = b"ds64".to_vec();
    ds.extend(28u32.to_le_bytes());
    ds.extend((bytes.len() as u64 + 36 - 8).to_le_bytes());
    ds.extend((bytes.len() as u64 - PCM_START as u64).to_le_bytes());
    ds.extend(4800u64.to_le_bytes());
    ds.extend(0u32.to_le_bytes());
    bytes.splice(12..12, ds);
    fs::write(&source, &bytes).unwrap();
    dir.render(json!({"source":source,"output":output,"buffer_frames":253}));
    let wet = fs::read(&output).unwrap();
    assert_eq!(&bytes[..PCM_START + 36], &wet[..PCM_START + 36]);
    assert_ne!(&bytes[PCM_START + 36..], &wet[PCM_START + 36..]);
    assert!(wet[PCM_START + 36..]
        .chunks_exact(2)
        .all(|s| s[0] & 0xf == 0));
    dir.check(&output, 2, false);
    bytes[32 + 36] = 1;
    fs::write(&source, bytes).unwrap();
    let error = dir.cli(
        &[
            "--audio-vibrato",
            &json!({"source":source,"output":output,"overwrite":true}).to_string(),
        ],
        false,
    );
    assert!(error.contains("alignment"), "{error}");
    assert_eq!(fs::read(output).unwrap(), wet);
}

#[test]
fn missing_invalid_and_truncated_sources_preserve_existing_outputs_and_recover() {
    let dir = Scratch::new("failure");
    let source = dir.0.join("input.wav");
    let output = dir.0.join("delivery.wav");
    let existing = wave(&output, 1, 5000, false);
    let error = dir.cli(
        &[
            "--audio-vibrato",
            &json!({"source":source,"output":output,"overwrite":true}).to_string(),
        ],
        false,
    );
    assert!(error.contains("source"), "{error}");
    let mut truncated = wave(&source, 1, 5000, false);
    truncated.extend(b"cue ");
    truncated.extend(100u32.to_le_bytes());
    let len = (truncated.len() - 8) as u32;
    truncated[4..8].copy_from_slice(&len.to_le_bytes());
    fs::write(&source, &truncated).unwrap();
    let error = dir.cli(
        &[
            "--audio-vibrato",
            &json!({"source":source,"output":output,"overwrite":true}).to_string(),
        ],
        false,
    );
    assert!(error.contains("Truncated"), "{error}");
    assert_eq!(fs::read(&output).unwrap(), existing);
    assert!(!dir.staging());
    wave(&source, 1, 5000, false);
    for fields in [
        json!({"track":2}),
        json!({"depth_cents":-1}),
        json!({"phase_deg":"x"}),
        json!({"waveform":"square"}),
        json!({"rate_hz":24000}),
        json!({"output":dir.0.join("bad.flac"),"bitrate_kbps":128}),
        json!({"workers":u64::MAX,"resource_mode":"yolo"}),
        json!({"unknown":1}),
        json!({"mix":1.1}),
        json!({"overwrite":false}),
        json!({"output":source}),
    ] {
        let mut args = json!({"source":source,"output":output,"overwrite":true});
        args.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        dir.cli(&["--audio-vibrato", &args.to_string()], false);
        assert_eq!(fs::read(&output).unwrap(), existing);
        assert!(!dir.staging());
    }
    let report = dir
        .render(json!({"source":source,"output":output,"overwrite":true,"resource_mode":"yolo"}));
    assert_eq!(
        report["workers"],
        std::thread::available_parallelism().unwrap().get()
    );
    assert_eq!(report["workers_used"], report["workers"]);
    assert_ne!(fs::read(output).unwrap(), existing);
}

fn movie(path: &Path) {
    let chapter = MarkerSpan {
        start_ms: 0,
        end_ms: 500,
        kind: MarkerKind::Chapter,
        label: "Opening".into(),
    };
    let mut movie = Mp4Writer::create(path, 64, 48, 10, &Default::default(), &[chapter]).unwrap();
    let mut encoder = RealH264Encoder::new(64, 48, 10, 900);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    movie.set_video_config(encoder.avcc_record());
    movie.set_color_info(1, 1, 1, true);
    movie.set_picture_rate(1000, 100).unwrap();
    for i in 0..5 {
        let luma: Vec<_> = (0..64 * 48)
            .map(|p| (16 + (p + i * 7) % 210) as u8)
            .collect();
        let (frame, _) = encoder.encode_yuv420p(
            &topology,
            &luma,
            &[120; 768],
            &[130; 768],
            i as u64 * 100000,
            i == 0,
        );
        movie
            .write_video_sample(&frame.avcc_sample, frame.keyframe)
            .unwrap();
    }
    movie.set_video_durations(&[80, 120, 90, 110, 100]).unwrap();
    for (language, label) in [(*b"fra", "Dialogue"), (*b"eng", "Commentary")] {
        let index = movie.add_audio(AudioTrackSpec::pcm(
            label,
            language,
            RATE as u32,
            1,
            PcmDepth::Float64,
        ));
        movie.set_audio_default(index, index == 1);
        if index == 1 {
            movie.set_audio_lead_ms(index, 10);
        }
        movie
            .write_pcm_samples_f64(index, &(0..RATE / 2).map(tone).collect::<Vec<_>>())
            .unwrap();
    }
    movie.finish().unwrap();
}

#[test]
fn video_playback_clock_color_chapters_and_sibling_soundtrack_survive() {
    let dir = Scratch::new("movie");
    let source = dir.0.join("original.mov");
    movie(&source);
    let output = dir.0.join("effect.mov");
    let report = dir.render(
        json!({"source":source,"output":output,"track":2,"waveform":"smoothed_square",
        "square_smoothing":0.2,"workers":3,"buffer_frames":347,"mix":0.85}),
    );
    assert_eq!(report["video_preserved"], true);
    assert_eq!(report["audio_tracks"], 2);
    assert_eq!(report["tracks"][0]["processed"], false);
    assert_eq!(report["tracks"][1]["processed"], true);
    let old = mp4::read_tracks(&source).unwrap();
    let new = mp4::read_tracks(&output).unwrap();
    assert_eq!(old.len(), 3);
    assert_eq!(new.len(), 3);
    assert_eq!(
        mp4::read_track_edits(&source).unwrap(),
        mp4::read_track_edits(&output).unwrap()
    );
    let chapters = mp4::read_chapters(&output).unwrap();
    assert_eq!(chapters[0].label, "Opening");
    let mut before = File::open(&source).unwrap();
    let mut after = File::open(&output).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&new[0].avcc_record).unwrap();
    for (i, (a, b)) in old.iter().zip(&new).enumerate() {
        assert_eq!(a.duration_ticks, b.duration_ticks);
        assert_eq!(a.timescale, b.timescale);
        assert_eq!(a.sample_durations, b.sample_durations);
        assert_eq!(a.language, b.language);
        assert_eq!(a.name, b.name);
        assert_eq!(a.enabled, b.enabled);
        assert_eq!(a.codec, b.codec);
        if a.is_video() {
            assert_eq!((b.width, b.height), (64, 48));
            assert_eq!(a.color_nclx, b.color_nclx);
            assert_eq!(a.composition_offsets, b.composition_offsets);
            for n in 0..a.sizes.len() {
                let packet = mp4::read_sample(&mut after, b, n).unwrap();
                assert_eq!(mp4::read_sample(&mut before, a, n).unwrap(), packet);
                let picture = decoder.decode_avcc_sample(&packet).unwrap();
                assert_eq!((picture.width, picture.height), (64, 48));
            }
        } else {
            let input = a.read_pcm_samples_f64(&mut before).unwrap();
            let delivered = b.read_pcm_samples_f64(&mut after).unwrap();
            assert_eq!(input.len(), delivered.len());
            assert_eq!(input == delivered, i == 1);
        }
    }
    dir.check(&output, 1, true);
    let mp4 = dir.0.join("soundtrack.mp4");
    dir.render(json!({"source":output,"output":mp4,"bitrate_kbps":128}));
    dir.check(&mp4, 1, true);
    let processed = dir.0.join("lossless.mp4");
    dir.render(json!({"source":mp4,"output":processed}));
    let streams = mp4::read_tracks(&processed).unwrap();
    assert_eq!(streams[1].codec, "alac");
    assert_eq!(streams[1].duration_ticks, (RATE / 2) as u64);
    dir.check(&processed, 1, true);
}

#[test]
fn served_rpc_schema_audio_movie_and_scoped_error_recovery() {
    let dir = Scratch::new("rpc");
    let source = dir.0.join("mono.wav");
    let output = dir.0.join("output.flac");
    wave(&source, 1, RATE / 2, false);
    movie_rpc::enable_mcp_settings(&dir.0);
    let (_server, port, key) = movie_rpc::start_serve(&dir.0);
    let catalog = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == "audio_vibrato")
        .unwrap();
    let schema = &tool["inputSchema"]["properties"];
    assert_eq!(
        schema["waveform"]["enum"],
        json!(["sine", "triangle", "smoothed_square"])
    );
    assert!(schema["workers"].get("maximum").is_none());
    for field in [
        "rate_hz",
        "depth_cents",
        "phase_deg",
        "stereo_offset_deg",
        "fade_in_ms",
        "mix",
        "square_smoothing",
    ] {
        assert_eq!(schema[field]["type"], "number");
    }
    let args = json!({"source":source,"output":output,"waveform":"triangle","depth_cents":65,"rate_hz":5.5,
        "phase_deg":-20,"stereo_offset_deg":120,"fade_in_ms":25.5,"mix":0.83,"workers":2,"buffer_frames":239});
    let result = movie_rpc::tool_call(port, &key, "audio_vibrato", json!({"input":args}));
    assert_eq!(result["workers_used"], 2);
    assert_eq!(result["tracks"][0]["frames"], RATE / 2);
    let bytes = fs::read(&output).unwrap();
    let decoded = disc_library::audio_codecs::flac::decode_flac(&bytes).unwrap();
    assert_eq!(decoded.frames(), RATE / 2);
    assert_eq!(decoded.sample_rate, RATE as u32);
    assert_eq!(decoded.channels, 1);
    assert!(decoded
        .samples
        .iter()
        .enumerate()
        .any(|(i, &x)| (f64::from(x) - tone(i)).abs() > 0.05));
    let failure = movie_rpc::rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name":"audio_vibrato",
        "arguments":{"source":dir.0.join("does-not-exist.wav"),"output":output,"overwrite":true}}),
    );
    assert_eq!(failure["isError"], true, "{failure}");
    assert!(failure["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("source"));
    let invalid = movie_rpc::rpc_reply(
        port,
        &key,
        "audio_vibrato",
        json!({"source":source,"output":output,"mix":-0.1,"overwrite":true}),
    );
    assert!(invalid["error"]["message"]
        .as_str()
        .unwrap()
        .contains("mix"));
    assert_eq!(fs::read(&output).unwrap(), bytes);
    assert!(
        movie_rpc::rpc_reply(port, &key, "resources/list", json!({}))["result"]["resources"]
            .is_array()
    );
    let clip = dir.0.join("clip.mov");
    movie(&clip);
    let delivered = dir.0.join("clip.mkv");
    let movie = movie_rpc::rpc_call(
        port,
        &key,
        "audio_vibrato",
        json!({"source":clip,"output":delivered,"workers":2}),
    );
    assert_eq!(movie["video_preserved"], true, "{movie}");
    assert_eq!(movie["audio_tracks"], 2);
    dir.check(&delivered, 1, true);
    let same = dir.0.join("repeat.mkv");
    let result = movie_rpc::tool_call(
        port,
        &key,
        "audio_vibrato",
        json!({"source":delivered,"output":same,"track":1,"resource_mode":"performance"}),
    );
    assert_eq!(result["resource_mode"], "performance");
    assert_eq!(result["tracks"][1]["processed"], false);
    dir.check(&same, 1, true);
    for file in [&delivered, &same] {
        let media = mkv::read_mkv_media(file).unwrap();
        assert_eq!(media.chapters[0].label, "Opening");
        assert_eq!(media.duration_ms, 510);
        let video = media.tracks.iter().find(|t| t.track_type == 1).unwrap();
        assert_eq!((video.width, video.height), (64, 48));
        let mut decoder = BaselineH264Decoder::from_avcc(&video.codec_private).unwrap();
        let mut times = Vec::new();
        for block in media
            .blocks
            .iter()
            .filter(|p| p.track_number == video.track_number)
        {
            times.push(block.pts_ms);
            let frame = decoder.decode_avcc_sample(&block.data).unwrap();
            assert_eq!((frame.width, frame.height), (64, 48));
        }
        assert_eq!(times, [0, 80, 200, 290, 400]);
        let starts: Vec<_> = media
            .tracks
            .iter()
            .filter(|tr| tr.track_type == 2)
            .map(|tr| {
                let first = media
                    .blocks
                    .iter()
                    .find(|b| b.track_number == tr.track_number)
                    .unwrap();
                (tr.language, first.pts_ms)
            })
            .collect();
        assert_eq!(starts, [(*b"fra", 0), (*b"eng", 10)]);
    }
    let returned = dir.0.join("return.mov");
    dir.render(json!({"source":same,"output":returned,"workers":2}));
    dir.check(&returned, 1, true);
    let movie = mp4::read_tracks(&returned).unwrap();
    assert_eq!(movie[0].sample_durations, [80, 120, 90, 110, 100]);
    assert_eq!(movie[0].color_nclx, Some((1, 1, 1, true)));
    assert_eq!(movie[1].start_delay_ms, 0);
    assert_eq!(movie[2].start_delay_ms, 10);
    assert_eq!(movie[2].duration_ticks, RATE as u64 / 2);
    assert_eq!(mp4::read_chapters(&returned).unwrap()[0].label, "Opening");
    let error = dir.cli(
        &[
            "--audio-vibrato",
            &json!({"source":returned,"output":output,"overwrite":true}).to_string(),
        ],
        false,
    );
    assert!(error.contains("preserve the video"), "{error}");
    assert_eq!(fs::read(output).unwrap(), bytes);
}

#[test]
fn served_cancellation_during_render_retains_the_existing_file() {
    let dir = Scratch::new("cancel");
    let source = dir.0.join("long.wav");
    wave(&source, 2, RATE * 6, false);
    let output = dir.0.join("existing.wav");
    let old = wave(&output, 1, 4096, false);
    movie_rpc::enable_mcp_settings(&dir.0);
    let (_server, port, key) = movie_rpc::start_serve(&dir.0);
    let args =
        json!({"source":source,"output":output,"overwrite":true,"workers":1,"buffer_frames":127});
    std::thread::scope(|scope| {
        let handle = scope.spawn(|| {
            movie_rpc::rpc_call(
                port,
                &key,
                "tools/call",
                json!({"name":"audio_vibrato","arguments":args}),
            )
        });
        let start = Instant::now();
        while !dir.staging() {
            assert!(
                !handle.is_finished() && start.elapsed() < Duration::from_secs(30),
                "request did not reach rendering"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        let body =
            json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})
                .to_string();
        let mut peer = TcpStream::connect(("127.0.0.1", port)).unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(20)))
            .unwrap();
        write!(peer,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
        let mut reply = String::new();
        peer.read_to_string(&mut reply).unwrap();
        assert!(reply.starts_with("HTTP/1.1 202"), "{reply}");
        let failure = handle.join().unwrap();
        assert_eq!(failure["isError"], true, "{failure}");
        assert!(
            failure.to_string().to_lowercase().contains("cancel"),
            "{failure}"
        );
    });
    assert_eq!(fs::read(&output).unwrap(), old);
    assert!(!dir.staging());
    let next = dir.0.join("next.wav");
    movie_rpc::tool_call(
        port,
        &key,
        "audio_vibrato",
        json!({"source":output,"output":next}),
    );
    dir.check(&next, 1, false);
}

#[test]
fn real_mp3_speech_delivers_synced_output_and_preserves_on_overwrite_and_scoped_failure() {
    let dir = Scratch::new("real-speech");
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spoken_language/english_speech.mp3");
    assert!(source.is_file(), "Missing real fixture {}", source.display());
    let output = dir.0.join("spoken-vibrato.wav");
    let report = dir.render(json!({
        "source": source,
        "output": output,
        "waveform": "sine",
        "rate_hz": 5.5,
        "depth_cents": 35.0,
        "fade_in_ms": 50.0,
        "mix": 0.75
    }));
    assert_eq!(report["format"], "wav");
    assert_eq!(report["latency_compensated"], true);
    let first_bytes = fs::read(&output).unwrap();
    assert_eq!(
        report["output_bytes"].as_u64(),
        Some(first_bytes.len() as u64)
    );
    assert!(!first_bytes.is_empty());
    assert!(!dir.staging());
    dir.check(&output, 1, false);

    // Overwriting an existing published file must also sync and publish cleanly.
    let overwritten = dir.render(json!({
        "source": source,
        "output": output,
        "waveform": "triangle",
        "rate_hz": 4.0,
        "depth_cents": 40.0,
        "fade_in_ms": 25.0,
        "mix": 0.6,
        "overwrite": true
    }));
    let second_bytes = fs::read(&output).unwrap();
    assert_eq!(
        overwritten["output_bytes"].as_u64(),
        Some(second_bytes.len() as u64)
    );
    assert_ne!(first_bytes, second_bytes);
    assert!(!dir.staging());
    dir.check(&output, 1, false);

    // A scoped missing-source failure must leave the existing output untouched and stage-free.
    let error = dir.cli(
        &[
            "--audio-vibrato",
            &json!({
                "source": dir.0.join("does-not-exist.mp3"),
                "output": output,
                "overwrite": true
            })
            .to_string(),
        ],
        false,
    );
    assert!(error.contains("Missing source file"), "{error}");
    assert_eq!(fs::read(&output).unwrap(), second_bytes);
    assert!(!dir.staging());
}
