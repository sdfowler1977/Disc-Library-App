//! Decode the actual deliveries from the command, settings and served paths.
//! Both the moving picture and the test tones are built in process.

#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::audio_codecs::{alac, flac, PcmTrack};
use disc_library::media_pipeline::{
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Writer, PcmDepth, SubtitleTrackSpec},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use movie_rpc::{enable_mcp_settings, rpc_call, rpc_reply, start_serve, tool_call};
use serde_json::{json, Value};
use std::f64::consts::TAU;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const RATE: u32 = 48_000;

struct Run(PathBuf);

impl Run {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp");
        fs::create_dir_all(&root).unwrap();
        loop {
            let path = root.join(format!(
                "tremolo-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("{e}"),
            }
        }
    }

    fn cli(&self, flag: &str, body: &str, success: bool) -> String {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args([flag, body])
            .env("DISC_LIBRARY_DATA", &self.0)
            .env_remove("DISC_LIBRARY_AUDIO_TREMOLO")
            .output()
            .unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert_eq!(
            out.status.success(),
            success,
            "{flag} {body}: {stdout} {stderr}"
        );
        if success {
            stdout
        } else {
            format!("{stdout}{stderr}")
        }
    }

    fn render(&self, body: Value) -> Value {
        serde_json::from_str(&self.cli("--audio-tremolo", &body.to_string(), true)).unwrap()
    }

    fn fail(&self, body: Value) -> String {
        self.cli("--audio-tremolo", &body.to_string(), false)
    }

    fn staged(&self) -> bool {
        self.0
            .read_dir()
            .unwrap()
            .flatten()
            .any(|entry| entry.file_name().to_string_lossy().starts_with(".tremolo-"))
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tone(n: usize) -> f64 {
    (TAU * 440.0 * n as f64 / f64::from(RATE)).cos() * 0.625
}

fn wave(path: &Path, channels: u16, frames: usize) -> Vec<i16> {
    let mut raw = Vec::new();
    let bytes = (frames * usize::from(channels) * 2) as u32;
    raw.extend(b"RIFF");
    raw.extend((36 + bytes).to_le_bytes());
    raw.extend(b"WAVEfmt ");
    raw.extend(16u32.to_le_bytes());
    raw.extend(1u16.to_le_bytes());
    raw.extend(channels.to_le_bytes());
    raw.extend(RATE.to_le_bytes());
    raw.extend((RATE * u32::from(channels) * 2).to_le_bytes());
    raw.extend((channels * 2).to_le_bytes());
    raw.extend(16u16.to_le_bytes());
    raw.extend(b"data");
    raw.extend(bytes.to_le_bytes());
    let mut values = Vec::new();
    for frame in 0..frames {
        for ch in 0..channels {
            let value = (tone(frame) * 32768.0 / (1. + f64::from(ch))).round() as i16;
            values.push(value);
            raw.extend(value.to_le_bytes());
        }
    }
    fs::write(path, raw).unwrap();
    values
}

fn pcm(path: &Path, channels: u16) -> Vec<i16> {
    let raw = fs::read(path).unwrap();
    assert_eq!(&raw[..4], b"RIFF");
    assert_eq!(
        u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize + 8,
        raw.len()
    );
    assert_eq!(&raw[8..16], b"WAVEfmt ");
    assert_eq!(&raw[20..22], &1u16.to_le_bytes());
    assert_eq!(&raw[22..24], &channels.to_le_bytes());
    assert_eq!(&raw[24..28], &RATE.to_le_bytes());
    assert_eq!(&raw[32..34], &(2 * channels).to_le_bytes());
    assert_eq!(&raw[34..36], &16u16.to_le_bytes());
    assert_eq!(&raw[36..40], b"data");
    assert_eq!(
        u32::from_le_bytes(raw[40..44].try_into().unwrap()) as usize + 44,
        raw.len()
    );
    raw[44..]
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]))
        .collect()
}

#[test]
fn cli_sample_clock_and_runtime_defaults() {
    let run = Run::new();
    let src = run.0.join("Signal.wav");
    let output = run.0.join("Tremolo.wav");
    let input = wave(&src, 2, 48017);
    let saved = json!({"waveform":"triangle","rate_hz":4.5,"depth":0.8,"phase_deg":-30,
       "stereo_offset_deg":90,"mix":0.45,"workers":1,"buffer_frames":509});
    run.cli("--settings-set", &format!("audio_tremolo={saved}"), true);
    let row: Value =
        serde_json::from_str(&run.cli("--settings-get", "audio_tremolo", true)).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(row["value"].as_str().unwrap()).unwrap(),
        saved
    );
    for invalid in [
        json!({"rate_hz":0}),
        json!({"depth":2}),
        json!({"source":"oops"}),
        json!({"square_smoothing":0}),
        json!({"overwrite":true}),
        json!({"unrelated":1}),
    ] {
        run.cli("--settings-set", &format!("audio_tremolo={invalid}"), false);
    }
    let answer = run.render(
        json!({"source":src,"output":output,"workers":5,"waveform":"sine","resource_mode":"yolo"}),
    );
    assert_eq!(answer["tracks"][0]["workers_used"], 5);
    assert_eq!(answer["workers"], 5);
    assert_eq!(answer["buffer_frames"], 509);
    assert_eq!(answer["rate_hz"], 4.5);
    let data = pcm(&output, 2);
    assert_eq!(input.len(), data.len());
    for (i, (&a, &b)) in input.iter().zip(&data).enumerate() {
        let phase = (i / 2) as f64 * 4.5 / RATE as f64
            + if i % 2 == 0 {
                -30.0 / 360.0
            } else {
                60.0 / 360.0
            };
        let gain = 1.0 - 0.45 * 0.8 * (1.0 - (TAU * phase).sin()) / 2.0;
        assert!(
            (f64::from(a) * gain - f64::from(b)).abs() <= 0.500001,
            "sample {i}"
        );
    }
    let serial = run.0.join("Serial.wav");
    run.render(json!({"source":src,"output":serial,"waveform":"sine","buffer_frames":7777}));
    assert_eq!(fs::read(serial).unwrap(), fs::read(output).unwrap());
}

#[test]
fn auto_pan_expands_mono_but_keeps_the_center_and_bass_in_surround() {
    let run = Run::new();
    for channels in [1, 6] {
        let source = run.0.join(format!("Input-{channels}.wav"));
        let output = run.0.join(format!("Output-{channels}.wav"));
        let input = wave(&source, channels, 48000);
        let answer = run.render(json!({"source":source,"output":output,"mode":"auto_pan",
            "waveform":"triangle","rate_hz":1.0,"phase_deg":90,"depth":1,"mix":1}));
        let workers = answer["tracks"][0]["workers_used"].as_u64().unwrap();
        if std::thread::available_parallelism().unwrap().get() > 1 {
            assert!(workers > 1);
        }
        let data = pcm(&output, channels.max(2));
        if channels == 1 {
            assert_eq!(data.len(), input.len() * 2);
            assert_eq!(&data[..2], &[0, input[0]]);
            assert_eq!(&data[48000..48002], &[input[24000], 0]);
            for (i, pair) in data.chunks_exact(2).enumerate() {
                let power = f64::from(pair[0]).hypot(f64::from(pair[1]));
                assert!((power - f64::from(input[i]).abs()).abs() < 0.71);
            }
        } else {
            assert_eq!(data.len(), input.len());
            for (a, b) in input.chunks_exact(6).zip(data.chunks_exact(6)) {
                assert_eq!(&a[2..4], &b[2..4]);
            }
            assert_eq!(&data[..6], &[0, input[1], input[2], input[3], 0, input[5]]);
        }
        let dry = run.0.join("Dry.wav");
        let result = run.render(
            json!({"source":source,"output":dry,"mode":"auto_pan","mix":0,
            "resource_mode":"yolo","overwrite":true}),
        );
        assert_eq!(
            result["workers"],
            std::thread::available_parallelism().unwrap().get()
        );
        assert_eq!(fs::read(source).unwrap(), fs::read(dry).unwrap());
    }
}

#[test]
fn flac_smoothed_square_has_finite_transitions() {
    let run = Run::new();
    let source = run.0.join("Tone.flac");
    let output = run.0.join("Square.flac");
    let signal = PcmTrack::new(RATE, 1, (0..48_000).map(|n| tone(n) as f32).collect());
    fs::write(&source, flac::encode_flac(&signal).unwrap()).unwrap();
    let dry = run.0.join("Dry.flac");
    run.render(json!({"source":source,"output":dry,"depth":0}));
    assert_eq!(fs::read(&source).unwrap(), fs::read(&dry).unwrap());
    run.fail(json!({"source":source,"output":output,"bitrate_kbps":128}));
    assert!(!output.exists());
    run.render(
        json!({"source":source,"output":output,"waveform":"smoothed_square",
        "square_smoothing":0.1,"rate_hz":1,"depth":1,"buffer_frames":1021,"workers":3}),
    );
    let out = flac::decode_flac(&fs::read(output).unwrap()).unwrap();
    assert_eq!(
        (out.channels, out.sample_rate, out.frames()),
        (1, RATE, 48000)
    );
    for (frame, gain) in [
        (0, 0.5),
        (1200, 0.84375),
        (2400, 1.0),
        (12000, 1.0),
        (24000, 0.5),
        (36000, 0.0),
    ] {
        assert!(
            (f64::from(out.samples[frame]) - tone(frame) * gain).abs() < 1e-6,
            "frame {frame}"
        );
    }
}

#[test]
fn scoped_rejections_and_late_corruption_leave_the_destination_intact() {
    let run = Run::new();
    let source = run.0.join("Input.wav");
    let output = run.0.join("Output.wav");
    wave(&source, 2, 12000);
    wave(&output, 1, 9000);
    let old = fs::read(&output).unwrap();
    let input = fs::read(&source).unwrap();
    for (field, value) in [
        ("source", json!(run.0.join("missing.wav"))),
        ("rate_hz", json!(24000)),
        ("workers", json!(-1)),
        ("mix", json!(1.01)),
        ("waveform", json!("unknown")),
        ("track", json!(1)),
        ("overwrite", json!(false)),
        ("bitrate_kbps", json!(128)),
        ("format", json!("mp4")),
        ("typo", json!(2)),
    ] {
        let mut body = json!({"source":source,"output":output,"overwrite":true});
        body[field] = value;
        let message = run.fail(body);
        assert!(
            message.to_lowercase().contains(field)
                || field == "overwrite" && message.contains("exists")
                || field == "format" && message.contains("audio format"),
            "{field}: {message}"
        );
        assert_eq!(old, fs::read(&output).unwrap());
    }
    let alias = run.0.join("Link.wav");
    fs::hard_link(&source, &alias).unwrap();
    run.fail(json!({"source":source,"output":alias,"overwrite":true}));
    assert_eq!(input, fs::read(&source).unwrap());
    let mut broken = input.clone();
    broken.extend(b"cue \x20\0\0\0");
    let length = (broken.len() - 8) as u32;
    broken[4..8].copy_from_slice(&length.to_le_bytes());
    fs::write(&source, broken).unwrap();
    run.fail(json!({"source":source,"output":output,"overwrite":true}));
    assert_eq!(old, fs::read(&output).unwrap());
    assert!(!run.staged());
    fs::write(&source, &input).unwrap();
    run.render(json!({"source":source,"output":output,"overwrite":true}));
    assert_ne!(old, fs::read(output).unwrap());
    assert!(!run.staged());
}

fn movie(path: &Path) {
    let chapters = [MarkerSpan {
        kind: MarkerKind::Chapter,
        start_ms: 0,
        end_ms: 500,
        label: "Opening".into(),
    }];
    let mut writer = Mp4Writer::create(path, 64, 48, 24, &MediaTags::default(), &chapters).unwrap();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::new(64, 48, 24, 400);
    writer.set_video_config(encoder.avcc_record());
    writer.set_picture_rate(24_000, 1000).unwrap();
    writer.set_color_info(1, 1, 1, false);
    for i in 0..12 {
        let y = (0..64 * 48)
            .map(|x| (16 + (x % 64 + i * 3) * 2) as u8)
            .collect::<Vec<_>>();
        let (frame, _) = encoder.encode_yuv420p(
            &topology,
            &y,
            &[92; 768],
            &[144; 768],
            i as u64 * 1_000_000 / 24,
            i == 0,
        );
        writer
            .write_video_sample(&frame.avcc_sample, frame.keyframe)
            .unwrap();
    }
    writer
        .set_video_durations(&[
            900, 1100, 960, 1040, 900, 1100, 950, 1050, 960, 1040, 1000, 1000,
        ])
        .unwrap();
    let samples = (0..24000).map(tone).collect::<Vec<_>>();
    let main = writer.add_audio(AudioTrackSpec::pcm(
        "Main",
        *b"fra",
        RATE,
        1,
        PcmDepth::Float64,
    ));
    writer.set_audio_default(main, true);
    writer.set_audio_lead_ms(main, 7);
    writer.write_pcm_samples_f64(main, &samples).unwrap();
    let track = PcmTrack::new(RATE, 1, samples.iter().map(|&v| v as f32).collect());
    let (cookie, packets) = alac::encode_alac_packets(&track).unwrap();
    let alt = writer.add_audio(AudioTrackSpec::alac("Commentary", *b"eng", RATE, 1, cookie));
    writer.set_audio_default(alt, false);
    for (data, n) in packets {
        writer
            .write_audio_sample_with_duration(alt, &data, n)
            .unwrap();
    }
    let text = writer.add_text_subtitle(SubtitleTrackSpec {
        name: "Words".into(),
        language_iso639_2: *b"eng",
        width: 64,
        height: 48,
        palette_yuv: [0; 64],
        enabled: true,
    });
    writer
        .write_subtitle_sample(text, 0, 400, b"\0\x04Test")
        .unwrap();
    writer.finish().unwrap();
}

#[test]
fn movie_preserves_physical_order_playback_metadata_and_unselected_packets() {
    let run = Run::new();
    let src = run.0.join("Movie.mov");
    let out = run.0.join("Mix.mov");
    movie(&src);
    let dry = run.0.join("Dry.mov");
    run.fail(json!({"source":src,"output":dry,"mix":0,"rate_hz":24000}));
    assert!(!dry.exists());
    run.render(json!({"source":src,"output":dry,"mix":0}));
    let mut original = File::open(&src).unwrap();
    let mut copy = File::open(&dry).unwrap();
    for (a, b) in mp4::read_tracks(&src)
        .unwrap()
        .iter()
        .zip(mp4::read_tracks(&dry).unwrap())
    {
        assert_eq!(a.sample_durations, b.sample_durations);
        for i in 0..a.sizes.len() {
            assert_eq!(
                mp4::read_sample(&mut original, a, i).unwrap(),
                mp4::read_sample(&mut copy, &b, i).unwrap()
            );
        }
    }
    let report = run.render(json!({"source":src,"output":out,"track":0,"rate_hz":2,
        "depth":1,"workers":3,"phase_deg":-90,"buffer_frames":1201}));
    assert_eq!(report["video_preserved"], true);
    assert_eq!(report["audio_tracks"], 2);
    let before = mp4::read_tracks(&src).unwrap();
    let after = mp4::read_tracks(&out).unwrap();
    let mut input = File::open(&src).unwrap();
    let mut output = File::open(&out).unwrap();
    assert_eq!(after.len(), 4);
    assert_eq!(
        mp4::read_chapters(&src).unwrap()[0].label,
        mp4::read_chapters(&out).unwrap()[0].label
    );
    assert_eq!(
        mp4::read_track_edits(&src).unwrap(),
        mp4::read_track_edits(&out).unwrap()
    );
    for (a, b) in before.iter().zip(&after) {
        assert_eq!(
            (&a.name, a.language, a.enabled, a.alternate_group),
            (&b.name, b.language, b.enabled, b.alternate_group)
        );
        assert_eq!(
            (a.timescale, a.duration_ticks),
            (b.timescale, b.duration_ticks)
        );
        if a.is_audio() && a.language == *b"fra" {
            let data = b.read_pcm_samples_f64(&mut output).unwrap();
            assert_eq!(data.len(), 24000);
            for (n, &v) in data.iter().enumerate() {
                let expected = tone(n) * (1.0 - (TAU * 2.0 * n as f64 / RATE as f64).cos()) * 0.5;
                assert!((v - expected).abs() < 1e-12, "frame {n}: {v} vs {expected}");
            }
        } else {
            assert_eq!(a.sample_durations, b.sample_durations);
            assert_eq!(a.composition_offsets, b.composition_offsets);
            assert_eq!(a.color_description, b.color_description);
            assert_eq!(a.avcc_record, b.avcc_record);
            let mut decoder = b
                .is_video()
                .then(|| BaselineH264Decoder::from_avcc(&b.avcc_record).unwrap());
            for i in 0..b.sizes.len() {
                let packet = mp4::read_sample(&mut output, b, i).unwrap();
                assert_eq!(packet, mp4::read_sample(&mut input, a, i).unwrap());
                if let Some(decoder) = decoder.as_mut() {
                    let frame = decoder.decode_avcc_sample(&packet).unwrap();
                    assert_eq!((frame.width, frame.height), (64, 48));
                }
            }
        }
    }
    let multi = run.0.join("Pan.mp4");
    run.render(
        json!({"source":src,"output":multi,"mode":"auto_pan","workers":2,"depth":1,"phase_deg":90}),
    );
    let tracks = mp4::read_tracks(&multi).unwrap();
    let mut file = File::open(&multi).unwrap();
    let alt = tracks
        .iter()
        .find(|t| t.is_audio() && t.language == *b"eng")
        .unwrap();
    let packets = (0..alt.sizes.len())
        .map(|i| mp4::read_sample(&mut file, alt, i).unwrap())
        .collect::<Vec<_>>();
    let signal = alac::decode_alac_packets(&alt.alac_cookie, &packets).unwrap();
    assert_eq!((signal.channels, signal.frames()), (2, 24000));
    assert!(signal.samples[0].abs() < 1e-6 && (signal.samples[1] - 0.625).abs() < 1e-6);
}

#[test]
fn served_tool_contract_success_and_scoped_failure() {
    let run = Run::new();
    let source = run.0.join("Audio.wav");
    let output = run.0.join("Served.wav");
    wave(&source, 1, 48000);
    enable_mcp_settings(&run.0);
    let (_server, port, key) = start_serve(&run.0);
    let list = rpc_call(port, &key, "tools/list", json!({}));
    let tool = list["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["name"] == "audio_tremolo")
        .unwrap();
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    let props = &schema["properties"];
    for field in [
        "source",
        "output",
        "mode",
        "rate_hz",
        "depth",
        "mix",
        "phase_deg",
        "stereo_offset_deg",
        "square_smoothing",
        "waveform",
        "track",
        "workers",
        "buffer_frames",
        "format",
        "bitrate_kbps",
        "resource_mode",
        "overwrite",
    ] {
        assert!(props[field].is_object(), "missing {field}");
    }
    assert!(props["workers"].get("maximum").is_none());
    let request = json!({"source":source,"output":output,"workers":3,"mode":"auto_pan",
        "waveform":"smoothed_square","depth":1,"rate_hz":2,"square_smoothing":0.1,"phase_deg":90});
    let result = tool_call(port, &key, "audio_tremolo", json!({"input":request}));
    assert_eq!(result["tracks"][0]["workers_used"], 3);
    let audio = pcm(&output, 2);
    assert_eq!(audio.len(), 96000);
    assert_eq!(&audio[0..2], &[0, 20480]);
    assert_eq!(&audio[24000..24002], &[20480, 0]);
    let original = fs::read(&output).unwrap();
    let missing = rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name":"audio_tremolo","arguments":{
        "source":run.0.join("missing.wav"),"output":output,"overwrite":true}}),
    );
    assert_eq!(missing["isError"], true, "{missing}");
    assert!(missing["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("missing.wav"));
    let invalid = rpc_reply(
        port,
        &key,
        "audio_tremolo",
        json!({"source":source,"output":output,
        "overwrite":true,"mix":-0.5}),
    );
    assert!(invalid["error"]["message"]
        .as_str()
        .unwrap()
        .contains("mix"));
    assert_eq!(fs::read(&output).unwrap(), original);
    let settings = rpc_reply(port, &key, "settings.get", json!({"key":"audio_tremolo"}));
    assert!(settings["error"].is_null(), "{settings}");
    let second = run.0.join("Second.wav");
    let direct = rpc_reply(
        port,
        &key,
        "audio_tremolo",
        json!({"source":source,"output":second,"depth":0}),
    );
    assert_eq!(direct["result"]["audio_tracks"], 1, "{direct}");
    assert_eq!(fs::read(&source).unwrap(), fs::read(second).unwrap());
    assert!(!run.staged());
}

#[test]
fn served_cancellation_during_render_never_publishes() {
    let run = Run::new();
    let source = run.0.join("Long.wav");
    let output = run.0.join("Old.wav");
    wave(&source, 2, 480_000);
    wave(&output, 1, 480);
    let original = fs::read(&output).unwrap();
    enable_mcp_settings(&run.0);
    let (_server, port, key) = start_serve(&run.0);
    let args =
        json!({"source":source,"output":output,"workers":2,"buffer_frames":64,"overwrite":true});
    let token = key.clone();
    let task = std::thread::spawn(move || rpc_reply(port, &token, "audio_tremolo", args));
    let deadline = Instant::now() + Duration::from_secs(15);
    while !run.staged() && !task.is_finished() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(!task.is_finished(), "render finished before cancellation");
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let body = json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})
        .to_string();
    write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).unwrap();
    let cancelled = task.join().unwrap();
    assert!(
        cancelled["error"]["message"]
            .as_str()
            .is_some_and(|s| s.contains("Cancelled")),
        "{cancelled}"
    );
    assert_eq!(original, fs::read(&output).unwrap());
    assert!(!run.staged());
    let result = tool_call(
        port,
        &key,
        "audio_tremolo",
        json!({"source":output,"output":run.0.join("Retry.wav")}),
    );
    assert_eq!(result["tracks"][0]["frames"], 480);
}

#[test]
fn rf64_precision_mask_cues_and_worker_requests_survive_uneven_blocks() {
    let run = Run::new();
    let src = run.0.join("Studio.wav");
    let dst = run.0.join("Surround.wav");
    // Left and right side speakers plus a center, ordered by speaker bit.
    let mask: u32 = (1 << 2) | (1 << 9) | (1 << 10);
    let frames = 4_801u64;
    let mut raw = b"RF64\xff\xff\xff\xffWAVEds64\x1c\0\0\0".to_vec();
    raw.extend(0u64.to_le_bytes());
    raw.extend((frames * 12).to_le_bytes());
    raw.extend(frames.to_le_bytes());
    raw.extend(0u32.to_le_bytes());
    raw.extend(b"fmt \x28\0\0\0\xfe\xff\x03\0");
    raw.extend(RATE.to_le_bytes());
    raw.extend((RATE * 12).to_le_bytes());
    raw.extend(b"\x0c\0\x20\0\x16\0\x18\0");
    raw.extend(mask.to_le_bytes());
    raw.extend([1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]);
    raw.extend(b"data\xff\xff\xff\xff");
    let start = raw.len();
    for n in 0..frames {
        for ch in 0..3 {
            let value = ((tone(n as usize) * 8_388_608.).round() as i32 + ch) << 8;
            raw.extend(value.to_le_bytes());
        }
    }
    let end = raw.len();
    raw.extend(b"cue \x1c\0\0\0\x01\0\0\0\x05\0\0\0");
    raw.extend(480u32.to_le_bytes());
    raw.extend(b"data\0\0\0\0\0\0\0\0");
    raw.extend(480u32.to_le_bytes());
    let size = raw.len() as u64 - 8;
    raw[20..28].copy_from_slice(&size.to_le_bytes());
    fs::write(&src, &raw).unwrap();
    let report = run.render(
        json!({"source":src,"output":dst,"mode":"auto_pan","rate_hz":5,
        "depth":1,"phase_deg":90,"buffer_frames":4800,"workers":17}),
    );
    assert_eq!(report["workers"], 17);
    assert_eq!(report["tracks"][0]["workers_used"], 17);
    assert_eq!(report["tracks"][0]["frames"], frames);
    let out = fs::read(&dst).unwrap();
    assert_eq!(&raw[..start], &out[..start]);
    assert_eq!(&raw[end..], &out[end..]);
    for (n, (a, b)) in raw[start..end]
        .chunks_exact(12)
        .zip(out[start..end].chunks_exact(12))
        .enumerate()
    {
        assert_eq!(&a[..4], &b[..4]);
        let pan = (TAU * n as f64 * 5.0 / RATE as f64).cos();
        for (pos, gain) in [
            (4, ((1.0 - pan) * 0.5).sqrt()),
            (8, ((1.0 + pan) * 0.5).sqrt()),
        ] {
            let original = i32::from_le_bytes(a[pos..pos + 4].try_into().unwrap()) >> 8;
            let rendered = i32::from_le_bytes(b[pos..pos + 4].try_into().unwrap());
            assert_eq!(rendered & 255, 0);
            assert!((f64::from(rendered >> 8) - f64::from(original) * gain).abs() < 0.50001);
        }
    }
    let large = run.render(
        json!({"source":src,"output":dst,"overwrite":true,"buffer_frames":2,
        "workers":100_000,"mix":0}),
    );
    assert_eq!(large["workers"], 100_000);
    assert_eq!(large["tracks"][0]["workers_used"], 2);
    assert_eq!(raw, fs::read(dst).unwrap());
}

#[test]
fn matroska_retains_delayed_block_clock_video_captions_and_chapters() {
    use disc_library::media_pipeline::mkv::{
        read_mkv_media, MkvTrackKind, MkvTrackSpec, MkvWriter,
    };
    let run = Run::new();
    let clip = run.0.join("Pictures.mov");
    movie(&clip);
    let picture = mp4::read_tracks(&clip)
        .unwrap()
        .into_iter()
        .find(|t| t.is_video())
        .unwrap();
    let mut file = File::open(&clip).unwrap();
    let src = run.0.join("Timed.mkv");
    let dst = run.0.join("Panned.mkv");
    let track = |track_number, name: &str, codec_id: &str, codec_private, kind| MkvTrackSpec {
        track_number,
        name: name.into(),
        codec_id: codec_id.into(),
        codec_private,
        kind,
        language: *b"fra",
        default_track: true,
    };
    let tracks = [
        track(
            1,
            "Picture",
            "V_MPEG4/ISO/AVC",
            picture.avcc_record.clone(),
            MkvTrackKind::Video {
                width: 64,
                height: 48,
                default_duration_ns: 41_666_667,
                colour: Default::default(),
                bits_per_channel: 8,
            },
        ),
        track(
            4,
            "Dialogue",
            "A_PCM/FLOAT/IEEE",
            Vec::new(),
            MkvTrackKind::Audio {
                sample_rate: RATE,
                channels: 1,
            },
        ),
        track(
            9,
            "Caption",
            "S_TEXT/UTF8",
            Vec::new(),
            MkvTrackKind::Subtitle,
        ),
    ];
    let mut writer = MkvWriter::create(&src, "Concert", &tracks).unwrap();
    for i in 0..12 {
        let sample = mp4::read_sample(&mut file, &picture, i).unwrap();
        let pts = (i * 1000 / 24) as u64;
        writer.write_block(1, pts, i == 0, &sample).unwrap();
        let samples = (i * 2000..(i + 1) * 2000)
            .flat_map(|n| (tone(n) as f32).to_le_bytes())
            .collect::<Vec<_>>();
        writer.write_block(4, pts + 23, true, &samples).unwrap();
        if i == 1 {
            writer.write_subtitle(9, 90, 330, b"Intro").unwrap();
        }
    }
    writer
        .finish_with_chapters(
            Some(523),
            &[MarkerSpan {
                kind: MarkerKind::Chapter,
                start_ms: 0,
                end_ms: 523,
                label: "First".into(),
            }],
        )
        .unwrap();
    let answer = run.render(json!({"source":src,"output":dst,"depth":1,"workers":3,
        "mode":"auto_pan","phase_deg":90,"rate_hz":2,"buffer_frames":1777}));
    assert_eq!(answer["video_preserved"], true);
    let before = read_mkv_media(&src).unwrap();
    let after = read_mkv_media(&dst).unwrap();
    assert_eq!(before.blocks.len(), after.blocks.len());
    assert_eq!(before.duration_ms, after.duration_ms);
    assert_eq!(after.tracks[1].channels, 2);
    assert_eq!(after.tracks[1].language, *b"fra");
    assert_eq!(after.chapters[0].label, "First");
    let mut decoder = BaselineH264Decoder::from_avcc(&after.tracks[0].codec_private).unwrap();
    let mut frame = 0;
    for (a, b) in before.blocks.iter().zip(&after.blocks) {
        assert_eq!(
            (a.track_number, a.pts_ms, a.duration_ms, a.keyframe),
            (b.track_number, b.pts_ms, b.duration_ms, b.keyframe)
        );
        if b.track_number == 4 {
            assert_eq!(b.data.len(), a.data.len() * 2);
            for sample in b.data.chunks_exact(8) {
                let pan = (TAU * 2.0 * frame as f64 / RATE as f64).cos();
                for (offset, sign) in [(0, -1.), (4, 1.)] {
                    let v = f32::from_le_bytes(sample[offset..offset + 4].try_into().unwrap());
                    assert!(
                        (f64::from(v) - tone(frame) * ((1. + sign * pan) / 2.).sqrt()).abs() < 1e-6
                    );
                }
                frame += 1;
            }
        } else {
            assert_eq!(a.data, b.data);
            if b.track_number == 1 {
                let decoded = decoder.decode_avcc_sample(&b.data).unwrap();
                assert_eq!((decoded.width, decoded.height), (64, 48));
            }
        }
    }
    assert_eq!(frame, 24000);
}

#[test]
fn aac_movie_output_and_input_keep_the_partial_last_packet_on_the_clock() {
    let run = Run::new();
    let source = run.0.join("Scenes.mov");
    let dst = run.0.join("Stereo.mp4");
    movie(&source);
    let out = run.render(json!({"source":source,"output":dst,"bitrate_kbps":128,
        "mode":"auto_pan","rate_hz":2.0,"depth":1,"phase_deg":90,"workers":3}));
    assert_eq!(out["tracks"][0]["frames"], 24000);
    let mut input = File::open(&dst).unwrap();
    for t in mp4::read_tracks(&dst)
        .unwrap()
        .iter()
        .filter(|t| t.is_audio())
    {
        assert_eq!(t.channels, 2);
        assert_eq!(t.duration_ticks, 24000);
        let packets = (0..t.sizes.len())
            .map(|n| mp4::read_sample(&mut input, t, n).unwrap())
            .collect::<Vec<_>>();
        let pcm = disc_library::media_pipeline::aac_lc::decode_audio_with_rate(&packets, 2, RATE)
            .unwrap();
        assert!(pcm.len() >= 48000);
        let power = |start: usize, channel: usize| {
            pcm[start * 2..start * 2 + 1200]
                .chunks_exact(2)
                .map(|pair| pair[channel].powi(2))
                .sum::<f32>()
        };
        assert!(power(1024, 1) > 3.0 * power(1024, 0));
        assert!(power(12000, 0) > 3.0 * power(12000, 1));
    }
    let decoded = run.0.join("Return.mov");
    let result = run.render(json!({"source":dst,"output":decoded,"workers":2}));
    assert_eq!(result["tracks"][1]["frames"], 24000);
    assert!(mp4::read_tracks(&decoded)
        .unwrap()
        .iter()
        .filter(|t| t.is_audio())
        .all(|t| t.duration_ticks == 24000));
}
