//! Exercise the installed command and served tool on playable waveforms and
//! movies. All fixture encoding and decoding uses the product's own codecs.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::audio_codecs::{alac, flac, PcmTrack};
use disc_library::media_pipeline::{
    aac::AacEncoder,
    aac_lc,
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Track, Mp4Writer, PcmDepth},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::f64::consts::TAU;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp");
        fs::create_dir_all(&root).unwrap();
        let dir = root.join(format!(
            "phaser-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn command(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .env("DISC_LIBRARY_DATA", &self.0)
            .current_dir(&self.0)
            .output()
            .unwrap()
    }

    fn ok(&self, args: &[&str]) -> Value {
        let output = self.command(args);
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }

    fn render(&self, fields: Value) -> Value {
        self.ok(&["--audio-phaser", &fields.to_string()])
    }

    fn fail(&self, args: &[&str], field: &str) {
        let result = self.command(args);
        let error = format!(
            "{}{}",
            String::from_utf8_lossy(&result.stderr),
            String::from_utf8_lossy(&result.stdout)
        );
        assert!(
            !result.status.success() && error.contains(field),
            "{args:?}: {error}"
        );
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tone(n: usize, hz: f64) -> f64 {
    0.32 * (TAU * n as f64 * hz / 48000.0).sin()
}

// A real 64-bit float wave with a cue chunk after the data. The second
// channel, when present, is identical so phase-offset behavior is measurable.
fn wave(path: &Path, channels: u16) {
    let mut data = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x03\0".to_vec();
    data.extend(channels.to_le_bytes());
    data.extend(48000u32.to_le_bytes());
    data.extend((48000 * u32::from(channels) * 8).to_le_bytes());
    data.extend((channels * 8).to_le_bytes());
    data.extend(64u16.to_le_bytes());
    data.extend(b"data");
    data.extend((48000 * u32::from(channels) * 8).to_le_bytes());
    for frame in 0..48000 {
        for _ in 0..channels {
            data.extend(tone(frame, 1200.0).to_le_bytes());
        }
    }
    data.extend(b"cue ");
    data.extend(28u32.to_le_bytes());
    for value in [1, 1, 7200, u32::from_le_bytes(*b"data"), 0, 0, 7200] {
        data.extend(value.to_le_bytes());
    }
    let length = data.len() as u32 - 8;
    data[4..8].copy_from_slice(&length.to_le_bytes());
    fs::write(path, data).unwrap();
}

fn samples(path: &Path) -> Vec<f64> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[8..16], b"WAVEfmt ");
    assert_eq!(&bytes[20..22], &3u16.to_le_bytes());
    assert_eq!(&bytes[34..36], &64u16.to_le_bytes());
    let len = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
    bytes[44..44 + len]
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

#[test]
fn mono_notch_and_dry_bypass_preserve_float_precision_and_cues() {
    let dir = Scratch::new();
    let source = dir.0.join("tone.wav");
    wave(&source, 1);
    let receipt = dir.ok(&[
        "--audio-phaser",
        "tone.wav",
        "notch.wav",
        "--stages",
        "2",
        "--rate-hz",
        "0",
        "--depth",
        "0",
        "--center-hz",
        "1200",
        "--feedback",
        "0",
        "--stereo-phase-deg",
        "-120",
        "--mix",
        "0.5",
        "--workers",
        "3",
        "--resource-mode",
        "yolo",
    ]);
    assert_eq!(receipt["workers"], 3);
    assert_eq!(receipt["workers_used"], 3);
    assert_eq!(receipt["tracks"][0]["frames"], 48000);
    let result = dir.0.join("notch.wav");
    let signal = samples(&result);
    assert_eq!(signal.len(), 48000);
    assert!(signal[1024..].iter().all(|v| v.abs() < 1e-11));
    let before = fs::read(&source).unwrap();
    let after = fs::read(&result).unwrap();
    assert_eq!(before[..44], after[..44]);
    assert_eq!(before[before.len() - 36..], after[after.len() - 36..]);
    dir.render(json!({"source":source,"output":result,"mix":0,"overwrite":true}));
    assert_eq!(fs::read(result).unwrap(), before);
}

#[test]
fn saved_effect_cli_overrides_and_exact_worker_counts_produce_repeatable_audio() {
    let dir = Scratch::new();
    let source = dir.0.join("stereo.wav");
    wave(&source, 2);
    let saved = r#"audio_phaser={"mix":0.75,"stages":9,"feedback":-0.65,"workers":1,"stereo_phase_deg":135}"#;
    dir.ok(&["--settings-set", saved]);
    let first = dir.0.join("first.wav");
    let second = dir.0.join("second.wav");
    let meta = dir.render(json!({"source":source,"output":first,"mix":0.8}));
    assert_eq!(meta["workers_used"], 1);
    assert_eq!(meta["stages"], 9);
    assert_eq!(meta["feedback"], -0.65);
    assert_eq!(meta["mix"], 0.8);
    let requested = std::thread::available_parallelism().unwrap().get() + 1;
    let meta = dir.render(json!({"source":source,"output":second,"mix":0.8,"workers":requested,"resource_mode":"standard"}));
    assert_eq!(meta["workers"], requested);
    assert_eq!(meta["workers_used"], requested);
    assert_eq!(fs::read(&first).unwrap(), fs::read(&second).unwrap());
    let data = samples(&first);
    assert!(data.chunks_exact(2).any(|f| (f[0] - f[1]).abs() > 0.05));
    let existing = fs::read(dir.0.join("studio.json")).unwrap();
    for (key, value) in [
        ("overwrite", "true"),
        ("source", "\"x\""),
        ("stages", "0"),
        ("mix", "2"),
        ("bad", "0"),
    ] {
        dir.fail(
            &[
                "--settings-set",
                &format!("audio_phaser={{\"{key}\":{value}}}"),
            ],
            key,
        );
    }
    assert_eq!(existing, fs::read(dir.0.join("studio.json")).unwrap());
    let settings = dir.ok(&["--settings-get", "audio_phaser"]);
    let stored: Value = serde_json::from_str(settings["value"].as_str().unwrap()).unwrap();
    assert_eq!(stored["mix"], 0.75);
}

#[test]
fn multichannel_flac_keeps_six_channels_and_silent_speakers() {
    let dir = Scratch::new();
    let samples = (0..18001)
        .flat_map(|i| {
            [
                tone(i, 420.0) as f32,
                0.0,
                0.0,
                0.0,
                0.0,
                tone(i, 840.0) as f32,
            ]
        })
        .collect();
    let source = dir.0.join("surround.flac");
    let output = dir.0.join("processed.flac");
    let track = PcmTrack::new(48000, 6, samples);
    fs::write(&source, flac::encode_flac(&track).unwrap()).unwrap();
    let receipt = dir.render(json!({"source":source,"output":output,"feedback":0.999999,"depth":1.0,"resource_mode":"yolo"}));
    let available = std::thread::available_parallelism().unwrap().get();
    assert_eq!(receipt["workers"], available);
    assert_eq!(receipt["workers_used"], available);
    let decoded = flac::decode_flac(&fs::read(output).unwrap()).unwrap();
    assert_eq!(
        (decoded.channels, decoded.sample_rate, decoded.frames()),
        (6, 48000, 18001)
    );
    assert!(decoded.samples.chunks_exact(6).all(|f| f[1..5] == [0.0; 4]));
    assert!(decoded
        .samples
        .iter()
        .zip(track.samples)
        .any(|(a, b)| (a - b).abs() > 0.05));
}

fn movie(path: &Path, tail: u32) {
    let mut writer = Mp4Writer::create(
        path,
        64,
        48,
        25,
        &MediaTags::default(),
        &[MarkerSpan {
            start_ms: 0,
            end_ms: 200,
            kind: MarkerKind::Chapter,
            label: "Scene".into(),
        }],
    )
    .unwrap();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::new(64, 48, 25, 500);
    writer.set_video_config(encoder.avcc_record());
    writer.set_picture_rate(90000, 3600).unwrap();
    let aac = AacEncoder::new(48000, 2, 192);
    let primary = writer.add_audio(AudioTrackSpec::aac(
        "Programme",
        *b"fra",
        48000,
        2,
        aac.audio_specific_config(),
    ));
    let secondary = writer.add_audio(AudioTrackSpec::pcm(
        "Commentary",
        *b"eng",
        48000,
        1,
        PcmDepth::Float64,
    ));
    writer.set_audio_default(primary, false);
    writer.set_audio_default(secondary, true);
    writer.set_audio_lead_ms(primary, 17);
    writer.set_audio_media_start(secondary, 64).unwrap();
    for frame in 0..5 {
        let plane: Vec<u8> = (0..64 * 48)
            .map(|i| 40 + ((i + frame * 15) % 128) as u8)
            .collect();
        let (sample, _) = encoder.encode_yuv420p(
            &topology,
            &plane,
            &[128; 768],
            &[128; 768],
            frame * 40000,
            frame == 0,
        );
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    writer
        .set_video_durations(&[3600, 3601, 3599, 4800, 2400])
        .unwrap();
    let stereo: Vec<f32> = (0..10240)
        .flat_map(|i| [tone(i, 420.0) as f32, tone(i, 770.0) as f32])
        .collect();
    let frames = aac.encode_pcm_f32(&stereo, 0);
    for (i, frame) in frames.iter().enumerate() {
        let duration = if i + 1 == frames.len() { tail } else { 1024 };
        writer
            .write_audio_sample_with_duration(primary, &frame.data, duration)
            .unwrap();
    }
    let mono: Vec<f64> = (0..9600).map(|i| tone(i, 1300.0)).collect();
    writer.write_pcm_samples_f64(secondary, &mono).unwrap();
    writer.finish().unwrap();
}

fn packets(path: &Path, t: &Mp4Track) -> Vec<Vec<u8>> {
    let mut file = File::open(path).unwrap();
    (0..t.sizes.len())
        .map(|i| mp4::read_sample(&mut file, t, i).unwrap())
        .collect()
}

#[test]
fn movie_keeps_video_timeline_chapters_and_untouched_audio_and_changes_selected_track() {
    let dir = Scratch::new();
    let source = dir.0.join("performance.mp4");
    let output = dir.0.join("sweep.mp4");
    movie(&source, 1024);
    let before = mp4::read_tracks(&source).unwrap();
    let sound = before.iter().find(|t| t.codec == "mp4a").unwrap();
    assert_eq!(sound.duration_ticks, sound.sizes.len() as u64 * 1024);
    let response =
        dir.render(json!({"source":source,"output":output,"track":0,"workers":2,"depth":0.91}));
    assert_eq!(response["video_preserved"], true);
    assert_eq!(response["audio_tracks"], 2);
    let after = mp4::read_tracks(&output).unwrap();
    assert_eq!(before.len(), 3);
    assert_eq!(before.len(), after.len());
    for (a, b) in before.iter().zip(&after) {
        assert_eq!(
            (a.handler, &a.name, a.language, a.enabled, a.alternate_group),
            (b.handler, &b.name, b.language, b.enabled, b.alternate_group)
        );
        assert_eq!(
            (
                a.duration_ticks,
                a.timescale,
                a.media_start,
                a.edit_delay_ticks
            ),
            (
                b.duration_ticks,
                b.timescale,
                b.media_start,
                b.edit_delay_ticks
            )
        );
        assert_eq!((a.channels, a.sample_rate), (b.channels, b.sample_rate));
        let orig = packets(&source, a);
        let copied = packets(&output, b);
        if a.is_video() {
            assert_eq!((b.width, b.height), (64, 48));
            assert_eq!(orig, copied);
            assert_eq!(a.avcc_record, b.avcc_record);
            assert_eq!(a.sample_durations, b.sample_durations);
            assert_eq!(a.composition_offsets, b.composition_offsets);
            assert_eq!(a.sync_samples, b.sync_samples);
            let mut decoder = BaselineH264Decoder::from_avcc(&b.avcc_record).unwrap();
            for sample in copied {
                decoder.decode_avcc_sample(&sample).unwrap();
            }
        } else if a.language == *b"fra" {
            let original = aac_lc::decode_audio_with_rate(&orig, 2, 48000).unwrap();
            let processed = alac::decode_alac_packets(&b.alac_cookie, &copied).unwrap();
            assert_eq!(original.len(), processed.samples.len());
            assert!(original
                .iter()
                .zip(processed.samples)
                .any(|(a, b)| (a - b).abs() > 0.01));
        } else {
            assert_eq!(orig, copied);
        }
    }
    let chapters = mp4::read_chapters(&output).unwrap();
    assert!(!chapters.is_empty());
    assert_eq!(
        chapters[0].label,
        mp4::read_chapters(&source).unwrap()[0].label
    );
    let stereo = dir.0.join("commentary.mp4");
    dir.render(json!({"source":source,"output":stereo,"track":1,"mix":1.0,"workers":2}));
    let edited = mp4::read_tracks(&stereo).unwrap();
    let t = edited.iter().find(|t| t.language == *b"eng").unwrap();
    assert_eq!(t.codec, "fl64");
    let pcm = t
        .read_pcm_samples_f64(&mut File::open(&stereo).unwrap())
        .unwrap();
    assert_eq!(pcm.len(), 9600);
    assert!(pcm
        .iter()
        .enumerate()
        .any(|(i, &v)| (tone(i, 1300.0) - v).abs() > 0.01));
}

#[test]
fn movie_uses_the_declared_last_packet_duration_and_refuses_an_audio_only_destination() {
    let dir = Scratch::new();
    let source = dir.0.join("tail.mp4");
    movie(&source, 237);
    let output = dir.0.join("tail.mov");
    dir.render(json!({"source":source,"output":output,"workers":2}));
    assert_eq!(&fs::read(&output).unwrap()[8..12], b"qt  ");
    let before = mp4::read_tracks(&source).unwrap();
    let sound = before.iter().find(|t| t.codec == "mp4a").unwrap();
    let after = mp4::read_tracks(&output).unwrap();
    let rendered = after.iter().find(|t| t.codec == "alac").unwrap();
    assert_eq!(rendered.duration_ticks, sound.duration_ticks);
    let pcm =
        alac::decode_alac_packets(&rendered.alac_cookie, &packets(&output, rendered)).unwrap();
    assert_eq!(pcm.frames(), (sound.sizes.len() - 1) * 1024 + 237);
    let audio = dir.0.join("tail.m4a");
    dir.fail(
        &[
            "--audio-phaser",
            source.to_str().unwrap(),
            audio.to_str().unwrap(),
        ],
        "video output",
    );
    assert!(!audio.exists());
}

#[test]
fn failed_and_conflicting_operations_leave_destination_and_source_intact() {
    let dir = Scratch::new();
    let source = dir.0.join("a.wav");
    wave(&source, 1);
    let output = dir.0.join("b.wav");
    fs::write(&output, b"existing output").unwrap();
    let original = fs::read(&source).unwrap();
    for (field, bad) in [
        ("rate_hz", json!(24000)),
        ("center_hz", json!(25000)),
        ("feedback", json!(1)),
        ("track", json!(2)),
        ("workers", json!(-1)),
        ("depth", json!(null)),
        ("nonexistent", json!(true)),
        ("stages", json!(u64::MAX)),
    ] {
        let mut request = json!({"source":source,"output":output,"overwrite":true});
        request[field] = bad;
        dir.fail(&["--audio-phaser", &request.to_string()], field);
        assert_eq!(fs::read(&output).unwrap(), b"existing output");
    }
    dir.fail(
        &["--audio-phaser", "missing.wav", "b.wav", "--overwrite"],
        "source",
    );
    dir.fail(&["--audio-phaser", "a.wav", "b.wav"], "exists");
    dir.fail(
        &["--audio-phaser", "a.wav", "a.wav", "--overwrite"],
        "source",
    );
    assert_eq!(fs::read(&source).unwrap(), original);
    // A nonfinite sample in a late block must not leak a partial render.
    let mut corrupt = original;
    let end = corrupt.len() - 36;
    corrupt[end - 8..end].copy_from_slice(&f64::NAN.to_le_bytes());
    fs::write(&source, corrupt).unwrap();
    dir.fail(
        &["--audio-phaser", "a.wav", "b.wav", "--overwrite"],
        "nonfinite",
    );
    assert_eq!(fs::read(output).unwrap(), b"existing output");
    assert!(!fs::read_dir(&dir.0)
        .unwrap()
        .flatten()
        .any(|f| f.file_name().to_string_lossy().starts_with(".phaser-")));
}

#[test]
fn served_rpc_scopes_failure_and_reuses_the_live_server_for_media_and_settings() {
    let dir = Scratch::new();
    let source = dir.0.join("original.wav");
    let output = dir.0.join("render.wav");
    wave(&source, 2);
    fs::write(&output, b"keep").unwrap();
    movie_rpc::enable_mcp_settings(&dir.0);
    let (_guard, port, key) = movie_rpc::start_serve(&dir.0);
    let tools = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let schema = &tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "audio_phaser")
        .unwrap()["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(schema["properties"]["feedback"]["exclusiveMaximum"], 1);
    let args = json!({"source":source,"output":output,"overwrite":true,"stages":7,"rate_hz":0.83,"depth":0.72,
        "center_hz":925.0,"feedback":-0.3,"stereo_phase_deg":90,"mix":0.62,"workers":2,"resource_mode":"performance"});
    for (field, bad) in [
        ("source", json!(dir.0.join("absent.wav"))),
        ("stages", json!(0)),
        ("foreign", json!(true)),
    ] {
        let mut invalid = args.clone();
        invalid[field] = bad;
        let error = movie_rpc::rpc_call(
            port,
            &key,
            "tools/call",
            json!({"name":"audio_phaser","arguments":invalid}),
        );
        assert_eq!(error["isError"], true, "{error}");
        assert!(
            error["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains(field),
            "{error}"
        );
        assert_eq!(fs::read(&output).unwrap(), b"keep");
    }
    let setting = movie_rpc::tool_call(port, &key, "settings_get", json!({"key":"audio_phaser"}));
    assert_eq!(setting["key"], "audio_phaser");
    let receipt = movie_rpc::tool_call(port, &key, "audio_phaser", json!({"input":args}));
    assert_eq!(receipt["workers_used"], 2);
    assert_eq!(receipt["stages"], 7);
    assert!(samples(&output)
        .chunks_exact(2)
        .any(|p| (p[0] - p[1]).abs() > 0.01));
    let mut direct = args;
    direct["output"] = json!(dir.0.join("direct.wav"));
    movie_rpc::tool_call(port, &key, "audio_phaser", direct);
    assert_eq!(
        fs::read(&output).unwrap(),
        fs::read(dir.0.join("direct.wav")).unwrap()
    );
}

#[test]
fn matroska_preserves_delayed_audio_picture_subtitles_and_chapters() {
    use disc_library::media_pipeline::mkv::{self, MkvTrackKind, MkvTrackSpec, MkvWriter};
    let dir = Scratch::new();
    let film = dir.0.join("frames.mp4");
    movie(&film, 1024);
    let tracks = mp4::read_tracks(&film).unwrap();
    let picture = tracks.iter().find(|t| t.is_video()).unwrap();
    let source = dir.0.join("delayed.mkv");
    let output = dir.0.join("phased.mkv");
    let pcm = PcmTrack::new(48000, 1, (0..9600).map(|i| tone(i, 1200.) as f32).collect());
    let (private, frames) = flac::encode_flac_packets(&pcm).unwrap();
    let spec = |track_number, codec: &str, codec_private, language, kind| MkvTrackSpec {
        track_number,
        codec_id: codec.into(),
        codec_private,
        language,
        name: format!("Stream {track_number}"),
        default_track: track_number != 4,
        kind,
    };
    let audio = MkvTrackKind::Audio {
        sample_rate: 48000,
        channels: 1,
    };
    let mut writer = MkvWriter::create(
        &source,
        "",
        &[
            spec(
                1,
                "V_MPEG4/ISO/AVC",
                picture.avcc_record.clone(),
                *b"und",
                MkvTrackKind::Video {
                    width: 64,
                    height: 48,
                    default_duration_ns: 40_000_000,
                    colour: Default::default(),
                    bits_per_channel: 8,
                },
            ),
            spec(4, "A_FLAC", private, *b"fra", audio.clone()),
            spec(6, "A_PCM/FLOAT/IEEE", Vec::new(), *b"eng", audio),
            spec(
                9,
                "S_TEXT/UTF8",
                Vec::new(),
                *b"eng",
                MkvTrackKind::Subtitle,
            ),
        ],
    )
    .unwrap();
    for (i, sample) in packets(&film, picture).iter().enumerate() {
        writer
            .write_block(1, i as u64 * 40, i == 0, sample)
            .unwrap();
    }
    let mut start = 31;
    for (packet, count) in frames {
        writer.write_block(4, start, true, &packet).unwrap();
        start += u64::from(count) * 1000 / 48000;
    }
    let commentary: Vec<_> = pcm.samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    writer.write_block(6, 12, true, &commentary).unwrap();
    writer.write_subtitle(9, 15, 140, b"Sound").unwrap();
    writer
        .finish_with_chapters(
            Some(231),
            &[MarkerSpan {
                start_ms: 0,
                end_ms: 231,
                kind: MarkerKind::Chapter,
                label: "Opening".into(),
            }],
        )
        .unwrap();
    let report =
        dir.render(json!({"source":source,"output":output,"track":0,"workers":3,"mix":0.7}));
    assert_eq!(report["video_preserved"], true);
    assert_eq!(report["tracks"][0]["frames"], 9600);
    let before = mkv::read_mkv_media(&source).unwrap();
    let after = mkv::read_mkv_media(&output).unwrap();
    assert_eq!(after.duration_ms, before.duration_ms);
    assert_eq!(after.chapters[0].label, "Opening");
    assert_eq!(after.tracks.len(), 4);
    assert_eq!(after.tracks[1].codec_id, "A_PCM/FLOAT/IEEE");
    assert_eq!(after.tracks[1].language, *b"fra");
    assert_eq!((after.tracks[0].width, after.tracks[0].height), (64, 48));
    let mut decoded = Vec::new();
    let mut video = BaselineH264Decoder::from_avcc(&after.tracks[0].codec_private).unwrap();
    assert_eq!(before.blocks.len(), after.blocks.len());
    for (a, b) in before.blocks.iter().zip(after.blocks) {
        assert_eq!(
            (a.track_number, a.pts_ms, a.duration_ms),
            (b.track_number, b.pts_ms, b.duration_ms)
        );
        if b.track_number == 4 {
            decoded.extend(
                b.data
                    .chunks_exact(4)
                    .map(|s| f32::from_le_bytes(s.try_into().unwrap())),
            );
        } else {
            assert_eq!(a.data, b.data);
            if b.track_number == 1 {
                video.decode_avcc_sample(&b.data).unwrap();
            }
        }
    }
    assert_eq!(decoded.len(), 9600);
    assert!(decoded
        .iter()
        .zip(pcm.samples)
        .any(|(a, b)| (a - b).abs() > 0.01));
    // Feed the exported PCM back through the installed decoder and renderer.
    dir.render(json!({"source":output,"output":dir.0.join("both.mkv"),"workers":2}));
}

#[test]
fn rf64_extensible_wave_preserves_speakers_valid_bits_and_sample_clock() {
    let dir = Scratch::new();
    let source = dir.0.join("speakers.wav");
    let output = dir.0.join("spatial.wav");
    let frames = 16387u64;
    let audio_len = frames * 24;
    let mut bytes = b"RF64\xff\xff\xff\xffWAVEds64\x1c\0\0\0".to_vec();
    bytes.extend((audio_len + 96).to_le_bytes());
    bytes.extend(audio_len.to_le_bytes());
    bytes.extend(frames.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(b"fmt \x28\0\0\0\xfe\xff\x06\0");
    bytes.extend(48000u32.to_le_bytes());
    bytes.extend((48000u32 * 24).to_le_bytes());
    bytes.extend([24, 0, 32, 0, 22, 0, 24, 0]);
    bytes.extend(0x3fu32.to_le_bytes());
    bytes.extend([1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]);
    bytes.extend(b"data\xff\xff\xff\xff");
    assert_eq!(bytes.len(), 104);
    for i in 0..frames {
        let v = ((tone(i as usize, 645.) * 8388608.) as i32) << 8;
        for value in [v, v, 0, 0, v, v] {
            bytes.extend(value.to_le_bytes());
        }
    }
    fs::write(&source, &bytes).unwrap();
    let result = dir.render(json!({"source":source,"output":output,"stereo_phase_deg":128}));
    assert_eq!(result["tracks"][0]["frames"], frames);
    if std::thread::available_parallelism().unwrap().get() > 1 {
        assert!(result["workers_used"].as_u64().unwrap() > 1);
    }
    let processed = fs::read(&output).unwrap();
    assert_eq!(processed.len(), bytes.len());
    assert_eq!(processed[..104], bytes[..104]);
    assert_ne!(processed[104..], bytes[104..]);
    for sample in processed[104..].chunks_exact(24) {
        assert!(sample.iter().step_by(4).all(|&b| b == 0));
        assert_eq!(sample[..8], sample[16..]);
        assert_eq!(sample[8..16], [0; 8]);
    }
    dir.render(json!({"source":source,"output":output,"mix":0.0,"overwrite":true}));
    assert_eq!(fs::read(output).unwrap(), bytes);
}

#[test]
fn lossy_audio_bitrate_is_user_selected_and_lossless_output_rejects_it() {
    let dir = Scratch::new();
    wave(&dir.0.join("stereo.wav"), 2);
    let mut lengths = Vec::new();
    for (name, rate) in [("low.mp2", "128"), ("high.mp2", "256")] {
        let result = dir.ok(&[
            "--audio-phaser",
            "stereo.wav",
            name,
            "--bitrate-kbps",
            rate,
            "--workers",
            "2",
        ]);
        assert_eq!(result["bitrate_kbps"], rate.parse::<u32>().unwrap());
        let bytes = fs::read(dir.0.join(name)).unwrap();
        let decoded = disc_library::media_pipeline::mp2::decode_pcm(&bytes).unwrap();
        assert_eq!((decoded.sample_rate, decoded.channels), (48000, 2));
        assert!(decoded.samples.iter().any(|&v| v.abs() > 0.01));
        lengths.push(bytes.len());
    }
    assert_eq!(lengths[1], 2 * lengths[0]);
    dir.ok(&["--audio-phaser", "low.mp2", "dry.mp2", "--mix", "0"]);
    assert_eq!(
        fs::read(dir.0.join("dry.mp2")).unwrap(),
        fs::read(dir.0.join("low.mp2")).unwrap()
    );
    dir.fail(
        &[
            "--audio-phaser",
            "stereo.wav",
            "lossless.wav",
            "--bitrate-kbps",
            "128",
        ],
        "bitrate_kbps",
    );
    assert!(!dir.0.join("lossless.wav").exists());
}

#[test]
fn served_cancellation_during_render_keeps_the_old_file_and_releases_the_output() {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::{Duration, Instant};

    let dir = Scratch::new();
    let source = dir.0.join("recording.wav");
    wave(&source, 2);
    let exports = dir.0.join("exports");
    fs::create_dir(&exports).unwrap();
    let output = exports.join("sound.wav");
    fs::write(&output, b"prior render").unwrap();
    movie_rpc::enable_mcp_settings(&dir.0);
    let (_server, port, key) = movie_rpc::start_serve(&dir.0);
    let args = json!({"source":source,"output":output,"overwrite":true,"stages":8192,"workers":2});
    std::thread::scope(|scope| {
        let pending = scope.spawn(|| {
            movie_rpc::rpc_call(
                port,
                &key,
                "tools/call",
                json!({"name":"audio_phaser","arguments":args}),
            )
        });
        // Wait until the renderer has opened the destination workspace so
        // cancellation targets a live request even on a busy test machine.
        let deadline = Instant::now() + Duration::from_secs(20);
        while fs::read_dir(&exports).unwrap().count() == 1 {
            assert!(
                !pending.is_finished() && Instant::now() < deadline,
                "render did not enter publication workspace"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        // rpc_call uses request ID 1. The notification uses a second connection.
        let body =
            json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})
                .to_string();
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(20)))
            .unwrap();
        write!(socket,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 202"), "{response}");
        let result = pending.join().unwrap();
        assert_eq!(result["isError"], true, "{result}");
        assert!(
            result["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("cancelled"),
            "{result}"
        );
    });
    assert_eq!(fs::read(&output).unwrap(), b"prior render");
    assert_eq!(fs::read_dir(&exports).unwrap().count(), 1);
    let success = movie_rpc::tool_call(
        port,
        &key,
        "audio_phaser",
        json!({"source":source,"output":output,"overwrite":true,"workers":2}),
    );
    assert_eq!(success["tracks"][0]["frames"], 48000);
    assert_eq!(samples(&output).len(), 96000);
}

#[test]
fn explicit_lossless_audio_extension_produces_the_requested_codec_even_when_dry() {
    let dir = Scratch::new();
    let source = dir.0.join("pcm.mov");
    let output = dir.0.join("dry.alac");
    let mut writer = Mp4Writer::create(&source, 0, 0, 1, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(mp4::Mp4Brand::QuickTime);
    let idx = writer.add_audio(AudioTrackSpec::pcm(
        "Sound",
        *b"eng",
        48000,
        1,
        PcmDepth::Float64,
    ));
    let signal: Vec<_> = (0..7023).map(|i| tone(i, 730.)).collect();
    writer.write_pcm_samples_f64(idx, &signal).unwrap();
    writer.finish().unwrap();
    dir.render(json!({"source":source,"output":output,"mix":0.0}));
    let tracks = mp4::read_tracks(&output).unwrap();
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].codec, "alac");
    let decoded =
        alac::decode_alac_packets(&tracks[0].alac_cookie, &packets(&output, &tracks[0])).unwrap();
    assert_eq!(decoded.frames(), signal.len());
    assert_eq!(decoded.sample_rate, 48000);
    assert!(decoded
        .samples
        .iter()
        .zip(signal)
        .all(|(&a, b)| (f64::from(a) - b).abs() < 0.000001));
}
