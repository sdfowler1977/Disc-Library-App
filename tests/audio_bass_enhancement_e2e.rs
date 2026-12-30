// SPDX-License-Identifier: MITNC-1.0
//! Public bass controls, independent sample measurements and playable movies.
#[path = "support/movie_rpc.rs"]
mod rpc;

use disc_library::{
    audio_codecs::{alac, flac, PcmTrack},
    media_pipeline::{
        compute::ComputeTopology,
        h264::{BaselineH264Decoder, RealH264Encoder},
        mkv::{self, MkvAudioTrack, MkvPacket, MkvVideoTrack},
        mp4::{self, AudioTrackSpec, Mp4Writer, SubtitleTrackSpec},
        types::{MediaTags, MemoryPolicy},
    },
};
use serde_json::{json, Value};
use std::{
    f64::consts::TAU,
    fs::{self, File},
    path::{Path, PathBuf},
    process::Command,
};

const EFFECT: &str = "audio_bass_enhancement";
const FLAG: &str = "--audio-bass-enhancement";
const RATE: u32 = 48000;

struct Case(PathBuf);
impl Case {
    fn new(name: &str) -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("bass-{}-{name}", std::process::id()));
        fs::create_dir_all(dir.parent().unwrap()).unwrap();
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn cli(&self, args: &[&str], success: bool) -> String {
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .current_dir(&self.0)
            .env("DISC_LIBRARY_DATA", &self.0)
            .output()
            .unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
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
    fn render(&self, args: &[&str]) -> Value {
        let stdout = self.cli(args, true);
        serde_json::from_str(&stdout).unwrap_or_else(|_| panic!("{stdout}"))
    }
}
impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sine(i: usize, frequency: f64) -> f64 {
    (TAU * frequency * i as f64 / RATE as f64).sin()
}
fn stereo() -> PcmTrack {
    PcmTrack::new(
        RATE,
        2,
        (0..RATE as usize)
            .flat_map(|i| {
                [
                    (0.12 * sine(i, 48.) + 0.07 * sine(i, 1800.)) as f32,
                    (0.16 * sine(i, 720.)) as f32,
                ]
            })
            .collect(),
    )
}
fn measure(pcm: &[f32], channel: usize, frequency: f64, expected: f64) {
    let middle = RATE as usize / 4..3 * RATE as usize / 4;
    let measured = middle
        .clone()
        .map(|i| f64::from(pcm[2 * i + channel]) * sine(i, frequency))
        .sum::<f64>()
        * 2.0
        / middle.len() as f64;
    assert!(
        (measured - expected).abs() < 0.00008,
        "{frequency} Hz in channel {channel}: {measured}, expected {expected}"
    );
}

fn wave(path: &Path) -> Vec<u8> {
    let mut data = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x02\0".to_vec();
    data.extend(RATE.to_le_bytes());
    data.extend((RATE * 4).to_le_bytes());
    data.extend(b"\x04\0\x10\0data");
    data.extend((RATE * 4).to_le_bytes());
    for x in stereo().samples {
        data.extend(((x * 32768.).round() as i16).to_le_bytes());
    }
    data.extend(b"LIST\x12\0\0\0INFOINAM\x06\0\0\0Study\0");
    let size = data.len() as u32 - 8;
    data[4..8].copy_from_slice(&size.to_le_bytes());
    fs::write(path, &data).unwrap();
    data
}
fn read_wave(path: &Path, original: &[u8]) -> Vec<f32> {
    let bytes = fs::read(path).unwrap();
    let end = 44 + RATE as usize * 4;
    assert_eq!(&bytes[..44], &original[..44]);
    assert_eq!(&bytes[end..], &original[end..]);
    bytes[44..end]
        .chunks_exact(2)
        .map(|c| f32::from(i16::from_le_bytes(c.try_into().unwrap())) / 32768.)
        .collect()
}

#[test]
fn cli_levels_defaults_workers_and_publication() {
    let case = Case::new("wave");
    let source = case.0.join("study.wav");
    let input = wave(&source);
    for invalid in [
        r#"audio_bass_enhancement={"harmonics":2}"#,
        r#"audio_bass_enhancement={"cutoff_hz":0}"#,
        r#"audio_bass_enhancement={"overwrite":true}"#,
        r#"audio_bass_enhancement={"gain_db":99999}"#,
    ] {
        case.cli(&["--settings-set", invalid], false);
    }
    case.cli(
        &[
            "--settings-set",
            r#"audio_bass_enhancement={"gain_db":3,"cutoff_hz":190,"workers":1}"#,
        ],
        true,
    );
    let info = case.render(&[
        FLAG,
        "study.wav",
        "full.wav",
        "--gain-db",
        "6.020599913279624",
        "--harmonics",
        "0",
        "--workers",
        "37",
        "--resource-mode",
        "yolo",
    ]);
    assert_eq!(info["cutoff_hz"], 190);
    assert_eq!(info["workers"], 37);
    assert_eq!(info["workers_used"], 37);
    let samples = read_wave(&case.0.join("full.wav"), &input);
    measure(&samples, 0, 48., 0.24);
    measure(&samples, 0, 1800., 0.07);
    measure(&samples, 1, 720., 0.16);
    measure(&samples, 1, 48., 0.);
    let saved = case.render(&[
        FLAG,
        "study.wav",
        "mix.wav",
        "--original-bass",
        "0.5",
        "--output-db",
        "-6.020599913279624",
        "--protect-peaks",
        "false",
        "--harmonics",
        "0",
        "--cutoff-hz",
        "150",
    ]);
    assert_eq!(saved["gain_db"], 3);
    assert_eq!(saved["workers_used"], 1);
    let mix = read_wave(&case.0.join("mix.wav"), &input);
    measure(&mix, 0, 48., 0.03 * 10f64.powf(3. / 20.));
    measure(&mix, 0, 1800., 0.035);
    case.cli(
        &[
            "--settings-set",
            r#"audio_bass_enhancement={"workers":311,"bitrate_kbps":192}"#,
        ],
        true,
    );
    let preview = case.render(&[
        FLAG,
        "study.wav",
        "--workers",
        "2",
        "--action",
        "preview",
        "--hardware",
        "false",
    ]);
    assert_eq!(preview["tracks"][0]["preview"]["frames"], RATE);
    assert!(preview.get("bitrate_kbps").is_none());
    assert_eq!(preview["workers_used"], 2);
    assert_eq!(preview["tracks"][0]["preview"]["hardware_active"], false);
    case.cli(
        &["--settings-set", r#"audio_bass_enhancement={"workers":1}"#],
        true,
    );
    let dest = case.0.join("mix.wav");
    let original = fs::read(&dest).unwrap();
    case.cli(&[FLAG, "study.wav", "mix.wav"], false);
    for (option, value) in [
        ("--track", "1"),
        ("--harmonics", "1.1"),
        ("--cutoff-hz", "24000"),
        ("--workers", "-1"),
        ("--gain-db", "9000"),
        ("--unknown", "42"),
    ] {
        case.cli(
            &[
                FLAG,
                "study.wav",
                "mix.wav",
                "--overwrite",
                "true",
                option,
                value,
            ],
            false,
        );
        assert_eq!(fs::read(&dest).unwrap(), original);
    }
    fs::hard_link(&source, case.0.join("alias.wav")).unwrap();
    case.cli(
        &[FLAG, "study.wav", "alias.wav", "--overwrite", "true"],
        false,
    );
    assert_eq!(fs::read(&source).unwrap(), input);
    assert!(!fs::read_dir(&case.0).unwrap().any(|e| e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".bass-")));
}

#[test]
fn served_schema_failure_isolation_and_render() {
    let case = Case::new("serve");
    let source = case.0.join("study.wav");
    let input = wave(&source);
    let output = case.0.join("result.wav");
    fs::write(&output, b"leave this alone").unwrap();
    rpc::enable_mcp_settings(&case.0);
    let (_server, port, key) = rpc::start_serve(&case.0);
    let list = rpc::rpc_call(port, &key, "tools/list", json!({}));
    let schema = &list["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == EFFECT)
        .unwrap()["inputSchema"];
    for field in [
        "source",
        "output",
        "gain_db",
        "cutoff_hz",
        "harmonics",
        "original_bass",
        "output_db",
        "workers",
        "resource_mode",
        "action",
        "track",
        "hardware",
        "overwrite",
        "bitrate_kbps",
        "protect_peaks",
    ] {
        assert!(schema["properties"][field].is_object(), "{field} {schema}");
    }
    for args in [
        json!({"source":case.0.join("absent.wav"),"output":output,"overwrite":true}),
        json!({"source":source,"output":output,"overwrite":true,"original_bass":-0.3}),
    ] {
        let error = rpc::rpc_call(
            port,
            &key,
            "tools/call",
            json!({"name":EFFECT,"arguments":args}),
        );
        assert_eq!(error["isError"], true, "{error}");
        assert_eq!(fs::read(&output).unwrap(), b"leave this alone");
    }
    let pref = rpc::tool_call(port, &key, "settings_get", json!({"key":EFFECT}));
    assert_eq!(pref["key"], EFFECT);
    let result = rpc::tool_call(
        port,
        &key,
        EFFECT,
        json!({"source":source,"output":output,"overwrite":true,
        "harmonics":0.6,"original_bass":0.0,"gain_db":0,"cutoff_hz":180,"output_db":0,
        "protect_peaks":true,"workers":3,"resource_mode":"performance","track":0}),
    );
    assert_eq!(result["workers_used"], 3);
    let samples = read_wave(&output, &input);
    measure(&samples, 0, 48., 0.);
    measure(&samples, 0, 1800., 0.07);
    measure(&samples, 1, 720., 0.16);
    let harmonic = (12000..36000)
        .map(|i| f64::from(samples[2 * i]) * (TAU * 96. * i as f64 / 48000.).cos())
        .sum::<f64>()
        / 12000.;
    assert!(harmonic.abs() > 0.03, "second harmonic {harmonic}");
    let result = rpc::tool_call(
        port,
        &key,
        EFFECT,
        json!({"source":source,"output":output,"overwrite":true,"gain_db":0,"harmonics":0,"resource_mode":"yolo"}),
    );
    assert_eq!(result["workers_requested"], 0);
    assert_eq!(result["workers"], result["workers_used"]);
    assert_eq!(fs::read(&output).unwrap(), input);
}

fn pictures() -> MkvVideoTrack {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::new(64, 48, 25, 256);
    let uv = [128u8; 64 * 48 / 4];
    let codec_private = encoder.avcc_record();
    let packets = (0..25)
        .map(|i| {
            let y = vec![32 + i as u8 * 6; 64 * 48];
            let (frame, _) = encoder.encode_yuv420p(&topology, &y, &uv, &uv, i * 40000, i == 0);
            MkvPacket {
                timestamp_ms: i * 40,
                duration_ms: 40,
                keyframe: frame.keyframe,
                data: frame.avcc_sample,
            }
        })
        .collect();
    MkvVideoTrack {
        codec_id: "V_MPEG4/ISO/AVC".into(),
        codec_private,
        width: 64,
        height: 48,
        fps: (25, 1),
        packets,
    }
}

fn movie(path: &Path) {
    let video = pictures();
    let tags = MediaTags {
        title: "Bass study".into(),
        ..MediaTags::default()
    };
    let mut writer = Mp4Writer::create(path, 64, 48, 25, &tags, &[]).unwrap();
    writer.set_video_config(video.codec_private);
    for frame in video.packets {
        writer
            .write_video_sample(&frame.data, frame.keyframe)
            .unwrap();
    }
    let (cookie, packets) = alac::encode_alac_packets(&stereo()).unwrap();
    for (title, language, default) in [("Alternate", *b"spa", false), ("Main", *b"eng", true)] {
        let id = writer.add_audio(AudioTrackSpec::alac(
            title,
            language,
            RATE,
            2,
            cookie.clone(),
        ));
        writer.set_audio_default(id, default);
        if !default {
            writer.set_audio_lead_ms(id, 35);
        }
        for (packet, frames) in &packets {
            writer
                .write_audio_sample_with_duration(id, packet, *frames)
                .unwrap();
        }
    }
    let text = writer.add_text_subtitle(SubtitleTrackSpec {
        name: "Notes".into(),
        language_iso639_2: *b"eng",
        width: 64,
        height: 48,
        palette_yuv: [0; 64],
        enabled: true,
    });
    writer
        .write_subtitle_sample(text, 0, 1000, b"\0\x04Tone")
        .unwrap();
    writer.finish().unwrap();
}
fn packets(path: &Path, track: &mp4::Mp4Track) -> Vec<Vec<u8>> {
    let mut file = File::open(path).unwrap();
    (0..track.sizes.len())
        .map(|i| mp4::read_sample(&mut file, track, i).unwrap())
        .collect()
}

#[test]
fn movie_selection_clocks_text_default_track_and_video_decode() {
    let case = Case::new("movie");
    let source = case.0.join("clip.mp4");
    movie(&source);
    let output = case.0.join("result.mp4");
    let original = mp4::read_tracks(&source).unwrap();
    assert_eq!(original.len(), 4);
    let result = case.render(&[
        FLAG,
        "clip.mp4",
        "result.mp4",
        "--track",
        "0",
        "--gain-db",
        "6.020599913279624",
        "--harmonics",
        "0",
        "--workers",
        "2",
    ]);
    assert_eq!(result["video_preserved"], true);
    assert_eq!(result["tracks"].as_array().unwrap().len(), 1);
    assert_eq!(result["audio_tracks"], 2);
    let rendered = mp4::read_tracks(&output).unwrap();
    assert_eq!(rendered.len(), original.len());
    assert_eq!(
        mp4::read_mp4_metadata(&output).unwrap().title,
        Some("Bass study".into())
    );
    for (before, after) in original.iter().zip(&rendered) {
        assert_eq!(before.handler, after.handler);
        assert_eq!(before.name, after.name);
        assert_eq!(before.language, after.language);
        assert_eq!(before.enabled, after.enabled);
        assert_eq!(before.timescale, after.timescale);
        assert_eq!(before.duration_ticks, after.duration_ticks);
        assert_eq!(before.edit_delay_ticks, after.edit_delay_ticks);
        assert_eq!(before.media_start, after.media_start);
        let data = packets(&output, after);
        if after.is_audio() && &after.language == b"spa" {
            let track = alac::decode_alac_packets(&after.alac_cookie, &data).unwrap();
            assert_eq!(track.frames(), RATE as usize);
            measure(&track.samples, 0, 48., 0.24);
            measure(&track.samples, 0, 1800., 0.07);
            measure(&track.samples, 1, 720., 0.16);
        } else {
            assert_eq!(before.sample_durations, after.sample_durations);
            assert_eq!(packets(&source, before), data);
        }
        if after.is_video() {
            assert_eq!((after.width, after.height), (64, 48));
            let mut decoder = BaselineH264Decoder::from_avcc(&after.avcc_record).unwrap();
            assert_eq!(data.len(), 25);
            for frame in data {
                decoder.decode_avcc_sample_checked(&frame).unwrap();
            }
        }
    }
    let keep = fs::read(&output).unwrap();
    case.cli(
        &[
            FLAG,
            "clip.mp4",
            "result.mp4",
            "--track",
            "2",
            "--overwrite",
            "true",
        ],
        false,
    );
    assert_eq!(fs::read(&output).unwrap(), keep);
    case.cli(&[FLAG, "clip.mp4", "result.wav"], false);
    assert!(!case.0.join("result.wav").exists());
    let result = case.render(&[
        FLAG,
        "clip.mp4",
        "both.mp4",
        "--bitrate-kbps",
        "192",
        "--workers",
        "3",
    ]);
    assert_eq!(result["tracks"].as_array().unwrap().len(), 2);
    let coded = mp4::read_tracks(&case.0.join("both.mp4")).unwrap();
    for (initial, audio) in original.iter().zip(&coded).filter(|(t, _)| t.is_audio()) {
        assert_eq!(audio.codec, "mp4a");
        assert_eq!(initial.media_start + 1024, audio.media_start);
        assert_eq!(initial.duration_ticks + 1024, audio.duration_ticks);
        assert_eq!(initial.edit_delay_ticks, audio.edit_delay_ticks);
        assert!(audio.sample_durations.iter().all(|&d| d > 0));
    }
    let preview = case.render(&[
        FLAG,
        "both.mp4",
        "--action",
        "preview",
        "--hardware",
        "false",
    ]);
    for track in preview["tracks"].as_array().unwrap() {
        assert_eq!(track["frames"], RATE);
        assert!(track["input_peak"].as_f64().unwrap() > 0.05);
    }
    case.render(&[
        FLAG,
        "both.mp4",
        "from-aac.mp4",
        "--gain-db",
        "2",
        "--workers",
        "2",
    ]);
    let recoded = mp4::read_tracks(&case.0.join("from-aac.mp4")).unwrap();
    for (source, track) in coded.iter().zip(&recoded).filter(|(t, _)| t.is_audio()) {
        assert_eq!(track.codec, "alac");
        assert_eq!(track.duration_ticks, source.duration_ticks);
        assert_eq!(track.media_start, source.media_start);
        assert_eq!(track.edit_delay_ticks, source.edit_delay_ticks);
    }
}

#[test]
fn standalone_lossless_audio_keeps_program_length_channels_and_treble() {
    let case = Case::new("lossless");
    let source = case.0.join("recording.flac");
    fs::write(&source, flac::encode_flac(&stereo()).unwrap()).unwrap();
    let result = case.render(&[
        FLAG,
        "recording.flac",
        "mix.flac",
        "--gain-db",
        "6.020599913279624",
        "--harmonics",
        "0",
    ]);
    let cores = std::thread::available_parallelism().unwrap().get();
    assert_eq!(result["workers"], cores);
    assert_eq!(result["workers_used"], cores);
    let sound = flac::decode_flac(&fs::read(case.0.join("mix.flac")).unwrap()).unwrap();
    assert_eq!(sound.frames(), RATE as usize);
    assert_eq!((sound.channels, sound.sample_rate), (2, RATE));
    measure(&sound.samples, 0, 48., 0.24);
    measure(&sound.samples, 0, 1800., 0.07);
    measure(&sound.samples, 1, 720., 0.16);
}

#[test]
fn matroska_picture_and_delayed_lossless_audio() {
    let case = Case::new("matroska");
    let video = pictures();
    let (private, packets) = flac::encode_flac_packets(&stereo()).unwrap();
    let mut clock = 0u64;
    let audio = MkvAudioTrack {
        codec_id: "A_FLAC".into(),
        codec_private: private,
        channels: 2,
        sample_rate: RATE,
        bit_depth: 24,
        language: *b"eng",
        name: "Main".into(),
        default_track: true,
        codec_delay_ns: 0,
        packets: packets
            .into_iter()
            .map(|(data, frames)| {
                let timestamp_ms = clock / 48;
                clock += u64::from(frames);
                MkvPacket {
                    timestamp_ms: timestamp_ms + 80 + if timestamp_ms >= 500 { 110 } else { 0 },
                    duration_ms: clock / 48 - timestamp_ms,
                    keyframe: true,
                    data,
                }
            })
            .collect(),
    };
    let source = case.0.join("clip.mkv");
    mkv::write_mkv(&source, Some(&video), &[audio]).unwrap();
    let output = case.0.join("render.mkv");
    let info = case.render(&[
        FLAG,
        "clip.mkv",
        "render.mkv",
        "--gain-db",
        "6.020599913279624",
        "--harmonics",
        "0",
    ]);
    assert_eq!(info["video_preserved"], true);
    let demux = mkv::read_mkv_media(&output).unwrap();
    assert_eq!(
        demux.duration_ms,
        mkv::read_mkv_media(&source).unwrap().duration_ms
    );
    let track = demux.tracks.iter().find(|t| t.track_type == 2).unwrap();
    assert_eq!(track.name, "Main");
    let blocks: Vec<_> = demux
        .blocks
        .iter()
        .filter(|b| b.track_number == track.track_number)
        .collect();
    assert_eq!(blocks[0].pts_ms, 80);
    let original = mkv::read_mkv_media(&source).unwrap();
    let times = |m: &mkv::MkvDemuxResult| {
        m.blocks
            .iter()
            .filter(|b| b.track_number == track.track_number)
            .map(|b| (b.pts_ms, b.duration_ms))
            .collect::<Vec<_>>()
    };
    assert_eq!(times(&demux), times(&original));
    let data: Vec<_> = blocks.iter().map(|b| b.data.clone()).collect();
    let sound = flac::decode_flac_packets(&track.codec_private, &data).unwrap();
    assert_eq!(sound.frames(), 48000);
    measure(&sound.samples, 0, 48., 0.24);
    measure(&sound.samples, 1, 720., 0.16);
    let actual = mkv::extract_mkv_video(&output).unwrap().unwrap();
    assert_eq!(actual.codec_private, video.codec_private);
    assert_eq!(actual.packets.len(), video.packets.len());
    for (a, b) in actual.packets.iter().zip(&video.packets) {
        assert_eq!(a.data, b.data);
        assert_eq!(a.timestamp_ms, b.timestamp_ms);
    }
}

#[test]
fn matroska_float_precision_and_discontinuous_packet_times() {
    let case = Case::new("float");
    let video = pictures();
    let packets = (0..10)
        .map(|block| {
            let data = (block * 4800..(block + 1) * 4800)
                .flat_map(|i| {
                    (0.11999999983112 * sine(i as usize, 50.)
                        + 0.11345120301235 * sine(i as usize, 800.))
                    .to_le_bytes()
                })
                .collect();
            MkvPacket {
                timestamp_ms: 100 * block + if block >= 5 { 120 } else { 0 },
                duration_ms: 100,
                keyframe: true,
                data,
            }
        })
        .collect();
    let audio = MkvAudioTrack {
        codec_id: "A_PCM/FLOAT/IEEE".into(),
        codec_private: vec![],
        channels: 1,
        sample_rate: RATE,
        bit_depth: 64,
        language: *b"eng",
        name: "Concert".into(),
        default_track: true,
        codec_delay_ns: 0,
        packets,
    };
    let source = case.0.join("float.mkv");
    mkv::write_mkv(&source, Some(&video), &[audio]).unwrap();
    let output = case.0.join("result.mkv");
    let result = case.render(&[
        FLAG,
        "float.mkv",
        "result.mkv",
        "--gain-db",
        "0",
        "--harmonics",
        "0",
        "--output-db",
        "-1",
        "--workers",
        "3",
    ]);
    assert_eq!(result["tracks"][0]["frames"], RATE);
    let before = mkv::read_mkv_media(&source).unwrap();
    let after = mkv::read_mkv_media(&output).unwrap();
    let track = after.tracks.iter().find(|t| t.track_type == 2).unwrap();
    assert_eq!(track.codec_id, "A_PCM/FLOAT/IEEE");
    assert_eq!(track.bit_depth, 64);
    assert_eq!(before.blocks.len(), after.blocks.len());
    let factor = 10f64.powf(-1. / 20.);
    for (a, b) in before.blocks.iter().zip(&after.blocks) {
        assert_eq!(
            (a.track_number, a.pts_ms, a.duration_ms),
            (b.track_number, b.pts_ms, b.duration_ms)
        );
        assert_eq!(a.data.len(), b.data.len());
        if a.track_number == track.track_number {
            for (x, y) in a.data.chunks_exact(8).zip(b.data.chunks_exact(8)) {
                let expected = f64::from_le_bytes(x.try_into().unwrap()) * factor;
                assert!((f64::from_le_bytes(y.try_into().unwrap()) - expected).abs() < 1e-15);
            }
        } else {
            assert_eq!(a.data, b.data);
        }
    }
}

#[test]
fn served_cancellation_during_processing_releases_staging_and_keeps_output() {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::{Duration, Instant};
    let case = Case::new("cancel");
    let source = case.0.join("long.wav");
    let output = case.0.join("keep.wav");
    let short = wave(&source);
    let mut audio = short[..44].to_vec();
    for _ in 0..12 {
        audio.extend_from_slice(&short[44..44 + RATE as usize * 4]);
    }
    let len = audio.len() as u32;
    audio[4..8].copy_from_slice(&(len - 8).to_le_bytes());
    audio[40..44].copy_from_slice(&(len - 44).to_le_bytes());
    fs::write(&source, audio).unwrap();
    fs::write(&output, b"original destination").unwrap();
    rpc::enable_mcp_settings(&case.0);
    let (_server, port, key) = rpc::start_serve(&case.0);
    let args = json!({"source":source,"output":output,"overwrite":true,"workers":1});
    let auth = key.clone();
    let render = std::thread::spawn(move || {
        rpc::rpc_reply(
            port,
            &auth,
            "tools/call",
            json!({"name":EFFECT,"arguments":args}),
        )
    });
    let staging = || {
        fs::read_dir(&case.0).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".bass-")
        })
    };
    let start = Instant::now();
    while !staging() && !render.is_finished() && start.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(staging(), "render never entered its working directory");
    let body = json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})
        .to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(20)))
        .unwrap();
    write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 202"), "{response}");
    let reply = render.join().unwrap();
    assert!(
        reply.to_string().to_lowercase().contains("cancelled"),
        "{reply}"
    );
    assert_eq!(fs::read(&output).unwrap(), b"original destination");
    assert!(!staging());
    let pref = rpc::tool_call(port, &key, "settings_get", json!({"key":EFFECT}));
    assert_eq!(pref["key"], EFFECT);
}

#[test]
fn extensible_wave_keeps_channel_mask_padding_and_multiple_data_chunks() {
    let case = Case::new("extensible");
    let mut wave = b"RIFF\0\0\0\0WAVEfmt \x28\0\0\0\xfe\xff\x01\0".to_vec();
    wave.extend(RATE.to_le_bytes());
    wave.extend((RATE * 4).to_le_bytes());
    wave.extend(b"\x04\0\x20\0\x16\0\x18\0\x04\0\0\0");
    wave.extend(b"\x01\0\0\0\0\0\x10\0\x80\0\0\xaa\x00\x38\x9b\x71");
    let mut spans = Vec::new();
    for part in 0..2 {
        wave.extend(b"data");
        wave.extend((RATE * 2).to_le_bytes());
        let start = wave.len();
        for i in part * 24000..(part + 1) * 24000 {
            let sample = (sine(i, 48.) * 800_000.).round() as i32;
            wave.extend((sample << 8).to_le_bytes());
        }
        spans.push(start..wave.len());
        wave.extend(b"JUNK\x03\0\0\0xyz\0");
    }
    let length = wave.len() as u32 - 8;
    wave[4..8].copy_from_slice(&length.to_le_bytes());
    fs::write(case.0.join("source.wav"), &wave).unwrap();
    let result = case.render(&[
        FLAG,
        "source.wav",
        "mix.wav",
        "--gain-db",
        "+3",
        "--harmonics",
        "0",
        "--workers",
        "2",
    ]);
    assert_eq!(result["tracks"][0]["frames"], RATE);
    let rendered = fs::read(case.0.join("mix.wav")).unwrap();
    // File edges have a reflection transient, so compare every frame to
    // one continuous render and measure gain on whole cycles in the middle.
    let mut plain = wave[..60].to_vec();
    plain.extend(b"data");
    plain.extend((RATE * 4).to_le_bytes());
    for span in &spans {
        plain.extend(&wave[span.clone()]);
    }
    let length = plain.len() as u32 - 8;
    plain[4..8].copy_from_slice(&length.to_le_bytes());
    fs::write(case.0.join("plain.wav"), plain).unwrap();
    case.render(&[
        FLAG,
        "plain.wav",
        "single.wav",
        "--gain-db",
        "3",
        "--harmonics",
        "0",
        "--workers",
        "1",
    ]);
    let single = fs::read(case.0.join("single.wav")).unwrap();
    let mut offset = 68;
    for span in spans {
        assert!(rendered[span.clone()].chunks_exact(4).all(|v| v[0] == 0));
        assert_eq!(
            &rendered[span.clone()],
            &single[offset..offset + span.len()]
        );
        offset += span.len();
        wave[span.clone()].copy_from_slice(&rendered[span]);
    }
    let amplitude = (12000..36000)
        .map(|i| {
            let pos = 68 + 4 * i;
            let value = i32::from_le_bytes(single[pos..pos + 4].try_into().unwrap()) >> 8;
            f64::from(value) * sine(i, 48.)
        })
        .sum::<f64>()
        / 12000.;
    let expected = 800_000. * 10f64.powf(3. / 20.);
    assert!(
        (amplitude - expected).abs() < 10.,
        "{amplitude} vs {expected}"
    );
    assert_eq!(rendered, wave);
}
