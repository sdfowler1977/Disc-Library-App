//! Exercise the shipped command and loopback server with playable media.
//! The tests examine delivered samples and movie packet tables independently.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::audio_codecs::{alac, flac, PcmTrack};
use disc_library::media_pipeline::{
    aac::AacEncoder, compute::ComputeTopology, h264, mp4, types::*,
};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const RATE: u32 = 48000;
const OP: &str = "audio_stereo_widening";
const FLAG: &str = "--audio-stereo-widening";

struct Files(PathBuf);
impl Files {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "stereo-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn cli(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .env("DISC_LIBRARY_DATA", &self.0)
            .env_remove("DISC_LIBRARY_AUDIO_STEREO_WIDENING")
            .output()
            .unwrap()
    }
    fn success(&self, args: &[&str]) -> Value {
        let out = self.cli(args);
        assert!(out.status.success(), "{}", message(&out));
        serde_json::from_slice(&out.stdout).unwrap_or_else(|_| panic!("{}", message(&out)))
    }
    fn run(&self, x: Value) -> Value {
        self.success(&[FLAG, &x.to_string()])
    }
    fn wave(&self) -> PathBuf {
        let path = self.file("stereo.wav");
        let mut payload = Vec::new();
        for i in 0..RATE {
            let t = f64::from(i) * std::f64::consts::TAU / f64::from(RATE);
            let mid = ((t * 440.).sin() * 5000.).round() as i16;
            let side =
                (((t * 30.).sin() + (t * 750.).sin() + (t * 7000.).sin()) * 1800.).round() as i16;
            for sample in [mid + side, mid - side] {
                payload.extend(sample.to_le_bytes());
            }
        }
        let mut wave = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x02\0".to_vec();
        wave.extend(RATE.to_le_bytes());
        wave.extend((RATE * 4).to_le_bytes());
        wave.extend(b"\x04\0\x10\0data");
        wave.extend((payload.len() as u32).to_le_bytes());
        wave.extend(payload);
        wave.extend(b"LIST\x12\0\0\0INFOINAM\x06\0\0\0Sound\0");
        let size = (wave.len() - 8) as u32;
        wave[4..8].copy_from_slice(&size.to_le_bytes());
        fs::write(&path, wave).unwrap();
        path
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn message(output: &Output) -> String {
    format!(
        "{} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}
fn pcm(wave: &[u8]) -> Vec<[f64; 2]> {
    wave[44..44 + RATE as usize * 4]
        .chunks_exact(4)
        .map(|v| {
            [
                f64::from(i16::from_le_bytes([v[0], v[1]])),
                f64::from(i16::from_le_bytes([v[2], v[3]])),
            ]
        })
        .collect()
}
fn component(samples: &[[f64; 2]], hz: f64) -> f64 {
    samples
        .iter()
        .enumerate()
        .map(|(i, [l, r])| {
            let t = i as f64 * std::f64::consts::TAU / f64::from(RATE);
            (l - r) * (hz * t).sin()
        })
        .sum::<f64>()
        / samples.len() as f64
}

#[test]
fn command_measures_delivered_bands_and_preserves_the_mono_sum_and_chunks() {
    let f = Files::new();
    let src = f.wave();
    let out = f.file("wider.wav");
    let request = json!({"source":src,"output":out,"width":1.5,"low_width":1.0,"mid_width":0.5,
        "high_width":1.5,"low_crossover_hz":150,"high_crossover_hz":2000,
        "bass_mono_hz":120,"mix":0.8,"meter_window_ms":100});
    let r = f.run(request.clone());
    assert_eq!(r["frames"], RATE);
    assert_eq!(r["after"]["windows"], 10);
    assert_eq!(r["workers"], disc_library::memory_budget::host_cpu_cores());
    assert_eq!(r["mono_peak_error"], 0.);
    let before = fs::read(&src).unwrap();
    let after = fs::read(&out).unwrap();
    assert_eq!(&before[..44], &after[..44]);
    assert_eq!(before.len(), after.len());
    assert_eq!(
        &before[44 + RATE as usize * 4..],
        &after[44 + RATE as usize * 4..]
    );
    let (a, b) = (pcm(&before), pcm(&after));
    let (mut ll, mut rr, mut lr) = (0., 0., 0.);
    for ([l, r], [x, y]) in a.iter().zip(&b) {
        assert_eq!(l + r, x + y);
        ll += x * x;
        rr += y * y;
        lr += x * y;
    }
    assert!((r["after"]["correlation"].as_f64().unwrap() - lr / (ll * rr).sqrt()).abs() < 1e-10);
    for (hz, target) in [(30., 0.2), (750., 0.8), (7000., 2.)] {
        let gain = component(&b, hz) / component(&a, hz);
        assert!((gain - target).abs() < 0.025, "{hz} Hz gain {gain}");
    }
    let mut direct = request;
    direct["overwrite"] = json!(true);
    direct["workers"] = json!(1);
    f.run(direct);
    assert_eq!(after, fs::read(&out).unwrap());
}

#[test]
fn saved_controls_preview_override_and_file_protection() {
    let f = Files::new();
    let src = f.wave();
    let out = f.file("existing.wav");
    fs::write(&out, b"keep this output").unwrap();
    let saved = r#"audio_stereo_widening={"width":2,"mix":0.25,"workers":3}"#;
    f.success(&["--settings-set", saved]);
    let value = f.success(&["--settings-get", OP]);
    let saved: Value = serde_json::from_str(value["value"].as_str().unwrap()).unwrap();
    assert_eq!(saved["width"], 2);
    for setting in [
        r#"{"overwrite":true}"#,
        r#"{"source":"file"}"#,
        r#"{"track":1}"#,
        r#"{"width":-1}"#,
        r#"{"low_crossover_hz":5000}"#,
        r#"{"unused":1}"#,
    ] {
        let bad = f.cli(&["--settings-set", &format!("{OP}={setting}")]);
        assert!(!bad.status.success(), "{}", message(&bad));
    }
    let preview = f.success(&[
        FLAG,
        "mono",
        &json!({"source":src,"hardware":false,"width":1.4}).to_string(),
    ]);
    assert_eq!(preview["settings"]["width"], 1.4);
    assert_eq!(preview["settings"]["mix"], 0.25);
    assert_eq!(preview["workers"], 3);
    assert_eq!(preview["monitor"]["mono"], true);
    assert_eq!(preview["monitor"]["hardware_active"], false);
    assert_eq!(preview["monitor"]["samples_written"], RATE);
    let bytes = fs::read(&src).unwrap();
    for request in [
        json!({"source":src,"output":out}),
        json!({"source":src,"output":out,"overwrite":true,"track":9}),
        json!({"source":src,"output":out,"overwrite":true,"mix":1.5}),
        json!({"source":src,"output":out,"overwrite":true,"widths":0}),
        json!({"source":src,"output":out,"overwrite":true,"bitrate_kbps":120}),
        json!({"source":src,"output":out,"overwrite":true,"bass_mono_hz":30000}),
        json!({"source":src,"output":src,"overwrite":true}),
        json!({"source":f.file("missing.wav"),"output":out,"overwrite":true}),
        json!({"source":out,"output":src,"overwrite":true}),
    ] {
        let bad = f.cli(&[FLAG, &request.to_string()]);
        assert!(!bad.status.success(), "unexpected success for {request}");
        assert_eq!(fs::read(&out).unwrap(), b"keep this output");
        assert_eq!(fs::read(&src).unwrap(), bytes);
    }
    let r = f.run(json!({"source":src,"output":out,"overwrite":true,"mix":0,"workers":4}));
    assert_eq!(r["settings"]["width"], 2);
    assert_eq!(r["workers"], 4);
    assert_eq!(fs::read(&out).unwrap(), bytes);
    assert!(fs::read_dir(&f.0).unwrap().all(|e| !e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".stereo-")));
}

#[test]
fn served_rpc_recovers_from_missing_input_and_honors_explicit_workers_in_yolo() {
    let f = Files::new();
    let src = f.wave();
    let output = f.file("served.wav");
    fs::write(&output, b"original").unwrap();
    movie_rpc::enable_mcp_settings(&f.0);
    let (_guard, port, key) = movie_rpc::start_serve(&f.0);
    let list = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = list["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == OP)
        .unwrap();
    let props = &tool["inputSchema"]["properties"];
    assert!(props.get("workers").unwrap().get("maximum").is_none());
    let widget: Value = serde_json::from_str(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .unwrap();
    for field in widget["controls"][OP]["fields"].as_array().unwrap() {
        let key = field.as_str().unwrap().split(':').next().unwrap();
        assert!(props[key].is_object(), "{key}");
    }
    for args in [
        json!({"source":f.file("missing.wav"),"output":output,"overwrite":true}),
        json!({"source":src,"output":output,"overwrite":true,"low_width":-1}),
    ] {
        let refused = movie_rpc::rpc_call(
            port,
            &key,
            "tools/call",
            json!({"name":OP,"arguments":args}),
        );
        assert_eq!(refused["isError"], true, "{refused}");
        assert_eq!(fs::read(&output).unwrap(), b"original");
    }
    let r = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"source":src,"output":output,"overwrite":true,
        "width":1.5,"workers":37,"resource_mode":"yolo"}),
    );
    assert_eq!(r["workers"], 37);
    assert_eq!(r["resource_mode"], "yolo");
    let a = pcm(&fs::read(&src).unwrap());
    let b = pcm(&fs::read(&output).unwrap());
    assert!((component(&b, 750.) / component(&a, 750.) - 1.5).abs() < 0.001);
    let preview = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"input":{
        "source":output,"action":"preview","hardware":false,"resource_mode":"yolo"}}),
    );
    assert_eq!(
        preview["workers"],
        disc_library::memory_budget::host_cpu_cores()
    );
    assert_eq!(preview["monitor"]["samples_written"], RATE);
    let unrelated = movie_rpc::tool_call(
        port,
        &key,
        "audio_loudness",
        json!({"source":output,"output":f.file("level.wav")}),
    );
    assert!(unrelated.is_object());
}

fn tones(n: usize) -> PcmTrack {
    PcmTrack::new(
        RATE,
        2,
        (0..n)
            .flat_map(|i| {
                let t = i as f32 * std::f32::consts::TAU / RATE as f32;
                let m = (440. * t).sin() * 0.18;
                let s = (1200. * t).sin() * 0.07;
                [m + s, m - s]
            })
            .collect(),
    )
}

#[test]
fn flac_survives_round_trip_and_a_tight_memory_budget_is_local() {
    let f = Files::new();
    let src = f.file("in.flac");
    let output = f.file("out.flac");
    let samples = tones(16001);
    fs::write(&src, flac::encode_flac(&samples).unwrap()).unwrap();
    f.success(&["--settings-set", "memory_budget.ceiling_bytes=65536"]);
    let request = json!({"source":src,"output":output,"width":0});
    let denied = f.cli(&[FLAG, &request.to_string()]);
    assert!(!denied.status.success(), "{}", message(&denied));
    assert!(!output.exists());
    let mut unbounded = request.clone();
    unbounded["resource_mode"] = json!("yolo");
    f.run(unbounded);
    let got = flac::decode_flac(&fs::read(&output).unwrap()).unwrap();
    assert_eq!(got.frames(), samples.frames());
    assert_eq!(got.sample_rate, RATE);
    for (a, b) in got
        .samples
        .chunks_exact(2)
        .zip(samples.samples.chunks_exact(2))
    {
        assert!((a[0] - a[1]).abs() < 1e-6 && (a[0] - (b[0] + b[1]) * 0.5).abs() < 1e-6);
    }
    assert!(!f
        .cli(&[
            FLAG,
            &json!({"source":src,"output":f.file("refused.flac")}).to_string()
        ])
        .status
        .success());
}

fn movie(src: &Path) {
    let tags = MediaTags {
        title: "Stereo example".into(),
        ..Default::default()
    };
    let chapters = [MarkerSpan {
        start_ms: 0,
        end_ms: 250,
        kind: MarkerKind::Chapter,
        label: "Start".into(),
    }];
    let mut writer = mp4::Mp4Writer::create(src, 64, 48, 24, &tags, &chapters).unwrap();
    let mut enc = h264::RealH264Encoder::new(64, 48, 24, 800);
    writer.set_picture_rate(24000, 1001).unwrap();
    writer.set_video_config(enc.avcc_record());
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    for i in 0..6 {
        let y: Vec<_> = (0..64 * 48)
            .map(|x| (24 + (x + i * 12) % 190) as u8)
            .collect();
        let (picture, _) = enc.encode_yuv420p(
            &topology,
            &y,
            &[124; 768],
            &[134; 768],
            i as u64 * 41708,
            i == 0,
        );
        writer
            .write_video_sample(&picture.avcc_sample, picture.keyframe)
            .unwrap();
    }
    writer
        .set_video_durations(&[1001, 999, 1003, 1001, 998, 1004])
        .unwrap();
    let sound = tones(10001);
    let aac = AacEncoder::new(RATE, 2, 192);
    let first = writer.add_audio(mp4::AudioTrackSpec::aac(
        "Commentary",
        *b"fra",
        RATE,
        2,
        aac.audio_specific_config(),
    ));
    writer.set_audio_default(first, false);
    writer.set_audio_frame_samples(first, 1024);
    for pkt in aac.encode_pcm_f32(&sound.samples, 0) {
        writer.write_audio_sample(first, &pkt.data).unwrap();
    }
    let (cookie, packets) = alac::encode_alac_packets(&sound).unwrap();
    let second = writer.add_audio(mp4::AudioTrackSpec::alac(
        "Main mix", *b"eng", RATE, 2, cookie,
    ));
    writer.set_audio_default(second, true);
    writer.set_audio_lead_ms(second, 36);
    for (pkt, len) in packets {
        writer
            .write_audio_sample_with_duration(second, &pkt, len)
            .unwrap();
    }
    let sub = writer.add_text_subtitle(mp4::SubtitleTrackSpec {
        name: "Dialogue".into(),
        language_iso639_2: *b"eng",
        width: 64,
        height: 48,
        palette_yuv: [0; 64],
        enabled: true,
    });
    writer
        .write_subtitle_sample(sub, 20, 100, b"\0\x05Hello")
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
fn movie_round_trip_preserves_picture_variable_timing_subtitles_edits_and_other_sound() {
    let f = Files::new();
    let source = f.file("clip.mp4");
    let output = f.file("wide.mp4");
    movie(&source);
    let r = f.run(json!({"source":source,"output":output,"track":1,"width":1.8,"workers":2}));
    assert_eq!(r["audio_tracks"], 2);
    assert_eq!(r["video"], true);
    assert_eq!(r["frames"], 10001);
    let a = mp4::read_tracks(&source).unwrap();
    let b = mp4::read_tracks(&output).unwrap();
    assert_eq!(a.len(), 4);
    assert_eq!(a.len(), b.len());
    assert_eq!(
        mp4::read_chapters(&source).unwrap(),
        mp4::read_chapters(&output).unwrap()
    );
    assert_eq!(
        mp4::read_mp4_title(&output).unwrap().as_deref(),
        Some("Stereo example")
    );
    for (i, (before, after)) in a.iter().zip(&b).enumerate() {
        assert_eq!(before.sample_durations, after.sample_durations);
        assert_eq!(before.timescale, after.timescale);
        assert_eq!(before.composition_offsets, after.composition_offsets);
        assert_eq!(before.duration_ticks, after.duration_ticks);
        assert_eq!(before.language, after.language);
        assert_eq!(before.name, after.name);
        assert_eq!(before.enabled, after.enabled);
        assert_eq!(before.start_delay_ticks, after.start_delay_ticks);
        let input = packets(&source, before);
        let delivery = packets(&output, after);
        if i == 2 {
            assert_ne!(input, delivery);
            let original = alac::decode_alac_packets(&before.alac_cookie, &input).unwrap();
            let processed = alac::decode_alac_packets(&after.alac_cookie, &delivery).unwrap();
            assert_eq!(original.frames(), processed.frames());
            for (x, y) in original
                .samples
                .chunks_exact(2)
                .zip(processed.samples.chunks_exact(2))
            {
                assert!((x[0] + x[1] - y[0] - y[1]).abs() < 1e-6);
                assert!(((x[0] - x[1]) * 1.8 - y[0] + y[1]).abs() < 1e-6);
            }
        } else {
            assert_eq!(input, delivery);
        }
        if after.is_video() {
            assert_eq!((after.width, after.height), (64, 48));
            let mut dec = h264::BaselineH264Decoder::from_avcc(&after.avcc_record).unwrap();
            for pkt in delivery {
                dec.decode_avcc_sample_checked(&pkt).unwrap();
            }
        }
    }
    let alt = f.file("commentary.mp4");
    f.run(json!({"source":source,"output":alt,"track":0,"width":0.5}));
    let c = mp4::read_tracks(&alt).unwrap();
    assert_eq!(c[1].codec, "alac");
    assert_eq!(c[1].duration_ticks, a[1].duration_ticks);
    assert_eq!(packets(&source, &a[2]), packets(&alt, &c[2]));
    let new = alac::decode_alac_packets(&c[1].alac_cookie, &packets(&alt, &c[1])).unwrap();
    assert!(new.samples.iter().any(|s| s.abs() > 0.05));
}

#[test]
fn float64_wave_keeps_sub_float_precision_and_multichannel_bystanders() {
    let f = Files::new();
    let src = f.file("precision.wav");
    let out = f.file("output.wav");
    let mut wave = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x03\0\x04\0".to_vec();
    wave.extend(RATE.to_le_bytes());
    wave.extend((RATE * 32).to_le_bytes());
    wave.extend(b"\x20\0\x40\0data");
    wave.extend((4096u32 * 32).to_le_bytes());
    for i in 0..4096 {
        let delta = (i as f64 * 0.13).sin() * 1e-11;
        for sample in [0.2 + delta, 0.2 - delta, 0.75, 0.124567890123456] {
            wave.extend(sample.to_le_bytes());
        }
    }
    let size = (wave.len() - 8) as u32;
    wave[4..8].copy_from_slice(&size.to_le_bytes());
    fs::write(&src, &wave).unwrap();
    f.run(json!({"source":src,"output":out,"width":2.}));
    let changed = fs::read(&out).unwrap();
    assert_eq!(&wave[..44], &changed[..44]);
    assert_ne!(&wave, &changed);
    for (a, b) in wave[44..]
        .chunks_exact(32)
        .zip(changed[44..].chunks_exact(32))
    {
        assert_eq!(&a[16..], &b[16..]);
        let difference = |raw: &[u8]| {
            f64::from_le_bytes(raw[..8].try_into().unwrap())
                - f64::from_le_bytes(raw[8..16].try_into().unwrap())
        };
        assert!((2. * difference(a) - difference(b)).abs() < 1e-15);
    }
}

#[test]
fn pcm_matroska_keeps_every_non_audio_byte_and_the_start_offset() {
    use disc_library::media_pipeline::mkv::{self, MkvAudioTrack, MkvPacket};
    let f = Files::new();
    let src = f.file("source.mkv");
    let out = f.file("stereo.mkv");
    let clip = f.file("sample.mp4");
    movie(&clip);
    let tracks = mp4::read_tracks(&clip).unwrap();
    let video = mkv::MkvVideoTrack {
        codec_id: "V_MPEG4/ISO/AVC".into(),
        codec_private: tracks[0].avcc_record.clone(),
        width: 64,
        height: 48,
        fps: (24, 1),
        packets: packets(&clip, &tracks[0])
            .into_iter()
            .enumerate()
            .map(|(i, data)| MkvPacket {
                timestamp_ms: i as u64 * 42,
                duration_ms: 42,
                keyframe: i == 0,
                data,
            })
            .collect(),
    };
    let audio = MkvAudioTrack {
        codec_id: "A_PCM/INT/LIT".into(),
        codec_private: Vec::new(),
        sample_rate: RATE,
        channels: 2,
        bit_depth: 16,
        language: *b"eng",
        name: "Program".into(),
        default_track: true,
        codec_delay_ns: 0,
        packets: tones(9600)
            .samples
            .chunks_exact(1920)
            .enumerate()
            .map(|(i, pcm)| MkvPacket {
                timestamp_ms: 32 + i as u64 * 20,
                duration_ms: 20,
                keyframe: true,
                data: pcm
                    .iter()
                    .flat_map(|s| ((*s * 32768.) as i16).to_le_bytes())
                    .collect(),
            })
            .collect(),
    };
    mkv::write_mkv(&src, Some(&video), &[audio]).unwrap();
    let r = f.run(json!({"source":src,"output":out,"width":0.}));
    assert_eq!(r["video"], true);
    assert_eq!(r["frames"], 9600);
    let idx = mkv::index_mkv_media(&out).unwrap();
    let mut got = fs::read(&out).unwrap();
    let original = fs::read(&src).unwrap();
    assert_ne!(original, got);
    let mut count = 0;
    for block in idx.blocks.iter().filter(|b| b.track_number == 2) {
        if count == 0 {
            assert_eq!(block.pts_ms, 32);
        }
        let range =
            block.payload_offset as usize..block.payload_offset as usize + block.payload_len;
        for frame in got[range.clone()].chunks_exact(4) {
            assert!(
                (i32::from(i16::from_le_bytes([frame[0], frame[1]]))
                    - i32::from(i16::from_le_bytes([frame[2], frame[3]])))
                .abs()
                    <= 1
            );
        }
        count += 1;
        got[range.clone()].copy_from_slice(&original[range]);
    }
    assert_eq!(count, 10);
    assert_eq!(original, got);
}

#[test]
fn aac_output_has_no_extra_block_of_delay_or_truncated_tail() {
    let f = Files::new();
    let src = f.file("clip.mp4");
    let dst = f.file("selected.mp4");
    movie(&src);
    f.run(json!({"source":src,"output":dst,"track":1,"width":1.4,"bitrate_kbps":192}));
    let tracks = mp4::read_tracks(&dst).unwrap();
    let sound = &tracks[2];
    assert_eq!(sound.duration_ticks, 10001);
    assert_eq!(
        sound.start_delay_ticks,
        mp4::read_tracks(&src).unwrap()[2].start_delay_ticks
    );
    assert_eq!(sound.codec, "mp4a");
    let pcm = disc_library::media_pipeline::aac_lc::decode_audio_with_rate(
        &packets(&dst, sound),
        2,
        RATE,
    )
    .unwrap();
    let reference = tones(10001);
    for range in [512..2048, 8192..10001] {
        let mut cross = 0.;
        let mut energy = 0.;
        for i in range {
            let original = reference.samples[2 * i] + reference.samples[2 * i + 1];
            let received = pcm[2 * i] + pcm[2 * i + 1];
            energy += original * original;
            cross += original * received;
        }
        assert!(
            cross / energy > 0.75,
            "misaligned AAC signal, gain {}",
            cross / energy
        );
    }
}

#[test]
fn compressed_matroska_keeps_chapters_captions_other_track_and_block_times() {
    use disc_library::media_pipeline::mkv::{self, MkvTrackKind, MkvTrackSpec, MkvWriter};
    let f = Files::new();
    let source = f.file("source.mkv");
    let out = f.file("out.mkv");
    let clip = f.file("video.mp4");
    movie(&clip);
    let video = mp4::read_tracks(&clip).unwrap().remove(0);
    let track = tones(10001);
    let (private, blocks) = flac::encode_flac_packets(&track).unwrap();
    let specs = [
        MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".into(),
            codec_private: video.avcc_record.clone(),
            language: *b"und",
            name: "Picture".into(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: 64,
                height: 48,
                default_duration_ns: 41708333,
                colour: Default::default(),
                bits_per_channel: 8,
            },
        },
        MkvTrackSpec {
            track_number: 2,
            codec_id: "A_FLAC".into(),
            codec_private: private.clone(),
            language: *b"ita",
            name: "Commentary".into(),
            default_track: false,
            kind: MkvTrackKind::Audio {
                sample_rate: RATE,
                channels: 2,
            },
        },
        MkvTrackSpec {
            track_number: 3,
            codec_id: "A_FLAC".into(),
            codec_private: private,
            language: *b"eng",
            name: "Main".into(),
            default_track: true,
            kind: MkvTrackKind::Audio {
                sample_rate: RATE,
                channels: 2,
            },
        },
        MkvTrackSpec {
            track_number: 4,
            codec_id: "S_TEXT/UTF8".into(),
            codec_private: Vec::new(),
            language: *b"eng",
            name: "Captions".into(),
            default_track: true,
            kind: MkvTrackKind::Subtitle,
        },
    ];
    let mut writer = MkvWriter::create(&source, "Movie title", &specs).unwrap();
    let mut events = vec![];
    for (i, data) in packets(&clip, &video).into_iter().enumerate() {
        events.push((i as u64 * 42, 1, None, i == 0, data));
    }
    let mut frame = 0;
    for (data, n) in blocks {
        for number in [2, 3] {
            events.push((
                29 + frame / 48,
                number,
                Some(u64::from(n) / 48),
                true,
                data.clone(),
            ));
        }
        frame += u64::from(n);
    }
    events.push((47, 4, Some(99), true, b"Caption".to_vec()));
    events.sort_by_key(|e| e.0);
    for (pts, number, length, key, bytes) in events {
        writer
            .write_block_with_duration(number, pts, length, key, &bytes)
            .unwrap();
    }
    writer
        .finish_with_chapters(
            Some(251),
            &[MarkerSpan {
                start_ms: 0,
                end_ms: 250,
                kind: MarkerKind::Chapter,
                label: "Start".into(),
            }],
        )
        .unwrap();
    let r = f.run(json!({"source":source,"output":out,"track":1,"width":0.0}));
    assert_eq!(r["frames"], 10001);
    let a = mkv::read_mkv_media(&source).unwrap();
    let b = mkv::read_mkv_media(&out).unwrap();
    assert_eq!(a.title, b.title);
    assert_eq!(a.duration_ms, b.duration_ms);
    assert_eq!(a.chapters, b.chapters);
    assert_eq!(b.tracks.len(), 4);
    assert_eq!(b.tracks[2].codec_id, "A_PCM/FLOAT/IEEE");
    assert_eq!(b.tracks[2].bit_depth, 32);
    assert_eq!(a.blocks.len(), b.blocks.len());
    let mut index = 0;
    for (x, y) in a.blocks.iter().zip(&b.blocks) {
        assert_eq!(
            (x.track_number, x.pts_ms, x.duration_ms, x.keyframe),
            (y.track_number, y.pts_ms, y.duration_ms, y.keyframe)
        );
        if x.track_number != 3 {
            assert_eq!(x.data, y.data);
        } else {
            for pair in y.data.chunks_exact(8) {
                assert_eq!(pair[..4], pair[4..]);
                let mid = f32::from_le_bytes(pair[..4].try_into().unwrap());
                assert!(
                    (mid - (track.samples[index] + track.samples[index + 1]) * 0.5).abs() < 1e-6
                );
                index += 2;
            }
        }
    }
    assert_eq!(index, track.samples.len());
    let p = f.run(json!({"source":out,"action":"preview","hardware":false,"track":1}));
    assert_eq!(p["frames"], 10001);
    assert_eq!(p["after"]["side_rms"], 0.);
}

#[test]
fn extensible_wave_keeps_valid_bits_and_rejects_an_absent_front_pair() {
    let f = Files::new();
    let source = f.file("aligned.wav");
    let output = f.file("edited.wav");
    let mut wave = b"RIFF\0\0\0\0WAVEfmt \x28\0\0\0\xfe\xff\x02\0".to_vec();
    wave.extend(RATE.to_le_bytes());
    wave.extend((RATE * 8).to_le_bytes());
    wave.extend(b"\x08\0\x20\0\x16\0\x18\0");
    wave.extend(3u32.to_le_bytes());
    wave.extend(b"\x01\0\0\0\0\0\x10\0\x80\0\0\xaa\0\x38\x9b\x71data");
    wave.extend((4096u32 * 8).to_le_bytes());
    for s in tones(4096).samples {
        wave.extend((((s * 8388608.) as i32) << 8).to_le_bytes());
    }
    let len = (wave.len() - 8) as u32;
    wave[4..8].copy_from_slice(&len.to_le_bytes());
    fs::write(&source, &wave).unwrap();
    let input = json!({"source":source,"output":output,"width":1.373,"overwrite":true});
    f.run(input.clone());
    let edited = fs::read(&output).unwrap();
    assert_eq!(&edited[..68], &wave[..68]);
    assert_ne!(edited, wave);
    let sum = |f: &[u8]| {
        f.chunks_exact(4)
            .map(|s| i64::from(i32::from_le_bytes(s.try_into().unwrap())))
            .sum::<i64>()
    };
    for (a, b) in wave[68..].chunks_exact(8).zip(edited[68..].chunks_exact(8)) {
        assert_eq!(sum(a), sum(b));
        assert_eq!((b[0], b[4]), (0, 0));
    }
    for (valid, mask) in [(24u16, 12u32), (33, 3)] {
        wave[38..40].copy_from_slice(&valid.to_le_bytes());
        wave[40..44].copy_from_slice(&mask.to_le_bytes());
        fs::write(&source, &wave).unwrap();
        assert!(!f.cli(&[FLAG, &input.to_string()]).status.success());
        assert_eq!(fs::read(&output).unwrap(), edited);
    }
}

#[test]
fn matroska_checksums_follow_the_new_audio_and_bad_crc_cannot_replace_output() {
    use disc_library::iso_archive::crc::crc32;
    use disc_library::media_pipeline::mkv::{self, MkvAudioTrack, MkvPacket};
    let f = Files::new();
    let src = f.file("checked.mka");
    let out = f.file("wide.mka");
    let track = MkvAudioTrack {
        codec_id: "A_PCM/INT/LIT".into(),
        codec_private: vec![],
        sample_rate: RATE,
        channels: 2,
        bit_depth: 16,
        language: *b"und",
        name: "Stereo".into(),
        default_track: true,
        codec_delay_ns: 0,
        packets: vec![MkvPacket {
            timestamp_ms: 0,
            duration_ms: 20,
            keyframe: true,
            data: tones(960)
                .samples
                .iter()
                .flat_map(|s| ((*s * 32768.) as i16).to_le_bytes())
                .collect(),
        }],
    };
    let mut raw = mkv::encode_mkv_bytes(None, &[track]).unwrap();
    let mut locations = vec![];
    for (id, added) in [(0x1F43_B675u32, 6u64), (0x1853_8067, 12)] {
        let at = raw.windows(4).position(|v| v == id.to_be_bytes()).unwrap() + 4;
        let (size, start) = mkv::read_vint_size(&raw, at).unwrap();
        let size = size.unwrap() + added;
        let width = start - at;
        assert_eq!(start + size as usize, raw.len() + 6);
        let bytes = ((1u64 << (7 * width)) | size).to_be_bytes();
        raw[at..start].copy_from_slice(&bytes[8 - width..]);
        let digest = crc32(&raw[start..]);
        raw.splice(
            start..start,
            [0xbf, 0x84].into_iter().chain(digest.to_le_bytes()),
        );
        for pos in &mut locations {
            *pos += 6;
        }
        locations.push(start + 2);
    }
    fs::write(&src, &raw).unwrap();
    let req = json!({"source":src,"output":out,"width":1.5,"overwrite":true});
    f.run(req.clone());
    let saved = fs::read(&out).unwrap();
    assert_ne!(saved, raw);
    for pos in locations {
        assert_eq!(
            &saved[pos..pos + 4],
            &crc32(&saved[pos + 4..]).to_le_bytes()
        );
    }
    *raw.last_mut().unwrap() ^= 1;
    fs::write(&src, raw).unwrap();
    let bad = f.cli(&[FLAG, &req.to_string()]);
    assert!(
        !bad.status.success() && message(&bad).contains("checksum"),
        "{}",
        message(&bad)
    );
    assert_eq!(fs::read(out).unwrap(), saved);
}

#[test]
fn operations_widget_keeps_both_audio_operations_with_a_valid_digest() {
    use sha2::{Digest, Sha256};
    let widget_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let raw = fs::read_to_string(&widget_path).expect("operations.dzv3 reads");
    let widget: Value = serde_json::from_str(&raw).expect("operations.dzv3 parses");
    let controls = widget["controls"]
        .as_object()
        .expect("operations.dzv3 has a controls object");
    assert!(
        controls.contains_key("audio_stereo_widening"),
        "operations.dzv3 must keep audio_stereo_widening"
    );
    assert!(
        controls.contains_key("audio_fingerprint"),
        "operations.dzv3 must keep audio_fingerprint"
    );
    assert!(
        controls.contains_key("combing_detection"),
        "operations.dzv3 must keep combing_detection"
    );
    assert!(
        controls.contains_key("audio_tremolo"),
        "operations.dzv3 must keep audio_tremolo"
    );
    assert!(
        controls.contains_key("audio_phaser"),
        "operations.dzv3 must keep audio_phaser"
    );
    let declared = widget["content_digest"]
        .as_str()
        .expect("operations.dzv3 declares content_digest");
    let mut body = widget.clone();
    body.as_object_mut()
        .expect("widget root is an object")
        .remove("content_digest");
    let canonical = serde_json::to_string(&body).expect("widget canonicalizes");
    let mut hasher = Sha256::new();
    hasher.update(canonical.as_bytes());
    let computed = format!("sha256:{:x}", hasher.finalize());
    assert_eq!(declared, computed, "the merged widget digest must match");
}

#[test]
fn served_cancel_during_output_keeps_the_old_file_and_the_server_available() {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::{Duration, Instant};
    let f = Files::new();
    let src = f.wave();
    let out = f.file("prior.wav");
    let wave = fs::read(&src).unwrap();
    let mut long = wave[..44].to_vec();
    for _ in 0..24 {
        long.extend(&wave[44..44 + RATE as usize * 4]);
    }
    let size = long.len() as u32;
    long[4..8].copy_from_slice(&(size - 8).to_le_bytes());
    long[40..44].copy_from_slice(&(size - 44).to_le_bytes());
    fs::write(&src, long).unwrap();
    fs::write(&out, &wave).unwrap();
    movie_rpc::enable_mcp_settings(&f.0);
    let (_guard, port, key) = movie_rpc::start_serve(&f.0);
    let request =
        json!({"name":OP,"arguments":{"source":src,"output":out,"workers":2,"overwrite":true}});
    let staged = || {
        fs::read_dir(&f.0).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".stereo-")
        })
    };
    std::thread::scope(|scope| {
        let job = scope.spawn(|| movie_rpc::rpc_reply(port, &key, "tools/call", request));
        let start = Instant::now();
        while !staged() && !job.is_finished() && start.elapsed() < Duration::from_secs(45) {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(staged(), "render did not reach the output stage");
        // movie_rpc::rpc_reply uses request id 1. A notification has no id
        // and returns an empty HTTP response instead of a JSON result.
        let cancel =
            json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})
                .to_string();
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        write!(socket,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{cancel}",cancel.len()).unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 202"), "{response}");
        let result = job.join().unwrap();
        assert!(
            result.to_string().to_lowercase().contains("cancel"),
            "{result}"
        );
    });
    assert_eq!(fs::read(&out).unwrap(), wave);
    assert!(!staged());
    let r = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"source":out,"action":"mono","hardware":false}),
    );
    assert_eq!(r["frames"], RATE);
}
