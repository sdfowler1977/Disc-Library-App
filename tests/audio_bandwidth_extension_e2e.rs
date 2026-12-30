//! Public operation tests. The only executable started here is the product.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;
use disc_library::{
    audio_codecs::{alac, flac, PcmTrack},
    media_pipeline::{
        compute::ComputeTopology,
        h264::{BaselineH264Decoder, RealH264Encoder},
        mp4::{self, AudioTrackSpec, Mp4Writer},
        types::{MediaTags, MemoryPolicy},
    },
};
use movie_rpc::*;
use serde_json::{json, Value};
use std::{
    f64::consts::TAU,
    fs::{self, File},
    path::{Path, PathBuf},
    process::Command,
};

const NAME: &str = "audio_bandwidth_extension";
const FLAG: &str = "--audio-bandwidth-extension";

struct Session(PathBuf);

impl Session {
    fn new(label: &str) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "bandwidth-{label}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn cli(&self, args: &[&str]) -> Result<Value, String> {
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args(args)
            .output()
            .unwrap();
        if !output.status.success() {
            return Err(String::from_utf8_lossy(&output.stderr).into_owned());
        }
        Ok(serde_json::from_slice(&output.stdout).expect("CLI JSON"))
    }
    fn render(&self, input: Value) -> Value {
        self.cli(&[FLAG, &input.to_string()]).unwrap()
    }
    fn source(&self) -> PathBuf {
        let path = self.0.join("input.flac");
        fs::write(&path, flac::encode_flac(&tone(3000., 16000)).unwrap()).unwrap();
        path
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tone(freq: f64, frames: usize) -> PcmTrack {
    PcmTrack::new(
        16000,
        2,
        (0..frames)
            .flat_map(|i| {
                let t = TAU * i as f64 / 16000.;
                [
                    (0.3 * (t * freq).sin()) as f32,
                    (0.1 * (t * 2000.).cos()) as f32,
                ]
            })
            .collect(),
    )
}

fn level(track: &PcmTrack, channel: usize, freq: f64) -> f64 {
    let (mut x, mut y) = (0., 0.);
    let start = track.frames() / 4;
    let end = track.frames() - start;
    for i in start..end {
        let (s, c) = (TAU * i as f64 * freq / track.sample_rate as f64).sin_cos();
        let v = f64::from(track.samples[i * track.channels + channel]);
        x += s * v;
        y += c * v;
    }
    x.hypot(y) * 2.0 / (end - start) as f64
}

fn flac_output(path: &Path) -> PcmTrack {
    flac::decode_flac(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn cli_extends_above_source_nyquist_and_all_controls_have_effect() {
    let session = Session::new("frequencies");
    let source = session.source();
    let analysis = session
        .cli(&[FLAG, "analyze", &json!({"source":source}).to_string()])
        .unwrap();
    let detected = analysis["tracks"][0]["detected_bandwidth_hz"]
        .as_f64()
        .unwrap();
    assert!((detected - 3000.).abs() < 10., "{analysis}");
    assert_eq!(analysis["tracks"][0]["crossover_hz"], detected);
    let render = |strength: f64, crossover: u32, workers: usize| {
        let path = session
            .0
            .join(format!("out-{strength}-{crossover}-{workers}.flac"));
        let receipt=session.render(json!({"source":source,"output":path,"sample_rate":96000,"strength":strength,
            "crossover_hz":crossover,"workers":workers,"fft_size":4096,"sinc_radius":40,"threshold_db":-50.0,
            "harmonic_decay":1.3,"resource_mode":"yolo"}));
        assert_eq!(receipt["workers"], workers);
        assert_eq!(receipt["workers_used"], workers);
        let data = flac_output(&path);
        assert_eq!(
            (data.sample_rate, data.channels, data.frames()),
            (96000, 2, 96000)
        );
        assert!((level(&data, 0, 3000.) - 0.3).abs() < 0.0002);
        assert!((level(&data, 1, 2000.) - 0.1).abs() < 0.0002);
        assert!(level(&data, 1, 9000.) < 0.00001);
        data
    };
    let full = render(1., 7500, 3);
    let energy = level(&full, 0, 9000.);
    assert!(energy > 0.04, "{energy}");
    assert!(level(&full, 0, 6000.) < 0.00001);
    assert_eq!(full.samples, render(1., 7500, 1).samples);
    assert!((level(&render(0.5, 7500, 2), 0, 9000.) - energy / 2.).abs() < 0.00002);
    assert!(level(&render(0., 7500, 2), 0, 9000.) < 0.00001);
    assert!(level(&render(1., 10000, 2), 0, 9000.) < 0.00001);
}

#[test]
fn settings_and_real_recorded_speech_preview() {
    let session = Session::new("preview");
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spoken_language/english_speech.mp3");
    session.cli(&["--settings-set",r#"audio_bandwidth_extension={"sample_rate":44100,"strength":0.7,"workers":2,"preview_duration_s":3}"#]).unwrap();
    let output = session.0.join("comparison.wav");
    let receipt = session
        .render(json!({"action":"preview","source":source,"output":output,"preview_start_s":1}));
    assert_eq!(receipt["tracks"][0]["output_frames"], 264600, "{receipt}");
    assert_eq!(receipt["comparison_split_frame"], 132300);
    assert_eq!(receipt["strength"], 0.7);
    assert!(receipt["tracks"][0]["added_rms"].as_f64().unwrap() > 0.);
    let bytes = fs::read(output).unwrap();
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 44100);
    let sound = &bytes[44..];
    assert_ne!(sound[..sound.len() / 2], sound[sound.len() / 2..]);
    for invalid in [
        json!({"source":source}),
        json!({"overwrite":true}),
        json!({"fft_size":123}),
        json!({"strength":1.1}),
        json!({"extra":true}),
    ] {
        assert!(
            session
                .cli(&["--settings-set", &format!("{NAME}={invalid}")])
                .is_err(),
            "{invalid}"
        );
    }
    let explicit=session.render(json!({"source":session.source(),"output":session.0.join("explicit.wav"),"sample_rate":48000}));
    assert_eq!(explicit["sample_rate"], 48000);
    assert_eq!(explicit["workers"], 2);
    assert_eq!(explicit["strength"], 0.7);
}

#[test]
fn scoped_failures_and_overwrite_leave_the_previous_file_untouched() {
    let session = Session::new("scope");
    let source = session.source();
    let output = session.0.join("existing.wav");
    fs::write(&output, b"previous").unwrap();
    let invalid = session.0.join("invalid.wav");
    fs::write(&invalid, b"RIFF\x04\0\0\0WAVE").unwrap();
    for args in [
        json!({"source":source,"output":output}),
        json!({"source":invalid,"output":output,"overwrite":true}),
        json!({"source":source,"output":output,"overwrite":true,"sample_rate":44100,"crossover_hz":22050}),
        json!({"source":source,"output":output,"overwrite":true,"fft_size":0}),
        json!({"source":source,"output":output,"overwrite":true,"strength":-0.1}),
        json!({"source":source,"output":output,"overwrite":true,"worker":3}),
        json!({"source":source,"output":output,"overwrite":true,"sample_rate":u32::MAX}),
    ] {
        assert!(session.cli(&[FLAG, &args.to_string()]).is_err(), "{args}");
        assert_eq!(fs::read(&output).unwrap(), b"previous");
    }
    let restored = session
        .render(json!({"source":source,"output":output,"overwrite":true,"sample_rate":88200}));
    assert_eq!(restored["tracks"][0]["output_frames"], 88200);
    assert_eq!(&fs::read(&output).unwrap()[..4], b"RIFF");
    assert!(!fs::read_dir(&session.0)
        .unwrap()
        .flatten()
        .any(|e| e.file_name().to_string_lossy().starts_with(".bandwidth-")));
}

/// A variable-rate picture and two real, independently decodable tracks. The
/// delayed second track is the default. Languages must stay in physical order.
fn movie(path: &Path) {
    let mut writer = Mp4Writer::create(path, 64, 32, 10, &MediaTags::default(), &[]).unwrap();
    let mut enc = RealH264Encoder::new(64, 32, 10, 1000);
    writer.set_video_config(enc.avcc_record());
    writer.set_picture_rate(90000, 9000).unwrap();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    for index in 0..4 {
        let (picture, _) = enc.encode_yuv420p(
            &topology,
            &vec![50 + index * 30; 64 * 32],
            &vec![120; 32 * 16],
            &vec![150; 32 * 16],
            u64::from(index) * 100000,
            index == 0,
        );
        writer
            .write_video_sample(&picture.avcc_sample, picture.keyframe)
            .unwrap();
    }
    writer
        .set_video_durations(&[8100, 9900, 7200, 10800])
        .unwrap();
    for (i, (freq, lang, name)) in [(2500., *b"fra", "Dialogue"), (3000., *b"eng", "Commentary")]
        .into_iter()
        .enumerate()
    {
        let (cookie, frames) = alac::encode_alac_packets(&tone(freq, 6400 - i * 800)).unwrap();
        let track = writer.add_audio(AudioTrackSpec::alac(name, lang, 16000, 2, cookie));
        writer.set_audio_default(track, i == 1);
        if i == 1 {
            writer.set_audio_lead_ms(track, 50);
        }
        for (packet, duration) in frames {
            writer
                .write_audio_sample_with_duration(track, &packet, duration)
                .unwrap();
        }
    }
    writer.finish().unwrap();
}

#[test]
fn served_movie_preserves_picture_timing_tracks_and_scoped_rpc_failure() {
    let session = Session::new("movie");
    let source = session.0.join("input.mp4");
    movie(&source);
    let target = session.0.join("extended.mp4");
    fs::write(&target, b"prior").unwrap();
    enable_mcp_settings(&session.0);
    let (_guard, port, key) = start_serve(&session.0);
    let catalog = rpc_call(port, &key, "tools/list", json!({}));
    let schema = &catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == NAME)
        .unwrap()["inputSchema"];
    for field in [
        "sample_rate",
        "strength",
        "crossover_hz",
        "threshold_db",
        "workers",
        "resource_mode",
        "sinc_radius",
        "fft_size",
        "harmonic_decay",
        "overwrite",
        "preview_track",
        "preview_start_s",
        "preview_duration_s",
    ] {
        assert!(
            schema["properties"].get(field).is_some(),
            "{field}: {schema}"
        );
    }
    let failed = rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name":NAME,"arguments":{"source":session.0.join("missing.wav"),"output":target,"overwrite":true}}),
    );
    assert_eq!(failed["isError"], true, "{failed}");
    assert!(failed["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("missing.wav"));
    assert_eq!(fs::read(&target).unwrap(), b"prior");
    assert_eq!(rpc_call(port, &key, "ping", json!({})), json!({}));
    let probe = rpc_reply(
        port,
        &key,
        NAME,
        json!({"source":source,"action":"analyze"}),
    );
    assert_eq!(
        probe["result"]["tracks"].as_array().map(Vec::len),
        Some(2),
        "{probe}"
    );
    let result = tool_call(
        port,
        &key,
        NAME,
        json!({"input":{"source":source,"output":target,"sample_rate":96000,"strength":0.8,"crossover_hz":7000,"workers":3,"overwrite":true}}),
    );
    assert_eq!(result["video_preserved"], true);
    let src = mp4::read_tracks(&source).unwrap();
    let dst = mp4::read_tracks(&target).unwrap();
    assert_eq!(dst.len(), 3);
    let mut original = File::open(&source).unwrap();
    let mut delivered = File::open(&target).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&dst[0].avcc_record).unwrap();
    assert_eq!((dst[0].width, dst[0].height), (64, 32));
    assert_eq!(dst[0].timescale, src[0].timescale);
    assert_eq!(dst[0].sample_durations, src[0].sample_durations);
    assert_eq!(dst[0].composition_offsets, src[0].composition_offsets);
    for i in 0..4 {
        let sample = mp4::read_sample(&mut delivered, &dst[0], i).unwrap();
        assert_eq!(sample, mp4::read_sample(&mut original, &src[0], i).unwrap());
        decoder.decode_avcc_sample_checked(&sample).unwrap();
    }
    for index in 1..=2 {
        let track = &dst[index];
        let before = &src[index];
        assert_eq!(track.language, before.language);
        assert_eq!(track.name, before.name);
        assert_eq!(track.enabled, before.enabled);
        assert_eq!(track.start_delay_ms, before.start_delay_ms);
        assert_eq!(track.timescale, 96000);
        assert_eq!(track.duration_ticks, before.duration_ticks * 6);
        let packets: Vec<_> = (0..track.sizes.len())
            .map(|i| mp4::read_sample(&mut delivered, track, i).unwrap())
            .collect();
        let pcm = alac::decode_alac_packets(&track.alac_cookie, &packets).unwrap();
        assert_eq!((pcm.sample_rate, pcm.channels), (96000, 2));
        assert!(level(&pcm, 0, if index == 1 { 10000. } else { 9000. }) > 0.01);
    }
}
