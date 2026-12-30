//! Exercise the installed command path and paired loopback API against a
//! lossless VFR movie. All samples are encoded and decoded by this product.
#[path = "support/movie_server.rs"]
mod server;

use disc_library::{
    hdr_replay_widgets::{canonical_json, parse_json, Json},
    media_pipeline::{
        aac::AacEncoder,
        compute::ComputeTopology,
        h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::{self, AudioTrackSpec, Mp4Writer},
        types::{MediaTags, MemoryPolicy},
    },
    memory_budget::host_cpu_cores,
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const FLAG: &str = "--keyframe-restoration";
const WIDTH: usize = 64;
const HEIGHT: usize = 48;
const DURATIONS: [u32; 10] = [900, 1100, 900, 1100, 900, 1100, 900, 1100, 900, 1100];
const EDIT: &str = r#""denoise":0,"sharpen":0,"keyframes":[{"frame":2,"brightness":0.25,"x":20,"y":18,"width":6,"height":8}]"#;
static NEXT: AtomicUsize = AtomicUsize::new(0);

fn path(p: &Path) -> String {
    canonical_json(&Json::Str(p.to_string_lossy().into_owned()))
}

struct Movie(PathBuf);
impl Drop for Movie {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Movie {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "restoration-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let movie = Self(dir);
        let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, 25, 0);
        config.rate_control = RateControlMode::Lossless;
        config.full_range = true;
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealH264Encoder::with_config(config);
        let mut writer = Mp4Writer::create(
            &movie.0.join("source.mp4"),
            WIDTH as u32,
            HEIGHT as u32,
            25,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_video_config(encoder.avcc_record());
        writer.set_picture_rate(25000, 1000).unwrap();
        writer.set_color_info(1, 1, 1, true);
        let audio = AacEncoder::new(48000, 2, 128);
        let track = writer.add_audio(AudioTrackSpec::aac(
            "Sound",
            *b"eng",
            48000,
            2,
            audio.audio_specific_config(),
        ));
        let uv = vec![128; WIDTH * HEIGHT / 4];
        for i in 0..DURATIONS.len() {
            let mut y = vec![if i < 6 { 32 } else { 180 }; WIDTH * HEIGHT];
            if i < 6 {
                for row in 12..36 {
                    for column in 10..30 {
                        y[row * WIDTH + column + 2 * i] =
                            (75 + (column * 41 + row * 37 + column * row * 13) % 72) as u8;
                    }
                }
            }
            let (frame, _) = encoder
                .try_encode_yuv420p(&topology, &y, &uv, &uv, i as u64 * 40000, true)
                .unwrap();
            writer.write_video_sample(&frame.avcc_sample, true).unwrap();
        }
        writer.set_video_durations(&DURATIONS).unwrap();
        let pcm: Vec<i16> = (0..DURATIONS.len() * 1920 * 2)
            .map(|n| ((n / 2) % 100) as i16 * 80 - 4000)
            .collect();
        for sample in audio.encode_pcm(&pcm, 0) {
            writer.write_audio_sample(track, &sample.data).unwrap();
        }
        writer.finish().unwrap();
        movie
    }

    fn request(&self, output: &str, fields: &str) -> String {
        format!(
            r#"{{"source":{},"output":{},{fields}}}"#,
            path(&self.0.join("source.mp4")),
            path(&self.0.join(output))
        )
    }

    fn cli(&self, args: &[&str], success: bool) -> String {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .env("DISC_LIBRARY_DATA", &self.0)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.success(), success, "{args:?} {stdout} {stderr}");
        if success {
            canonical_json(&parse_json(&stdout).unwrap())
        } else {
            format!("{stdout}{stderr}")
        }
    }

    fn verify(&self, output: &str, edited: std::ops::Range<usize>) {
        let decode = |name: &str| {
            let file = self.0.join(name);
            let tracks = mp4::read_tracks(&file).unwrap();
            let video = tracks.iter().find(|t| t.is_video()).unwrap();
            let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
            assert_eq!(tracks.len(), 2);
            assert_eq!(
                (video.width as usize, video.height as usize),
                (WIDTH, HEIGHT)
            );
            assert_eq!(video.sample_durations, DURATIONS);
            assert_eq!(video.timescale, 25000);
            assert_eq!(video.color_nclx, Some((1, 1, 1, true)));
            assert!(!audio.sizes.is_empty());
            let mut file = fs::File::open(file).unwrap();
            let sound: Vec<_> = (0..audio.sizes.len())
                .map(|i| mp4::read_sample(&mut file, audio, i).unwrap())
                .collect();
            let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
            let pictures: Vec<_> = (0..video.sizes.len())
                .map(|i| {
                    let sample = mp4::read_sample(&mut file, video, i).unwrap();
                    let frame = decoder.decode_avcc_sample(&sample).unwrap();
                    (frame.y, frame.u, frame.v)
                })
                .collect();
            assert_eq!(pictures.len(), DURATIONS.len());
            (
                (sound, audio.timescale, audio.sample_durations.clone()),
                pictures,
            )
        };
        let (audio, source) = decode("source.mp4");
        let (restored, frames) = decode(output);
        assert_eq!(audio, restored, "Audio timing and packets must be exact");
        for (i, (a, b)) in source.iter().zip(frames.iter()).enumerate() {
            if edited.contains(&i) {
                let p = 22 * WIDTH + 18 + i * 2;
                assert!(
                    b.0[p] > a.0[p] + 30,
                    "frame {i} at {p}: {} -> {}",
                    a.0[p],
                    b.0[p]
                );
                assert_eq!(b.0[0], a.0[0]);
                if i == 5 {
                    assert_eq!(
                        b.0[22 * WIDTH + 20],
                        a.0[22 * WIDTH + 20],
                        "patch must leave its old position"
                    );
                }
            } else {
                assert!(a == b, "unexpected change on frame {i}");
            }
        }
    }
}

#[test]
fn motion_audio_cuts_and_explicit_workers() {
    let m = Movie::new();
    let workers = host_cpu_cores() + 1;
    let request = m.request("edit.mp4", &format!(r#"{EDIT},"workers":{workers}"#));
    let reply = m.cli(&[FLAG, &request], true);
    for field in ["workers", "workers_requested", "workers_used"] {
        assert!(
            reply.contains(&format!(r#""{field}":{workers}"#)),
            "{reply}"
        );
    }
    assert!(
        reply.contains(r#""cuts":[6]"#) && reply.contains(r#""propagated_frames":5"#),
        "{reply}"
    );
    m.verify("edit.mp4", 0..6);
    let request = m.request("neutral.mov", &format!(r#"{EDIT},"correction_strength":0"#));
    let reply = m.cli(&["--memory-budget-mode", "yolo", FLAG, &request], true);
    assert!(
        reply.contains(&format!(r#""workers_used":{}"#, host_cpu_cores())),
        "{reply}"
    );
    m.verify("neutral.mov", 0..0);
}

#[test]
fn saved_settings_and_manual_overrides() {
    let m = Movie::new();
    for invalid in [
        "keyframe_restoration.decay=1.1",
        r#"keyframe_restoration={"cuts":[3]}"#,
        r#"keyframe_restoration={"overwrite":true}"#,
    ] {
        m.cli(&["--settings-set", invalid], false);
    }
    m.cli(
        &[
            "--settings-set",
            r#"keyframe_restoration={"propagation":"forward","workers":3}"#,
        ],
        true,
    );
    m.cli(
        &["--settings-set", "keyframe_restoration.max_distance=1"],
        true,
    );
    let reply = m.cli(&[FLAG, &m.request("saved.mp4", EDIT)], true);
    assert!(reply.contains(r#""workers_used":3"#), "{reply}");
    m.verify("saved.mp4", 2..4);
    let request = m.request(
        "custom.mp4",
        &format!(r#"{EDIT},"propagation":"backward","max_distance":0,"cuts":[{{"frame":1}}]"#),
    );
    m.cli(&[FLAG, &request], true);
    m.verify("custom.mp4", 1..3);
}

#[test]
fn invalid_edits_and_source_alias_protect_files() {
    let m = Movie::new();
    let output = m.0.join("existing.mp4");
    fs::write(&output, b"previous").unwrap();
    for invalid in [
        r#""keyframes":[1,1]"#,
        r#""keyframes":[{"frame":2,"x":1}]"#,
        r#""keyframes":[{"frame":3,"bogus":1}]"#,
        r#""cuts":[15]"#,
        r#""keyframes":[10]"#,
    ] {
        m.cli(
            &[
                FLAG,
                &m.request("existing.mp4", &format!(r#""overwrite":true,{invalid}"#)),
            ],
            false,
        );
        assert_eq!(fs::read(&output).unwrap(), b"previous");
    }
    m.cli(&[FLAG, &m.request("existing.mp4", EDIT)], false);
    assert_eq!(fs::read(&output).unwrap(), b"previous");
    let source = m.0.join("source.mp4");
    let before = fs::read(&source).unwrap();
    fs::hard_link(&source, m.0.join("same.mov")).unwrap();
    m.cli(
        &[FLAG, &m.request("same.mov", r#""overwrite":true"#)],
        false,
    );
    assert_eq!(fs::read(&source).unwrap(), before);
}

#[test]
fn served_rpc_failure_is_scoped_and_recovery_preserves_the_movie() {
    let m = Movie::new();
    server::enable_mcp_settings(&m.0);
    let (_guard, port, key) = server::start_serve(&m.0);
    let rpc = |method: &str, params: &str| {
        let body = format!(r#"{{"jsonrpc":"2.0","id":1,"method":"{method}","params":{params}}}"#);
        server::post(port, &key, &body)
    };
    let list = rpc("tools/list", "{}");
    assert!(list.contains(r#""name":"keyframe_restoration""#) && list.contains("color_tolerance"));
    let call = |name: &str, args: &str| {
        rpc(
            "tools/call",
            &format!(r#"{{"name":"{name}","arguments":{args}}}"#),
        )
    };
    let output = m.0.join("served.mp4");
    fs::write(&output, b"previous").unwrap();
    let args = m.request(
        "served.mp4",
        &format!(r#"{EDIT},"workers":2,"overwrite":true"#),
    );
    let refused = call(
        "keyframe_restoration",
        &args.replace("source.mp4", "absent.mp4"),
    );
    assert!(refused.contains("Source movie not found"), "{refused}");
    assert_eq!(fs::read(&output).unwrap(), b"previous");
    let scan = call(
        "scene_cut",
        &format!(
            r#"{{"action":"analyze","source":{}}}"#,
            path(&m.0.join("source.mp4"))
        ),
    );
    assert!(
        scan.contains(r#""isError":false"#) && scan.contains(r#""frames":10"#),
        "{scan}"
    );
    let result = call("keyframe_restoration", &format!(r#"{{"input":{args}}}"#));
    assert!(
        result.contains(r#""isError":false"#) && result.contains(r#""cuts":[6]"#),
        "{result}"
    );
    m.verify("served.mp4", 0..6);
}
