//! Exercise the command, saved settings, and a live loopback server. The
//! reference movie has lossless luma and chroma, a hard cut, and AAC audio.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;
use disc_library::media_pipeline::{
    aac::AacEncoder,
    color,
    compute::ComputeTopology,
    h264::{self, BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Writer},
    quality,
    types::{MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

const OP: &str = "target_quality_encoding";
const FLAG: &str = "--target-quality-encoding";
const WIDTH: usize = 64;
const HEIGHT: usize = 48;
const COUNT: usize = 8;
static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Movie(PathBuf);
impl Movie {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "quality-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let movie = Self(dir);
        let mut config = H264EncoderConfig::new(WIDTH, HEIGHT, 25, 0);
        config.rate_control = RateControlMode::Lossless;
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealH264Encoder::with_config(config);
        let mut writer = Mp4Writer::create(
            &movie.source(),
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
            "Private track name",
            *b"eng",
            48000,
            2,
            audio.audio_specific_config(),
        ));
        for n in 0..COUNT {
            let (y, u, v) = picture(n);
            let (frame, _) = encoder
                .try_encode_yuv420p(&topology, &y, &u, &v, n as u64 * 40000, true)
                .unwrap();
            writer.write_video_sample(&frame.avcc_sample, true).unwrap();
        }
        writer
            .set_video_durations(&[900, 1100, 900, 1100, 900, 1100, 900, 1100])
            .unwrap();
        let pcm: Vec<i16> = (0..COUNT * 1920 * 2)
            .map(|n| ((n / 2) % 100) as i16 * 80 - 4000)
            .collect();
        for sample in audio.encode_pcm(&pcm, 0) {
            writer.write_audio_sample(track, &sample.data).unwrap();
        }
        writer.finish().unwrap();
        movie
    }
    fn source(&self) -> PathBuf {
        self.0.join("source.mp4")
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .env("DISC_LIBRARY_DATA", &self.0)
            .output()
            .unwrap()
    }
    fn ok(&self, args: &[&str]) -> Value {
        let out = self.run(args);
        assert!(
            out.status.success(),
            "{args:?}: {} {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn request(&self, name: &str) -> Value {
        json!({"source":self.source(),"output":self.0.join(name),"target_quality":70.0,
            "min_qp":0,"max_qp":48,"qp_step":12,"workers":3})
    }
}
impl Drop for Movie {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn picture(n: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let y = if n < 4 {
        vec![32; WIDTH * HEIGHT]
    } else {
        (0..WIDTH * HEIGHT)
            .map(|p| {
                let (x, y) = (p % WIDTH, p / WIDTH);
                130 + ((x * 17 + y * 13 + (x * y) % 71 + n * 7) % 100) as u8
            })
            .collect()
    };
    (
        y,
        vec![if n < 4 { 128 } else { 112 }; WIDTH * HEIGHT / 4],
        vec![if n < 4 { 128 } else { 133 }; WIDTH * HEIGHT / 4],
    )
}

fn verify(report: &Value) {
    let path = Path::new(report["output"].as_str().unwrap());
    let bytes = fs::read(path).unwrap();
    assert_eq!(report["output_bytes"], bytes.len() as u64);
    for tag in [
        b"Private track name".as_slice(),
        b"\xa9too",
        b"\xa9xyz",
        b"c2pa",
        b"udta",
        b"chpl",
    ] {
        assert!(
            !bytes.windows(tag.len()).any(|b| b == tag),
            "unwanted tag {tag:?}"
        );
    }
    let tracks = mp4::read_tracks(path).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let audio = tracks.iter().find(|t| &t.handler == b"soun").unwrap();
    assert!(!audio.sizes.is_empty());
    assert_eq!(video.sizes.len(), COUNT);
    assert_eq!(video.timescale, 25000);
    assert_eq!(video.color_nclx, Some((1, 1, 1, true)));
    assert_eq!(
        video.sample_durations,
        [900, 1100, 900, 1100, 900, 1100, 900, 1100]
    );
    assert_eq!(report["scene_count"], 2);
    assert_eq!(report["scenes"][0]["end_frame"], 4);
    assert_eq!(report["scenes"][1]["start_frame"], 4);
    assert_eq!(
        report["video_bytes"],
        video.sizes.iter().map(|&n| u64::from(n)).sum::<u64>()
    );
    let mut file = fs::File::open(path).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    let mut measured = Vec::new();
    for index in 0..COUNT {
        let raw = mp4::read_sample(&mut file, video, index).unwrap();
        h264::verify_avcc_sample_clean(&raw).unwrap();
        if index % 4 == 0 {
            // A fresh decoder must be able to start on every scene.
            let mut fresh = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
            fresh.decode_avcc_sample(&raw).unwrap();
        }
        let decoded = decoder.decode_avcc_sample(&raw).unwrap();
        let (y, u, v) = picture(index);
        let rgb = color::yuv420p_matrix_to_rgb24(&y, &u, &v, WIDTH, HEIGHT, 1, true).unwrap();
        let reconstructed = color::yuv420p_matrix_to_rgb24(
            &decoded.y, &decoded.u, &decoded.v, WIDTH, HEIGHT, 1, true,
        )
        .unwrap();
        measured.push(quality::perceptual_rgb24(&rgb, &reconstructed, WIDTH, HEIGHT).unwrap());
    }
    for (i, group) in measured.chunks_exact(4).enumerate() {
        let scene = &report["scenes"][i];
        assert_eq!(
            scene["minimum_quality"],
            group.iter().copied().fold(100., f64::min)
        );
        assert_eq!(scene["mean_quality"], group.iter().sum::<f64>() / 4.);
        assert_eq!(
            scene["video_bytes"],
            video.sizes[i * 4..i * 4 + 4].iter().sum::<u32>()
        );
    }
    let misses = measured
        .iter()
        .filter(|&&v| v < report["target_quality"].as_f64().unwrap())
        .count();
    assert_eq!(report["missed_frames"], misses);
    assert_eq!(report["target_met"], misses == 0);
    assert_eq!(report["warning"].is_null(), misses == 0);
    println!(
        "{} bytes, minimum {}, mean {}, scenes {}",
        bytes.len(),
        report["minimum_quality"],
        report["mean_quality"],
        report["scenes"]
    );
}

#[test]
fn cli_selects_the_smallest_passing_scene_and_matches_readback() {
    let movie = Movie::new();
    let request = movie.request("adaptive.mp4");
    let result = movie.ok(&[FLAG, "encode", &request.to_string()]);
    verify(&result);
    assert_eq!(result["workers"], 3);
    assert_eq!(result["target_met"], true);
    assert_ne!(result["scenes"][0]["qp"], result["scenes"][1]["qp"]);
    let mut fixed = movie.request("fixed.mp4");
    fixed["shortfall"] = json!("report");
    fixed["overwrite"] = json!(true);
    for qp in [0, 12, 24, 36, 48] {
        fixed["min_qp"] = json!(qp);
        fixed["max_qp"] = json!(qp);
        let reference = movie.ok(&[FLAG, &fixed.to_string()]);
        for i in 0..2 {
            let candidate = &reference["scenes"][i];
            if candidate["target_met"] == true {
                assert!(
                    candidate["video_bytes"].as_u64()
                        >= result["scenes"][i]["video_bytes"].as_u64()
                );
            }
        }
    }
    let mut single = movie.request("serial.mp4");
    single["workers"] = json!(1);
    let other = movie.ok(&[FLAG, &single.to_string()]);
    assert_eq!(other["scenes"], result["scenes"]);
    assert_eq!(
        fs::read(movie.0.join("serial.mp4")).unwrap(),
        fs::read(movie.0.join("adaptive.mp4")).unwrap()
    );
}

#[test]
fn prores_xq_alpha_source_reaches_the_same_scene_search() {
    use disc_library::media_pipeline::{
        mp4::Mp4Brand,
        prores::{ProResEncoder, ProResProfile},
    };
    let movie = Movie::new();
    let source = movie.0.join("alpha.mov");
    let mut writer = Mp4Writer::create(&source, 64, 48, 25, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"ap4x", [0; 4], Vec::new());
    let encoder = ProResEncoder::new(WIDTH, HEIGHT, ProResProfile::ProRes4444Xq);
    let neutral = vec![2048; WIDTH * HEIGHT];
    let alpha: Vec<u16> = (0..WIDTH * HEIGHT).map(|n| (n * 15) as u16).collect();
    for level in [512, 512, 3200, 3200] {
        let y = vec![level; WIDTH * HEIGHT];
        let packet = encoder
            .encode_yuv444p12_alpha(&y, &neutral, &neutral, Some(&alpha), 2)
            .unwrap();
        writer.write_video_sample(&packet, true).unwrap();
    }
    writer.finish().unwrap();
    let mut request = movie.request("converted.mp4");
    request["source"] = json!(source);
    let result = movie.ok(&[FLAG, &request.to_string()]);
    assert_eq!(result["target_met"], true);
    assert_eq!(result["frames"], 4);
    assert_eq!(result["scene_count"], 2);
    let tracks = mp4::read_tracks(&movie.0.join("converted.mp4")).unwrap();
    assert_eq!(tracks[0].codec, "avc1");
    assert_eq!(tracks[0].sizes.len(), 4);
}

#[test]
fn strict_shortfall_keeps_the_existing_movie_and_report_names_every_miss() {
    let movie = Movie::new();
    let out = movie.0.join("held.mp4");
    fs::write(&out, b"held").unwrap();
    let mut request = movie.request("held.mp4");
    request["target_quality"] = json!(100.0);
    request["min_qp"] = json!(48);
    request["overwrite"] = json!(true);
    let failure = movie.run(&[FLAG, &request.to_string()]);
    assert!(!failure.status.success());
    let message = format!(
        "{}{}",
        String::from_utf8_lossy(&failure.stdout),
        String::from_utf8_lossy(&failure.stderr)
    );
    assert!(
        message.contains("below target") && message.contains("frame"),
        "{message}"
    );
    assert_eq!(fs::read(&out).unwrap(), b"held");
    request["shortfall"] = json!("report");
    let reported = movie.ok(&[FLAG, &request.to_string()]);
    verify(&reported);
    assert_eq!(reported["target_met"], false);
    let saved = fs::read(&out).unwrap();
    request["overwrite"] = json!(false);
    assert!(!movie.run(&[FLAG, &request.to_string()]).status.success());
    assert_eq!(fs::read(&out).unwrap(), saved);
    let alias = movie.0.join("alias.mp4");
    fs::hard_link(movie.source(), &alias).unwrap();
    request["overwrite"] = json!(true);
    request["output"] = json!(alias);
    assert!(!movie.run(&[FLAG, &request.to_string()]).status.success());
    for entry in fs::read_dir(&movie.0).unwrap() {
        assert!(!entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".scene-cut-"));
    }
}

#[test]
fn registry_persists_only_options_and_explicit_requests_take_precedence() {
    let movie = Movie::new();
    for setting in [
        "target_quality_encoding.target_quality=101",
        "target_quality_encoding.min_qp=52",
        "target_quality_encoding.qp_step=0",
        r#"target_quality_encoding={"overwrite":true}"#,
        r#"target_quality_encoding={"min_qp":30,"max_qp":20}"#,
    ] {
        assert!(
            !movie.run(&["--settings-set", setting]).status.success(),
            "{setting}"
        );
    }
    movie.ok(&[
        "--settings-set",
        r#"target_quality_encoding={"target_quality":20,"min_qp":6,"max_qp":12,"qp_step":6}"#,
    ]);
    movie.ok(&[
        "--settings-set",
        "target_quality_encoding.target_quality=38.5",
    ]);
    let mut request = json!({"source":movie.source(),"output":movie.0.join("saved.mp4")});
    let saved = movie.ok(&[FLAG, &request.to_string()]);
    assert_eq!(saved["target_quality"], 38.5);
    assert_eq!(saved["quantizers"], json!([6, 12]));
    request["target_quality"] = json!(45.25);
    request["output"] = json!(movie.0.join("explicit.mp4"));
    let result = movie.ok(&[FLAG, &request.to_string()]);
    assert_eq!(result["target_quality"], 45.25);
    verify(&result);
}

#[test]
fn served_rpc_advertises_options_and_recovers_from_a_quality_miss() {
    use movie_rpc::*;
    let movie = Movie::new();
    enable_mcp_settings(&movie.0);
    let (_server, port, key) = start_serve(&movie.0);
    let list = rpc_call(port, &key, "tools/list", json!({}));
    let tool = list["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == OP)
        .unwrap();
    assert_eq!(
        tool["inputSchema"]["properties"]["target_quality"]["maximum"],
        100
    );
    let mut request = movie.request("served.mp4");
    request["min_qp"] = json!(48);
    request["target_quality"] = json!(100);
    let refused = rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name":OP,"arguments":request}),
    );
    assert!(refused.to_string().contains("below target"), "{refused}");
    assert!(!movie.0.join("served.mp4").exists());
    let scan = tool_call(
        port,
        &key,
        "scene_cut",
        json!({"action":"analyze","source":movie.source()}),
    );
    assert_eq!(scan["frames"], COUNT);
    let response = tool_call(port, &key, OP, json!({"input":movie.request("served.mp4")}));
    verify(&response);
    assert_eq!(response["target_met"], true);
}
