//! Exercise the shipped command and served operation using independently
//! decoded stills, variable-duration AVC with AAC, and 16-bit RGBA movies.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::media_pipeline::{
    aac_lc::{encode_aac_lc_frame, AacLcStreamDecoder},
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer},
    types::{MediaTags, MemoryPolicy},
};
use disc_library::preview_media_io::{read_source_frame, FrameData, FrameSelector};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

const OP: &str = "video_colorization";
const FLAG: &str = "--video-colorization";

struct Job(PathBuf);

impl Job {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "video-colorization-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }
    fn ok(&self, args: &[&str]) -> Value {
        let out = self.run(args);
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn execute(&self, request: Value) -> Value {
        self.ok(&[FLAG, &request.to_string()])
    }
    fn refuse(&self, args: &[&str]) -> String {
        let out = self.run(args);
        assert!(!out.status.success(), "{args:?}");
        String::from_utf8(out.stderr).unwrap()
    }
    fn gray(&self) -> PathBuf {
        let path = self.path("tones.pgm");
        let mut image = b"P5\n# grayscale ramp\n256 2\n255\n".to_vec();
        image.extend(0u8..=255);
        image.extend((0u8..=255).rev());
        fs::write(&path, image).unwrap();
        path
    }
    fn video_frame(&self, movie: &Path, index: usize) -> FrameData {
        let tracks = mp4::read_tracks(movie).unwrap();
        let track = tracks.iter().find(|t| t.is_video()).unwrap();
        assert_eq!(track.codec, "png ");
        let sample = mp4::read_sample(&mut File::open(movie).unwrap(), track, index).unwrap();
        let file = self.path("decoded.png");
        fs::write(&file, sample).unwrap();
        decode(&file)
    }
    fn assert_clean(&self) {
        for item in fs::read_dir(&self.0).unwrap() {
            assert_ne!(
                item.unwrap().path().extension().and_then(|s| s.to_str()),
                Some("part")
            );
        }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn decode(path: &Path) -> FrameData {
    read_source_frame(path, &FrameSelector::default(), 0).unwrap()
}

fn luma(pixel: &[u16]) -> f64 {
    0.2126 * f64::from(pixel[0]) + 0.7152 * f64::from(pixel[1]) + 0.0722 * f64::from(pixel[2])
}

fn rgba_movie(path: &Path, colors: &[[u16; 3]]) {
    let mut writer = Mp4Writer::create(path, 32, 16, 24, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"png ", [0; 4], Vec::new());
    writer.set_video_sample_depth(64);
    writer.set_picture_rate(24000, 1001).unwrap();
    for (frame, rgb) in colors.iter().enumerate() {
        let mut rgba = Vec::new();
        for i in 0..512 {
            let a = if i == 0 { (frame * 777) as u16 } else { 65535 };
            rgba.extend([rgb[0], rgb[1], rgb[2], a]);
        }
        let bytes = disc_library::snapshot_png::encode_rgba16(32, 16, &rgba);
        writer.write_video_sample(&bytes, true).unwrap();
    }
    writer.finish().unwrap();
}

fn sound_movie(path: &Path) {
    let mut writer = Mp4Writer::create(path, 64, 32, 30, &MediaTags::default(), &[]).unwrap();
    let mut encoder = RealH264Encoder::new(64, 32, 30, 2400);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    writer.set_video_config(encoder.avcc_record());
    writer.set_color_info(1, 1, 1, false);
    writer.set_hdr_boxes(vec![(*b"pasp", vec![0, 0, 0, 4, 0, 0, 0, 3])]);
    writer.set_picture_rate(90000, 3003).unwrap();
    for frame in 0..5 {
        let y: Vec<_> = (0..64 * 32)
            .map(|i| {
                let x = i % 64;
                if (10 + frame * 2..26 + frame * 2).contains(&x) && (7..24).contains(&(i / 64)) {
                    180
                } else {
                    80
                }
            })
            .collect();
        let (packet, _) = encoder.encode_yuv420p(
            &topology,
            &y,
            &[128; 512],
            &[128; 512],
            (frame * 33367) as u64,
            frame == 0,
        );
        writer
            .write_video_sample(&packet.avcc_sample, packet.keyframe)
            .unwrap();
    }
    writer
        .set_video_durations(&[3003, 1502, 4504, 3003, 3003])
        .unwrap();
    let sound = writer.add_audio(AudioTrackSpec::aac(
        "Sound",
        *b"eng",
        48000,
        1,
        [0x11, 0x88],
    ));
    let mut history = vec![[0.0; 1024]];
    for frame in 0..8 {
        let pcm: Vec<_> = (0..1024)
            .map(|sample| {
                let phase =
                    (frame * 1024 + sample) as f64 * std::f64::consts::TAU * 440.0 / 48000.0;
                (phase.sin() * 8000.0) as i16
            })
            .collect();
        let bytes = encode_aac_lc_frame(&pcm, &mut history, 1, 48000, 64);
        writer
            .write_audio_sample_with_duration(sound, &bytes, 1024)
            .unwrap();
    }
    writer.finish().unwrap();
}

fn verify_movie(source: &Path, output: &Path) {
    let before = mp4::read_tracks(source).unwrap();
    let after = mp4::read_tracks(output).unwrap();
    assert_eq!(before.len(), 2);
    assert_eq!(before.len(), after.len());
    assert_eq!(
        mp4::read_track_edits(source).unwrap(),
        mp4::read_track_edits(output).unwrap()
    );
    for (a, b) in before.iter().zip(&after) {
        assert_eq!(a.timescale, b.timescale);
        assert_eq!(a.sample_durations, b.sample_durations);
        assert_eq!(a.duration_ticks, b.duration_ticks);
        assert_eq!(a.media_start, b.media_start);
        assert_eq!(a.language, b.language);
        if a.is_video() {
            assert_eq!((b.width, b.height, b.sizes.len()), (64, 32, 5));
            assert_eq!(b.color_description, Some((1, 1, 0, Some(true))));
            assert_eq!(b.codec, "png ");
        } else {
            assert!(a.is_audio() && b.is_audio());
            assert_eq!(a.codec, b.codec);
            assert_eq!(a.audio_specific_config_raw, b.audio_specific_config_raw);
            assert_eq!(a.sizes.len(), 8);
            let mut input = File::open(source).unwrap();
            let mut out = File::open(output).unwrap();
            let mut decoder = AacLcStreamDecoder::new(1, 48000).unwrap();
            let mut pcm = Vec::new();
            for i in 0..a.sizes.len() {
                let packet = mp4::read_sample(&mut out, b, i).unwrap();
                assert_eq!(mp4::read_sample(&mut input, a, i).unwrap(), packet);
                decoder.decode_frame(&packet, &mut pcm).unwrap();
            }
            assert_eq!(pcm.len(), 8 * 1024);
            assert!(pcm.iter().all(|s| s.is_finite()));
            assert!(pcm.iter().any(|s| s.abs() > 0.01));
        }
    }
    assert!(fs::read(output)
        .unwrap()
        .windows(12)
        .any(|w| w == b"pasp\0\0\0\x04\0\0\0\x03"));
}

#[test]
fn automatic_pgm_has_multiple_hues_and_exact_rounded_lightness() {
    let job = Job::new();
    let source = job.gray();
    let output = job.path("result.png");
    let report = job.ok(&[FLAG, source.to_str().unwrap(), output.to_str().unwrap()]);
    assert_eq!(report["mode"], "automatic");
    assert_eq!(
        report["workers"],
        std::thread::available_parallelism().unwrap().get()
    );
    let picture = decode(&output);
    assert_eq!((picture.width, picture.height), (256, 2));
    let mut warm = 0;
    let mut cool = 0;
    for (i, pixel) in picture.rgba16.chunks_exact(4).enumerate() {
        let expected = if i < 256 { i } else { 511 - i };
        assert_eq!((luma(pixel) / 257.0).round() as usize, expected);
        if pixel[0] > pixel[2] {
            warm += 1;
        }
        if pixel[0] < pixel[2] {
            cool += 1;
        }
    }
    assert!(warm > 40 && cool > 40, "{warm} {cool}");
    let repeated = job.path("serial.png");
    job.execute(json!({"source":source,"output":repeated,"workers":1}));
    assert_eq!(fs::read(output).unwrap(), fs::read(repeated).unwrap());
}

#[test]
fn grayscale_line_endings_keep_whitespace_valued_samples() {
    let job = Job::new();
    let source = job.path("scan.pgm");
    for (ending, name) in [("\r", "cr.png"), ("\r\n", "crlf.png"), ("\n", "lf.png")] {
        fs::write(&source, format!("P5\n3 1\n255{ending}\n\r ")).unwrap();
        let output = job.path(name);
        job.execute(json!({"source":source,"output":output,"workers":1}));
        let image = decode(&output);
        for (sample, pixel) in [10.0, 13.0, 32.0]
            .into_iter()
            .zip(image.rgba16.chunks_exact(4))
        {
            assert_eq!((luma(pixel) / 257.0).round(), sample);
        }
    }
}

#[test]
fn selected_reference_video_frame_preserves_straight_alpha_and_precision() {
    let job = Job::new();
    let source = job.path("source.png");
    let rgba = [
        1234, 1234, 1234, 0, 32221, 32221, 32221, 82, 41234, 41234, 41234, 65535,
    ];
    fs::write(
        &source,
        disc_library::snapshot_png::encode_rgba16(3, 1, &rgba),
    )
    .unwrap();
    let reference = job.path("reference.mov");
    rgba_movie(&reference, &[[55555, 15000, 5000], [5000, 15000, 55555]]);
    for (frame, name) in [(0, "warm.png"), (1, "cool.png")] {
        let output = job.path(name);
        let report = job.ok(&[
            FLAG,
            source.to_str().unwrap(),
            output.to_str().unwrap(),
            "--reference",
            reference.to_str().unwrap(),
            "--reference-frame",
            &frame.to_string(),
            "--workers",
            "3",
            "--reference-strength",
            "1",
            "--saturation",
            "2.5",
        ]);
        assert_eq!(report["reference_frames"][0]["frame"], frame);
        assert_eq!(report["workers"], 3);
        let image = decode(&output);
        assert_eq!(image.bit_depth, 16);
        for (a, b) in rgba.chunks_exact(4).zip(image.rgba16.chunks_exact(4)) {
            assert_eq!(a[3], b[3]);
            assert!((luma(b) - f64::from(a[0])).abs() <= 0.51);
            if a[3] == 0 {
                assert_eq!(a, b);
            } else {
                assert_eq!(b[0] > b[2], frame == 0);
            }
        }
    }
    let refusal = job.refuse(&[
        FLAG,
        &json!({"source":source,"output":job.path("lost.ppm")}).to_string(),
    ]);
    assert!(refusal.contains("alpha"), "{refusal}");
    assert!(!job.path("lost.ppm").exists());
}

#[test]
fn movie_reference_timeline_controls_interpolation_and_keeps_each_alpha_plane() {
    let job = Job::new();
    let source = job.path("ramp.mov");
    let reference = job.path("colors.mov");
    rgba_movie(&source, &[[32222; 3]; 5]);
    rgba_movie(&reference, &[[55555, 24000, 11000], [11000, 24000, 55555]]);
    let mut samples = Vec::new();
    for selection in ["blend", "nearest", "previous"] {
        let output = job.path(&format!("{selection}.mov"));
        let request = json!({"source":source,"output":output,
            "references":[{"at":4,"path":reference,"frame":1},{"at":0,"path":reference,"frame":0}],
            "reference_selection":selection,"workers":2});
        let reply = job.execute(request);
        assert_eq!(reply["frames"], 5);
        let mut differences = Vec::new();
        for i in 0..5 {
            let picture = job.video_frame(&output, i);
            assert_eq!(picture.rgba16[3], (777 * i) as u16);
            let p = &picture.rgba16[4..8];
            assert!((luma(p) - 32222.0).abs() <= 0.51);
            differences.push(i32::from(p[0]) - i32::from(p[2]));
        }
        assert!(differences[0] > 20000 && differences[4] < -20000);
        samples.push(differences);
    }
    assert!(samples[0].windows(2).all(|w| w[0] > w[1]), "{samples:?}");
    assert!(samples[1][3] < 0 && samples[2][3] > 0, "{samples:?}");
}

#[test]
fn propagation_reduces_chroma_flicker_without_smoothing_luma_or_crossing_a_cut() {
    let job = Job::new();
    let source = job.path("flicker.mov");
    let levels = [35000u16, 36000, 35000, 36000, 61000];
    rgba_movie(&source, &levels.map(|v| [v; 3]));
    let render = |name: &str, propagation: f64| {
        let output = job.path(name);
        let result = job.execute(json!({
            "source":source, "output":output, "workers":2,
            "propagation":propagation, "scene_threshold":0.2
        }));
        assert_eq!(result["scene_cuts"], 1);
        let mut chroma = Vec::new();
        for (i, &level) in levels.iter().enumerate() {
            let frame = job.video_frame(&output, i);
            let p = &frame.rgba16[32..36];
            assert_eq!(luma(p).round(), f64::from(level));
            chroma.push(i32::from(p[0]) - i32::from(p[2]));
        }
        chroma
    };
    let independent = render("independent.mov", 0.0);
    let propagated = render("propagated.mov", 1.0);
    let variation = |samples: &[i32]| {
        samples[..4]
            .windows(2)
            .map(|p| p[0].abs_diff(p[1]))
            .sum::<u32>()
    };
    assert!(variation(&propagated) < variation(&independent));
    assert_eq!(propagated[0], independent[0]);
    assert_eq!(propagated[4], independent[4]);
}

#[test]
fn cli_avc_variable_timing_audio_and_metadata_survive_lossless_export() {
    let job = Job::new();
    let source = job.path("archive.mp4");
    let output = job.path("restored.mov");
    sound_movie(&source);
    let report =
        job.execute(json!({"source":source,"output":output,"workers":3,"propagation":0.9}));
    assert_eq!(report["frames"], 5);
    assert!(report["propagated_pixels"].as_u64().unwrap() > 0);
    verify_movie(&source, &output);
    let tracks = mp4::read_tracks(&source).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let mut avc = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    let mut input = File::open(&source).unwrap();
    for i in 0..5 {
        let packet = mp4::read_sample(&mut input, video, i).unwrap();
        let original = avc.decode_avcc_sample(&packet).unwrap();
        let decoded = job.video_frame(&output, i);
        assert!(decoded.rgb.chunks_exact(3).any(|p| p[0].abs_diff(p[2]) > 5));
        assert_eq!(original.y.len(), decoded.rgb.len() / 3);
        for (&sample, pixel) in original.y.iter().zip(decoded.rgba16.chunks_exact(4)) {
            let expected = if avc.vui_full_range() == Some(true) {
                f64::from(sample)
            } else {
                ((f64::from(sample) - 16.0) * 255.0 / 219.0).clamp(0.0, 255.0)
            };
            let actual = match avc.vui_matrix_coefficients() {
                Some(5 | 6) => {
                    0.299 * f64::from(pixel[0])
                        + 0.587 * f64::from(pixel[1])
                        + 0.114 * f64::from(pixel[2])
                }
                _ => luma(pixel),
            } / 257.0;
            assert!(
                (expected - actual).abs() <= 0.51,
                "frame {i}: {expected} vs {actual}"
            );
        }
    }
}

#[test]
fn cli_settings_request_precedence_and_invalid_input_are_scoped() {
    let job = Job::new();
    let source = job.gray();
    let saved = job.path("saved.png");
    let override_path = job.path("override.png");
    let set = job.run(&[
        "--settings-set",
        r#"video_colorization={"saturation":0,"workers":2,"reference_selection":"previous"}"#,
    ]);
    assert!(
        set.status.success(),
        "{}",
        String::from_utf8_lossy(&set.stderr)
    );
    let reply = job.execute(json!({"source":source,"output":saved}));
    assert_eq!(reply["workers"], 2);
    assert_eq!(reply["reference_selection"], "previous");
    assert!(decode(&saved)
        .rgb
        .chunks_exact(3)
        .all(|p| p[0] == p[1] && p[1] == p[2]));
    let count = std::thread::available_parallelism().unwrap().get() + 1;
    let explicit = job
        .execute(json!({"source":source,"output":override_path,"saturation":1.2,"workers":count}));
    assert_eq!(explicit["workers"], count);
    assert_ne!(decode(&saved).rgb, decode(&override_path).rgb);
    for invalid in [
        r#"video_colorization={"reference":"missing.png"}"#,
        r#"video_colorization={"workers":-1}"#,
        r#"video_colorization={"propagation":1.1}"#,
    ] {
        job.refuse(&["--settings-set", invalid]);
    }
    let sentinel = fs::read(&saved).unwrap();
    job.refuse(&[FLAG, &json!({"source":source,"output":saved}).to_string()]);
    assert_eq!(sentinel, fs::read(saved).unwrap());
    let output = job.path("bad.png");
    for mut invalid in [
        json!({"reference_frame":5}),
        json!({"reference":source}),
        json!({"reference":job.path("missing.png")}),
        json!({"tolerance":0}),
        json!({"saturation":-1}),
        json!({"workers":1.25}),
        json!({"unknown":1}),
        json!({"references":[{"at":1,"path":"a","unused":true}]}),
    ] {
        invalid["source"] = json!(source);
        invalid["output"] = json!(output);
        job.refuse(&[FLAG, &invalid.to_string()]);
        assert!(!output.exists());
    }
    job.assert_clean();
}

#[test]
fn served_rpc_missing_input_does_not_affect_other_tools_or_subsequent_movie() {
    use movie_rpc::*;
    let job = Job::new();
    let source = job.path("film.mp4");
    let output = job.path("served.mov");
    sound_movie(&source);
    enable_mcp_settings(&job.0);
    let (_child, port, key) = start_serve(&job.0);
    let tools = rpc_call(port, &key, "tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == OP)
        .unwrap();
    let props = &tool["inputSchema"]["properties"];
    assert_eq!(
        props["references"]["items"]["properties"]["frame"]["type"],
        "integer"
    );
    assert_eq!(props["propagation"]["maximum"], 1);
    assert!(props["workers"].get("maximum").is_none());
    let bad = rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name":OP,"arguments":{
        "source":job.path("absent.mp4"),"output":output}}),
    );
    assert_eq!(bad["result"]["isError"], true, "{bad}");
    assert!(bad.to_string().contains("absent.mp4"));
    assert!(!output.exists());
    let unrelated = tool_call(
        port,
        &key,
        "color_scopes",
        json!({"source":job.gray(),"action":"measure","scopes":"histogram"}),
    );
    assert_eq!(unrelated["width"], 256);
    let report = tool_call(
        port,
        &key,
        OP,
        json!({"input":{"source":source,"output":output,"workers":2}}),
    );
    assert_eq!(report["frames"], 5);
    verify_movie(&source, &output);
    let guide = job.path("guide.ppm");
    fs::write(&guide, b"P6\n1 1\n255\n\xe0\x70\x30").unwrap();
    let image = job.path("served.png");
    let guided = tool_call(
        port,
        &key,
        OP,
        json!({"source":job.gray(),"output":image,"reference":guide}),
    );
    assert_eq!(guided["mode"], "reference");
    let pixel = &decode(&image).rgb[300..303];
    assert!(pixel[0] > pixel[2]);
    let bytes = fs::read(&output).unwrap();
    let refused = rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name":OP,"arguments":{"source":source,"output":output}}),
    );
    assert_eq!(refused["result"]["isError"], true, "{refused}");
    assert_eq!(fs::read(output).unwrap(), bytes);
    job.assert_clean();
}

#[test]
fn late_reference_failure_rolls_back_staged_movie_and_out_of_range_selection() {
    let job = Job::new();
    let source = job.path("gray.mov");
    let painted = job.path("guide.mov");
    let output = job.path("result.mov");
    rgba_movie(&source, &[[30170; 3]; 4]);
    rgba_movie(&painted, &[[58000, 12000, 2000]]);
    for extra in [
        json!({"at":3,"path":job.path("absent.png")}),
        json!({"at":3,"path":painted,"frame":1}),
        json!({"at":4,"path":painted}),
        json!({"at":0,"path":painted}),
    ] {
        let request = json!({"source":source,"output":output,"reference":painted,
            "references":[extra],"reference_selection":"previous","workers":2});
        let error = job.refuse(&[FLAG, &request.to_string()]);
        assert!(error.to_lowercase().contains("reference"), "{error}");
        assert!(!output.exists());
        job.assert_clean();
    }
    job.execute(json!({"source":source,"output":output,"reference":painted,"workers":2}));
    assert_eq!(job.video_frame(&output, 3).width, 32);
}

#[test]
fn deep_pgm_scales_its_declared_peak_and_yolo_honors_explicit_workers() {
    let job = Job::new();
    let source = job.path("gray.pgm");
    let mut pgm = b"P5\n4 1\n1023\n".to_vec();
    let values = [0u16, 186, 683, 1023];
    for x in values {
        pgm.extend(x.to_be_bytes());
    }
    fs::write(&source, &pgm).unwrap();
    let set = job.run(&["--settings-set", "memory_budget.mode=yolo"]);
    assert!(
        set.status.success(),
        "{}",
        String::from_utf8_lossy(&set.stderr)
    );
    for workers in [None, Some(3)] {
        let output = job.path(if workers.is_some() {
            "explicit.png"
        } else {
            "automatic.png"
        });
        let mut input = json!({"source":source,"output":output});
        if let Some(n) = workers {
            input["workers"] = json!(n);
        }
        let report = job.execute(input);
        assert_eq!(
            report["workers"],
            workers.unwrap_or_else(|| std::thread::available_parallelism().unwrap().get())
        );
        let pic = decode(&output);
        assert_eq!(pic.bit_depth, 16);
        for (v, p) in values.iter().zip(pic.rgba16.chunks_exact(4)) {
            assert_eq!(luma(p).round(), (f64::from(*v) * 65535.0 / 1023.0).round());
        }
    }
    *pgm.last_mut().unwrap() = 0;
    let high_byte = pgm.len() - 2;
    pgm[high_byte] = 4;
    fs::write(&source, pgm).unwrap();
    let output = job.path("invalid.png");
    let error = job.refuse(&[FLAG, &json!({"source":source,"output":output}).to_string()]);
    assert!(error.contains("peak"), "{error}");
    assert!(!output.exists());
}
