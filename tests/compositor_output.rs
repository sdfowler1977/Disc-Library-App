//! Public render, persistence, failure isolation, and byte-level export checks.
use disc_library::studio_compositor::*;
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Session(PathBuf);
impl Session {
    fn new() -> Self {
        let mut nonce = [0; 16];
        getrandom::fill(&mut nonce).unwrap();
        let dir = std::env::temp_dir().join(format!("compositor-{:x}", u128::from_le_bytes(nonce)));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.current_dir(&self.0).env("DISC_LIBRARY_DATA", &self.0);
        cmd
    }
    fn invoke(&self, request: &Value) -> Output {
        self.command()
            .args(["--studio-compositor", &request.to_string()])
            .output()
            .unwrap()
    }
    fn render(&self, request: &Value) -> Value {
        response(self.invoke(request))
    }
    fn refuse(&self, request: &Value) {
        let result = self.invoke(request);
        assert_eq!(result.status.code(), Some(1), "{result:?}");
        assert!(!result.stderr.is_empty());
    }
    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn response(result: Output) -> Value {
    assert!(result.status.success(), "{result:?}");
    serde_json::from_slice(&result.stdout).unwrap()
}

fn show() -> Value {
    let mut show = SceneCollection::new("PrivateStudioXYZ");
    let mut scene = Scene::new("main", "Main");
    scene.add_source(Source::new(
        "s",
        "Card",
        SourceKind::Image,
        SourceContent::External,
    ));
    show.add_scene(scene);
    serde_json::from_str(&show.to_json()).unwrap()
}

fn request(path: &str) -> Value {
    json!({"action":"render","show":show(),"sources":{"s":{"color":"#ff2010"}},"width":64,"height":64,"output":path})
}

#[test]
fn concurrent_outputs_and_aliases_never_replace_media() {
    let session = Session::new();
    let mut r = request("take.ppm");
    let mut writers = Vec::new();
    for _ in 0..4 {
        writers.push(
            session
                .command()
                .args(["--studio-compositor", &r.to_string()])
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap(),
        );
    }
    let results = writers
        .into_iter()
        .map(|child| child.wait_with_output().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        results.iter().filter(|v| v.status.success()).count(),
        1,
        "{results:?}"
    );
    let saved = session.read("take.ppm");
    assert_eq!(saved.len(), 12301);
    assert_eq!(&saved[13..16], &[255, 32, 16]);
    r["sources"]["s"] = json!({"image":"take.ppm"});
    r["width"] = json!(32);
    session.refuse(&r);
    fs::hard_link(session.0.join("take.ppm"), session.0.join("alias.ppm")).unwrap();
    r["output"] = json!("alias.ppm");
    session.refuse(&r);
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("take.ppm", session.0.join("link.ppm")).unwrap();
        r["output"] = json!("link.ppm");
        session.refuse(&r);
    }
    assert_eq!(saved, session.read("take.ppm"));
    assert!(fs::read_dir(&session.0).unwrap().all(|e| !e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".render-")));
}

#[test]
fn invalid_precision_and_scene_extents_are_scoped_errors() {
    let session = Session::new();
    let mut r = request("invalid.ppm");
    r["show"]["scenes"][0]["sources"][0]["transform"]["position"][0] = json!(1e100);
    session.refuse(&r);
    r["show"] = show();
    r["show"]["scenes"][0]["sources"][0]["filters"] =
        json!([{"kind":"lut3d","cube":"LUT_3D_SIZE 4294967295"}]);
    session.refuse(&r);
    r["show"] = json!({"active":0,"scenes":[{"name":"Bad","width":4294967360u64,"height":64,"layers":[]}]});
    session.refuse(&r);
    r["show"]["scenes"][0]["width"] = json!(64);
    r["show"]["scenes"][0]["layers"] = json!("broken");
    session.refuse(&r);
    assert!(!session.0.join("invalid.ppm").exists());
}

#[test]
fn geometry_is_exact_or_refused_before_publication() {
    let session = Session::new();
    for (name, w, h) in [
        ("odd.mp4", 65, 67),
        ("tiny.mp4", 8, 16),
        ("wide.jpg", 65537, 1),
        ("tall.jpeg", 1, 65536),
        ("empty.ppm", 0, 8),
        ("overflow.png", u32::MAX, u32::MAX),
    ] {
        let mut r = request(name);
        r["width"] = json!(w);
        r["height"] = json!(h);
        session.refuse(&r);
        assert!(!session.0.join(name).exists());
    }
    for name in ["still.bmp", "still.jpg", "still.mp4", "still.png"] {
        let report = session.render(&request(name));
        assert_eq!(
            (report["width"].as_u64(), report["height"].as_u64()),
            (Some(64), Some(64))
        );
        let bytes = session.read(name);
        match name {
            "still.bmp" => assert_eq!(&bytes[18..26], &[64, 0, 0, 0, 64, 0, 0, 0]),
            "still.png" => assert_eq!(&bytes[16..24], &[0, 0, 0, 64, 0, 0, 0, 64]),
            "still.jpg" => {
                let sof = bytes.windows(2).position(|s| s == [255, 192]).unwrap();
                assert_eq!(&bytes[sof + 5..sof + 9], &[0, 64, 0, 64]);
            }
            _ => {
                let header = bytes
                    .windows(4)
                    .enumerate()
                    .find(|(at, s)| *s == b"avc1" && *at > 32)
                    .unwrap()
                    .0;
                assert_eq!(&bytes[header + 28..header + 32], &[0, 64, 0, 64]);
            }
        }
    }
}

#[test]
fn high_depth_samples_and_transparent_png_survive_without_metadata() {
    let session = Session::new();
    let data = b"P6\n# native range\n1 1\n65535\n\x12\x34\x00\x01\xff\xff";
    fs::write(session.0.join("sample.ppm"), data).unwrap();
    let mut r = request("exact.ppm");
    r["width"] = json!(1);
    r["height"] = json!(1);
    r["bit_depth"] = json!(16);
    r["sources"]["s"] = json!({"image":"sample.ppm"});
    r["show"]["scenes"][0]["sources"][0]["filters"] = json!([
        {"kind":"scale","width":2,"height":2},
        {"kind":"scale","width":1,"height":1}
    ]);
    session.render(&r);
    assert!(session.read("exact.ppm").ends_with(&data[data.len() - 6..]));
    r["transparent"] = json!(true);
    r["show"]["scenes"][0]["sources"][0]["opacity"] = json!(0.5);
    for name in ["first.png", "repeat.png"] {
        r["output"] = json!(name);
        session.render(&r);
    }
    let png = session.read("first.png");
    assert_eq!(png, session.read("repeat.png"));
    assert_eq!(&png[24..26], &[16, 6]);
    assert!(png
        .windows(8)
        .any(|part| part == [0x12, 0x34, 0, 1, 255, 255, 128, 0]));
    for key in ["PrivateStudioXYZ", "Captured", "Screen", "tEXt", "tIME"] {
        assert!(!png.windows(key.len()).any(|data| data == key.as_bytes()));
    }
}

#[test]
fn nested_scene_identity_and_actual_frame_requests() {
    let session = Session::new();
    let mut r = request("nested.ppm");
    let mut child = r["show"]["scenes"][0].clone();
    child["name"] = json!("Blue");
    r["show"]["scenes"].as_array_mut().unwrap().push(child);
    r["scene"] = json!("Blue");
    session.refuse(&r);
    r["show"]["scenes"][1]["id"] = json!("blue");
    r["show"]["scenes"][1]["sources"][0]["id"] = json!("remote");
    r["show"]["scenes"][0]["sources"][0]["content"] = json!({"kind":"scene","scene":"blue"});
    r["scene"] = json!("main");
    let mut hidden = r["show"]["scenes"][1]["sources"][0].clone();
    hidden["id"] = json!("hidden");
    hidden["visible"] = json!(false);
    r["show"]["scenes"][1]["sources"]
        .as_array_mut()
        .unwrap()
        .push(hidden);
    let outcome = session.render(&r);
    assert_eq!(outcome["partial"], true);
    assert_eq!(outcome["sources_without_frames"], json!(["remote"]));
    r["sources"]["remote"] = json!({"color":"0000ff"});
    r["output"] = json!("blue.ppm");
    assert_eq!(session.render(&r)["partial"], false);
    assert!(session.read("blue.ppm").ends_with(&[0, 0, 255]));
    r["show"]["scenes"][1]["sources"][0]["content"] = json!({"kind":"scene","scene":"main"});
    r["output"] = json!("loop.ppm");
    session.refuse(&r);
    assert!(!session.0.join("loop.ppm").exists());
}

#[test]
fn preferences_cancellation_and_memory_refusals_are_local() {
    let session = Session::new();
    let set = |pair: &str| {
        session
            .command()
            .args(["--settings-set", pair])
            .output()
            .unwrap()
    };
    assert!(!set(r#"studio_compositor={"width":"32"}"#).status.success());
    response(set(
        r#"studio_compositor={"width":32,"show_file":"unused.json","sources_file":"absent.json"}"#,
    ));
    let status = || {
        response(
            session
                .command()
                .args(["--studio-compositor", "status"])
                .output()
                .unwrap(),
        )
    };
    assert_eq!(status()["action"], "status");
    let mut r = request("out.ppm");
    r.as_object_mut().unwrap().remove("width");
    r["cancel_file"] = json!("stop");
    fs::write(session.0.join("stop"), b"cancel").unwrap();
    session.refuse(&r);
    r["cancel_file"] = json!("next");
    response(set("memory_budget.ceiling_bytes=1"));
    session.refuse(&r);
    assert!(!session.0.join("out.ppm").exists());
    assert_eq!(status()["action"], "status");
    let answer = response(
        session
            .command()
            .args(["--yolo", "--studio-compositor", "render", &r.to_string()])
            .output()
            .unwrap(),
    );
    assert_eq!(answer["width"], 32);
    assert_eq!(answer["height"], 64);
    if std::thread::available_parallelism().unwrap().get() > 1 {
        assert!(answer["compute"]["workers"].as_u64().unwrap() > 1);
    }
    assert_eq!(session.read("out.ppm").len(), 13 + 32 * 64 * 3);
}

fn write_test_wav(path: &std::path::Path, sample_rate: u32, samples_stereo: &[(f32, f32)]) {
    let data_bytes = (samples_stereo.len() * 4) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&2u16.to_le_bytes()); // stereo
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &(l, r) in samples_stereo {
        let li = (l.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        let ri = (r.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        out.extend_from_slice(&li.to_le_bytes());
        out.extend_from_slice(&ri.to_le_bytes());
    }
    fs::write(path, out).unwrap();
}

fn two_scene_show() -> Value {
    let mut show = SceneCollection::new("BroadcastShow");
    let mut scene_a = Scene::new("scene_a", "Scene A");
    scene_a.add_source(Source::new(
        "plate_a",
        "Plate A",
        SourceKind::Image,
        SourceContent::External,
    ));
    let mut scene_b = Scene::new("scene_b", "Scene B");
    scene_b.add_source(Source::new(
        "plate_b",
        "Plate B",
        SourceKind::Image,
        SourceContent::External,
    ));
    show.add_scene(scene_a);
    show.add_scene(scene_b);
    serde_json::from_str(&show.to_json()).unwrap()
}

#[test]
fn ingest_ready_vbr_two_pass_cbr_cqp_crf_cfr_and_mezzanine_exports() {
    let session = Session::new();

    // 1. Real 2-pass VBR multi-frame CFR (23.976 = 24000/1001) with animated fade transition.
    let vbr2 = json!({
        "action": "render",
        "show": two_scene_show(),
        "scene": "scene_a",
        "transition_to_scene": "scene_b",
        "transition": "fade",
        "sources": {
            "plate_a": {"color": "#e03020"},
            "plate_b": {"color": "#2060e0"}
        },
        "width": 64,
        "height": 64,
        "frames": 6,
        "fps_num": 24000,
        "fps_den": 1001,
        "cfr": true,
        "codec": "h264",
        "rate_control": "vbr",
        "passes": 2,
        "bitrate_kbps": 2000,
        "max_bitrate_kbps": 3000,
        "color_space": "bt709",
        "output": "vbr2.mp4"
    });
    let rep = session.render(&vbr2);
    assert_eq!(rep["frames"], 6);
    assert_eq!(rep["encode"]["passes"], 2);
    assert_eq!(rep["encode"]["pass1_analyzed_frames"], 6);
    assert_eq!(rep["encode"]["rate_control"], "vbr");
    assert_eq!(rep["encode"]["target_bitrate_kbps"], 2000);
    assert_eq!(rep["encode"]["max_bitrate_kbps"], 3000);
    assert_eq!(rep["encode"]["fps_num"], 24000);
    assert_eq!(rep["encode"]["fps_den"], 1001);
    assert_eq!(rep["encode"]["cfr"], true);
    assert_eq!(rep["encode"]["frames_encoded"], 6);
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&session.0.join("vbr2.mp4")).unwrap();
    let vtrack = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(vtrack.sizes.len(), 6);
    assert_eq!(vtrack.timescale, 24000);
    assert_eq!(vtrack.sample_delta, 1001);

    // 2. Edit-ready H.264 All-Intra Mezzanine in QuickTime .mov container at 60 fps CFR.
    let mut mov = vbr2.clone();
    mov["output"] = json!("mezz.mov");
    mov["codec"] = json!("h264_intra");
    mov["profile"] = json!("mezzanine");
    mov["passes"] = json!(1);
    mov["frames"] = json!(4);
    mov.as_object_mut().unwrap().remove("fps_num");
    mov.as_object_mut().unwrap().remove("fps_den");
    mov["fps"] = json!(60);
    let mov_rep = session.render(&mov);
    assert_eq!(mov_rep["format"], "mov");
    assert_eq!(mov_rep["encode"]["mezzanine_intraframe"], true);
    assert_eq!(mov_rep["encode"]["idr_frames"], 4);
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&session.0.join("mezz.mov")).unwrap();
    let video = tracks.iter().find(|track| track.is_video()).unwrap();
    assert!(video.composition_offsets.iter().all(|offset| *offset == 0));
    let mov_bytes = session.read("mezz.mov");
    assert_eq!(&mov_bytes[4..12], b"ftypqt  ");

    // 3. Edit-ready HEVC All-Intra Mezzanine .mp4 (`hvc1` / `hvcC`).
    let mut hevc = mov.clone();
    hevc["output"] = json!("mezz_hevc.mp4");
    hevc["codec"] = json!("hevc_intra");
    hevc["frames"] = json!(3);
    hevc["fps"] = json!(30);
    let hevc_rep = session.render(&hevc);
    assert_eq!(hevc_rep["encode"]["codec"], "hevc_intra");
    assert_eq!(hevc_rep["encode"]["mezzanine_intraframe"], true);
    assert_eq!(hevc_rep["encode"]["idr_frames"], 3);
    let hevc_bytes = session.read("mezz_hevc.mp4");
    assert!(hevc_bytes.windows(4).any(|w| w == b"hvc1"));
    assert!(hevc_bytes.windows(4).any(|w| w == b"hvcC"));

    // 4. CBR, CQP, and CRF rate-control modes.
    for (name, rc, extra_key, extra_val) in [
        ("mode_cbr.mp4", "cbr", "bitrate_kbps", json!(1500)),
        ("mode_cqp.mp4", "cqp", "qp", json!(20)),
        ("mode_crf.mp4", "crf", "crf", json!(22)),
    ] {
        let mut req = request(name);
        req["frames"] = json!(4);
        req["fps"] = json!(30);
        req["rate_control"] = json!(rc);
        req[extra_key] = extra_val;
        let r = session.render(&req);
        assert_eq!(r["encode"]["rate_control"], rc);
        assert_eq!(r["encode"]["frames_encoded"], 4);
    }

    // 5. Invalid encoder settings are refused locally without writing output.
    let mut bad_max = request("bad_max.mp4");
    bad_max["rate_control"] = json!("vbr");
    bad_max["bitrate_kbps"] = json!(4000);
    bad_max["max_bitrate_kbps"] = json!(2000);
    session.refuse(&bad_max);
    assert!(!session.0.join("bad_max.mp4").exists());

    let mut bad_still = request("bad_still.png");
    bad_still["codec"] = json!("h264");
    session.refuse(&bad_still);
    assert!(!session.0.join("bad_still.png").exists());
}

#[test]
fn lossless_and_gcc_phat_reference_audio_resync_exports() {
    let session = Session::new();
    let sr = 48_000u32;
    let total = sr as usize * 3; // 3 seconds for reliable multi-window GCC-PHAT correlation
    // Reference soundtrack: deterministic multi-frequency chirp burst starting at 0.500s.
    let mut ref_samples = vec![(0.0f32, 0.0f32); total];
    let mut delayed_samples = vec![(0.0f32, 0.0f32); total];
    let shift_samples = (sr as usize * 120) / 1000; // +120 ms offset in target vs ref
    for i in 0..total {
        let t = i as f64 / f64::from(sr);
        let env = if (0.3..=2.4).contains(&t) { 0.6 } else { 0.0 };
        let sig = (env
            * ((2.0 * std::f64::consts::PI * (220.0 + 400.0 * t) * t).sin()
                + 0.5 * (2.0 * std::f64::consts::PI * (710.0 * t + 80.0 * t * t)).sin()))
            as f32;
        ref_samples[i] = (sig, sig);
        if i + shift_samples < total {
            delayed_samples[i + shift_samples] = (sig, sig);
        }
    }
    let ref_wav = session.0.join("ref.wav");
    let src_wav = session.0.join("src.wav");
    write_test_wav(&ref_wav, sr, &ref_samples);
    write_test_wav(&src_wav, sr, &delayed_samples);

    // 1. Explicit lossless offset + clock speed ratio resync.
    let explicit = json!({
        "action": "render",
        "show": show(),
        "sources": {"s": {"color": "#3080c0"}},
        "width": 64,
        "height": 64,
        "frames": 15,
        "fps": 30,
        "audio_source": "ref.wav",
        "audio_resync": {
            "offset_ms": 80,
            "video_speed_ratio": 1.001
        },
        "output": "resync_explicit.mp4"
    });
    let exp_rep = session.render(&explicit);
    assert_eq!(exp_rep["encode"]["audio_tracks"], 1);
    assert_eq!(exp_rep["encode"]["audio_resync"]["mode"], "explicit_lossless");
    assert_eq!(exp_rep["encode"]["audio_resync"]["report"]["offset_ms"], 80);
    let diag =
        disc_library::media_pipeline::audio_sync::analyze_mp4_sync(&session.0.join("resync_explicit.mp4"))
            .unwrap();
    assert_eq!(diag.audio_tracks.len(), 1);
    assert!(diag.audio_tracks[0].start_delay_ms >= 75);

    // 2. Reference waveform GCC-PHAT auto-resync.
    let auto_req = json!({
        "action": "render",
        "show": show(),
        "sources": {"s": {"color": "#40a060"}},
        "width": 64,
        "height": 64,
        "frames": 15,
        "fps": 30,
        "audio_source": "src.wav",
        "audio_resync": {
            "reference_audio": "ref.wav"
        },
        "output": "resync_auto.mp4"
    });
    let auto_rep = session.render(&auto_req);
    assert_eq!(auto_rep["encode"]["audio_tracks"], 1);
    assert_eq!(auto_rep["encode"]["audio_resync"]["mode"], "gcc_phat_reference");
    let measured = auto_rep["encode"]["audio_resync"]["estimate"]["offset_ms"]
        .as_i64()
        .unwrap();
    assert!(
        (measured + 120).abs() <= 25,
        "GCC-PHAT should recover ~-120ms shift, got {measured}ms"
    );
}

#[test]
fn multi_format_image_sources_layouts_and_compute_topology_receipt() {
    let session = Session::new();

    // Check status advertises expanded capabilities and compute topology.
    let status = response(
        session
            .command()
            .args(["--studio-compositor", "status"])
            .output()
            .unwrap(),
    );
    assert!(status["outputs"].as_array().unwrap().contains(&json!("mov")));
    assert!(status["source_images"].as_array().unwrap().contains(&json!("PNG")));
    assert!(status["source_images"].as_array().unwrap().contains(&json!("BMP")));
    assert!(status["video_codecs"].as_array().unwrap().contains(&json!("h264_intra")));
    assert!(status["video_codecs"].as_array().unwrap().contains(&json!("hevc_intra")));
    assert!(status["compute"]["devices_discovered"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["id"] == "cpu"));

    // Render a 16-bit PNG plate and a 24-bit BMP plate, then consume BOTH as inputs!
    let mut make_png = request("plate16.png");
    make_png["bit_depth"] = json!(16);
    make_png["transparent"] = json!(true);
    make_png["sources"]["s"] = json!({"color": "#123456789abcffff"});
    make_png["width"] = json!(16);
    make_png["height"] = json!(16);
    session.render(&make_png);

    let mut make_bmp = request("plate24.bmp");
    make_bmp["sources"]["s"] = json!({"color": "#10c040"});
    make_bmp["width"] = json!(16);
    make_bmp["height"] = json!(16);
    session.render(&make_bmp);

    // Round-trip 16-bit PNG input -> 16-bit PPM output without 8-bit loss!
    let mut rt = request("roundtrip16.ppm");
    rt["bit_depth"] = json!(16);
    rt["width"] = json!(16);
    rt["height"] = json!(16);
    rt["sources"]["s"] = json!({"image": "plate16.png"});
    let rt_rep = session.render(&rt);
    assert!(rt_rep["compute"]["cpu_isa"].as_str().is_some());
    assert!(rt_rep["compute"]["worker_budget"].as_u64().unwrap() >= 1);
    assert!(rt_rep["compute"]["residency"]["system_bytes"].as_u64().unwrap() > 0);
    let rt_ppm = session.read("roundtrip16.ppm");
    assert!(rt_ppm.ends_with(&[0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc]));

    // Studio Mode (side-by-side preview + program) reading BMP + PNG sources!
    let sm = json!({
        "action": "render",
        "show": two_scene_show(),
        "scene": "scene_a",
        "layout": "studio_mode",
        "sources": {
            "plate_a": {"image": "plate24.bmp"},
            "plate_b": {"image": "plate16.png"}
        },
        "width": 32,
        "height": 16,
        "accelerator": "cpu",
        "output": "studio_mode.ppm"
    });
    let sm_rep = session.render(&sm);
    assert_eq!(sm_rep["layout"], "studio_mode");
    assert!(sm_rep["compute"]["engine"].as_str().unwrap().starts_with("cpu"));
    let sm_bytes = session.read("studio_mode.ppm");
    let header_end = sm_bytes.len() - (32 * 16 * 3);
    // Sample dead center of each Studio Mode cell (16x16 source centered inside 32x16 scene):
    // left cell center (8, 8) = preview (scene_b = plate16.png), right cell center (24, 8) = program (scene_a = plate24.bmp).
    let left_off = header_end + (8 * 32 + 8) * 3;
    let right_off = header_end + (8 * 32 + 24) * 3;
    let left_px = &sm_bytes[left_off..left_off + 3];
    let right_px = &sm_bytes[right_off..right_off + 3];
    assert_eq!(right_px, &[0x10, 0xc0, 0x40]);
    assert_ne!(left_px, right_px);

    // Multiview layout renders both scenes into a grid.
    let mut mv = sm.clone();
    mv["layout"] = json!("multiview");
    mv["output"] = json!("multiview.ppm");
    let mv_rep = session.render(&mv);
    assert_eq!(mv_rep["layout"], "multiview");
}

#[test]
fn restore_commands_execute_without_digest_gates_and_isolate_errors() {
    let session = Session::new();
    // Scoped failure on absent input for positional --legacy-intake, --vhs-restore, --vhs-calibrate
    // must fail nonzero with a truthful missing-input error, NEVER a declaration content_digest mismatch.
    for (args, expected_missing) in [
        (vec!["--legacy-intake", "absent-tape.dv"], "absent-tape.dv"),
        (vec!["--vhs-restore", "absent-tape.dv", "out.disctape"], "absent-tape.dv"),
        (vec!["--vhs-calibrate", "absent-tape.dv", "out.raw"], "absent-tape.dv"),
    ] {
        let out = session.command().args(&args).output().unwrap();
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "command {args:?} with absent input must fail nonzero: {combined}"
        );
        assert!(
            !combined.contains("content_digest"),
            "command {args:?} hit a declaration digest gate: {combined}"
        );
        let low = combined.to_ascii_lowercase();
        assert!(
            low.contains(expected_missing)
                || low.contains("no such")
                || low.contains("cannot")
                || low.contains("not found")
                || low.contains("missing")
                || low.contains("open"),
            "command {args:?} must report a truthful missing-input error, got: {combined}"
        );
        assert!(!session.0.join("out.y4m").exists());
    }
    // Unrelated studio_compositor status, ordinary render, and radio_podcast status
    // stay healthy after scoped failures.
    let status = response(
        session
            .command()
            .args(["--studio-compositor", "status"])
            .output()
            .unwrap(),
    );
    assert_eq!(status["action"], "status");
    let ordinary = session.render(&request("healthy_after_scoped_err.ppm"));
    assert_eq!(ordinary["width"], 64);
    assert_eq!(ordinary["height"], 64);
    let radio_status = response(
        session
            .command()
            .args(["--radio-podcast", "status"])
            .output()
            .unwrap(),
    );
    assert_eq!(radio_status["action"], "status");
}

#[test]
fn hevc_controls_vbr_two_pass_cbr_cqp_crf_bframes_and_measured_receipts() {
    let session = Session::new();

    // 1. Real HEVC 2-pass VBR with B-frames, target & max bitrate, measured container facts,
    //    and full round-trip decode through the owned ITU-T H.265 decoder!
    let hevc_vbr2 = json!({
        "action": "render",
        "show": two_scene_show(),
        "scene": "scene_a",
        "transition_to_scene": "scene_b",
        "transition": "swipe",
        "sources": {
            "plate_a": {"color": "#e04020"},
            "plate_b": {"color": "#2070d8"}
        },
        "width": 64,
        "height": 64,
        "frames": 8,
        "fps": 30,
        "cfr": true,
        "codec": "hevc",
        "rate_control": "vbr",
        "passes": 2,
        "bitrate_kbps": 900,
        "max_bitrate_kbps": 1400,
        "keyframe_interval": 30,
        "b_frames": 2,
        "profile": "main",
        "color_space": "bt709",
        "output": "hevc_vbr2_bframes.mp4"
    });
    let rep = session.render(&hevc_vbr2);
    assert_eq!(rep["encode"]["codec"], "hevc");
    assert_eq!(rep["encode"]["measured_fourcc"], "hvc1");
    assert_eq!(rep["encode"]["measured_profile"], "main");
    assert_eq!(rep["encode"]["measured_bit_depth"], 8);
    assert_eq!(rep["encode"]["pixel_format"], "yuv420p");
    assert_eq!(rep["encode"]["mezzanine_intraframe"], false);
    assert_eq!(rep["encode"]["passes"], 2);
    assert_eq!(rep["encode"]["pass1_analyzed_frames"], 8);
    assert_eq!(rep["encode"]["idr_frames"], 1);
    assert!(rep["encode"]["p_frames_encoded"].as_u64().unwrap() > 0);
    assert!(rep["encode"]["b_frames_encoded"].as_u64().unwrap() > 0);
    assert_eq!(rep["encode"]["b_frames"], 2);
    assert!(rep["encode"]["qp_min_used"].as_u64().is_some());
    assert!(rep["encode"]["qp_max_used"].as_u64().is_some());
    assert!(rep["encode"]["actual_avg_bitrate_kbps"].as_u64().unwrap() > 0);
    assert!(rep["encode"]["window_1s_max_bitrate_kbps"].as_u64().unwrap() > 0);

    let vbr2_path = session.0.join("hevc_vbr2_bframes.mp4");
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&vbr2_path).unwrap();
    let vtrack = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(vtrack.codec, "hvc1");
    assert_eq!(vtrack.sizes.len(), 8);
    assert_eq!(vtrack.sync_samples.len(), 1);
    assert!(
        vtrack.composition_offsets.iter().any(|&o| o != 0),
        "HEVC with b_frames=2 must emit non-zero MP4 ctts composition offsets"
    );
    let raw_mp4 = fs::read(&vbr2_path).unwrap();
    let samples: Vec<Vec<u8>> = vtrack
        .offsets
        .iter()
        .zip(vtrack.sizes.iter())
        .map(|(&off, &sz)| raw_mp4[off as usize..off as usize + sz as usize].to_vec())
        .collect();
    let (dw, dh, decoded) =
        disc_library::media_pipeline::hevc::dec::decode_hvcc_samples_yuv420p(
            &vtrack.avcc_record,
            &samples,
        )
        .unwrap();
    assert_eq!((dw, dh), (64, 64));
    assert_eq!(decoded.len(), 8);

    // 2. HEVC CBR bitrate window conformance + clean decode.
    let mut hevc_cbr = hevc_vbr2.clone();
    hevc_cbr["output"] = json!("hevc_cbr.mp4");
    hevc_cbr["rate_control"] = json!("cbr");
    hevc_cbr["passes"] = json!(1);
    hevc_cbr["bitrate_kbps"] = json!(700);
    hevc_cbr.as_object_mut().unwrap().remove("max_bitrate_kbps");
    hevc_cbr["b_frames"] = json!(0);
    let cbr_rep = session.render(&hevc_cbr);
    let cbr_avg = cbr_rep["encode"]["actual_avg_bitrate_kbps"].as_u64().unwrap() as i64;
    assert!(
        (cbr_avg - 700).abs() <= 175,
        "HEVC CBR average bitrate {cbr_avg} kbps deviated from 700 kbps"
    );

    // 3. HEVC CQP and CRF monotonic rate-distortion response (not echoed/ignored).
    let mut cqp_lo = hevc_cbr.clone();
    cqp_lo["output"] = json!("hevc_cqp12.mp4");
    cqp_lo["rate_control"] = json!("cqp");
    cqp_lo["qp"] = json!(12);
    cqp_lo.as_object_mut().unwrap().remove("bitrate_kbps");
    let r_q12 = session.render(&cqp_lo);
    let mut cqp_hi = cqp_lo.clone();
    cqp_hi["output"] = json!("hevc_cqp42.mp4");
    cqp_hi["qp"] = json!(42);
    let r_q42 = session.render(&cqp_hi);
    assert!(
        r_q12["encode"]["total_video_bytes"].as_u64().unwrap()
            > r_q42["encode"]["total_video_bytes"].as_u64().unwrap(),
        "HEVC CQP=12 must allocate more bytes than CQP=42: q12={} q42={}",
        r_q12["encode"]["total_video_bytes"],
        r_q42["encode"]["total_video_bytes"]
    );
    assert!(
        r_q12["encode"]["qp_avg_used"].as_f64().unwrap()
            < r_q42["encode"]["qp_avg_used"].as_f64().unwrap()
    );

    let mut crf_lo = cqp_lo.clone();
    crf_lo["output"] = json!("hevc_crf14.mp4");
    crf_lo["rate_control"] = json!("crf");
    crf_lo.as_object_mut().unwrap().remove("qp");
    crf_lo["crf"] = json!(14);
    let r_crf14 = session.render(&crf_lo);
    let mut crf_hi = crf_lo.clone();
    crf_hi["output"] = json!("hevc_crf42.mp4");
    crf_hi["crf"] = json!(42);
    let r_crf42 = session.render(&crf_hi);
    assert!(
        r_crf14["encode"]["total_video_bytes"].as_u64().unwrap()
            > r_crf42["encode"]["total_video_bytes"].as_u64().unwrap()
    );

    // 4. True all-intra `hevc_intra` (lossless PCM default) vs compressed all-intra VBR.
    let mut hevc_lossless = json!({
        "action": "render",
        "show": show(),
        "sources": {"s": {"color": "#48a0d0"}},
        "width": 64,
        "height": 64,
        "frames": 3,
        "fps": 30,
        "codec": "hevc_intra",
        "output": "hevc_intra_lossless.mp4"
    });
    let ll_rep = session.render(&hevc_lossless);
    assert_eq!(ll_rep["encode"]["rate_control"], "lossless");
    assert_eq!(ll_rep["encode"]["mezzanine_intraframe"], true);
    assert_eq!(ll_rep["encode"]["idr_frames"], 3);
    assert_eq!(ll_rep["encode"]["p_frames_encoded"], 0);
    assert_eq!(ll_rep["encode"]["b_frames_encoded"], 0);

    // 5. Unsupported HEVC combinations are rejected truthfully without creating output.
    hevc_lossless["output"] = json!("bad_hevc_bframes.mp4");
    hevc_lossless["b_frames"] = json!(2);
    session.refuse(&hevc_lossless);
    assert!(!session.0.join("bad_hevc_bframes.mp4").exists());

    let mut bad_hevc_kf = json!({
        "action": "render",
        "show": show(),
        "sources": {"s": {"color": "#48a0d0"}},
        "width": 64,
        "height": 64,
        "frames": 3,
        "codec": "hevc_intra",
        "keyframe_interval": 30,
        "output": "bad_hevc_kf.mp4"
    });
    session.refuse(&bad_hevc_kf);
    assert!(!session.0.join("bad_hevc_kf.mp4").exists());

    bad_hevc_kf["codec"] = json!("hevc");
    bad_hevc_kf["profile"] = json!("baseline");
    bad_hevc_kf["output"] = json!("bad_hevc_prof.mp4");
    session.refuse(&bad_hevc_kf);
    assert!(!session.0.join("bad_hevc_prof.mp4").exists());

    let mut bad_cqp2 = cqp_lo.clone();
    bad_cqp2["passes"] = json!(2);
    bad_cqp2["output"] = json!("bad_cqp2.mp4");
    session.refuse(&bad_cqp2);
    assert!(!session.0.join("bad_cqp2.mp4").exists());
}

#[test]
fn high_bit_depth_video_exports_and_vfr_timing_conformance() {
    let session = Session::new();

    // 1. 10-bit HEVC Main 10 preserves sub-8-bit precision (two distinct 10-bit values that
    //    both round to the same 8-bit value produce distinct 10-bit Main 10 bitstreams).
    let make_ppm16 = |name: &str, r16: u16, g16: u16, b16: u16| {
        let mut bytes = b"P6\n16 16\n65535\n".to_vec();
        for _ in 0..(16 * 16) {
            bytes.extend_from_slice(&r16.to_be_bytes());
            bytes.extend_from_slice(&g16.to_be_bytes());
            bytes.extend_from_slice(&b16.to_be_bytes());
        }
        fs::write(session.0.join(name), bytes).unwrap();
    };
    // 0x8000 (32768 -> 8-bit 128, 10-bit 512) vs 0x8080 (32896 -> 8-bit 128, 10-bit 514)
    make_ppm16("tone_a.ppm", 0x8000, 0x8000, 0x8000);
    make_ppm16("tone_b.ppm", 0x8080, 0x8080, 0x8080);

    let mut main10_a = request("main10_a.mp4");
    main10_a["width"] = json!(16);
    main10_a["height"] = json!(16);
    main10_a["bit_depth"] = json!(10);
    main10_a["codec"] = json!("hevc_intra");
    main10_a["sources"]["s"] = json!({"image": "tone_a.ppm"});
    let rep10_a = session.render(&main10_a);
    assert_eq!(rep10_a["encode"]["measured_fourcc"], "hvc1");
    assert_eq!(rep10_a["encode"]["measured_profile"], "main-10");
    assert_eq!(rep10_a["encode"]["measured_bit_depth"], 10);
    assert_eq!(rep10_a["encode"]["pixel_format"], "yuv420p10le");

    let mut main10_b = main10_a.clone();
    main10_b["output"] = json!("main10_b.mp4");
    main10_b["sources"]["s"] = json!({"image": "tone_b.ppm"});
    let _ = session.render(&main10_b);
    let tracks_a =
        disc_library::media_pipeline::mp4::read_tracks(&session.0.join("main10_a.mp4")).unwrap();
    let tracks_b =
        disc_library::media_pipeline::mp4::read_tracks(&session.0.join("main10_b.mp4")).unwrap();
    let vt_a = tracks_a.iter().find(|t| t.is_video()).unwrap();
    let vt_b = tracks_b.iter().find(|t| t.is_video()).unwrap();
    let hvcc_a = disc_library::hevc_av1::parse_hvcc(&vt_a.avcc_record).unwrap();
    assert_eq!(hvcc_a.profile_tier_level.profile_idc, 2);
    assert_eq!(hvcc_a.bit_depth_luma, 10);
    assert_eq!(hvcc_a.bit_depth_chroma, 10);
    let raw_a = session.read("main10_a.mp4");
    let raw_b = session.read("main10_b.mp4");
    let sample_a = &raw_a[vt_a.offsets[0] as usize..vt_a.offsets[0] as usize + vt_a.sizes[0] as usize];
    let sample_b = &raw_b[vt_b.offsets[0] as usize..vt_b.offsets[0] as usize + vt_b.sizes[0] as usize];
    assert_ne!(
        sample_a, sample_b,
        "10-bit HEVC Main 10 must preserve sub-8-bit differences instead of quantizing to 8-bit"
    );

    // 2. 10-bit compressed HEVC Main 10 CRF with B-frames.
    let mut main10_crf = json!({
        "action": "render",
        "show": two_scene_show(),
        "scene": "scene_a",
        "transition_to_scene": "scene_b",
        "transition": "fade",
        "sources": {
            "plate_a": {"color": "#e04020"},
            "plate_b": {"color": "#2070d8"}
        },
        "width": 64,
        "height": 64,
        "frames": 5,
        "fps": 30,
        "bit_depth": 10,
        "codec": "hevc",
        "rate_control": "crf",
        "crf": 20,
        "b_frames": 1,
        "profile": "main10",
        "color_space": "bt2020_pq",
        "output": "main10_crf.mp4"
    });
    let rep10_crf = session.render(&main10_crf);
    assert_eq!(rep10_crf["encode"]["measured_bit_depth"], 10);
    assert_eq!(rep10_crf["encode"]["measured_profile"], "main-10");
    assert!(rep10_crf["encode"]["b_frames_encoded"].as_u64().unwrap() > 0);
    assert_eq!(rep10_crf["encode"]["mezzanine_intraframe"], false);

    // 3. 16-bit QuickTime MOV (`b64a`) preserves full 16-bit RGBA + alpha end-to-end!
    let mut png16 = request("plate16_alpha.png");
    png16["width"] = json!(16);
    png16["height"] = json!(16);
    png16["bit_depth"] = json!(16);
    png16["transparent"] = json!(true);
    png16["sources"]["s"] = json!({"color": "#123456789abc8000"});
    session.render(&png16);

    let mut mov16 = request("master16.mov");
    mov16["width"] = json!(16);
    mov16["height"] = json!(16);
    mov16["bit_depth"] = json!(16);
    mov16["transparent"] = json!(true);
    mov16["frames"] = json!(2);
    mov16["sources"]["s"] = json!({"image": "plate16_alpha.png"});
    let mov16_rep = session.render(&mov16);
    assert_eq!(mov16_rep["encode"]["measured_fourcc"], "b64a");
    assert_eq!(mov16_rep["encode"]["measured_bit_depth"], 16);
    assert_eq!(mov16_rep["encode"]["pixel_format"], "argb64be");
    let mov16_bytes = session.read("master16.mov");
    assert_eq!(&mov16_bytes[4..12], b"ftypqt  ");
    let mov16_tracks =
        disc_library::media_pipeline::mp4::read_tracks(&session.0.join("master16.mov")).unwrap();
    let mv = mov16_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(mv.codec, "b64a");
    assert_eq!(mv.video_depth, 64);
    assert_eq!(mv.sizes[0], 16 * 16 * 8);
    let px0 = &mov16_bytes[mv.offsets[0] as usize..mv.offsets[0] as usize + 8];
    let a16 = u16::from_be_bytes([px0[0], px0[1]]);
    let r16 = u16::from_be_bytes([px0[2], px0[3]]);
    let g16 = u16::from_be_bytes([px0[4], px0[5]]);
    let b16 = u16::from_be_bytes([px0[6], px0[7]]);
    assert!((i32::from(a16) - 0x8000).abs() <= 1, "alpha16={a16:#x}");
    assert!((i32::from(r16) - 0x1234).abs() <= 1, "r16={r16:#x}");
    assert!((i32::from(g16) - 0x5678).abs() <= 1, "g16={g16:#x}");
    assert!((i32::from(b16) - 0x9abc).abs() <= 1, "b16={b16:#x}");

    // 4. Unsupported precision combinations are rejected truthfully.
    let mut bad_mp4_16 = request("bad_16bit.mp4");
    bad_mp4_16["bit_depth"] = json!(16);
    session.refuse(&bad_mp4_16);
    assert!(!session.0.join("bad_16bit.mp4").exists());

    let mut bad_h264_10 = request("bad_h264_10.mp4");
    bad_h264_10["bit_depth"] = json!(10);
    bad_h264_10["codec"] = json!("h264");
    session.refuse(&bad_h264_10);
    assert!(!session.0.join("bad_h264_10.mp4").exists());

    main10_crf["bit_depth"] = json!(16);
    main10_crf["output"] = json!("bad_hevc_16.mov");
    session.refuse(&main10_crf);
    assert!(!session.0.join("bad_hevc_16.mov").exists());

    // 5. Genuine VFR (`cfr: false`) writes varying `stts` durations and probes `cfr == false`.
    let vfr_req = json!({
        "action": "render",
        "show": show(),
        "sources": {"s": {"color": "#3090c0"}},
        "width": 64,
        "height": 64,
        "frames": 4,
        "cfr": false,
        "frame_durations_ms": [20, 40, 80, 20],
        "codec": "hevc",
        "rate_control": "cqp",
        "qp": 22,
        "output": "vfr_hevc.mp4"
    });
    let vfr_rep = session.render(&vfr_req);
    assert_eq!(vfr_rep["encode"]["cfr"], false);
    assert_eq!(vfr_rep["encode"]["measured_timescale"], 1000);
    assert_eq!(vfr_rep["encode"]["measured_min_sample_delta"], 20);
    assert_eq!(vfr_rep["encode"]["measured_max_sample_delta"], 80);
    assert_eq!(vfr_rep["encode"]["measured_distinct_sample_deltas"], 3);
    let vfr_tracks =
        disc_library::media_pipeline::mp4::read_tracks(&session.0.join("vfr_hevc.mp4")).unwrap();
    let vfr_vt = vfr_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(vfr_vt.sample_durations, vec![20, 40, 80, 20]);

    // `cfr: false` without explicit `frame_durations_ms` is rejected truthfully.
    let mut bad_vfr = vfr_req.clone();
    bad_vfr.as_object_mut().unwrap().remove("frame_durations_ms");
    bad_vfr["output"] = json!("bad_vfr.mp4");
    session.refuse(&bad_vfr);
    assert!(!session.0.join("bad_vfr.mp4").exists());
}

#[test]
fn radio_podcast_icy_splitting_parallel_capture_podcast_sync_and_schedules() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let session = Session::new();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    // Build an Icecast/Shoutcast ICY-interleaved MP3 stream with 3 segments (2 songs + 1 ad).
    let make_icy_body = |metaint: usize, segments: &[(&str, u8)]| -> Vec<u8> {
        let mut body = Vec::new();
        for &(title, fill) in segments {
            let meta_text = format!("StreamTitle='{title}';");
            let blocks = meta_text.len().div_ceil(16).max(1);
            let mut meta = vec![0u8; blocks * 16];
            meta[..meta_text.len()].copy_from_slice(meta_text.as_bytes());
            // Send audio chunk followed by metadata block announcing next title
            body.extend(std::iter::repeat(fill).take(metaint));
            body.push(blocks as u8);
            body.extend_from_slice(&meta);
        }
        // Final audio chunk for last announced title
        body.extend(std::iter::repeat(0xCC).take(metaint));
        body
    };

    let jazz_body = make_icy_body(
        256,
        &[
            ("Miles Davis - So What", 0xAA),
            ("Commercial Break", 0xBB),
            ("John Coltrane - Giant Steps", 0xCC),
        ],
    );
    let classical_body = make_icy_body(256, &[("Bach - Cello Suite", 0xDD)]);
    let ep_bytes = vec![0xFF, 0xFB, 0x90, 0x00, 0x11, 0x22, 0x33, 0x44].repeat(64);
    let rss_xml = format!(
        r#"<?xml version="1.0"?>
        <rss version="2.0">
          <channel>
            <title>Studio Engineering Pod</title>
            <description>Audio engineering</description>
            <language>en</language>
            <item>
              <title>Episode One</title>
              <guid>ep-001</guid>
              <enclosure url="http://{addr}/ep1.mp3" length="{}" type="audio/mpeg"/>
            </item>
          </channel>
        </rss>"#,
        ep_bytes.len()
    );

    let server = std::thread::spawn(move || {
        for _ in 0..7 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let jazz = jazz_body.clone();
            let classical = classical_body.clone();
            let rss = rss_xml.clone();
            let ep = ep_bytes.clone();
            std::thread::spawn(move || {
                let mut req = [0u8; 1024];
                let n = stream.read(&mut req).unwrap_or(0);
                let line = String::from_utf8_lossy(&req[..n]);
                let path = line.split_whitespace().nth(1).unwrap_or("/");
                match path {
                    "/jazz.mp3" => {
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: Jazz Lab\r\nicy-genre: Jazz\r\nicy-br: 192\r\nicy-metaint: 256\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&jazz);
                    }
                    "/classical.mp3" => {
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: Classical FM\r\nicy-genre: Classical\r\nicy-br: 256\r\nicy-metaint: 256\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&classical);
                    }
                    "/feed.xml" => {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            rss.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(rss.as_bytes());
                    }
                    "/ep1.mp3" => {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            ep.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&ep);
                    }
                    _ => {
                        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                    }
                }
            });
        }
    });

    let call_radio = |req: Value| -> Value {
        response(
            session
                .command()
                .args(["--radio-podcast", &req.to_string()])
                .output()
                .unwrap(),
        )
    };

    // 1. Add two stations & discover them.
    call_radio(json!({
        "action": "add_station",
        "id": "jazz-lab",
        "name": "Jazz Lab",
        "url": format!("http://{addr}/jazz.mp3"),
        "genre": "Jazz",
        "bitrate_kbps": 192
    }));
    call_radio(json!({
        "action": "add_station",
        "id": "classical-fm",
        "name": "Classical FM",
        "url": format!("http://{addr}/classical.mp3"),
        "genre": "Classical",
        "bitrate_kbps": 256
    }));
    let disc = call_radio(json!({"action": "discover_stations", "genre": "jazz"}));
    assert_eq!(disc["count"], 1);
    assert_eq!(disc["stations"][0]["id"], "jazz-lab");

    // 2. Single-station capture with ICY track splitting + ad filtering!
    let rec = call_radio(json!({
        "action": "record_station",
        "station_id": "jazz-lab",
        "output_dir": session.0.join("single_cap").to_string_lossy(),
        "split_tracks": true,
        "skip_ads": true,
        "duration_seconds": 5
    }));
    let written = rec["receipt"]["tracks_written"].as_array().unwrap();
    let skipped = rec["receipt"]["tracks_skipped"].as_array().unwrap();
    assert!(
        written.len() >= 2,
        "expected >= 2 split music tracks, got {rec}"
    );
    assert_eq!(
        skipped.len(),
        1,
        "expected 1 commercial track skipped, got {rec}"
    );

    // 3. Parallel multi-station recording!
    let par = call_radio(json!({
        "action": "record_parallel",
        "station_ids": ["jazz-lab", "classical-fm"],
        "output_dir": session.0.join("parallel_cap").to_string_lossy(),
        "duration_seconds": 5
    }));
    assert_eq!(par["succeeded"], 2, "{par}");
    assert_eq!(par["failed"], 0, "{par}");

    // 4. Podcast subscription, feed sync, and deduplication.
    call_radio(json!({
        "action": "subscribe_podcast",
        "id": "eng-pod",
        "name": "Studio Engineering Pod",
        "feed_url": format!("http://{addr}/feed.xml")
    }));
    let sync1 = call_radio(json!({
        "action": "sync_podcasts",
        "output_dir": session.0.join("podcasts").to_string_lossy()
    }));
    assert_eq!(sync1["succeeded"], 1, "{sync1}");
    assert_eq!(sync1["results"][0]["downloaded"].as_array().unwrap().len(), 1);
    let sync2 = call_radio(json!({
        "action": "sync_podcasts",
        "output_dir": session.0.join("podcasts").to_string_lossy()
    }));
    assert_eq!(sync2["results"][0]["downloaded"].as_array().unwrap().len(), 0);
    assert_eq!(sync2["results"][0]["skipped_existing"], 1);

    // 5. Scheduled capture (one-shot station capture) runs when due!
    call_radio(json!({
        "action": "schedule_add",
        "id": "sched-jazz",
        "target_kind": "station",
        "target_id": "jazz-lab",
        "mode": "once",
        "start_epoch_s": 1_700_000_000,
        "duration_seconds": 5,
        "output_dir": session.0.join("scheduled").to_string_lossy()
    }));
    let not_due = call_radio(json!({
        "action": "schedule_due",
        "now_epoch_s": 1_699_999_999
    }));
    assert_eq!(not_due["due_count"], 0);
    let ran = call_radio(json!({
        "action": "schedule_run_due",
        "now_epoch_s": 1_700_000_010
    }));
    assert_eq!(ran["executed"], 1, "{ran}");
    assert_eq!(ran["succeeded"], 1, "{ran}");

    let _ = server.join();
}

#[test]
fn compositor_r20_cpu_matrix_topology_and_color_matrix_kernel() {
    let session = Session::new();
    let status = response(
        session
            .command()
            .args(["--studio-compositor", "status"])
            .output()
            .unwrap(),
    );
    let topo = &status["compute"]["cpu_topology"];
    assert!(topo["arch"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(topo["tier"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(topo["vector_bits"].as_u64().unwrap() >= 64);
    assert!(topo["cache_line_bytes"].as_u64().unwrap() >= 32);
    assert!(topo["numa_nodes"].as_u64().unwrap() >= 1);
    assert!(topo["matrix_unit"].as_str().is_some());

    let mut req = request("saturated.ppm");
    req["show"]["scenes"][0]["sources"][0]["filters"] = json!([{
        "kind": "color_correction",
        "brightness": 0.0,
        "contrast": 1.0,
        "saturation": 1.4,
        "gamma": 1.0,
        "hue_degrees": 0.0
    }]);
    req["sources"]["s"] = json!({"color": "#c06040"});
    let rep = session.render(&req);
    assert!(
        rep["compute"]["matrix_kernel_used"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "color matrix filter must report measured matrix/SIMD kernel tier: {rep}"
    );
}

#[test]
fn secondary_panels_report_missing_sources_and_recover() {
    let session = Session::new();
    for layout in ["studio_mode", "multiview"] {
        let mut r = request(&format!("{layout}.ppm"));
        r["show"] = two_scene_show();
        r["layout"] = json!(layout);
        r["sources"] = json!({"plate_a":{"color":"ff0000"}});
        let result = session.render(&r);
        assert_eq!(result["partial"], true);
        assert_eq!(result["sources_without_frames"], json!(["plate_b"]));
        r["sources"]["plate_b"] = json!({"color":"0000ff"});
        let name = format!("{layout}-complete.ppm");
        r["output"] = json!(name);
        let complete = session.render(&r);
        assert_eq!(complete["partial"], false);
        assert_eq!(complete["sources_without_frames"], json!([]));
        assert_ne!(session.read(&name), session.read(&format!("{layout}.ppm")));
    }
}

#[test]
fn configured_source_and_rate_limits_are_local_and_yolo_bypasses_them() {
    let session = Session::new();
    session.render(&request("source.png"));
    for (key, value) in [
        ("studio.image_budget_bytes", 128),
        ("studio.png_chunk_limit", 1),
        ("video.fps_limit", 24),
    ] {
        let set = |n| response(session.command()
            .args(["--settings-set", &format!("{key}={n}")]).output().unwrap());
        set(value);
        let output = if key == "video.fps_limit" { "rate.mp4".to_owned() } else { format!("{key}.ppm") };
        let mut r = request(&output);
        if key == "video.fps_limit" {
            r["fps"] = json!(480);
        } else {
            r["sources"]["s"] = json!({"image":"source.png"});
        }
        session.refuse(&r);
        assert!(!session.0.join(&output).exists());
        response(session.command().args(["--yolo", "--studio-compositor", "render", &r.to_string()])
            .output().unwrap());
        assert!(!session.read(&output).is_empty());
        set(0);
    }
}

#[test]
fn png_and_bmp_sources_enforce_memory_budget_cancel_cleanly_and_keep_yolo_uncapped() {
    let session = Session::new();
    session.render(&request("plate.png"));
    session.render(&request("plate.bmp"));

    let set = |pair: &str| {
        response(
            session
                .command()
                .args(["--settings-set", pair])
                .output()
                .unwrap(),
        )
    };
    let status = || {
        response(
            session
                .command()
                .args(["--studio-compositor", "status"])
                .output()
                .unwrap(),
        )
    };

    for (src, prefix) in [("plate.png", "png"), ("plate.bmp", "bmp")] {
        // 1. Tight memory budget refuses before allocating/publishing, keeping status healthy.
        set("memory_budget.ceiling_bytes=1024");
        let mut r = request(&format!("{prefix}_budget.ppm"));
        r["sources"]["s"] = json!({"image": src});
        session.refuse(&r);
        assert!(!session.0.join(format!("{prefix}_budget.ppm")).exists());
        assert_eq!(status()["action"], "status");

        // 2. YOLO bypasses the software memory cap on the exact same PNG/BMP source.
        response(
            session
                .command()
                .args(["--yolo", "--studio-compositor", "render", &r.to_string()])
                .output()
                .unwrap(),
        );
        assert_eq!(session.read(&format!("{prefix}_budget.ppm")).len(), 13 + 64 * 64 * 3);
        set("memory_budget.ceiling_bytes=0");

        // 3. Cancellation refuses PNG/BMP decode cleanly without publishing.
        let stop = format!("{prefix}_stop");
        fs::write(session.0.join(&stop), b"cancel").unwrap();
        let mut rc = request(&format!("{prefix}_cancelled.ppm"));
        rc["sources"]["s"] = json!({"image": src});
        rc["cancel_file"] = json!(stop);
        session.refuse(&rc);
        assert!(!session.0.join(format!("{prefix}_cancelled.ppm")).exists());
    }
}

#[test]
fn compositor_compute_report_separates_executed_engine_from_available_isa() {
    let session = Session::new();
    let status = response(
        session
            .command()
            .args(["--studio-compositor", "status"])
            .output()
            .unwrap(),
    );
    let host_isa = status["compute"]["available_cpu_isa"]
        .as_str()
        .expect("status reports available_cpu_isa");
    assert!(!host_isa.is_empty());
    assert_eq!(status["compute"]["cpu_isa"], host_isa);

    // Produce a real PNG source plate first so both test renders process real decoded media.
    let mut plate = request("real_plate.png");
    plate["width"] = json!(32);
    plate["height"] = json!(32);
    plate["sources"]["s"] = json!({"color": "#c06040"});
    session.render(&plate);
    assert!(session.read("real_plate.png").starts_with(b"\x89PNG\r\n\x1a\n"));

    // 1. Scalar-only render (opaque plate + scalar 3x3 sharpen -> PPM):
    //    no SIMD kernel runs, so engine MUST be "cpu", simd_used MUST be false,
    //    cpu_isa MUST be "scalar", and available_cpu_isa MUST list host_isa separately.
    let mut scalar_req = request("scalar_sharpen.ppm");
    scalar_req["width"] = json!(32);
    scalar_req["height"] = json!(32);
    scalar_req["accelerator"] = json!("cpu");
    scalar_req["show"]["scenes"][0]["sources"][0]["filters"] =
        json!([{"kind": "sharpen", "amount": 0.4}]);
    scalar_req["sources"]["s"] = json!({"image": "real_plate.png"});
    let scalar_rep = session.render(&scalar_req);
    let scalar_comp = &scalar_rep["compute"];
    assert_eq!(scalar_comp["engine"], "cpu", "scalar render mislabeled: {scalar_comp}");
    assert_eq!(scalar_comp["simd_used"], false, "{scalar_comp}");
    assert_eq!(scalar_comp["cpu_isa"], "scalar", "{scalar_comp}");
    assert!(scalar_comp["simd_kernel_used"].is_null(), "{scalar_comp}");
    assert_eq!(scalar_comp["available_cpu_isa"], host_isa, "{scalar_comp}");
    let scalar_fallbacks = scalar_comp["fallbacks"].as_array().unwrap();
    assert!(!scalar_fallbacks.is_empty(), "{scalar_comp}");
    for fb in scalar_fallbacks {
        assert_eq!(fb["executed"], "cpu", "scalar fallback must not claim cpu_simd: {fb}");
    }
    let scalar_ppm = session.read("scalar_sharpen.ppm");
    assert_eq!(scalar_ppm.len(), 13 + 32 * 32 * 3);
    assert!(scalar_ppm.ends_with(&[0xc0, 0x60, 0x40]));

    // 2. SIMD matrix render (real PNG plate + saturation color matrix -> PPM):
    //    when host_isa != "scalar", a real SIMD/matrix kernel runs, so engine MUST be
    //    "cpu_simd" and cpu_isa/simd_kernel_used MUST record the executed tier.
    let mut matrix_req = request("simd_matrix.ppm");
    matrix_req["width"] = json!(32);
    matrix_req["height"] = json!(32);
    matrix_req["accelerator"] = json!("cpu");
    matrix_req["show"]["scenes"][0]["sources"][0]["filters"] = json!([{
        "kind": "color_correction",
        "brightness": 0.0,
        "contrast": 1.0,
        "saturation": 1.5,
        "gamma": 1.0,
        "hue_degrees": 0.0
    }]);
    matrix_req["sources"]["s"] = json!({"image": "real_plate.png"});
    let matrix_rep = session.render(&matrix_req);
    let matrix_comp = &matrix_rep["compute"];
    assert_eq!(matrix_comp["available_cpu_isa"], host_isa, "{matrix_comp}");
    if host_isa != "scalar" {
        assert_eq!(matrix_comp["engine"], "cpu_simd", "{matrix_comp}");
        assert_eq!(matrix_comp["simd_used"], true, "{matrix_comp}");
        assert_ne!(matrix_comp["cpu_isa"], "scalar", "{matrix_comp}");
        assert_eq!(matrix_comp["simd_kernel_used"], matrix_comp["cpu_isa"], "{matrix_comp}");
    } else {
        assert_eq!(matrix_comp["engine"], "cpu", "{matrix_comp}");
        assert_eq!(matrix_comp["simd_used"], false, "{matrix_comp}");
        assert_eq!(matrix_comp["cpu_isa"], "scalar", "{matrix_comp}");
    }
    let matrix_ppm = session.read("simd_matrix.ppm");
    assert_eq!(matrix_ppm.len(), 13 + 32 * 32 * 3);
    assert_ne!(matrix_ppm, scalar_ppm, "saturation matrix must transform real pixels");

    // 3. Semi-transparent Normal blend on real PNG plate exercises the SIMD blend kernel.
    let mut blend_req = request("simd_blend.ppm");
    blend_req["width"] = json!(32);
    blend_req["height"] = json!(32);
    blend_req["accelerator"] = json!("cpu");
    blend_req["show"]["scenes"][0]["sources"][0]["opacity"] = json!(0.5);
    blend_req["sources"]["s"] = json!({"image": "real_plate.png"});
    let blend_rep = session.render(&blend_req);
    let blend_comp = &blend_rep["compute"];
    assert_eq!(blend_comp["available_cpu_isa"], host_isa, "{blend_comp}");
    if host_isa != "scalar" {
        assert_eq!(blend_comp["engine"], "cpu_simd", "{blend_comp}");
        assert_eq!(blend_comp["simd_used"], true, "{blend_comp}");
        assert_ne!(blend_comp["cpu_isa"], "scalar", "{blend_comp}");
        assert_eq!(blend_comp["simd_kernel_used"], blend_comp["cpu_isa"], "{blend_comp}");
    } else {
        assert_eq!(blend_comp["engine"], "cpu", "{blend_comp}");
        assert_eq!(blend_comp["simd_used"], false, "{blend_comp}");
    }
    let blend_ppm = session.read("simd_blend.ppm");
    assert_eq!(blend_ppm.len(), 13 + 32 * 32 * 3);
    // 50% opacity of (0xc0, 0x60, 0x40) over opaque black canvas -> (0x60, 0x30, 0x20).
    assert!(blend_ppm.ends_with(&[0x60, 0x30, 0x20]));
}

#[test]
fn real_png_quantization_reports_executed_tier_separately_from_available_isa() {
    use disc_library::studio_compositor::{
        image_io::decode_png_rgba_f32,
        surface::{detected_cpu_isa, Render, Surface},
    };

    let session = Session::new();
    let host_isa = detected_cpu_isa();

    for (w, h, name) in [
        (1u32, 1u32, "quant_1x1.png"),
        (2u32, 1u32, "quant_2x1.png"),
        (32u32, 32u32, "quant_32x32.png"),
    ] {
        let mut req = request(name);
        req["width"] = json!(w);
        req["height"] = json!(h);
        req["sources"]["s"] = json!({"color": "#c06040"});
        session.render(&req);

        let png_bytes = session.read(name);
        assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        let (dec_w, dec_h, pixels) = decode_png_rgba_f32(&png_bytes).expect("decode rendered PNG");
        assert_eq!((dec_w, dec_h), (w, h));
        let len = (w * h) as usize;
        assert_eq!(pixels.len(), len);

        #[cfg(target_arch = "x86_64")]
        let expected_tier = if len >= 4 && std::arch::is_x86_feature_detected!("avx512f") {
            "avx512f"
        } else if len >= 2 && std::arch::is_x86_feature_detected!("avx2") {
            "avx2"
        } else if std::arch::is_x86_feature_detected!("sse2") {
            "sse2"
        } else {
            "scalar"
        };
        #[cfg(target_arch = "aarch64")]
        let expected_tier = if std::arch::is_aarch64_feature_detected!("neon") {
            "neon"
        } else {
            "scalar"
        };
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let expected_tier = "scalar";

        let render = Render::with_options(None, Some("cpu"), Some(2), false, false);
        let surface = Surface::from_pixels(&render, dec_w, dec_h, pixels).unwrap();
        let u8_buf = surface.bytes(&render, false).unwrap();
        let u16_buf = surface.rgba16(&render).unwrap();
        assert_eq!(&u8_buf.as_slice()[..4], &[0xc0, 0x60, 0x40, 0xff]);
        assert_eq!(u16_buf.as_slice()[0], [0xc0c0, 0x6060, 0x4040, 0xffff]);

        let report = render.compute_report(std::mem::size_of_val(surface.pixels.as_slice()));
        let doc = report.to_json();
        assert_eq!(report.available_cpu_isa, host_isa);
        assert_eq!(doc["available_cpu_isa"], host_isa);
        assert_eq!(report.cpu_isa, expected_tier, "file={name}");
        assert_eq!(doc["cpu_isa"], expected_tier, "file={name}");
        assert_ne!(report.cpu_isa, "avx2+fma", "quantizer must not claim FMA");
        assert_ne!(report.cpu_isa, "sse4.1", "quantizer must not claim SSE4.1");
        if expected_tier != "scalar" {
            assert_eq!(report.engine, "cpu_simd");
            assert!(report.simd_used);
            assert_eq!(report.simd_kernel_used, Some(expected_tier));
        } else {
            assert_eq!(report.engine, "cpu");
            assert!(!report.simd_used);
            assert_eq!(report.simd_kernel_used, None);
        }
    }
}
