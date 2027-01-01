//! Public render, persistence, failure isolation, served JSON-RPC, GUI parity,
//! and byte-level export checks for the standalone studio compositor.
use disc_library::studio_compositor::*;
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    time::Duration,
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
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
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

fn write_test_wav(path: &Path, sample_rate: u32, samples_stereo: &[(f32, f32)]) {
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
    let total = sr as usize * 3;
    let mut ref_samples = vec![(0.0f32, 0.0f32); total];
    let mut delayed_samples = vec![(0.0f32, 0.0f32); total];
    let shift_samples = (sr as usize * 120) / 1000;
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
fn multi_format_image_media_sources_layouts_and_truthful_status() {
    let session = Session::new();

    // Check status truthfully advertises ONLY sources this standalone path can ingest.
    let status = response(
        session
            .command()
            .args(["--studio-compositor", "status"])
            .output()
            .unwrap(),
    );
    let kinds = status["source_kinds"].as_array().unwrap();
    assert_eq!(kinds, &vec![json!("color"), json!("image"), json!("media"), json!("audio"), json!("scene")]);
    for unimplemented in ["display", "window", "game_hook", "camera"] {
        assert!(
            !kinds.contains(&json!(unimplemented)),
            "standalone studio_compositor status must not advertise unimplemented live source {unimplemented}"
        );
    }
    assert!(status["outputs"].as_array().unwrap().contains(&json!("mov")));
    assert!(status["source_images"].as_array().unwrap().contains(&json!("PNG")));
    assert!(status["source_images"].as_array().unwrap().contains(&json!("BMP")));
    assert!(status["source_images"].as_array().unwrap().contains(&json!("JPEG")));
    assert!(status["source_media"].as_array().unwrap().contains(&json!("mp4")));
    assert!(status["video_codecs"].as_array().unwrap().contains(&json!("h264_intra")));
    assert!(status["video_codecs"].as_array().unwrap().contains(&json!("hevc_intra")));
    assert!(status["compute"]["devices_discovered"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["id"] == "cpu"));
    assert!(
        status.get("connected_modules").is_none(),
        "standalone studio_compositor status must not emit a static connected_modules catalog: {status}"
    );

    // Render 16-bit PNG, 24-bit BMP, JPEG, and a real MP4 media clip, then ingest ALL of them.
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

    let mut make_jpg = request("plate.jpg");
    make_jpg["sources"]["s"] = json!({"color": "#e04020"});
    make_jpg["width"] = json!(16);
    make_jpg["height"] = json!(16);
    session.render(&make_jpg);

    let mut make_mp4 = request("clip.mp4");
    make_mp4["sources"]["s"] = json!({"color": "#2040e0"});
    make_mp4["width"] = json!(32);
    make_mp4["height"] = json!(32);
    make_mp4["frames"] = json!(2);
    session.render(&make_mp4);

    // Ingest real JPEG source image.
    let mut from_jpg = request("from_jpg.ppm");
    from_jpg["width"] = json!(16);
    from_jpg["height"] = json!(16);
    from_jpg["sources"]["s"] = json!({"image": "plate.jpg"});
    let jpg_rep = session.render(&from_jpg);
    assert_eq!(jpg_rep["partial"], false);
    let jpg_ppm = session.read("from_jpg.ppm");
    let jpg_px = &jpg_ppm[jpg_ppm.len() - 3..];
    assert!(jpg_px[0] > 180 && jpg_px[1] < 100 && jpg_px[2] < 80, "JPEG pixel mismatch: {jpg_px:?}");

    // Ingest real MP4 video media source.
    let mut from_mp4 = request("from_mp4.ppm");
    from_mp4["width"] = json!(32);
    from_mp4["height"] = json!(32);
    from_mp4["sources"]["s"] = json!({"media": "clip.mp4", "frame_index": 1});
    let mp4_rep = session.render(&from_mp4);
    assert_eq!(mp4_rep["partial"], false);
    let mp4_ppm = session.read("from_mp4.ppm");
    let mp4_px = &mp4_ppm[mp4_ppm.len() - 3..];
    assert!(mp4_px[2] > 180 && mp4_px[0] < 90, "MP4 media pixel mismatch: {mp4_px:?}");

    // Round-trip 16-bit PNG input -> 16-bit PPM output without 8-bit loss.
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

    // Studio Mode (side-by-side preview + program) reading BMP + PNG sources.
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
fn high_fps_vfr_durations_explicit_workers_and_widget_parity() {
    let session = Session::new();

    // 1. Scalar fps above 240 must succeed (no artificial 240 fps cap).
    let mut hi_fps = request("fps300.mp4");
    hi_fps["frames"] = json!(2);
    hi_fps["fps"] = json!(300);
    hi_fps["workers"] = json!(5);
    let hi_rep = session.render(&hi_fps);
    assert_eq!(hi_rep["encode"]["fps_num"], 300);
    assert_eq!(hi_rep["encode"]["fps_den"], 1);
    assert_eq!(
        hi_rep["compute"]["worker_budget"], 5,
        "explicit workers request must be honored without clamping"
    );

    // 2. Variable frame rate (frame_durations_ms) persists exact per-frame durations in MP4.
    let mut vfr = request("vfr.mp4");
    vfr["frames"] = json!(3);
    vfr["cfr"] = json!(false);
    vfr["frame_durations_ms"] = json!([20, 40, 60]);
    let vfr_rep = session.render(&vfr);
    assert_eq!(vfr_rep["encode"]["cfr"], false);
    assert_eq!(vfr_rep["encode"]["frame_durations_ms"], json!([20, 40, 60]));
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&session.0.join("vfr.mp4")).unwrap();
    let vtrack = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(vtrack.timescale, 1_000);
    assert_eq!(vtrack.sample_durations, vec![20, 40, 60]);

    // 3. Operations widget declaration exposes full GUI parameter parity and valid canonical digest.
    let widget_raw = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("design/widgets/widget.disc-library.operations.dzv3"),
    )
    .unwrap();
    let doc: Value = serde_json::from_str(&widget_raw).unwrap();
    let declared = doc["content_digest"].as_str().unwrap();
    let computed = disc_library::capture_studio_widgets::canonical_digest(&widget_raw);
    assert_eq!(declared, computed, "operations.dzv3 content_digest must match canonical JSON");
    let fields = doc["controls"]["studio_compositor"]["fields"]
        .as_array()
        .expect("studio_compositor widget fields");
    let field_names: Vec<&str> = fields
        .iter()
        .filter_map(|f| f.as_str().and_then(|s| s.split(':').next()))
        .collect();
    for required in [
        "show_file",
        "show",
        "scene",
        "output",
        "sources_file",
        "sources",
        "width",
        "height",
        "bit_depth",
        "transparent",
        "cancel_file",
        "accelerator",
        "workers",
        "layout",
        "transition",
        "transition_to_scene",
        "transition_progress",
        "frames",
        "fps",
        "fps_num",
        "fps_den",
        "cfr",
        "frame_durations_ms",
        "codec",
        "rate_control",
        "passes",
        "bitrate_kbps",
        "max_bitrate_kbps",
        "qp",
        "crf",
        "keyframe_interval",
        "b_frames",
        "profile",
        "color_space",
        "full_range",
        "audio_source",
        "audio_tracks",
        "audio_bitrate_kbps",
        "audio_resync",
    ] {
        assert!(
            field_names.contains(&required),
            "operations.dzv3 studio_compositor missing field {required:?}"
        );
    }
}

#[test]
fn public_cli_render_accepts_b_frames_above_three_and_refuses_outside_the_encoder_field() {
    let session = Session::new();
    let mut render = request("bframes-four.mp4");
    render["frames"] = json!(8);
    render["b_frames"] = json!(4);
    let report = session.render(&render);
    assert_eq!(report["encode"]["b_frames"], 4);
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&session.0.join("bframes-four.mp4"))
        .expect("the compositor writes a readable MP4");
    let video = tracks.iter().find(|track| track.is_video()).expect("video track");
    assert_eq!(video.sample_durations.len(), 8);

    let mut outside_field = request("bframes-overflow.mp4");
    outside_field["frames"] = json!(1);
    outside_field["b_frames"] = json!(u16::from(u8::MAX) + 1);
    session.refuse(&outside_field);
    assert!(!session.0.join("bframes-overflow.mp4").exists());
}

struct ServedSession {
    port: u16,
    key: String,
    child: Child,
}

impl ServedSession {
    fn start(session: &Session) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
        fs::write(session.0.join("settings"), settings).unwrap();
        let mut child = session
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("server stdout"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("server address line");
        let address = line.trim().to_string();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "server did not bind loopback: {address:?}"
        );
        let key = fs::read_to_string(session.0.join("server.key"))
            .expect("server bearer key")
            .trim()
            .to_string();
        Self { port, key, child }
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let payload = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).unwrap();
        stream.write_all(payload.as_bytes()).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("complete HTTP reply");
        let body: Value = serde_json::from_slice(&raw[split + 4..]).unwrap();
        body["result"].clone()
    }
}

impl Drop for ServedSession {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn served_rpc_exposes_schema_renders_media_and_isolates_scoped_failures() {
    let session = Session::new();
    let server = ServedSession::start(&session);

    // 1. tools/list publishes studio_compositor with complete schema and no 240 fps cap.
    let tools = server.rpc("tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "studio_compositor")
        .expect("studio_compositor published in tools/list");
    let props = &tool["inputSchema"]["properties"];
    assert_eq!(props["fps"]["maximum"], json!(u32::MAX));
    assert_eq!(props["b_frames"]["maximum"], json!(u8::MAX));
    assert!(props.get("frame_durations_ms").is_some());
    assert!(props.get("audio_resync").is_some());
    assert!(props.get("workers").is_some());

    // 2. tools/call status succeeds.
    let status_reply = server.rpc(
        "tools/call",
        json!({"name": "studio_compositor", "arguments": {"action": "status"}}),
    );
    assert_ne!(status_reply["isError"], json!(true), "{status_reply}");
    let status_doc: Value =
        serde_json::from_str(status_reply["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(status_doc["action"], "status");
    assert!(
        status_doc.get("connected_modules").is_none(),
        "RPC studio_compositor status must not emit a static connected_modules catalog: {status_doc}"
    );

    // 3. tools/call render produces a real PNG on disk.
    let mut render_args = request("rpc_out.png");
    render_args["width"] = json!(16);
    render_args["height"] = json!(16);
    let render_reply = server.rpc(
        "tools/call",
        json!({"name": "studio_compositor", "arguments": render_args}),
    );
    assert_ne!(render_reply["isError"], json!(true), "{render_reply}");
    let render_doc: Value =
        serde_json::from_str(render_reply["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(render_doc["format"], "png");
    assert!(session.0.join("rpc_out.png").is_file());

    // 3a. The served API accepts a B-frame count above the old compositor cap.
    let mut video_args = request("rpc_bframes.mp4");
    video_args["frames"] = json!(8);
    video_args["b_frames"] = json!(4);
    let video_reply = server.rpc(
        "tools/call",
        json!({"name": "studio_compositor", "arguments": video_args}),
    );
    assert_ne!(video_reply["isError"], json!(true), "{video_reply}");
    let video_doc: Value =
        serde_json::from_str(video_reply["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(video_doc["encode"]["b_frames"], 4);
    assert!(session.0.join("rpc_bframes.mp4").is_file());

    let mut rejected_video_args = request("rpc_bframes_overflow.mp4");
    rejected_video_args["frames"] = json!(1);
    rejected_video_args["b_frames"] = json!(u16::from(u8::MAX) + 1);
    let rejected_video = server.rpc(
        "tools/call",
        json!({"name": "studio_compositor", "arguments": rejected_video_args}),
    );
    assert_eq!(rejected_video["isError"], json!(true), "{rejected_video}");
    assert!(!session.0.join("rpc_bframes_overflow.mp4").exists());

    // 4. Scoped failure (missing source image) returns an error without disturbing status or unrelated tools.
    let mut bad_args = request("rpc_fail.png");
    bad_args["sources"]["s"] = json!({"image": "does-not-exist.ppm"});
    let fail_reply = server.rpc(
        "tools/call",
        json!({"name": "studio_compositor", "arguments": bad_args}),
    );
    assert_eq!(fail_reply["isError"], json!(true), "{fail_reply}");
    assert!(!session.0.join("rpc_fail.png").exists());

    // 5. Subsequent status and unrelated tool (`memory_budget`) remain healthy.
    let after_status = server.rpc(
        "tools/call",
        json!({"name": "studio_compositor", "arguments": {"action": "status"}}),
    );
    assert_ne!(after_status["isError"], json!(true));
    let after_status_doc: Value =
        serde_json::from_str(after_status["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(
        after_status_doc.get("connected_modules").is_none(),
        "post-failure RPC studio_compositor status must not emit a static connected_modules catalog: {after_status_doc}"
    );
    let budget = server.rpc(
        "tools/call",
        json!({"name": "memory_budget", "arguments": {"action": "status"}}),
    );
    assert_ne!(budget["isError"], json!(true), "{budget}");
}

#[test]
fn restore_commands_execute_without_digest_gates_and_isolate_errors() {
    let session = Session::new();
    for args in [
        vec!["--legacy-intake", "absent-tape.dv"],
        vec!["--vhs-restore", "absent-tape.y4m", "out.y4m"],
        vec!["--vhs-calibrate", "absent-tape.y4m", "out.y4m"],
    ] {
        let out = session.command().args(&args).output().unwrap();
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !combined.contains("content_digest"),
            "command {args:?} hit a declaration digest gate: {combined}"
        );
    }
    let status = response(
        session
            .command()
            .args(["--studio-compositor", "status"])
            .output()
            .unwrap(),
    );
    assert_eq!(status["action"], "status");
}

fn png_crc32(kind: &[u8; 4], payload: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in kind.iter().chain(payload.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                0xEDB8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    crc ^ 0xFFFF_FFFF
}

fn build_multi_chunk_png(width: u32, height: u32, rgb: [u8; 3], extra_chunks: usize) -> Vec<u8> {
    let push_chunk = |out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]| {
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out.extend_from_slice(&png_crc32(kind, payload).to_be_bytes());
    };
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    push_chunk(&mut png, b"IHDR", &ihdr);
    for _ in 0..extra_chunks {
        push_chunk(&mut png, b"tEXt", b"k\0v");
    }
    let mut raw = Vec::with_capacity(height as usize * (1 + width as usize * 3));
    for _ in 0..height {
        raw.push(0);
        for _ in 0..width {
            raw.extend_from_slice(&rgb);
        }
    }
    let mut zlib = vec![0x78, 0x01];
    let len = raw.len() as u16;
    zlib.push(1);
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&raw);
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in &raw {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
    push_chunk(&mut png, b"IDAT", &zlib);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

#[test]
fn png_over_8192_chunks_renders_through_cli() {
    let session = Session::new();
    let png = build_multi_chunk_png(8, 8, [0x24, 0xA8, 0x60], 8_500);
    fs::write(session.0.join("many_chunks.png"), &png).unwrap();
    let mut r = request("from_many_chunks.ppm");
    r["width"] = json!(8);
    r["height"] = json!(8);
    r["sources"]["s"] = json!({"image": "many_chunks.png"});
    let rep = session.render(&r);
    assert_eq!(rep["format"], "ppm");
    let ppm = session.read("from_many_chunks.ppm");
    let header_end = ppm
        .iter()
        .enumerate()
        .filter(|(_, &b)| b == b'\n')
        .nth(2)
        .map(|(i, _)| i + 1)
        .unwrap();
    assert_eq!(&ppm[header_end..header_end + 3], &[0x24, 0xA8, 0x60]);
}

#[test]
fn audio_tracks_supports_8_channel_71_and_rejects_unsupported_channels_without_clamping() {
    let session = Session::new();

    // 1. 8-channel (7.1) AAC-LC track succeeds and preserves all 8 channels in the MP4.
    let mut ok_71 = request("surround71.mp4");
    ok_71["frames"] = json!(2);
    ok_71["fps"] = json!(30);
    ok_71["audio_tracks"] = json!([{
        "name": "7.1 Surround",
        "language": "eng",
        "tone_hz": 440.0,
        "duration_seconds": 0.25,
        "sample_rate": 48000,
        "channels": 8
    }]);
    let rep = session.render(&ok_71);
    assert_eq!(rep["encode"]["audio_tracks"], 1);
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&session.0.join("surround71.mp4"))
        .expect("read 7.1 MP4 tracks");
    let atrack = tracks.iter().find(|t| t.is_audio()).expect("audio track present");
    assert_eq!(atrack.channels, 8, "7.1 track must keep 8 channels without clamping to 6");

    // 2. Unsupported channel counts (e.g., 7 and 9) fail with a scoped error and publish no output.
    for bad_ch in [7u32, 9] {
        let mut bad = request(&format!("bad_{bad_ch}ch.mp4"));
        bad["frames"] = json!(2);
        bad["fps"] = json!(30);
        bad["audio_tracks"] = json!([{
            "name": "Bad Channels",
            "tone_hz": 440.0,
            "duration_seconds": 0.25,
            "sample_rate": 48000,
            "channels": bad_ch
        }]);
        let out = session.invoke(&bad);
        assert_eq!(out.status.code(), Some(1), "channels={bad_ch} must fail: {out:?}");
        assert!(
            !session.0.join(format!("bad_{bad_ch}ch.mp4")).exists(),
            "scoped audio channel failure must not publish output"
        );
    }

    // 3. Subsequent status remains healthy.
    let status = response(
        session
            .command()
            .args(["--studio-compositor", "status"])
            .output()
            .unwrap(),
    );
    assert_eq!(status["action"], "status");
}

#[test]
fn non_h264_mp4_and_mov_media_sources_route_to_inhouse_decoders() {
    let session = Session::new();

    // 1. Export real HEVC MP4 and HEVC MOV sources, then ingest both back as `media` sources.
    for (src_name, out_name, hex_color, expect_rgb) in [
        ("src_hevc.mp4", "from_hevc_mp4.ppm", "#20c040", [0x20u8, 0xc0, 0x40]),
        ("src_hevc.mov", "from_hevc_mov.ppm", "#3060e0", [0x30u8, 0x60, 0xe0]),
    ] {
        let mut make = request(src_name);
        make["width"] = json!(32);
        make["height"] = json!(32);
        make["frames"] = json!(2);
        make["fps"] = json!(30);
        make["codec"] = json!("hevc_intra");
        make["sources"]["s"] = json!({"color": hex_color});
        let mrep = session.render(&make);
        assert_eq!(mrep["encode"]["codec"], "hevc_intra");

        let mut ingest = request(out_name);
        ingest["width"] = json!(32);
        ingest["height"] = json!(32);
        ingest["sources"]["s"] = json!({"media": src_name, "frame_index": 1});
        let irep = session.render(&ingest);
        assert_eq!(irep["format"], "ppm");
        let ppm = session.read(out_name);
        let off = ppm
            .iter()
            .enumerate()
            .filter(|(_, &b)| b == b'\n')
            .nth(2)
            .map(|(i, _)| i + 1)
            .unwrap();
        let px = &ppm[off..off + 3];
        for c in 0..3 {
            assert!(
                (i32::from(px[c]) - i32::from(expect_rgb[c])).abs() <= 16,
                "{src_name} decoded pixel {px:?} drifted from expected {expect_rgb:?}"
            );
        }
    }

    // 2. Build a real ProRes 422 (`apcn`) MOV with the in-house ProResEncoder and ingest it.
    {
        use disc_library::media_pipeline::{
            mp4::{Mp4Brand, Mp4Writer},
            prores::{ProResEncoder, ProResProfile},
        };
        let prores_path = session.0.join("src_prores.mov");
        let enc = ProResEncoder::new(32, 32, ProResProfile::Standard);
        // BT.709 green-ish 10-bit 4:2:2 (Y=600, Cb=300, Cr=300 -> bright green).
        let y = vec![600u16; 32 * 32];
        let cb = vec![300u16; 16 * 32];
        let cr = vec![300u16; 16 * 32];
        let frame_bytes = enc.encode_yuv422_10bit(&y, &cb, &cr);
        assert!(!frame_bytes.is_empty());
        let mut writer = Mp4Writer::create(&prores_path, 32, 32, 30, &Default::default(), &[])
            .expect("create ProRes MOV");
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_video_codec(enc.fourcc(), *b"fiel", vec![1, 0]);
        writer.write_video_sample(&frame_bytes, true).unwrap();
        writer.finish().unwrap();

        let mut ingest = request("from_prores_mov.ppm");
        ingest["width"] = json!(32);
        ingest["height"] = json!(32);
        ingest["sources"]["s"] = json!({"media": "src_prores.mov"});
        session.render(&ingest);
        let ppm = session.read("from_prores_mov.ppm");
        let off = ppm
            .iter()
            .enumerate()
            .filter(|(_, &b)| b == b'\n')
            .nth(2)
            .map(|(i, _)| i + 1)
            .unwrap();
        let px = &ppm[off..off + 3];
        assert!(
            px[1] > px[0] + 40 && px[1] > px[2] + 40,
            "ProRes green frame should decode dominantly green, got {px:?}"
        );
    }

    // 3. Build a real PNG-in-MOV (`png `) file and ingest it as a `media` source.
    {
        use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
        let png_mov = session.0.join("src_png.mov");
        let png_bytes = build_multi_chunk_png(32, 32, [0xE0, 0x30, 0x90], 0);
        let mut writer = Mp4Writer::create(&png_mov, 32, 32, 30, &Default::default(), &[])
            .expect("create PNG MOV");
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_video_codec(*b"png ", *b"fiel", vec![1, 0]);
        writer.write_video_sample(&png_bytes, true).unwrap();
        writer.finish().unwrap();

        let mut ingest = request("from_png_mov.ppm");
        ingest["width"] = json!(32);
        ingest["height"] = json!(32);
        ingest["sources"]["s"] = json!({"media": "src_png.mov"});
        session.render(&ingest);
        let ppm = session.read("from_png_mov.ppm");
        let off = ppm
            .iter()
            .enumerate()
            .filter(|(_, &b)| b == b'\n')
            .nth(2)
            .map(|(i, _)| i + 1)
            .unwrap();
        assert_eq!(&ppm[off..off + 3], &[0xE0, 0x30, 0x90]);
    }
}

#[test]
fn audio_bitrate_kbps_renders_below_64_and_above_512_and_merged_widget_keeps_all_controls() {
    let session = Session::new();
    let make_req = |out_name: &str, audio_bitrate_kbps: u32| {
        let mut req = request(out_name);
        req["width"] = json!(32);
        req["height"] = json!(32);
        req["frames"] = json!(2);
        req["fps"] = json!(30);
        req["codec"] = json!("h264");
        req["rate_control"] = json!("crf");
        req["crf"] = json!(24);
        req["audio_bitrate_kbps"] = json!(audio_bitrate_kbps);
        req["audio_tracks"] = json!([{
            "name": "Mix",
            "tone_hz": 440.0,
            "duration_seconds": 0.25,
            "sample_rate": 48000,
            "channels": 2
        }]);
        req
    };

    for (name, kbps) in [("low_32.mp4", 32u32), ("high_640.mp4", 640u32)] {
        let rep = session.render(&make_req(name, kbps));
        assert_eq!(rep["encode"]["audio_tracks"], 1);
        let tracks = disc_library::media_pipeline::mp4::read_tracks(&session.0.join(name))
            .unwrap_or_else(|e| panic!("read_tracks for {name}: {e}"));
        assert!(tracks.iter().any(|t| t.is_video()), "{name} missing video track");
        assert!(tracks.iter().any(|t| t.is_audio()), "{name} missing AAC audio track");
    }

    // Scoped failure: zero audio_bitrate_kbps is refused cleanly without breaking subsequent renders.
    let bad = session.invoke(&make_req("bad_zero.mp4", 0));
    assert!(!bad.status.success(), "audio_bitrate_kbps=0 must fail");
    let err = format!(
        "{}{}",
        String::from_utf8_lossy(&bad.stdout),
        String::from_utf8_lossy(&bad.stderr)
    );
    assert!(
        err.contains("audio_bitrate_kbps"),
        "expected audio_bitrate_kbps error, got: {err}"
    );
    assert!(!session.0.join("bad_zero.mp4").exists());

    // Confirm merged operations widget preserves both master and studio_compositor controls with valid digest.
    let widget_raw = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("design/widgets/widget.disc-library.operations.dzv3"),
    )
    .unwrap();
    let doc: Value = serde_json::from_str(&widget_raw).unwrap();
    let declared = doc["content_digest"].as_str().unwrap();
    let computed = disc_library::capture_studio_widgets::canonical_digest(&widget_raw);
    assert_eq!(declared, computed);
    let controls = doc["controls"].as_object().unwrap();
    for key in ["studio_compositor", "farbfeld_sequence", "dds_sequence", "surround_upmix"] {
        assert!(controls.contains_key(key), "merged operations widget missing {key}");
    }
}

#[test]
fn configured_compute_threads_above_host_cores_not_capped_in_standard_mode() {
    let session = Session::new();
    let host_cores = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .max(1);
    let above_cores = host_cores.saturating_add(4);

    let mut req = request("uncapped_threads.ppm");
    req["width"] = json!(32);
    req["height"] = json!(32);
    req["accelerator"] = json!("cpu");
    req.as_object_mut().unwrap().remove("workers");

    let output = session
        .command()
        .env("DISC_COMPUTE_THREADS", above_cores.to_string())
        .args(["--studio-compositor", &req.to_string()])
        .output()
        .unwrap();
    let report = response(output);
    assert_eq!(
        report["compute"]["worker_budget"].as_u64(),
        Some(above_cores as u64),
        "DISC_COMPUTE_THREADS={above_cores} must not be clamped to host_cores ({host_cores}) in Standard mode: {report}"
    );
    assert!(session.0.join("uncapped_threads.ppm").exists());
}
