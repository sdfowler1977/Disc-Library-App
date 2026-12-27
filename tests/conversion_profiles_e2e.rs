use disc_library::media_pipeline::{
    ac3,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Writer},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
struct Scratch(PathBuf);
impl Scratch {
    fn new(tag: &str) -> Self {
        let data = std::env::temp_dir().join(format!("disc-profiles-{tag}-{}", std::process::id()));
        fs::create_dir(&data).unwrap();
        Self(data)
    }
    fn cli(&self, args: &[&str]) -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {} {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn action(&self, v: Value) -> Value {
        self.cli(&["--conversion-profiles", &v.to_string()])
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn movie(path: &Path) {
    recording(path, false);
}

fn recording(path: &Path, sync_pattern: bool) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(64, 48, 30, 1500);
    cfg.use_cabac = false;
    let mut enc = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(
        path,
        64,
        48,
        30,
        &MediaTags::default(),
        &[MarkerSpan {
            start_ms: 0,
            end_ms: 100,
            kind: MarkerKind::Chapter,
            label: "Opening".into(),
        }],
    )
    .unwrap();
    writer.set_picture_rate(30000, 1001).unwrap();
    writer.set_video_config(enc.avcc_record());
    for i in 0..8 {
        let y = vec![if i < 4 { 50 } else { 208 }; 64 * 48];
        let uv = vec![128; 32 * 24];
        let (frame, _) = enc.encode_yuv420p(&topology, &y, &uv, &uv, i * 33367, true);
        writer
            .write_video_sample(&frame.avcc_sample, frame.keyframe)
            .unwrap();
    }
    let last = if sync_pattern { 40 * 1001 } else { 1001 };
    writer
        .set_video_durations(&[1001, 2002, 1001, 1001, 1001, 1001, 1001, last])
        .unwrap();
    let a = writer.add_audio(AudioTrackSpec::ac3("Mix", *b"eng", 48000, 2));
    let count = if sync_pattern { 50 } else { 10 };
    let silent = ac3::build_silent_frame(48000, 2, 192).unwrap();
    let packets =
        ac3::split_syncframes(&ac3::generate_ac3_stream(count, ac3::Ac3Role::Main)).frames;
    for (i, packet) in packets.iter().enumerate() {
        let packet = if sync_pattern && !matches!(i, 3..=7 | 20..=26 | 34..=36) {
            &silent
        } else {
            packet
        };
        writer.set_audio_frame_samples(a, 1536);
        writer.write_audio_sample(a, packet).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn conversion_profiles_waveform_sync_moves_pcm_to_the_reference() {
    let d = Scratch::new("waveform");
    let src = d.0.join("original.mp4");
    recording(&src, true);
    let early = d.0.join("early.mov");
    let reference = d.0.join("reference.mov");
    let aligned = d.0.join("aligned.mov");
    for (file, delay) in [(&early, 0), (&reference, 128)] {
        d.action(json!({"action":"apply","source":src,"output":file,
            "overrides":{"audio_offset_ms":delay,"sidecars":false}}));
    }
    let report = d.action(json!({"action":"apply","source":early,"output":aligned,
        "reference":reference,"overrides":{"codec":"prores_422"}}));
    assert_eq!(report["frames"], 48);
    assert_eq!(report["audio_offset_ms"], 128, "{report}");
    let samples = |file: &Path| {
        let tracks = mp4::read_tracks(file).unwrap();
        let track = &tracks[1];
        assert!(track.pcm_little_endian);
        mp4::read_sample_range(
            &mut fs::File::open(file).unwrap(),
            track,
            0..track.sizes.len(),
        )
        .unwrap()
    };
    let reference = samples(&reference);
    assert!(reference.iter().any(|&v| v != 0));
    assert!(
        samples(&aligned) == reference,
        "corrected PCM must match the reference"
    );
}

#[test]
fn conversion_profiles_settings_and_action_form_preserve_explicit_choices() {
    let d = Scratch::new("defaults");
    let settings = d.cli(&["--settings-describe"]);
    assert!(settings.as_array().unwrap().iter().any(
        |s| s["key"] == "conversion_profiles" && s["modes"] == json!(["basic", "professional"])
    ));
    d.cli(&[
        "--settings-set",
        r#"conversion_profiles={"profile":"archive"}"#,
    ]);
    assert_eq!(
        d.cli(&["--conversion-profiles", "load"])["profile"]["codec"],
        "ffv1"
    );
    let request = r#"{"profile":"share","overrides":{"rate_control":"crf","quantizer":17}}"#;
    let result = d.cli(&["--conversion-profiles", "validate", request]);
    assert_eq!(result["profile"]["quantizer"], 17);
    assert_eq!(result["profile"]["codec"], "h264");
    for body in [
        r#"{"profile":"edit","profile":"share"}"#,
        r#"{"overrides":{"codec":"h264","codec":"ffv1"}}"#,
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &d.0)
            .args(["--conversion-profiles", "validate", body])
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr)
            .to_ascii_lowercase()
            .contains("duplicate"));
    }
}

#[test]
fn conversion_profiles_timed_ingest_stems_and_saved_goal() {
    let d = Scratch::new("timeline");
    let src = d.0.join("source.mp4");
    let out = d.0.join("A & B #é.mov");
    movie(&src);
    fs::write(
        src.with_extension("chapters.json"),
        r#"{"recording":"source.mp4","chapters":[{"pts_ms":100,"kind":"program_resume","label":"Return"}]}"#,
    )
    .unwrap();
    let p=d.action(json!({"action":"save","name":"studio","profile":"edit","overrides":{
        "stems":[{"track":1,"channels":[2,1],"name":"Bed"},{"track":1,"channels":[1],"name":"Voice","offset_ms":20}]}}));
    assert_eq!(d.action(json!({"action":"load","profile":"studio"})), p);
    let r = d.cli(&[
        "--convert",
        src.to_str().unwrap(),
        out.to_str().unwrap(),
        "--profile",
        "studio",
        "--markers",
        r#"[{"kind":"cut","frame":2,"end_frame":4,"label":"Intro <A> & B"}]"#,
    ]);
    assert_eq!(r["frames"], 9);
    let xml = fs::read_to_string(out.with_extension("xml")).unwrap();
    assert!(xml.contains("A%20%26%20B%20%23%C3%A9.mov") && xml.contains("Intro &lt;A&gt; &amp; B"));
    assert!(
        xml.contains("<in>2</in><out>4</out>") && xml.contains("<displayformat>DF</displayformat>")
    );
    assert!(
        xml.contains("<name>Opening</name>")
            && xml.contains("<name>Return</name>")
            && xml.contains("<trackindex>3</trackindex>")
    );
    let manifest: Value =
        serde_json::from_slice(&fs::read(out.with_extension("ingest.json")).unwrap()).unwrap();
    assert!(manifest["markers"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["kind"] == "cut" && m["frame"] == 3 && m["label"] == "Return"));
    assert!(manifest["markers"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["kind"] == "scene" && m["frame"] == 5));
    let tracks = mp4::read_tracks(&out).unwrap();
    assert_eq!(tracks.len(), 3);
    assert_eq!(
        (
            tracks[0].codec.as_str(),
            tracks[0].timescale,
            tracks[0].sample_delta,
            tracks[0].sizes.len()
        ),
        ("apch", 30000, 1001, 9)
    );
    assert_eq!((tracks[1].channels, tracks[2].channels), (2, 1));
    assert_eq!(tracks[2].duration_ticks, 14414);
    let mut f = fs::File::open(&out).unwrap();
    for i in 0..960 {
        assert!(mp4::read_sample(&mut f, &tracks[2], i)
            .unwrap()
            .iter()
            .all(|b| *b == 0));
    }
    assert!((960..3000).any(|i| mp4::read_sample(&mut f, &tracks[2], i)
        .unwrap()
        .iter()
        .any(|b| *b != 0)));
    assert_eq!(mp4::read_chapters(&out).unwrap()[0].label, "Opening");
}

#[test]
fn conversion_profiles_real_pass_counts_cfr_and_resource_invariance() {
    let d = Scratch::new("passes");
    let src = d.0.join("input.mp4");
    movie(&src);
    let mut bytes = None;
    for mode in ["standard", "performance", "yolo"] {
        d.cli(&["--settings-set", &format!("memory_budget.mode={mode}")]);
        let out = d.0.join(format!("{mode}.mp4"));
        let r = d.action(
            json!({"action":"apply","profile":"share","source":src,"output":out,
            "overrides":{"cfr":[60000,1001],"target_kbps":1500,"max_kbps":2500}}),
        );
        assert_eq!(r["passes_executed"], 2);
        assert_eq!(r["pass1_frames_analyzed"], 18);
        let tracks = mp4::read_tracks(&out).unwrap();
        assert_eq!(
            (
                tracks[0].timescale,
                tracks[0].sample_delta,
                tracks[0].sizes.len()
            ),
            (60000, 1001, 18)
        );
        let data = fs::read(&out).unwrap();
        if let Some(prev) = bytes {
            assert!(prev == data, "resource mode changed the bitstream");
        }
        bytes = Some(data);
    }
    for mode in ["vbr_1pass", "cbr", "cqp", "crf"] {
        let out = d.0.join(format!("{mode}.mp4"));
        let r = d.action(
            json!({"action":"apply","profile":"share","source":src,"output":out,
            "overrides":{"rate_control":mode,"target_kbps":1500,"max_kbps":1500}}),
        );
        assert_eq!(r["passes_executed"], 1);
        assert_eq!(r["pass1_frames_analyzed"], 0);
        assert_eq!(mp4::read_tracks(&out).unwrap()[0].sizes.len(), 9);
    }
}

#[test]
fn conversion_profiles_isolate_bad_files_and_preserve_existing_outputs() {
    let d = Scratch::new("batch");
    let src = d.0.join("incoming");
    fs::create_dir(&src).unwrap();
    movie(&src.join("first.mp4"));
    fs::copy(src.join("first.mp4"), src.join("second.mp4")).unwrap();
    fs::write(src.join("broken.mov"), b"broken").unwrap();
    let dst = d.0.join("edits");
    let r = d.action(
        json!({"action":"apply","source":src,"output":dst,"overrides":{"codec":"dnxhr_hq"}}),
    );
    assert_eq!(
        (r["converted"].as_u64(), r["failed"].as_u64()),
        (Some(2), Some(1)),
        "{r}"
    );
    let file = dst.join("first.mov");
    let tracks = mp4::read_tracks(&file).unwrap();
    assert_eq!(tracks[0].codec, "AVdh");
    let mut f = fs::File::open(&file).unwrap();
    let sample = mp4::read_sample(&mut f, &tracks[0], 0).unwrap();
    assert_eq!(sample.len(), 8192);
    assert_eq!(&sample[40..44], &1272u32.to_be_bytes());
    assert_ne!(sample, mp4::read_sample(&mut f, &tracks[0], 8).unwrap());
    let before = fs::read(&file).unwrap();
    let r = d.action(json!({"action":"apply","source":src,"output":dst}));
    assert_eq!(r["failed"], 3);
    assert_eq!(before, fs::read(file).unwrap());
    assert!(!dst.join("broken.mov").exists());
    let archive = d.0.join("archive.mkv");
    d.action(json!({"action":"apply","source":src.join("first.mp4"),"output":archive,"profile":"archive"}));
    let mkv = disc_library::media_pipeline::mkv::read_mkv_media(&archive).unwrap();
    assert_eq!(mkv.tracks[0].codec_id, "V_FFV1");
    let (_, u, _) = disc_library::media_pipeline::ffv1::decode_ffv1_frame(
        &mkv.tracks[0].codec_private,
        &mkv.blocks
            .iter()
            .find(|b| b.track_number == mkv.tracks[0].track_number)
            .unwrap()
            .data,
        64,
        48,
    )
    .unwrap();
    assert_eq!(u.len(), 768);
}

#[test]
fn conversion_profiles_reads_back_dnxhr_avdh_and_streams_mkv_and_uncapped_settings() {
    let d = Scratch::new("dnxhr-readback-uncapped");
    let src = d.0.join("source.mp4");
    movie(&src);

    // 1. Produce a DNxHR HQ (`AVdh`) MOV and read it back as a conversion input
    //    with automatic scene detection enabled.
    let dnxhr = d.0.join("mezzanine.mov");
    let r1 = d.action(json!({
        "action": "apply",
        "source": src,
        "output": dnxhr,
        "overrides": {"codec": "dnxhr_hq", "container": "mov", "sidecars": false}
    }));
    assert_eq!(r1["frames"], 9);
    let dnx_tracks = mp4::read_tracks(&dnxhr).unwrap();
    assert_eq!(dnx_tracks[0].codec, "AVdh");

    let roundtrip = d.0.join("from_dnxhr.mp4");
    let r2 = d.action(json!({
        "action": "apply",
        "profile": "share",
        "source": dnxhr,
        "output": roundtrip,
        "overrides": {
            "rate_control": "vbr_1pass",
            "target_kbps": 1_500_000,
            "max_kbps": 2_000_000,
            "keyframe_interval": 25_000,
            "sidecars": true,
            "detect_scenes": true,
            "scene_threshold": 40
        }
    }));
    assert_eq!(r2["frames"], 9);
    assert_eq!(r2["scene_detection_applied"], true);
    let manifest: Value = serde_json::from_slice(
        &fs::read(roundtrip.with_extension("ingest.json")).unwrap(),
    )
    .unwrap();
    assert!(
        manifest["markers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["kind"] == "scene" && m["frame"] == 5),
        "DNxHR AVdh readback must decode real scene cut: {manifest}"
    );
    let rt_tracks = mp4::read_tracks(&roundtrip).unwrap();
    assert_eq!(rt_tracks[0].sizes.len(), 9);
    assert_eq!(rt_tracks.len(), 2);

    // 2. High CFR (> 120 fps), > 8 routed channels (10-ch stem), > 1 hr offset, > 100k ppm drift.
    let uncapped_mov = d.0.join("uncapped.mov");
    let r3 = d.action(json!({
        "action": "apply",
        "source": dnxhr,
        "output": uncapped_mov,
        "overrides": {
            "codec": "prores_proxy",
            "container": "mov",
            "cfr": [240, 1],
            "audio_offset_ms": 4_000_000,
            "drift_ppm": 150_000,
            "audio_codec": "pcm",
            "audio_bit_depth": 16,
            "audio_sample_rate": 96_000,
            "sidecars": false,
            "stems": [{
                "name": "TenChannel",
                "track": 1,
                "channels": [1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
                "offset_ms": -4_000_000
            }]
        }
    }));
    assert!(r3["frames"].as_u64().unwrap() >= 60, "{r3}");
    let uncapped_tracks = mp4::read_tracks(&uncapped_mov).unwrap();
    assert_eq!(uncapped_tracks[0].timescale, 240);
    assert_eq!(uncapped_tracks[1].channels, 10);
    assert_eq!(uncapped_tracks[1].sample_rate, 96_000);

    // 3. Stream FFV1 MKV archive back into MP4 without whole-file footage loading.
    let archive = d.0.join("archive.mkv");
    d.action(json!({
        "action": "apply",
        "source": src,
        "output": archive,
        "profile": "archive"
    }));
    let from_mkv = d.0.join("from_mkv.mp4");
    let r4 = d.action(json!({
        "action": "apply",
        "profile": "share",
        "source": archive,
        "output": from_mkv,
        "overrides": {"rate_control": "crf", "quantizer": 20, "cfr": [25000, 1001]}
    }));
    assert!(r4["frames"].as_u64().unwrap() >= 1, "{r4}");
    let mkv_rt_tracks = mp4::read_tracks(&from_mkv).unwrap();
    assert_eq!((mkv_rt_tracks[0].timescale, mkv_rt_tracks[0].sample_delta), (25000, 1001));
}
