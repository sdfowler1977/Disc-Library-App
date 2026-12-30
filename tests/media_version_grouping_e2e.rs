#[path = "support/version_media.rs"]
mod fixtures;
#[path = "support/movie_rpc.rs"]
mod rpc;

use disc_library::media_pipeline::{
    aac::AacEncoder,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RealH264Encoder},
    mp4::{AudioTrackSpec, Mp4Writer, SubtitleTrackSpec},
    types::{MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const NAME: &str = "media_version_grouping";
const CLI: &str = "--media-version-grouping";

#[test]
fn feature_documentation_has_no_external_product_links() {
    let documentation = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/media-version-grouping.md"),
    )
    .expect("feature documentation is available");
    assert!(documentation.contains("## Method notes"));
    assert!(!documentation.contains("http://"));
    assert!(!documentation.contains("https://"));
}

#[test]
fn operations_widget_keeps_merged_controls_and_canonical_digest() {
    use sha2::Digest;

    let raw = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("design/widgets/widget.disc-library.operations.dzv3"),
    )
    .expect("operations widget is available");
    let mut document: Value = serde_json::from_str(&raw).expect("operations widget parses");
    let controls = document["controls"].as_object().expect("controls object");
    for control in [
        "media_version_grouping",
        "combing_detection",
        "audio_tremolo",
        "audio_phaser",
        "universal_auto_capture",
    ] {
        assert!(controls.contains_key(control), "missing merged control {control}");
    }
    let declared = document["content_digest"]
        .as_str()
        .expect("widget digest is present")
        .to_owned();
    document.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&document).expect("canonical widget JSON");
    let computed = format!("sha256:{:x}", sha2::Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared, computed, "operations widget digest matches its content");
}

struct Library {
    data: PathBuf,
    root: PathBuf,
}
impl Library {
    fn new(test: &str) -> Self {
        let data =
            std::env::temp_dir().join(format!("library-versions-{test}-{}", std::process::id()));
        let root = data.join("media");
        fs::create_dir(&data).unwrap();
        fs::create_dir(&root).unwrap();
        Self { data, root }
    }
    fn state(&self) -> Vec<u8> {
        fs::read(self.data.join("library-catalog/media-versions.json")).unwrap()
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.data);
        cmd
    }
    fn action(&self, action: &str, mut request: Value) -> Value {
        request["root"] = json!(self.root);
        let out = self
            .command()
            .args([CLI, action, &request.to_string()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{request}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn refusal(&self, request: Value) {
        let out = self
            .command()
            .args([CLI, &request.to_string()])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "{request}: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        assert!(!out.stderr.is_empty());
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.data);
    }
}

#[test]
fn audio_scan_manual_groups_preferences_and_non_destructive_rescan() {
    let library = Library::new("choices");
    let paths = fixtures::audio(&library.root);
    let original = paths.each_ref().map(|file| fs::read(file).unwrap());
    let report = library.action("scan", json!({}));
    assert_eq!(report["total"], 3, "{report}");
    assert_eq!(report["group_count"], 1, "{report}");
    assert!(!report.to_string().contains(r"\\?\"), "{report}");
    assert_eq!(report["singles"][0]["path"], json!(paths[2]));
    assert_eq!(report["singles"][0]["title"], "Sweep");
    assert_eq!(report["singles"][0]["artist"], "Ensemble");
    let group = &report["groups"][0];
    assert_eq!(group["origin"], "automatic");
    assert_eq!(group["best"], json!(paths[1]));
    assert_eq!(group["members"][0]["artist"], "Ensemble");
    assert_eq!(group["members"][0]["audio_tracks"][0]["bit_depth"], 24);
    let comparison = &group["members"][1]["comparison"];
    assert_eq!(comparison["metadata"], true);
    assert!(comparison["audio_percent"].as_f64().unwrap() > 97.);
    if std::thread::available_parallelism().unwrap().get() > 1 {
        assert!(report["workers_used"].as_u64().unwrap() > 1);
    }
    let sequential = library.action("scan", json!({"workers":1}));
    assert_eq!(sequential["workers_used"], 1);
    assert_eq!(sequential["groups"], report["groups"]);
    let prefer = library.action("prefer", json!({"members":["Sweep.wav"]}));
    assert_eq!(prefer["groups"][0]["preferred"], json!(paths[0]));
    assert_eq!(prefer["groups"][0]["best"], json!(paths[1]));
    assert_eq!(
        library.action("scan", json!({"workers":2}))["groups"],
        prefer["groups"]
    );
    let detached = library.action("ungroup", json!({"members":[paths[0]]}));
    assert_eq!(detached["group_count"], 0);
    assert_eq!(library.action("scan", json!({}))["group_count"], 0);
    let manual = library.action("group", json!({"members":[paths[0],paths[2]]}));
    assert_eq!(manual["groups"][0]["origin"], "manual");
    assert_eq!(manual["groups"][0]["members"].as_array().unwrap().len(), 2);
    assert_eq!(manual["singles"][0]["path"], json!(paths[1]));
    assert_eq!(
        manual["groups"],
        library.action("list", json!({}))["groups"]
    );
    assert_eq!(
        manual["groups"],
        library.action("scan", json!({}))["groups"]
    );
    let reset = library.action("restore", json!({"members":paths}));
    assert_eq!(reset["groups"], report["groups"]);
    assert_eq!(paths.each_ref().map(|p| fs::read(p).unwrap()), original);
    assert_eq!(fs::read_dir(&library.root).unwrap().count(), 3);
}

fn luma(w: usize, h: usize, frame: usize) -> Vec<u8> {
    (0..w * h)
        .map(|i| {
            let col = i % w * 8 / w;
            let row = i / w * 8 / h;
            if (col + frame) % 8 < 3 {
                200
            } else {
                (40 + row * 12) as u8
            }
        })
        .collect()
}

fn movie(root: &Path) -> [PathBuf; 2] {
    let raw = root.join("Source.y4m");
    let coded = root.join("New name.mp4");
    let mut bytes = b"YUV4MPEG2 W32 H24 F8:1 Ip A1:1 C420jpeg\n".to_vec();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(64, 48, 8, 800);
    config.use_cabac = false;
    config.keyframe_interval = 1;
    config.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(config);
    let mut writer = Mp4Writer::create(
        &coded,
        64,
        48,
        8,
        &MediaTags {
            title: "Motion".into(),
            ..Default::default()
        },
        &[],
    )
    .unwrap();
    writer.set_video_config(encoder.avcc_record());
    for frame in 0..8 {
        bytes.extend_from_slice(b"FRAME\n");
        bytes.extend(luma(32, 24, frame));
        bytes.extend([128; 32 * 24 / 2]);
        let y = luma(64, 48, frame);
        let uv = [128; 64 * 48 / 4];
        let (picture, _) =
            encoder.encode_yuv420p(&topology, &y, &uv, &uv, frame as u64 * 125000, true);
        writer
            .write_video_sample(&picture.avcc_sample, picture.keyframe)
            .unwrap();
    }
    let aac = AacEncoder::new(48000, 2, 128);
    let audio = writer.add_audio(AudioTrackSpec::aac(
        "Mix",
        *b"eng",
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));
    let pcm = (0..48 * 1024)
        .flat_map(|i| {
            let sample = (6000. * (std::f32::consts::TAU * 500. * i as f32 / 48000.).sin()) as i16;
            [sample, sample]
        })
        .collect::<Vec<_>>();
    for packet in aac.encode_pcm(&pcm, 0) {
        writer.write_audio_sample(audio, &packet.data).unwrap();
    }
    let subtitles = writer.add_text_subtitle(SubtitleTrackSpec {
        name: "Captions".into(),
        language_iso639_2: *b"spa",
        width: 64,
        height: 48,
        palette_yuv: [0; 64],
        enabled: true,
    });
    writer
        .write_subtitle_sample(subtitles, 0, 1000, b"\x00\x05Hello")
        .unwrap();
    writer.finish().unwrap();
    fs::write(&raw, bytes).unwrap();
    for path in [&raw, &coded] {
        let frame = disc_library::preview_media_io::read_source_frame(path, &Default::default(), 0)
            .unwrap();
        assert_eq!(frame.media.frame_count, 8);
    }
    [raw, coded]
}

#[test]
fn video_resolution_codec_and_language_differences_are_measured() {
    let library = Library::new("pictures");
    let paths = movie(&library.root);
    let before = paths.each_ref().map(|p| fs::read(p).unwrap());
    let report = library.action("scan", json!({"samples":8,"workers":2}));
    assert_eq!(report["workers_used"], 2, "{report}");
    assert_eq!(report["group_count"], 1, "{report}");
    let group = &report["groups"][0];
    assert_eq!(group["preferred"], json!(paths[1]));
    assert_eq!(group["members"][0]["video"]["width"], 64);
    assert_eq!(group["members"][1]["video"]["width"], 32);
    assert_ne!(
        group["members"][0]["video"]["codec"],
        group["members"][1]["video"]["codec"]
    );
    assert_eq!(group["members"][0]["title"], "Motion");
    assert_eq!(group["members"][0]["audio_tracks"][0]["language"], "eng");
    assert_eq!(group["members"][0]["audio_samples"], 8, "{report}");
    assert_eq!(group["members"][0]["subtitle_tracks"][0]["language"], "spa");
    assert!(
        group["members"][1]["comparison"]["visual_percent"]
            .as_f64()
            .unwrap()
            > 90.
    );
    assert_eq!(group["members"][1]["comparison"]["metadata"], false);
    for field in ["video", "audio_tracks", "subtitle_tracks", "container"] {
        assert!(group["differences"]
            .as_array()
            .unwrap()
            .contains(&json!(field)));
    }
    assert_eq!(before, paths.each_ref().map(|p| fs::read(p).unwrap()));
}

#[test]
fn tagless_compressed_audio_recursion_and_worker_settings() {
    use disc_library::audio_track_splitter::{
        audio_codecs::{mpeg_audio, PcmTrack},
        stream,
    };
    let lib = Library::new("compressed");
    let copies = lib.root.join("Portable");
    fs::create_dir(&copies).unwrap();
    let pcm = (0..48000)
        .map(|i| 0.6 * (std::f32::consts::TAU * 440. * i as f32 / 48000.).sin())
        .collect();
    let track = PcmTrack::new(48000, 1, pcm);
    let master = lib.root.join("Tone.wav");
    let compressed = copies.join("Portable.mp3");
    let mp3 = mpeg_audio::encode_mp3(&track, 192).unwrap();
    assert_eq!(mp3[0], 0xff);
    fs::write(&compressed, mp3).unwrap();
    fs::write(&master, stream::write_wav(&track).unwrap()).unwrap();
    fs::write(copies.join("Broken.wav"), b"truncated").unwrap();
    for setting in [
        "memory_budget.mode=yolo",
        r#"media_version_grouping={"recursive":false,"samples":9,"workers":1}"#,
    ] {
        let out = lib
            .command()
            .args(["--settings-set", setting])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let top = lib.action("scan", json!({}));
    assert_eq!(top["total"], 1);
    assert_eq!(top["singles"][0]["audio_samples"], 9);
    let all = lib.action("scan", json!({"recursive":true, "workers":0}));
    assert_eq!(all["group_count"], 1, "{all}");
    assert_eq!(all["groups"][0]["best"], json!(master));
    assert_eq!(all["groups"][0]["members"][1]["path"], json!(compressed));
    assert_eq!(all["warnings"].as_array().unwrap().len(), 1);
    assert_eq!(
        all["workers_used"],
        std::thread::available_parallelism().unwrap().get().min(3)
    );
    let explicit = lib.action("scan", json!({"recursive":true, "workers":3}));
    assert_eq!(explicit["workers_used"], 3);
    assert_eq!(explicit["groups"], all["groups"]);
    let nested = lib.action("scan", json!({"recursive":true}));
    assert_eq!(nested["workers_used"], 1);
    assert_eq!(nested["groups"], all["groups"]);
}

#[test]
fn explicit_workers_can_exceed_the_cpu_count_and_yolo_uses_all_cores() {
    use disc_library::audio_track_splitter::{audio_codecs::PcmTrack, stream};
    let lib = Library::new("workers");
    let cores = std::thread::available_parallelism().unwrap().get();
    let requested = cores + 1;
    let track = PcmTrack::new(8000, 1, [0.25, 0.5, -0.25, -0.5].repeat(256));
    let wav = stream::write_wav(&track).unwrap();
    for i in 0..requested {
        fs::write(lib.root.join(format!("Recording {i}.wav")), &wav).unwrap();
    }
    let ordinary = lib.action("scan", json!({"workers":requested,"samples":1}));
    assert_eq!(ordinary["total"], requested);
    assert_eq!(ordinary["workers_used"], requested);
    let out = lib
        .command()
        .args(["--settings-set", "memory_budget.mode=yolo"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let automatic = lib.action("scan", json!({"samples":1}));
    assert_eq!(automatic["workers_used"], cores);
    assert_eq!(ordinary["groups"], automatic["groups"]);
    let explicit = lib.action("scan", json!({"workers":requested,"samples":1}));
    assert_eq!(explicit["workers_used"], requested);
    assert_eq!(explicit["groups"], automatic["groups"]);
}

#[test]
fn invalid_members_and_invalid_media_leave_the_catalog_intact() {
    let lib = Library::new("failures");
    let paths = fixtures::audio(&lib.root);
    let good = lib.action("scan", json!({}));
    let state = lib.state();
    for request in [
        json!({"root":lib.root,"action":"group","members":[paths[0],"missing.wav"]}),
        json!({"root":lib.root,"action":"group","members":[paths[0],"Sweep.wav"]}),
        json!({"root":lib.root,"action":"group","members":[paths[0],"../library-catalog/media-versions.json"]}),
        json!({"root":lib.root,"action":"list","samples":0}),
        json!({"root":lib.root,"action":"scan","similarity_percent":101}),
        json!({"root":lib.root,"action":"ungroup","members":[]}),
        json!({"root":lib.root,"action":"delete","members":[paths[0]]}),
        json!({"root":lib.root,"action":"scan","overwrite":true}),
    ] {
        lib.refusal(request);
        assert_eq!(state, lib.state());
    }
    let bad = lib.data.join("invalid");
    fs::create_dir(&bad).unwrap();
    fs::write(bad.join("broken.wav"), b"this is not a sound file").unwrap();
    lib.refusal(json!({"root":bad}));
    assert_eq!(state, lib.state());
    // Even a same-size replacement must not inherit stale measurements.
    let len = fs::metadata(&paths[0]).unwrap().len() as usize;
    fs::write(&paths[0], vec![0; len]).unwrap();
    fs::File::options()
        .write(true)
        .open(&paths[0])
        .unwrap()
        .set_modified(std::time::UNIX_EPOCH)
        .unwrap();
    lib.refusal(json!({"root":lib.root,"action":"prefer","members":[paths[0]]}));
    assert_eq!(state, lib.state());
    assert_eq!(lib.action("list", json!({}))["groups"], good["groups"]);
}

#[test]
fn served_rpc_schema_defaults_manual_edits_and_failure_isolation() {
    let lib = Library::new("served");
    let paths = fixtures::audio(&lib.root);
    rpc::enable_mcp_settings(&lib.data);
    let (_server, port, key) = rpc::start_serve(&lib.data);
    let tools = rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == NAME)
        .unwrap();
    assert_eq!(
        tool["inputSchema"]["properties"]["members"]["items"]["type"],
        "string"
    );
    let call = |name: &str, input: Value| rpc::tool_call(port, &key, name, input);
    call(
        "settings_set",
        json!({"key":NAME,"value":json!({"workers":1,"samples":7,"recursive":false}).to_string()}),
    );
    let scan = call(
        NAME,
        json!({"input":{"root":lib.root,"action":"scan","workers":2}}),
    );
    assert_eq!(scan["group_count"], 1, "{scan}");
    assert_eq!(scan["workers_used"], 2);
    assert_eq!(scan["settings"]["samples"], 7);
    let manual = call(
        NAME,
        json!({"root":lib.root,"action":"group","members":[paths[0],paths[2]]}),
    );
    assert_eq!(manual["groups"][0]["origin"], "manual");
    let state = lib.state();
    for input in [
        json!({"root":lib.root.join("missing")}),
        json!({"action":"prefer","root":lib.root,"members":["missing"]}),
        json!({"root":lib.root,"samples":0}),
    ] {
        let response = rpc::rpc_reply(
            port,
            &key,
            "tools/call",
            json!({"name":NAME,"arguments":input}),
        );
        assert!(
            response.get("error").is_some() || response["result"]["isError"] == true,
            "{response}"
        );
        assert_eq!(state, lib.state());
    }
    let status = call("memory_budget", json!({"action":"status"}));
    assert!(status.is_object(), "{status}");
    let again = call(NAME, json!({"root":lib.root}));
    assert_eq!(again["workers_used"], 1);
    assert_eq!(again["groups"], manual["groups"]);
    let separated = call(
        NAME,
        json!({"root":lib.root,"action":"ungroup","members":[paths[0]]}),
    );
    assert_eq!(separated["group_count"], 0);
    assert_eq!(
        lib.action("list", json!({}))["singles"],
        separated["singles"]
    );
}
