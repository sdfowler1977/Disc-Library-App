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
        assert!(
            controls.contains_key(control),
            "missing merged control {control}"
        );
    }
    let declared = document["content_digest"]
        .as_str()
        .expect("widget digest is present")
        .to_owned();
    document.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&document).expect("canonical widget JSON");
    let computed = format!("sha256:{:x}", sha2::Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations widget digest matches its content"
    );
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

fn type_matches(value: &Value, name: &str) -> bool {
    match name {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
        "number" => value.is_number(),
        _ => false,
    }
}

enum PatternAtom {
    Literal(char),
    Any,
    Class(fn(char) -> bool),
    Repeat(Box<PatternAtom>, bool),
    Start,
    End,
}

/// A minimal regular-expression reader covering the literals, escapes,
/// character classes, anchors and repetition the advertised schemas use.
fn pattern_tokens(pattern: &str) -> Vec<PatternAtom> {
    let mut atoms: Vec<PatternAtom> = Vec::new();
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        let atom = match c {
            '\\' => match chars.next() {
                Some('s') => PatternAtom::Class(char::is_whitespace),
                Some('S') => PatternAtom::Class(|c| !char::is_whitespace(c)),
                Some('d') => PatternAtom::Class(|c| c.is_ascii_digit()),
                Some('D') => PatternAtom::Class(|c| !c.is_ascii_digit()),
                Some('w') => PatternAtom::Class(|c| c.is_alphanumeric() || c == '_'),
                Some('W') => PatternAtom::Class(|c| !(c.is_alphanumeric() || c == '_')),
                Some('t') => PatternAtom::Literal('\t'),
                Some('n') => PatternAtom::Literal('\n'),
                Some(other) => PatternAtom::Literal(other),
                None => break,
            },
            '.' => PatternAtom::Any,
            '^' => PatternAtom::Start,
            '$' => PatternAtom::End,
            literal => PatternAtom::Literal(literal),
        };
        match chars.peek().copied() {
            Some('*') => {
                chars.next();
                atoms.push(PatternAtom::Repeat(Box::new(atom), true));
            }
            Some('+') => {
                chars.next();
                atoms.push(PatternAtom::Repeat(Box::new(atom), false));
            }
            _ => atoms.push(atom),
        }
    }
    atoms
}

fn pattern_step(atom: &PatternAtom, text: &[char], at: usize) -> Option<usize> {
    match atom {
        PatternAtom::Literal(want) => (text.get(at) == Some(want)).then_some(at + 1),
        PatternAtom::Any => (at < text.len()).then_some(at + 1),
        PatternAtom::Class(matches) => text
            .get(at)
            .is_some_and(|got| matches(*got))
            .then_some(at + 1),
        PatternAtom::Repeat(_, _) | PatternAtom::Start | PatternAtom::End => None,
    }
}

fn pattern_walk(atoms: &[PatternAtom], text: &[char], ai: usize, ti: usize) -> bool {
    if ai == atoms.len() {
        return true;
    }
    match &atoms[ai] {
        PatternAtom::Start => ti == 0 && pattern_walk(atoms, text, ai + 1, ti),
        PatternAtom::End => ti == text.len() && pattern_walk(atoms, text, ai + 1, ti),
        PatternAtom::Repeat(inner, star) => {
            if pattern_step(inner, text, ti)
                .is_some_and(|next| pattern_repeat(atoms, text, ai, next))
            {
                return true;
            }
            *star && pattern_walk(atoms, text, ai + 1, ti)
        }
        single => pattern_step(single, text, ti)
            .is_some_and(|next| pattern_walk(atoms, text, ai + 1, next)),
    }
}

/// `ti` sits after at least one consumed occurrence of the repeat's inner
/// atom: consume another occurrence or step out of the repeat here.
fn pattern_repeat(atoms: &[PatternAtom], text: &[char], ai: usize, ti: usize) -> bool {
    match &atoms[ai] {
        PatternAtom::Repeat(inner, _) => {
            pattern_step(inner, text, ti).is_some_and(|next| pattern_repeat(atoms, text, ai, next))
                || pattern_walk(atoms, text, ai + 1, ti)
        }
        _ => pattern_walk(atoms, text, ai, ti),
    }
}

fn pattern_matches(pattern: &str, text: &str) -> bool {
    let atoms = pattern_tokens(pattern);
    let chars: Vec<char> = text.chars().collect();
    let anchored = matches!(atoms.first(), Some(PatternAtom::Start));
    (0..=chars.len())
        .any(|start| (!anchored || start == 0) && pattern_walk(&atoms, &chars, 0, start))
}

/// Validates a request against an advertised inputSchema using the JSON
/// Schema subset the catalog publishes: type, enum, const, numeric and
/// string bounds, items, property counts, required, properties,
/// additionalProperties, allOf, anyOf, oneOf and not.
fn validate_schema(schema: &Value, value: &Value) -> bool {
    if let Some(types) = schema.get("type") {
        let names: Vec<&str> = match types {
            Value::Array(items) => items.iter().filter_map(|v| v.as_str()).collect(),
            other => match other.as_str() {
                Some(name) => vec![name],
                None => return false,
            },
        };
        if names.is_empty() || !names.iter().any(|name| type_matches(value, name)) {
            return false;
        }
    }
    if let Some(choices) = schema.get("enum").and_then(|v| v.as_array()) {
        if !choices.contains(value) {
            return false;
        }
    }
    if let Some(constant) = schema.get("const") {
        if constant != value {
            return false;
        }
    }
    if value.is_number() {
        if let Some(minimum) = schema.get("minimum").and_then(|v| v.as_f64()) {
            if value.as_f64().unwrap() < minimum {
                return false;
            }
        }
        if let Some(maximum) = schema.get("maximum").and_then(|v| v.as_f64()) {
            if value.as_f64().unwrap() > maximum {
                return false;
            }
        }
    }
    if let Some(text) = value.as_str() {
        if let Some(minimum) = schema.get("minLength").and_then(|v| v.as_u64()) {
            if (text.chars().count() as u64) < minimum {
                return false;
            }
        }
        if let Some(maximum) = schema.get("maxLength").and_then(|v| v.as_u64()) {
            if (text.chars().count() as u64) > maximum {
                return false;
            }
        }
        if let Some(pattern) = schema.get("pattern").and_then(|v| v.as_str()) {
            if !pattern_matches(pattern, text) {
                return false;
            }
        }
    }
    if let Some(items) = value.as_array() {
        if let Some(minimum) = schema.get("minItems").and_then(|v| v.as_u64()) {
            if (items.len() as u64) < minimum {
                return false;
            }
        }
        if let Some(maximum) = schema.get("maxItems").and_then(|v| v.as_u64()) {
            if (items.len() as u64) > maximum {
                return false;
            }
        }
        if let Some(item_schema) = schema.get("items") {
            if !items.iter().all(|item| validate_schema(item_schema, item)) {
                return false;
            }
        }
    }
    if let Some(map) = value.as_object() {
        if let Some(minimum) = schema.get("minProperties").and_then(|v| v.as_u64()) {
            if (map.len() as u64) < minimum {
                return false;
            }
        }
        if let Some(maximum) = schema.get("maxProperties").and_then(|v| v.as_u64()) {
            if (map.len() as u64) > maximum {
                return false;
            }
        }
        if let Some(required) = schema.get("required").and_then(|v| v.as_array()) {
            for key in required.iter().filter_map(|v| v.as_str()) {
                if !map.contains_key(key) {
                    return false;
                }
            }
        }
        if let Some(properties) = schema.get("properties").and_then(|v| v.as_object()) {
            for (key, child) in map {
                if let Some(subschema) = properties.get(key.as_str()) {
                    if !validate_schema(subschema, child) {
                        return false;
                    }
                }
            }
        }
        if schema.get("additionalProperties").and_then(|v| v.as_bool()) == Some(false) {
            match schema.get("properties").and_then(|v| v.as_object()) {
                Some(properties) => {
                    if map.keys().any(|key| !properties.contains_key(key.as_str())) {
                        return false;
                    }
                }
                None => {
                    if !map.is_empty() {
                        return false;
                    }
                }
            }
        }
    }
    if let Some(children) = schema.get("allOf").and_then(|v| v.as_array()) {
        if !children.iter().all(|child| validate_schema(child, value)) {
            return false;
        }
    }
    if let Some(children) = schema.get("anyOf").and_then(|v| v.as_array()) {
        if !children.iter().any(|child| validate_schema(child, value)) {
            return false;
        }
    }
    if let Some(children) = schema.get("oneOf").and_then(|v| v.as_array()) {
        if children
            .iter()
            .filter(|child| validate_schema(child, value))
            .count()
            != 1
        {
            return false;
        }
    }
    if let Some(child) = schema.get("not") {
        if validate_schema(child, value) {
            return false;
        }
    }
    true
}

#[test]
fn served_schema_describes_every_supported_form_without_an_outer_root() {
    let lib = Library::new("schema-contract");
    let paths = fixtures::audio(&lib.root);
    rpc::enable_mcp_settings(&lib.data);
    let (_server, port, key) = rpc::start_serve(&lib.data);
    let tools = rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == NAME)
        .expect("the operation tool is advertised");
    let schema = tool["inputSchema"].clone();

    // The advertised contract must describe the envelope the RPC accepts.
    let envelope = schema["properties"]["input"]["type"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    for expected in ["object", "string"] {
        assert!(
            envelope.iter().any(|kind| kind == expected),
            "the envelope declaration must offer {expected}: {schema}"
        );
    }

    // No required keyword anywhere in the advertised schema may demand the
    // outer root: the RPC accepts {"input":{...}} requests that carry no
    // top-level root, so a required outer root contradicts that envelope.
    fn required_root_hides(value: &Value) -> bool {
        match value {
            Value::Object(map) => map.iter().any(|(key, child)| {
                (key == "required"
                    && child
                        .as_array()
                        .is_some_and(|list| list.iter().any(|item| item == "root")))
                    || required_root_hides(child)
            }),
            Value::Array(items) => items.iter().any(required_root_hides),
            _ => false,
        }
    }
    assert!(
        !required_root_hides(&schema),
        "an outer root is required somewhere in the advertised schema: {schema}"
    );

    // Every form the RPC normalizer supports validates against the
    // advertised schema, and the forms the contract refuses also fail it.
    let encoded = json!({"root":lib.root.to_str().unwrap(),"action":"scan"}).to_string();
    for request in [
        json!({"input":{"root":lib.root,"action":"scan","workers":2}}),
        json!({"input":encoded}),
        json!({"root":lib.root}),
        json!({"root":lib.root,"action":"group","members":[paths[0],paths[2]]}),
        json!({"input":{"root":lib.root}}),
        json!({"input":{"action":"scan"}}),
    ] {
        assert!(
            validate_schema(&schema, &request),
            "the advertised schema must describe {request}"
        );
    }
    for request in [
        json!({"input":{"root":lib.root,"samples":0}}),
        json!({"root":lib.root,"action":"teleport"}),
        json!({"root":lib.root,"input":{"root":lib.root}}),
        json!({"nope":true}),
        json!({"input":5}),
        json!({"input":{"root":lib.root,"members":[]}}),
    ] {
        assert!(
            !validate_schema(&schema, &request),
            "the advertised schema must refuse {request}"
        );
    }

    // The handler agreement: the envelope and the direct form both run, and
    // a schema-valid request without a root still receives the scoped
    // handler refusal without touching the catalog.
    let scan = rpc::tool_call(
        port,
        &key,
        NAME,
        json!({"input":{"root":lib.root,"action":"scan","workers":2}}),
    );
    assert_eq!(scan["group_count"], 1, "{scan}");
    let listing = rpc::tool_call(port, &key, NAME, json!({"root":lib.root,"action":"list"}));
    assert!(listing["groups"].is_array(), "{listing}");
    let state = lib.state();
    let scoped = rpc::rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name":NAME,"arguments":{"input":{"action":"scan"}}}),
    );
    assert!(
        scoped.get("error").is_some() || scoped["result"]["isError"] == true,
        "{scoped}"
    );
    assert_eq!(state, lib.state());
}
