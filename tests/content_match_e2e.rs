#[path = "../src/media_pipeline/types.rs"] mod types;
#[path = "../src/overrides.rs"] pub mod overrides;
#[path = "../src/media_pipeline/metadata.rs"] mod metadata;
#[path = "../src/media_pipeline/compute.rs"] mod compute;
#[path = "../src/media_pipeline/h264_cabac.rs"] mod h264_cabac;
#[path = "../src/media_pipeline/h264_deblock.rs"] mod h264_deblock;
#[path = "../src/media_pipeline/h264.rs"] mod h264;
#[path = "../src/media_pipeline/mp4.rs"] mod mp4;
#[path = "../src/media_pipeline/ac3.rs"] mod ac3;
mod media_pipeline {
    pub(crate) use crate::{compute, h264, types};
}

use std::{fs, io::{BufRead, BufReader, Read, Write}, net::{TcpListener, TcpStream}, path::{Path, PathBuf}, process::{Command, Stdio}};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use ac3::{generate_ac3_stream, split_syncframes, Ac3Role};
use compute::ComputeTopology;
use h264::RealH264Encoder;
use mp4::{AudioTrackSpec, Mp4Writer};
use types::{MediaTags, MemoryPolicy};

const SCENE_FORMAT: &str = "content-match.scene-dct";
const AUDIO_FORMAT: &str = "content-match.spectral-peaks";

fn scratch(tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp")
        .join(format!("content-match-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn fixture(dir: &Path, name: &str, pattern: u32) -> PathBuf {
    let path = dir.join(name);
    let mut writer = Mp4Writer::create(&path, 64, 32, 25, &MediaTags::default(), &[]).unwrap();
    let mut encoder = RealH264Encoder::new(64, 32, 25, 1000);
    writer.set_video_config(encoder.avcc_record());
    let track = writer.add_audio(AudioTrackSpec::ac3("Sound", *b"eng", 48_000, 2));
    writer.set_audio_frame_samples(track, 1536);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let (u, v) = (vec![128u8; 32 * 16], vec![128u8; 32 * 16]);
    let packets = split_syncframes(&generate_ac3_stream(6, Ac3Role::Main)).frames;
    for index in 0..8.max(packets.len()) {
        if index < 8 {
            let mut y = vec![0u8; 64 * 32];
            let shift = (index as u32) % 4;
            for row in 0..32u32 {
                for col in 0..64u32 {
                    y[(row * 64 + col) as usize] = if pattern == 0 {
                        if ((col + shift * 2) / 8 + row / 8) % 2 == 0 { 220 } else { 28 }
                    } else if col < 20 + shift * 3 {
                        205
                    } else if row > 20 {
                        35
                    } else {
                        92
                    };
                }
            }
            let (video, _) = encoder.encode_yuv420p(
                &topology,
                &y,
                &u,
                &v,
                index as u64 * 40_000,
                index == 0,
            );
            writer.write_video_sample(&video.avcc_sample, video.keyframe).unwrap();
        }
        if index < packets.len() {
            writer.write_audio_sample(track, &packets[index]).unwrap();
        }
    }
    writer.finish().unwrap();
    path
}

fn run_cli(data: &Path, args: &[String]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", data)
        .args(args)
        .output()
        .unwrap()
}

fn cli_json(data: &Path, args: &[String]) -> Value {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "CLI did not print JSON ({error}): {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn cli_error(data: &Path, args: &[String]) -> String {
    let output = run_cli(data, args);
    assert!(
        !output.status.success(),
        "CLI unexpectedly succeeded: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn operation_args(action: &str, mut payload: Value) -> Vec<String> {
    payload.as_object_mut().unwrap().remove("action");
    vec!["--content-match".to_owned(), action.to_owned(), payload.to_string()]
}

struct Serve(std::process::Child);
impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct ServeClient {
    _server: Serve,
    data: PathBuf,
    port: u16,
    key: String,
}

impl ServeClient {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).unwrap();
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut address = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut address)
            .unwrap();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server printed {address:?}"
        );
        let key = fs::read_to_string(data.join("harness-v2.key")).unwrap();
        Self { _server: Serve(child), data: data.to_path_buf(), port, key }
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":7,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the reply has headers");
        let reply: Value = serde_json::from_slice(&response[split + 4..]).unwrap();
        assert_eq!(reply["id"], 7, "{reply}");
        assert!(reply.get("error").is_none(), "{reply}");
        reply["result"].clone()
    }

    fn tool(&mut self, name: &str, arguments: Value) -> Value {
        let result = self.request(
            "tools/call",
            json!({"name": name, "arguments": arguments}),
        );
        assert!(
            result["isError"] != true,
            "RPC tool failed: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    fn tool_error(&mut self, name: &str, arguments: Value) -> String {
        let result = self.request(
            "tools/call",
            json!({"name": name, "arguments": arguments}),
        );
        assert_eq!(result["isError"], true, "{result}");
        result["content"][0]["text"].as_str().unwrap_or_default().to_owned()
    }

    fn data(&self) -> &Path {
        &self.data
    }
}

#[test]
fn content_match_cli_and_rpc_share_the_real_operation() {
    let dir = scratch("e2e");
    let a = fixture(&dir, "episode-a.mp4", 0);
    let a_copy = fixture(&dir, "episode-a-copy.mp4", 0);
    let b = fixture(&dir, "episode-b.mp4", 1);
    let record_a = dir.join("record-a.json");
    let record_restored = dir.join("record-restored.json");

    // Fingerprint through the one-argument JSON CLI form.
    let one_argument = json!({
        "action": "fingerprint",
        "source": a,
        "record_id": "episode-a",
        "output": record_a,
    });
    let fingerprint = cli_json(
        &dir,
        &["--content-match".to_owned(), one_argument.to_string()],
    );
    assert_eq!(fingerprint["action"], "fingerprint");
    assert_eq!(fingerprint["record_id"], "episode-a");
    assert_eq!(fingerprint["scene_format"], SCENE_FORMAT);
    assert_eq!(fingerprint["audio_format"], AUDIO_FORMAT);
    assert!(fingerprint["scene_hash_count"].as_u64().unwrap() > 0);
    assert!(fingerprint["audio_frame_count"].as_u64().unwrap() > 0);
    assert!(fingerprint["opening_scene_hash"].is_u64() || fingerprint["opening_scene_hash"].is_i64());
    assert_eq!(fingerprint["settings"]["visual_threshold"], 60);

    // The stored record carries its format markers and none of R16's forbidden
    // host, user, path or clock metadata.
    let stored_text = fs::read_to_string(&record_a).unwrap();
    let stored: Value = serde_json::from_str(&stored_text).unwrap();
    assert_eq!(stored["record_id"], "episode-a");
    assert_eq!(stored["scene_format"], SCENE_FORMAT);
    assert_eq!(stored["audio_format"], AUDIO_FORMAT);
    let mut keys: Vec<&str> = stored.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        vec![
            "audio_format",
            "audio_frame_hop",
            "audio_frames",
            "audio_sample_rate",
            "chapter_hints",
            "frame_count",
            "record_id",
            "scene_format",
            "scene_hashes",
        ]
    );
    assert!(!stored_text.contains(dir.to_string_lossy().as_ref()));
    assert!(!stored_text.contains("episode-a.mp4"));
    for forbidden in ["path", "source", "user", "host", "created", "modified", "timestamp", "clock"] {
        assert!(!keys.iter().any(|key| key.contains(forbidden)), "R16 key {forbidden} leaked: {keys:?}");
    }

    // Compare media against the stored record: the round trip keeps identity.
    let compare_record = cli_json(
        &dir,
        &operation_args("compare", json!({"source": record_a, "other": a_copy})),
    );
    assert_eq!(compare_record["action"], "compare");
    assert_eq!(compare_record["same_recording"], true, "{compare_record}");
    let visual = compare_record["visual_similarity"].as_f64().unwrap();
    let audio = compare_record["audio_similarity"].as_f64().unwrap();
    let opening = compare_record["opening_audio_similarity"].as_f64().unwrap();
    assert!(visual > 0.99, "{compare_record}");
    assert!(audio > 0.99, "{compare_record}");
    assert!(opening > 0.99, "{compare_record}");
    assert!(compare_record["chapter_hint_similarity"].is_number());
    assert_eq!(compare_record["source"]["kind"], "stored_record");
    assert_eq!(compare_record["other"]["kind"], "media");
    assert_eq!(
        compare_record["source"]["opening_scene_hash"],
        fingerprint["opening_scene_hash"]
    );

    // Two different recordings are not the same recording.
    let compare_different = cli_json(
        &dir,
        &operation_args("compare", json!({"source": a, "other": b})),
    );
    assert_eq!(compare_different["same_recording"], false, "{compare_different}");
    for field in [
        "visual_similarity",
        "audio_similarity",
        "opening_audio_similarity",
        "chapter_hint_similarity",
        "same_recording",
    ] {
        assert!(compare_different.get(field).is_some(), "missing {field}");
    }

    // Grouping is list-only and never deletes or rewrites its inputs.
    let sizes: Vec<u64> = [&a, &a_copy, &b].iter().map(|path| fs::metadata(path).unwrap().len()).collect();
    let group_copies = cli_json(
        &dir,
        &operation_args("group_copies", json!({"sources": [a, a_copy, b]})),
    );
    assert_eq!(group_copies["action"], "group_copies");
    assert_eq!(group_copies["source_count"], 3);
    assert_eq!(group_copies["group_count"], 1, "{group_copies}");
    assert_eq!(group_copies["groups"][0]["members"], json!([0, 1]));
    assert_eq!(group_copies["groups"][0]["copies"], 2);
    assert_eq!(group_copies["singles"], json!([2]));
    assert_eq!(group_copies["sources"].as_array().unwrap().len(), 3);

    let series_output = dir.join("series.json");
    let group_series = cli_json(
        &dir,
        &operation_args(
            "group_series",
            json!({"sources": [a, a_copy, b], "output": series_output}),
        ),
    );
    assert_eq!(group_series["action"], "group_series");
    assert_eq!(group_series["group_count"], 1, "{group_series}");
    assert_eq!(group_series["groups"][0]["members"], json!([0, 1, 2]));
    assert_eq!(group_series["output"], series_output.to_string_lossy().as_ref());
    let written: Value = serde_json::from_str(&fs::read_to_string(&series_output).unwrap()).unwrap();
    assert_eq!(written["action"], "group_series");
    let sizes_after: Vec<u64> = [&a, &a_copy, &b].iter().map(|path| fs::metadata(path).unwrap().len()).collect();
    assert_eq!(sizes, sizes_after, "grouping modified its inputs");

    // A fingerprint can also be read back from a stored record into a new record.
    let regrouped = cli_json(
        &dir,
        &operation_args(
            "fingerprint",
            json!({"source": a_copy, "record_id": "restored-copy", "output": record_restored}),
        ),
    );
    assert_eq!(regrouped["record_id"], "restored-copy");
    let stored_copy: Value = serde_json::from_str(&fs::read_to_string(&record_restored).unwrap()).unwrap();
    assert_eq!(stored_copy["scene_hashes"], stored["scene_hashes"]);
    assert_eq!(stored_copy["audio_frames"], stored["audio_frames"]);

    // Corrupt, missing and unsupported inputs are refused honestly (R5).
    let corrupt_text = stored_text.replace(SCENE_FORMAT, "content-match.scene-unknown");
    let corrupt_record = dir.join("corrupt-record.json");
    fs::write(&corrupt_record, corrupt_text).unwrap();
    let error = cli_error(
        &dir,
        &operation_args("compare", json!({"source": a, "other": corrupt_record})),
    );
    assert!(error.contains("Unknown scene format marker"), "{error}");

    let corrupt_audio_text = stored_text.replace(AUDIO_FORMAT, "content-match.audio-unknown");
    let corrupt_audio_record = dir.join("corrupt-audio-record.json");
    fs::write(&corrupt_audio_record, corrupt_audio_text).unwrap();
    let error = cli_error(
        &dir,
        &operation_args("compare", json!({"source": a, "other": corrupt_audio_record})),
    );
    assert!(error.contains("Unknown audio format marker"), "{error}");

    let corrupt_media = dir.join("corrupt.mp4");
    fs::write(&corrupt_media, b"not a media stream at all").unwrap();
    let error = cli_error(
        &dir,
        &operation_args("fingerprint", json!({"source": corrupt_media})),
    );
    assert!(!error.trim().is_empty());

    let empty = dir.join("empty.mp4");
    fs::write(&empty, b"").unwrap();
    let error = cli_error(&dir, &operation_args("fingerprint", json!({"source": empty})));
    assert!(error.contains("empty"), "{error}");

    let missing = dir.join("missing.mp4");
    let error = cli_error(&dir, &operation_args("fingerprint", json!({"source": missing})));
    assert!(!error.trim().is_empty());

    let error = cli_error(
        &dir,
        &operation_args("fingerprint", json!({"source": a, "output": dir.join("out.mp4")})),
    );
    assert!(error.contains(".json"), "{error}");

    let error = cli_error(
        &dir,
        &operation_args("fingerprint", json!({"source": record_a})),
    );
    assert!(error.contains("stored record"), "{error}");

    let error = cli_error(&dir, &operation_args("explode", json!({"source": a})));
    assert!(error.contains("unknown action"), "{error}");

    let error = cli_error(
        &dir,
        &operation_args("compare", json!({"source": a, "other": a_copy, "visual_threshold": 101})),
    );
    assert!(!error.trim().is_empty());

    let error = cli_error(
        &dir,
        &operation_args("compare", json!({"source": a, "other": a_copy, "no_such_setting": 7})),
    );
    assert!(error.contains("unknown field"), "{error}");

    // The same real operation is reachable over the --serve RPC surface.
    let rpc_data = dir.join("rpc-home");
    let mut client = ServeClient::start(&rpc_data);
    let tools = client.request("tools/list", json!({}));
    assert!(
        tools["tools"].as_array().unwrap().iter().any(|tool| tool["name"] == "content_match"),
        "content_match missing from tools/list"
    );

    let rpc_record = dir.join("rpc-record.json");
    let rpc_fingerprint = client.tool(
        "content_match",
        json!({"action": "fingerprint", "source": a, "record_id": "rpc-a", "output": rpc_record}),
    );
    assert_eq!(rpc_fingerprint["scene_format"], SCENE_FORMAT);
    assert_eq!(rpc_fingerprint["record_id"], "rpc-a");
    assert!(rpc_record.is_file());

    let rpc_compare = client.tool(
        "content_match",
        json!({"action": "compare", "source": rpc_record, "other": a_copy}),
    );
    assert_eq!(rpc_compare["same_recording"], true, "{rpc_compare}");
    assert_eq!(rpc_compare["settings"]["audio_threshold"], 85);

    let rpc_groups = client.tool(
        "content_match",
        json!({"action": "group_copies", "sources": [a, a_copy, b]}),
    );
    assert_eq!(rpc_groups["group_count"], 1, "{rpc_groups}");
    assert_eq!(rpc_groups["groups"][0]["members"], json!([0, 1]));

    let rpc_series = client.tool(
        "content_match",
        json!({"action": "group_series", "sources": [a, a_copy, b]}),
    );
    assert_eq!(rpc_series["group_count"], 1, "{rpc_series}");

    let error = client.tool_error(
        "content_match",
        json!({"action": "compare", "source": a, "other": corrupt_record}),
    );
    assert!(error.contains("Unknown scene format marker"), "{error}");
    let error = client.tool_error(
        "content_match",
        json!({"action": "fingerprint", "source": corrupt_media}),
    );
    assert!(!error.trim().is_empty());
    let error = client.tool_error(
        "content_match",
        json!({"action": "fingerprint", "source": a, "output": dir.join("bad.mp4")}),
    );
    assert!(error.contains(".json"), "{error}");

    // Saved settings reach live execution; explicit request fields outrank them.
    let set = cli_json(
        client.data(),
        &["--settings-set".to_owned(), "content_match.visual_threshold=72".to_owned()],
    );
    assert_eq!(set["key"], "content_match.visual_threshold");
    assert_eq!(set["value"], 72);
    let with_saved = client.tool(
        "content_match",
        json!({"action": "compare", "source": rpc_record, "other": a_copy}),
    );
    assert_eq!(with_saved["settings"]["visual_threshold"], 72, "{with_saved}");
    let with_override = client.tool(
        "content_match",
        json!({"action": "compare", "source": rpc_record, "other": a_copy, "visual_threshold": 65}),
    );
    assert_eq!(with_override["settings"]["visual_threshold"], 65, "{with_override}");
}

fn canonical_digest(value: &Value) -> String {
    let mut document = value.clone();
    document.as_object_mut().unwrap().remove("content_digest");
    let canonical = document.to_string();
    let digest = Sha256::digest(canonical.as_bytes());
    format!("sha256:{:x}", digest)
}

#[test]
fn content_match_settings_registry_and_widget_payloads_are_wired() {
    let dir = scratch("wiring");
    let a = fixture(&dir, "ui-a.mp4", 0);
    let copy = fixture(&dir, "ui-a-copy.mp4", 0);

    let described = cli_json(&dir, &["--settings-describe".to_owned()]);
    let rows = described.as_array().unwrap();
    let row = |key: &str| {
        rows.iter()
            .find(|row| row["key"] == key)
            .unwrap_or_else(|| panic!("missing registry key {key}"))
    };
    let expected_defaults = [
        ("content_match.hash_width", 32),
        ("content_match.hash_height", 32),
        ("content_match.hash_block", 8),
        ("content_match.scene_cut_threshold", 16),
        ("content_match.cut_gap_frames", 4),
        ("content_match.scene_match_distance", 16),
        ("content_match.visual_threshold", 60),
        ("content_match.fft_size", 1024),
        ("content_match.frame_hop", 512),
        ("content_match.peak_floor_percent", 18),
        ("content_match.peaks_per_frame", 10),
        ("content_match.peak_tolerance", 1),
        ("content_match.frame_match_threshold", 55),
        ("content_match.audio_threshold", 85),
        ("content_match.opening_seconds", 4),
        ("content_match.card_motion", 10),
        ("content_match.card_dark_level", 48),
        ("content_match.card_bright_level", 208),
        ("content_match.card_extreme_percent", 55),
        ("content_match.card_min_frames", 12),
        ("content_match.silence_level", 30),
        ("content_match.silence_block_samples", 200),
        ("content_match.silence_min_blocks", 24),
        ("content_match.series_opening_threshold", 60),
        ("content_match.series_hint_threshold", 60),
        ("content_match.hint_tolerance_percent", 4),
    ];
    for (key, default) in expected_defaults {
        let entry = row(key);
        assert_eq!(entry["default"], default, "{key}: {entry}");
        assert_eq!(entry["value"], default, "{key}: {entry}");
    }
    assert_eq!(row("content_match.visual_threshold")["unit"], "percent");
    assert_eq!(row("content_match.audio_threshold")["unit"], "percent");
    assert_eq!(row("content_match.card_dark_level")["unit"], "level");

    // Registry bounds refuse out-of-range values instead of deferring them.
    let error = cli_error(
        &dir,
        &["--settings-set".to_owned(), "content_match.visual_threshold=101".to_owned()],
    );
    assert!(!error.trim().is_empty());
    let error = cli_error(
        &dir,
        &["--settings-set".to_owned(), "content_match.hash_width=0".to_owned()],
    );
    assert!(!error.trim().is_empty());
    let error = cli_error(
        &dir,
        &["--settings-set".to_owned(), "content_match.silence_level=1001".to_owned()],
    );
    assert!(!error.trim().is_empty());

    // Request-specific paths cannot be saved as operation defaults.
    let error = cli_error(
        &dir,
        &[
            "--settings-set".to_owned(),
            format!("content_match={}", json!({"source": a})),
        ],
    );
    assert!(error.contains("not as a saved default"), "{error}");

    // The Dazzle Operations widget declares the content_match kind, its four
    // actions, its fields and a matching canonical digest.
    let widget_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let widget: Value = serde_json::from_str(&fs::read_to_string(&widget_path).unwrap()).unwrap();
    assert_eq!(
        widget["content_digest"],
        canonical_digest(&widget),
        "widget content_digest is stale"
    );
    let control = &widget["controls"]["content_match"];
    assert_eq!(control["label"], "Content match");
    assert_eq!(
        control["actions"],
        json!(["fingerprint", "compare", "group_copies", "group_series"])
    );
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|field| field.as_str().unwrap())
        .collect();
    for expected in [
        "source:path",
        "other:path",
        "sources:list:path.path",
        "output:path",
    ] {
        assert!(fields.contains(&expected), "widget field {expected} missing from {fields:?}");
    }

    // Payloads built only from the widget's declared fields and actions reach
    // the engine unchanged.
    let ui_record = dir.join("ui-record.json");
    let ui_fingerprint = cli_json(
        &dir,
        &[
            "--settings-set".to_owned(),
            "content_match.visual_threshold=70".to_owned(),
        ],
    );
    assert_eq!(ui_fingerprint["value"], 70);
    let fingerprint_payload = json!({
        "action": "fingerprint",
        "source": a,
        "record_id": "ui-record",
        "output": ui_record,
    });
    let fingerprint = cli_json(&dir, &operation_args("fingerprint", fingerprint_payload));
    assert_eq!(fingerprint["record_id"], "ui-record");
    assert_eq!(fingerprint["settings"]["visual_threshold"], 70);
    assert!(ui_record.is_file());

    let compare_payload = json!({
        "action": "compare",
        "source": ui_record,
        "other": copy,
    });
    let compare = cli_json(&dir, &operation_args("compare", compare_payload));
    assert_eq!(compare["same_recording"], true, "{compare}");
    assert_eq!(compare["settings"]["visual_threshold"], 70);

    let compare_override = cli_json(
        &dir,
        &operation_args(
            "compare",
            json!({"action": "compare", "source": ui_record, "other": copy, "visual_threshold": 64}),
        ),
    );
    assert_eq!(compare_override["settings"]["visual_threshold"], 64);

    // The list widget turns rows into [{"path": ...}], which the operation accepts.
    let grouped = cli_json(
        &dir,
        &operation_args(
            "group_copies",
            json!({"action": "group_copies", "sources": [{"path": ui_record}, {"path": copy}]}),
        ),
    );
    assert_eq!(grouped["source_count"], 2);
    assert_eq!(grouped["group_count"], 1, "{grouped}");
    assert_eq!(grouped["groups"][0]["members"], json!([0, 1]));

    let series = cli_json(
        &dir,
        &operation_args(
            "group_series",
            json!({"action": "group_series", "sources": [{"path": ui_record}, {"path": copy}]}),
        ),
    );
    assert_eq!(series["group_count"], 1, "{series}");

    // Unbounded grid and FFT sizes accepted by SettingsRegistry are also
    // accepted by MatchSettings::validate() without arbitrary software caps,
    // while mathematical invariants (power of two, non-zero) still hold.
    let set_grid = cli_json(
        &dir,
        &["--settings-set".to_owned(), "content_match.hash_width=8192".to_owned()],
    );
    assert_eq!(set_grid["value"], 8192);
    let set_fft = cli_json(
        &dir,
        &["--settings-set".to_owned(), "content_match.fft_size=2097152".to_owned()],
    );
    assert_eq!(set_fft["value"], 2097152);
    let saved_unbounded = cli_json(
        &dir,
        &[
            "--settings-set".to_owned(),
            format!(
                "content_match={}",
                json!({"hash_width": 8192, "hash_height": 8192, "fft_size": 2097152})
            ),
        ],
    );
    assert_eq!(saved_unbounded["key"], "content_match");
    let non_pow2 = cli_error(
        &dir,
        &[
            "--settings-set".to_owned(),
            format!("content_match={}", json!({"fft_size": 1000})),
        ],
    );
    assert!(non_pow2.contains("power of two"), "{non_pow2}");
}

fn write_melody_wav(path: &Path, rate: u32, notes: &[f64], note_secs: f64, gain: f64) {
    let per_note = (f64::from(rate) * note_secs) as usize;
    let mut pcm = Vec::with_capacity(per_note * notes.len());
    for &freq in notes {
        for i in 0..per_note {
            let t = i as f64 / f64::from(rate);
            let sample = ((std::f64::consts::TAU * freq * t).sin()
                + 0.35 * (std::f64::consts::TAU * (freq * 2.0) * t).sin())
                * 0.45
                * gain;
            pcm.push((sample.clamp(-1.0, 1.0) * 32767.0) as i16);
        }
    }
    let data_bytes = (pcm.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for s in pcm {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, wav).unwrap();
}

#[test]
fn legacy_positional_cli_and_json_operation_cli_both_work() {
    let dir = scratch("legacy-cli");
    let a = fixture(&dir, "clip-a.mp4", 0);
    let a_copy = fixture(&dir, "clip-a-copy.mp4", 0);
    let b = fixture(&dir, "clip-b.mp4", 1);
    let sound = dir.join("track.wav");
    write_melody_wav(&sound, 48_000, &[440.0, 554.37, 659.25], 0.4, 1.0);

    // Legacy positional invocation: `disc-library --content-match SOURCE SOURCE`
    let legacy = cli_json(
        &dir,
        &[
            "--content-match".to_owned(),
            a.to_string_lossy().into_owned(),
            a_copy.to_string_lossy().into_owned(),
        ],
    );
    assert_eq!(legacy["sources"], json!(["clip-a.mp4", "clip-a-copy.mp4"]));
    assert_eq!(legacy["recordings"].as_array().unwrap().len(), 2);
    assert_eq!(
        legacy["copies"]["groups"],
        json!([["clip-a.mp4", "clip-a-copy.mp4"]]),
        "{legacy}"
    );

    // Legacy positional with distinct clips does not falsely group copies.
    let legacy_diff = cli_json(
        &dir,
        &[
            "--content-match".to_owned(),
            a.to_string_lossy().into_owned(),
            b.to_string_lossy().into_owned(),
        ],
    );
    assert!(
        legacy_diff["copies"]["groups"].as_array().unwrap().is_empty(),
        "{legacy_diff}"
    );

    // Legacy positional with `--sound FILE` measures audio frames.
    let legacy_sound = cli_json(
        &dir,
        &[
            "--content-match".to_owned(),
            a.to_string_lossy().into_owned(),
            a_copy.to_string_lossy().into_owned(),
            "--sound".to_owned(),
            sound.to_string_lossy().into_owned(),
        ],
    );
    assert!(
        legacy_sound["recordings"][0]["audio_frames"].as_u64().unwrap() > 0,
        "{legacy_sound}"
    );

    // Legacy positional with `--library FILE` matches against a stored record.
    let record_file = dir.join("library.json");
    let _fp = cli_json(
        &dir,
        &[
            "--content-match".to_owned(),
            json!({
                "action": "fingerprint",
                "source": a,
                "record_id": "clip-a-stored",
                "output": record_file,
            })
            .to_string(),
        ],
    );
    let legacy_library = cli_json(
        &dir,
        &[
            "--content-match".to_owned(),
            a_copy.to_string_lossy().into_owned(),
            "--library".to_owned(),
            record_file.to_string_lossy().into_owned(),
        ],
    );
    assert_eq!(legacy_library["library"]["records"], 1, "{legacy_library}");
    assert_eq!(
        legacy_library["library"]["matches"][0]["record"],
        "clip-a-stored"
    );

    // Missing arguments still fail cleanly with legacy usage message.
    let empty_err = cli_error(&dir, &["--content-match".to_owned()]);
    assert!(empty_err.contains("--content-match SOURCE"), "{empty_err}");

    // Structured JSON operation form also works in the same binary.
    let structured = cli_json(
        &dir,
        &[
            "--content-match".to_owned(),
            json!({"action": "compare", "source": a, "other": a_copy}).to_string(),
        ],
    );
    assert_eq!(structured["action"], "compare");
    assert_eq!(structured["same_recording"], true, "{structured}");
}

#[test]
fn audio_only_wav_rejects_distinct_melodies_and_matches_copies_reencodes_and_trims() {
    let dir = scratch("audio-wav");
    let a = dir.join("melody-a.wav");
    let a_copy = dir.join("melody-a-copy.wav");
    let a_reenc = dir.join("melody-a-44k.wav");
    let a_trim = dir.join("melody-a-trim.wav");
    let b = dir.join("melody-b.wav");
    let a_rev = dir.join("melody-a-reversed.wav");
    let tone_440 = dir.join("tone-440.wav");
    let tone_660 = dir.join("tone-660.wav");

    let notes_a = [261.63, 329.63, 392.00, 523.25, 440.00, 392.00];
    let notes_b = [293.66, 369.99, 440.00, 587.33, 493.88, 369.99];
    let notes_a_rev = [392.00, 440.00, 523.25, 392.00, 329.63, 261.63];

    write_melody_wav(&a, 48_000, &notes_a, 0.6, 1.0);
    write_melody_wav(&a_copy, 48_000, &notes_a, 0.6, 1.0);
    write_melody_wav(&a_reenc, 44_100, &notes_a, 0.6, 0.65);
    write_melody_wav(&a_trim, 48_000, &notes_a[1..5], 0.6, 0.9);
    write_melody_wav(&b, 48_000, &notes_b, 0.6, 1.0);
    write_melody_wav(&a_rev, 48_000, &notes_a_rev, 0.6, 1.0);
    write_melody_wav(&tone_440, 48_000, &[440.0], 2.0, 1.0);
    write_melody_wav(&tone_660, 48_000, &[660.0], 2.0, 1.0);

    // CLI: identical, resampled/re-encoded, and trimmed WAVs match.
    for (label, candidate) in [
        ("copy", &a_copy),
        ("resampled 44.1kHz + gain shift", &a_reenc),
        ("trimmed middle excerpt", &a_trim),
    ] {
        let cmp = cli_json(
            &dir,
            &operation_args("compare", json!({"source": a, "other": candidate})),
        );
        assert_eq!(cmp["same_recording"], true, "CLI {label} must match: {cmp}");
        assert!(
            cmp["audio_similarity"].as_f64().unwrap() >= 0.85,
            "CLI {label} audio similarity too low: {cmp}"
        );
    }

    // CLI: distinct melodies, reversed melody, and different tones must NOT match.
    for (label, left, right) in [
        ("melody A vs melody B", &a, &b),
        ("melody A vs reversed melody A", &a, &a_rev),
        ("440 Hz vs 660 Hz", &tone_440, &tone_660),
    ] {
        let cmp = cli_json(
            &dir,
            &operation_args("compare", json!({"source": left, "other": right})),
        );
        assert_eq!(cmp["same_recording"], false, "CLI {label} falsely matched: {cmp}");
        assert!(
            cmp["audio_similarity"].as_f64().unwrap() < 0.50,
            "CLI {label} audio similarity unexpectedly high: {cmp}"
        );
    }

    // CLI: group_copies groups copies/re-encodes/trims and leaves distinct melody standalone.
    let copies = cli_json(
        &dir,
        &operation_args("group_copies", json!({"sources": [a, a_reenc, a_trim, b]})),
    );
    assert_eq!(copies["group_count"], 1, "{copies}");
    assert_eq!(copies["groups"][0]["members"], json!([0, 1, 2]), "{copies}");
    assert_eq!(copies["singles"], json!([3]), "{copies}");

    // CLI: group_series does NOT group unrelated audio-only melodies.
    let series = cli_json(
        &dir,
        &operation_args("group_series", json!({"sources": [a, b, tone_440, tone_660]})),
    );
    assert_eq!(series["group_count"], 0, "unrelated WAVs falsely grouped in series: {series}");
    assert_eq!(series["singles"], json!([0, 1, 2, 3]), "{series}");

    // --serve RPC: same truthful behavior for distinct melodies and matching audio.
    let rpc_data = dir.join("rpc-wav");
    let mut client = ServeClient::start(&rpc_data);

    let rpc_same = client.tool(
        "content_match",
        json!({"action": "compare", "source": a, "other": a_reenc}),
    );
    assert_eq!(rpc_same["same_recording"], true, "{rpc_same}");

    let rpc_diff = client.tool(
        "content_match",
        json!({"action": "compare", "source": a, "other": b}),
    );
    assert_eq!(rpc_diff["same_recording"], false, "{rpc_diff}");

    let rpc_copies = client.tool(
        "content_match",
        json!({"action": "group_copies", "sources": [a, a_copy, b]}),
    );
    assert_eq!(rpc_copies["group_count"], 1, "{rpc_copies}");
    assert_eq!(rpc_copies["groups"][0]["members"], json!([0, 1]), "{rpc_copies}");
    assert_eq!(rpc_copies["singles"], json!([2]), "{rpc_copies}");

    let rpc_series = client.tool(
        "content_match",
        json!({"action": "group_series", "sources": [a, b]}),
    );
    assert_eq!(rpc_series["group_count"], 0, "{rpc_series}");
    assert_eq!(rpc_series["singles"], json!([0, 1]), "{rpc_series}");
}
