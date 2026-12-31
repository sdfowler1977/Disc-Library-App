#[path = "support/movie_rpc.rs"]
mod rpc;

use disc_library::audio_track_splitter::{audio_codecs::PcmTrack, stream};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const NAME: &str = "portable_device_transfer";
const CLI: &str = "--portable-device-transfer";

#[test]
fn feature_documentation_has_no_external_product_links() {
    let documentation = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/portable-device-transfer.md"),
    )
    .expect("feature documentation is available");
    assert!(documentation.contains("## Method notes"));
    assert!(!documentation.contains("http://"));
    assert!(!documentation.contains("https://"));
}

#[test]
fn operations_widget_declares_portable_transfer_with_canonical_digest() {
    use sha2::Digest;

    let raw = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("design/widgets/widget.disc-library.operations.dzv3"),
    )
    .expect("operations widget is available");
    let mut document: Value = serde_json::from_str(&raw).expect("operations widget parses");
    let control = &document["controls"]["portable_device_transfer"];
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .expect("the control declares actions")
        .iter()
        .filter_map(|value| value.as_str())
        .collect();
    for expected in [
        "scan",
        "plan",
        "transfer",
        "status",
        "profile_save",
        "profile_list",
        "profile_delete",
    ] {
        assert!(actions.contains(&expected), "missing action {expected}");
    }
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .expect("the control declares fields")
        .iter()
        .filter_map(|value| value.as_str())
        .map(|spec| spec.split(':').next().unwrap_or_default())
        .collect();
    for expected in [
        "destination",
        "format",
        "collision",
        "verify",
        "items",
        "playlist",
        "collection",
        "workers",
    ] {
        assert!(fields.contains(&expected), "missing field {expected}");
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

/// A silent one-second mono recording made with the product's own codec, so
/// no system volume, device or external tool takes part in the transfer.
fn silent_wav(root: &Path, name: &str) -> PathBuf {
    let rate = 8000u32;
    let samples = (0..rate)
        .map(|i| 0.5 * (std::f32::consts::TAU * 440. * i as f32 / rate as f32).sin())
        .collect();
    let track = PcmTrack::new(rate, 1, samples);
    let path = root.join(name);
    fs::write(&path, stream::write_wav(&track).unwrap()).unwrap();
    path
}

struct Lab {
    data: PathBuf,
    root: PathBuf,
    dest: PathBuf,
}
impl Lab {
    fn new(test: &str) -> Self {
        let data = std::env::temp_dir()
            .join(format!("portable-transfer-{test}-{}", std::process::id()));
        let root = data.join("media");
        let dest = data.join("destination");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&dest).unwrap();
        Self { data, root, dest }
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.data);
        cmd
    }
    fn action(&self, action: &str, mut request: Value) -> Value {
        request["action"] = json!(action);
        let out = self
            .command()
            .args([CLI, &request.to_string()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{request}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn refusal(&self, action: &str, mut request: Value) -> String {
        request["action"] = json!(action);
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
        String::from_utf8_lossy(&out.stderr).to_string()
    }
    fn rooted(&self, mut request: Value) -> Value {
        request["root"] = json!(self.root.to_str().unwrap());
        request["destination"] = json!(self.dest.to_str().unwrap());
        request
    }
}
impl Drop for Lab {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.data);
    }
}

#[test]
fn cli_transfer_copies_sidecars_verifies_and_resumes() {
    let lab = Lab::new("success");
    let sweep = silent_wav(&lab.root, "Sweep.wav");
    let other = silent_wav(&lab.root, "Alternate.wav");
    fs::write(
        lab.root.join("Sweep.srt"),
        b"1\n00:00:00,000 --> 00:00:01,000\nHello\n",
    )
    .unwrap();
    let originals = [fs::read(&sweep).unwrap(), fs::read(&other).unwrap()];

    // A named destination scan reports the free space without enumerating mounts.
    let scan = lab.action("scan", json!({"destination": lab.dest}));
    assert_eq!(scan["action"], "scan", "{scan}");
    assert_eq!(scan["destinations"].as_array().unwrap().len(), 1, "{scan}");
    assert!(scan["destinations"][0]["free_bytes"].as_u64().unwrap() > 0, "{scan}");

    let report = lab.action(
        "transfer",
        lab.rooted(json!({"items":["Sweep.wav"],"workers":1})),
    );
    assert_eq!(report["totals"]["transferred"], 2, "{report}");
    assert_eq!(report["totals"]["failed"], 0, "{report}");
    assert_eq!(report["workers_used"], 1, "{report}");
    assert_eq!(report["cancelled"], false, "{report}");
    for file in report["files"].as_array().unwrap() {
        assert!(
            file["digest"].as_str().is_some_and(|text| text.len() == 64),
            "{file}"
        );
        assert!(file["size_bytes"].as_u64().unwrap() > 0, "{file}");
    }
    assert!(lab.dest.join("Sweep/Sweep.wav").is_file());
    assert!(lab.dest.join("Sweep/Sweep.srt").is_file());
    assert!(!lab.dest.join("Alternate").exists());
    assert_eq!(fs::read(&sweep).unwrap(), originals[0]);
    assert_eq!(fs::read(&other).unwrap(), originals[1]);

    let status = lab.action("status", json!({}));
    assert_eq!(status["action"], "status", "{status}");
    assert!(
        status["state"]["entries"].as_array().unwrap().len() >= 2,
        "{status}"
    );
    assert_eq!(status["state"]["cancelled"], false, "{status}");

    // A later run resumes the verified files instead of copying them again.
    let again = lab.action(
        "transfer",
        lab.rooted(json!({"items":["Sweep.wav"],"workers":1})),
    );
    assert_eq!(again["totals"]["resumed"], 2, "{again}");
    assert_eq!(again["totals"]["transferred"], 0, "{again}");
    assert_eq!(again["resumed"], 2, "{again}");
}

#[test]
fn cli_scoped_failures_keep_sources_and_existing_files() {
    let lab = Lab::new("failures");
    let sweep = silent_wav(&lab.root, "Sweep.wav");
    let original = fs::read(&sweep).unwrap();

    // A missing selection entry fails before anything publishes.
    let error = lab.refusal(
        "transfer",
        lab.rooted(json!({"items":["Missing.wav"],"workers":1})),
    );
    assert!(error.contains("Missing.wav"), "{error}");
    assert_eq!(
        fs::read_dir(&lab.dest).unwrap().count(),
        0,
        "a failed selection publishes nothing"
    );

    // A selection with no media fails the same way.
    let empty = lab.refusal("transfer", lab.rooted(json!({"items":[],"workers":1})));
    assert!(empty.contains("selection"), "{empty}");

    // A name collision with the fail policy reports the conflict and keeps
    // the existing user file and the source media.
    fs::create_dir_all(lab.dest.join("Sweep")).unwrap();
    fs::write(lab.dest.join("Sweep/Sweep.wav"), b"keep me").unwrap();
    let report = lab.action(
        "transfer",
        lab.rooted(json!({"items":["Sweep.wav"],"collision":"fail","workers":1})),
    );
    assert_eq!(report["totals"]["failed"], 1, "{report}");
    assert_eq!(report["totals"]["transferred"], 0, "{report}");
    let failed = report["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|file| file["status"] == "failed")
        .expect("the collision is reported as a failed file");
    assert!(
        failed["error"].as_str().is_some_and(|text| !text.is_empty()),
        "{failed}"
    );
    assert_eq!(
        fs::read(lab.dest.join("Sweep/Sweep.wav")).unwrap(),
        b"keep me"
    );
    assert_eq!(fs::read(&sweep).unwrap(), original);

    // The rename policy publishes beside the occupied name.
    let renamed = lab.action(
        "transfer",
        lab.rooted(json!({"items":["Sweep.wav"],"collision":"rename","workers":1})),
    );
    assert_eq!(renamed["totals"]["transferred"], 1, "{renamed}");
    assert!(lab.dest.join("Sweep/Sweep (2).wav").is_file(), "{renamed}");
    assert_eq!(
        fs::read(lab.dest.join("Sweep/Sweep.wav")).unwrap(),
        b"keep me"
    );

    // An enormous reserve makes the plan report the shortfall and the
    // transfer refuse the run without publishing anything. The restart
    // switch forces the earlier verified copies out of the resume path so
    // the capacity check runs against real work.
    let planned = lab.action(
        "plan",
        lab.rooted(json!({"items":["Sweep.wav"],"reserve_bytes":u64::MAX / 2})),
    );
    assert_eq!(planned["capacity"]["fits"], false, "{planned}");
    assert!(
        planned["capacity"]["shortfall_bytes"].as_u64().unwrap() > 0,
        "{planned}"
    );
    let short = lab.refusal(
        "transfer",
        lab.rooted(json!({"items":["Sweep.wav"],"reserve_bytes":u64::MAX / 2,"restart":true,"workers":1})),
    );
    assert!(short.contains("short by"), "{short}");
}

#[test]
fn cli_profiles_fill_a_later_transfer_and_conversion_uses_the_codec() {
    let lab = Lab::new("profiles");
    let sweep = silent_wav(&lab.root, "Sweep.wav");
    let other = silent_wav(&lab.root, "Alternate.wav");
    let original = fs::read(&sweep).unwrap();

    let saved = lab.action(
        "profile_save",
        json!({"name":"Phone","destination":lab.dest,"format":"flac","workers":1}),
    );
    assert_eq!(saved["action"], "profile_save", "{saved}");
    assert_eq!(saved["name"], "Phone", "{saved}");

    let listed = lab.action("profile_list", json!({}));
    assert_eq!(listed["count"], 1, "{listed}");
    assert_eq!(listed["profiles"][0]["name"], "Phone", "{listed}");
    assert_eq!(listed["profiles"][0]["format"], "flac", "{listed}");

    // The profile fills the destination, format and workers the request
    // leaves unset, so the transfer converts the medium.
    let report = lab.action(
        "transfer",
        lab.rooted(json!({"items":["Sweep.wav"],"profile":"Phone"})),
    );
    assert_eq!(report["totals"]["transferred"], 1, "{report}");
    assert_eq!(report["files"][0]["convert"], true, "{report}");
    assert!(lab.dest.join("Sweep/Sweep.flac").is_file(), "{report}");
    assert_eq!(fs::read(&sweep).unwrap(), original);

    // A playlist selection transfers every item it names.
    fs::write(
        lab.data.join("library_playlists.json"),
        json!({
            "version": 1,
            "playlists": [{
                "id": "p1",
                "name": "Weekend",
                "items": ["Sweep.wav", "Alternate.wav"],
                "created_ms": 0,
                "updated_ms": 0
            }],
            "active": null
        })
        .to_string(),
    )
    .unwrap();
    // The restart switch publishes the playlist afresh instead of resuming
    // the earlier converted delivery of the same source.
    let playlist = lab.action(
        "transfer",
        lab.rooted(json!({"playlist":"Weekend","format":"source","collision":"rename","restart":true,"workers":1})),
    );
    assert_eq!(playlist["totals"]["transferred"], 2, "{playlist}");
    assert!(lab.dest.join("Sweep/Sweep.wav").is_file(), "{playlist}");
    assert!(lab.dest.join("Alternate/Alternate.wav").is_file(), "{playlist}");

    let deleted = lab.action("profile_delete", json!({"name":"Phone"}));
    assert_eq!(deleted["action"], "profile_delete", "{deleted}");
    let empty = lab.action("profile_list", json!({}));
    assert_eq!(empty["count"], 0, "{empty}");
    assert_eq!(other.is_file(), true);
}

#[test]
fn served_rpc_transfer_schema_preferences_and_failure_isolation() {
    let lab = Lab::new("served");
    let sweep = silent_wav(&lab.root, "Sweep.wav");
    silent_wav(&lab.root, "Alternate.wav");
    rpc::enable_mcp_settings(&lab.data);
    let (_server, port, key) = rpc::start_serve(&lab.data);

    let tools = rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == NAME)
        .expect("the operation tool is advertised");
    let schema = &tool["inputSchema"];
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
    assert_eq!(schema["properties"]["items"]["items"]["type"], "string", "{schema}");
    let formats: Vec<String> = schema["properties"]["format"]["enum"]
        .as_array()
        .expect("the format enum is declared")
        .iter()
        .filter_map(|value| value.as_str().map(str::to_owned))
        .collect();
    for expected in ["source", "mp4", "mov", "mkv", "wav", "flac", "m4a", "ac3"] {
        assert!(formats.iter().any(|kind| kind == expected), "{schema}");
    }
    let collisions: Vec<String> = schema["properties"]["collision"]["enum"]
        .as_array()
        .expect("the collision enum is declared")
        .iter()
        .filter_map(|value| value.as_str().map(str::to_owned))
        .collect();
    for expected in ["rename", "skip", "overwrite", "fail"] {
        assert!(collisions.iter().any(|kind| kind == expected), "{schema}");
    }
    assert_eq!(schema["additionalProperties"], false, "{schema}");

    let call = |name: &str, input: Value| rpc::tool_call(port, &key, name, input);
    // A saved preference applies to a later bare request.
    call(
        "settings_set",
        json!({"key":NAME,"value":json!({"format":"flac","workers":1}).to_string()}),
    );
    let transfer = call(
        NAME,
        json!({"input":{"action":"transfer","root":lab.root,"destination":lab.dest,"items":["Sweep.wav"]}}),
    );
    assert_eq!(transfer["totals"]["transferred"], 1, "{transfer}");
    assert_eq!(transfer["files"][0]["convert"], true, "{transfer}");
    assert!(lab.dest.join("Sweep/Sweep.flac").is_file(), "{transfer}");

    // The flat request form runs the same handler.
    let flat = call(
        NAME,
        json!({"action":"transfer","root":lab.root,"destination":lab.dest,"items":["Alternate.wav"],"format":"source"}),
    );
    assert_eq!(flat["totals"]["transferred"], 1, "{flat}");
    assert!(lab.dest.join("Alternate/Alternate.wav").is_file(), "{flat}");

    // Scoped failures leave the published state and the sources intact.
    let state = lab.data.join("transfer-state.json");
    let before = fs::read(&state).unwrap();
    for input in [
        json!({"input":{"action":"transfer","root":lab.root,"destination":lab.dest,"items":["Missing.wav"]}}),
        json!({"input":{"action":"transfer","root":lab.root,"destination":lab.dest,"items":["Sweep.wav"],"format":"bogus"}}),
        json!({"input":{"action":"transfer","root":lab.root,"destination":lab.dest}}),
        json!({"input":{"action":"transfer","root":lab.root,"destination":lab.dest,"items":["Sweep.wav"],"collision":"teleport"}}),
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
    }
    assert_eq!(before, fs::read(&state).unwrap());
    assert!(fs::read(&sweep).is_ok());
}
