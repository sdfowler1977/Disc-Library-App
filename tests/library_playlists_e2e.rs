//!
//! Local anonymous playlists are driven over real material: real movies are
//! written by the product's own encoder, the operation runs through the
//! command line and the served surface, and the exported M3U8 is read back
//! as a standard file and imported again, so a list travels between stores
//! rather than merely being reported. A vanished item is proven to be a
//! scoped error: the run keeps walking and names what it could not find.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;

#[path = "support/movie_rpc.rs"]
mod movie_rpc;
use movie_rpc::*;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the lane's own bloat tree, removed when it drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("library-playlists-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    /// The data directory the store and the served surface share.
    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A real movie written by the product's own encoder: a few frames of one
/// flat colour. A playlist carries the path, and the run proves the path
/// names real media.
fn write_movie(path: &Path, frames: usize) {
    let width = 32u32;
    let height = 24u32;
    let mut writer = Mp4Writer::create(path, width, height, 24, &MediaTags::default(), &[])
        .expect("the uncompressed writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    for frame in 0..frames {
        // One flat colour per frame, stretched to the writer's 16-bit planes.
        let level = ((40 + frame as u16 * 40) * 257).to_be_bytes();
        let sample: Vec<u8> = (0..width * height)
            .flat_map(|_| {
                let mut pixel = vec![0xffu8, 0xff];
                pixel.extend_from_slice(&level);
                pixel.extend_from_slice(&level);
                pixel.extend_from_slice(&level);
                pixel
            })
            .collect();
        writer
            .write_video_sample(&sample, true)
            .expect("the uncompressed frame is written");
    }
    writer.finish().expect("the uncompressed movie is closed");
}

/// One invocation of the shipped binary that must succeed; the answer.
fn cli_ok(data: &Path, request: Value) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", data)
        .args(["--library-playlists", &request.to_string()])
        .output()
        .expect("the binary spawns");
    assert!(
        output.status.success(),
        "the run failed: {request}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the answer is read: {e}: {text}"))
}

/// One invocation of the shipped binary that must fail; the fault text.
fn cli_fails(data: &Path, request: Value) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", data)
        .args(["--library-playlists", &request.to_string()])
        .output()
        .expect("the binary spawns");
    assert!(
        !output.status.success(),
        "the run unexpectedly succeeded: {request}"
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// One saved runtime setting, written through the shipped binary.
fn cli_setting(data: &Path, pair: &str) {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", data)
        .args(["--settings-set", pair])
        .output()
        .expect("the binary spawns");
    assert!(
        output.status.success(),
        "the setting {pair} is refused: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn a_list_of_real_media_plays_exports_as_m3u8_and_imports_back() {
    let scratch = Scratch::new("success");
    let root = scratch.path();
    let data = scratch.data();
    let one = root.join("one.mp4");
    let two = root.join("two.mp4");
    write_movie(&one, 3);
    write_movie(&two, 3);

    let created = cli_ok(&data, json!({"action": "create", "name": "Night reel"}));
    assert_eq!(created["action"], json!("create"));
    assert_eq!(created["playlist"]["name"], json!("Night reel"));

    let added = cli_ok(&data, json!({
        "action": "add_item",
        "name": "Night reel",
        "items": [{"path": one.to_string_lossy()}, {"path": two.to_string_lossy()}],
    }));
    assert_eq!(added["item_count"], json!(2));
    assert_eq!(added["added"][0], json!(one.to_string_lossy()));

    let played = cli_ok(&data, json!({"action": "play", "name": "Night reel"}));
    assert_eq!(played["playlist"], json!("Night reel"));
    assert_eq!(played["mode"], json!("sequential"));
    assert_eq!(played["item"]["path"], json!(one.to_string_lossy()));
    assert_eq!(played["item"]["position"], json!(1));
    assert_eq!(played["item"]["total"], json!(2));

    // The exported list is a standard M3U8 carrying relative paths.
    let export = root.join("night-reel.m3u8");
    let exported = cli_ok(&data, json!({
        "action": "export",
        "name": "Night reel",
        "output": export.to_string_lossy(),
    }));
    assert_eq!(exported["item_count"], json!(2));
    assert_eq!(exported["export"]["relative"], json!(2));
    let text = fs::read_to_string(&export).expect("the m3u8 reads");
    assert!(text.starts_with("#EXTM3U\n"));
    assert!(text.contains("one.mp4"));
    assert!(text.contains("two.mp4"));
    assert!(
        !text.contains(&one.to_string_lossy().to_string()),
        "the export carries relative paths, not the absolute ones it was given"
    );

    // The exported list re-imports into a second list as the same items.
    cli_ok(&data, json!({"action": "create", "name": "Night reel copy"}));
    let imported = cli_ok(&data, json!({
        "action": "import",
        "name": "Night reel copy",
        "file": export.to_string_lossy(),
    }));
    assert_eq!(imported["added"], json!(2));
    let status = cli_ok(&data, json!({"action": "status", "name": "Night reel copy"}));
    let items = status["playlists"][0]["items"]
        .as_array()
        .expect("the imported items");
    assert_eq!(items[0], json!(one.to_string_lossy()));
    assert_eq!(items[1], json!(two.to_string_lossy()));
}

#[test]
fn a_path_keeps_the_platform_spelling_and_is_found_by_any_spelling() {
    let scratch = Scratch::new("spelling");
    let root = scratch.path();
    let data = scratch.data();
    let one = root.join("one.mp4");
    write_movie(&one, 3);
    // The same path spelled with forward slashes names the same file on
    // Windows, so every answer carries the platform spelling.
    let foreign = one.to_string_lossy().replace('\\', "/");

    cli_ok(&data, json!({"action": "create", "name": "Spelled"}));
    let added = cli_ok(&data, json!({"action": "add_item", "name": "Spelled", "items": [foreign]}));
    assert_eq!(added["added"][0], json!(one.to_string_lossy()));

    let played = cli_ok(&data, json!({"action": "play", "name": "Spelled"}));
    assert_eq!(played["item"]["path"], json!(one.to_string_lossy()));

    // The item is found again by the other spelling of the same path.
    let removed = cli_ok(
        &data,
        json!({"action": "remove_item", "name": "Spelled", "path": one.to_string_lossy()}),
    );
    assert_eq!(removed["item_count"], json!(0));
}

#[test]
fn relative_input_keeps_audio_and_video_playable_from_a_different_directory() {
    use disc_library::audio_codecs::{aiff, PcmTrack};
    let scratch = Scratch::new("relative");
    let data = scratch.data();
    let root = scratch.path();
    let audio = root.join("#intro.aiff");
    let track = PcmTrack::new(44100, 1, (0..4410).map(|i| (i as f32 * 0.04).sin() * 0.2).collect());
    fs::write(&audio, aiff::encode_aiff(&track, false).unwrap()).unwrap();
    let video = root.join("feature.mp4");
    write_movie(&video, 3);
    fs::create_dir(root.join("lists")).unwrap();
    fs::write(root.join("lists/show.m3u8"), "\u{feff}#EXTM3U\r\n../#intro.aiff\r\n../feature.mp4\r\n").unwrap();
    cli_ok(&data, json!({"action":"create", "name":"Show"}));
    for request in [
        json!({"action":"import","name":"Show","file":"lists/show.m3u8"}),
        json!({"action":"export","name":"Show","output":"show.m3u8"}),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &data).current_dir(root)
            .args(["--library-playlists", &request.to_string()]).output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    }
    assert!(fs::read_to_string(root.join("show.m3u8")).unwrap().contains("\n./#intro.aiff\n"));
    let first = cli_ok(&data, json!({"action":"play","name":"Show"}));
    assert_eq!(first["item"]["path"], json!(audio));
    assert_eq!(aiff::decode_aiff(&fs::read(audio).unwrap()).unwrap().frames(), 4410);
    assert_eq!(cli_ok(&data, json!({"action":"next"}))["item"]["path"], json!(video));
}

#[test]
fn a_vanished_item_is_a_scoped_error_and_playback_continues() {
    let scratch = Scratch::new("scoped");
    let root = scratch.path();
    let data = scratch.data();
    let one = root.join("one.mp4");
    let three = root.join("three.mp4");
    write_movie(&one, 3);
    write_movie(&three, 3);
    let gone = root.join("gone.mp4"); // never written

    cli_ok(&data, json!({"action": "create", "name": "Mix"}));
    cli_ok(&data, json!({"action": "add_item", "name": "Mix", "path": one.to_string_lossy()}));
    cli_ok(&data, json!({
        "action": "add_item",
        "name": "Mix",
        "items": [{"path": gone.to_string_lossy()}, {"path": three.to_string_lossy()}],
    }));

    let played = cli_ok(&data, json!({"action": "play", "name": "Mix"}));
    assert_eq!(played["item"]["path"], json!(one.to_string_lossy()));

    // The vanished item is reported as a scoped error and the run continues
    // with the next available item.
    let next = cli_ok(&data, json!({"action": "next"}));
    assert_eq!(next["item"]["path"], json!(three.to_string_lossy()));
    let skipped = next["skipped"].as_array().expect("the scoped error");
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0]["path"], json!(gone.to_string_lossy()));
    assert_eq!(skipped[0]["reason"], json!("the file is missing"));

    // Past the last item the run reports exhaustion, not failure.
    let last = cli_ok(&data, json!({"action": "next"}));
    assert_eq!(last["exhausted"], json!(true));
    assert!(last["item"].is_null());

    let stopped = cli_ok(&data, json!({"action": "stop"}));
    assert_eq!(stopped["stopped"], json!(true));
    let status = cli_ok(&data, json!({"action": "status"}));
    assert!(status["active"].is_null());
}

#[test]
fn the_orders_walk_the_list_in_their_own_way() {
    let scratch = Scratch::new("modes");
    let root = scratch.path();
    let data = scratch.data();
    let paths: Vec<PathBuf> = (0..3)
        .map(|n| root.join(format!("clip{n}.mp4")))
        .collect();
    for path in &paths {
        write_movie(path, 2);
    }

    cli_ok(&data, json!({"action": "create", "name": "Orders"}));
    cli_ok(&data, json!({
        "action": "add_item",
        "name": "Orders",
        "items": paths
            .iter()
            .map(|p| json!({"path": p.to_string_lossy()}))
            .collect::<Vec<_>>(),
    }));

    // Repeat one holds the item it was given.
    let held = cli_ok(
        &data,
        json!({"action": "play", "name": "Orders", "mode": "repeat_one", "index": 1}),
    );
    assert_eq!(held["mode"], json!("repeat_one"));
    assert_eq!(held["item"]["path"], json!(paths[1].to_string_lossy()));
    let again = cli_ok(&data, json!({"action": "next"}));
    assert_eq!(again["item"]["path"], json!(paths[1].to_string_lossy()));

    // Repeat all wraps past the last item.
    cli_ok(&data, json!({"action": "stop"}));
    let first = cli_ok(&data, json!({"action": "play", "name": "Orders", "mode": "repeat_all"}));
    assert_eq!(first["item"]["path"], json!(paths[0].to_string_lossy()));
    for _ in 0..2 {
        cli_ok(&data, json!({"action": "next"}));
    }
    let wrapped = cli_ok(&data, json!({"action": "next"}));
    assert_eq!(wrapped["item"]["path"], json!(paths[0].to_string_lossy()));

    // A seeded shuffle visits every item exactly once.
    cli_ok(&data, json!({"action": "stop"}));
    let start =
        cli_ok(&data, json!({"action": "play", "name": "Orders", "mode": "shuffle", "seed": 7}));
    let mut visited = vec![start["item"]["path"]
        .as_str()
        .expect("the first item")
        .to_string()];
    for _ in 0..2 {
        let step = cli_ok(&data, json!({"action": "next"}));
        visited.push(step["item"]["path"]
            .as_str()
            .expect("the next item")
            .to_string());
    }
    visited.sort();
    let mut expected: Vec<String> = paths
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    expected.sort();
    assert_eq!(visited, expected, "a seeded shuffle visits every item once");
}

#[test]
fn the_list_is_renamed_reordered_duplicated_and_trimmed() {
    let scratch = Scratch::new("crud");
    let root = scratch.path();
    let data = scratch.data();
    let paths: Vec<PathBuf> = (0..3)
        .map(|n| root.join(format!("item{n}.mp4")))
        .collect();
    for path in &paths {
        write_movie(path, 2);
    }

    cli_ok(&data, json!({"action": "create", "name": "Evening"}));
    cli_ok(&data, json!({
        "action": "add_item",
        "name": "Evening",
        "items": paths
            .iter()
            .map(|p| json!({"path": p.to_string_lossy()}))
            .collect::<Vec<_>>(),
    }));

    let moved =
        cli_ok(&data, json!({"action": "move_item", "name": "Evening", "from": 2, "to": 0}));
    assert_eq!(moved["to"], json!(0));
    assert_eq!(moved["items"][0], json!(paths[2].to_string_lossy()));

    let renamed =
        cli_ok(&data, json!({"action": "rename", "name": "Evening", "new_name": "Late night"}));
    assert_eq!(renamed["playlist"]["name"], json!("Late night"));

    let duplicated = cli_ok(&data, json!({"action": "duplicate", "name": "Late night"}));
    assert_eq!(duplicated["playlist"]["name"], json!("Late night copy"));
    assert_eq!(duplicated["playlist"]["item_count"], json!(3));

    let removed = cli_ok(
        &data,
        json!({"action": "remove_item", "name": "Late night copy", "path": paths[1].to_string_lossy()}),
    );
    assert_eq!(removed["item_count"], json!(2));

    // A field the action does not read is refused rather than ignored.
    let fault = cli_fails(
        &data,
        json!({"action": "remove_item", "name": "Late night copy", "output": "x.m3u8"}),
    );
    assert!(fault.contains("output"), "the fault names the stray field: {fault}");
}

#[test]
fn the_saved_order_reaches_a_request_that_does_not_repeat_it() {
    let scratch = Scratch::new("settings");
    let root = scratch.path();
    let data = scratch.data();
    let one = root.join("one.mp4");
    write_movie(&one, 2);

    cli_ok(&data, json!({"action": "create", "name": "Saved order"}));
    cli_ok(&data, json!({"action": "add_item", "name": "Saved order", "path": one.to_string_lossy()}));

    // The runtime setting is the order the operation runs in when the request
    // does not name one itself.
    cli_setting(&data, "library_playlists.mode=repeat_one");
    let played = cli_ok(&data, json!({"action": "play", "name": "Saved order"}));
    assert_eq!(played["mode"], json!("repeat_one"));

    // A request that names its own order is not overridden by the setting.
    cli_setting(&data, "library_playlists.mode=shuffle");
    let own = cli_ok(
        &data,
        json!({"action": "play", "name": "Saved order", "mode": "repeat_all"}),
    );
    assert_eq!(own["mode"], json!("repeat_all"));

    // A step walks inside the session it belongs to: a saved order does not
    // rewrite a repeat-one session that is already holding its item.
    cli_ok(&data, json!({"action": "stop"}));
    let held = cli_ok(
        &data,
        json!({"action": "play", "name": "Saved order", "mode": "repeat_one", "index": 0}),
    );
    assert_eq!(held["mode"], json!("repeat_one"));
    let stepped = cli_ok(&data, json!({"action": "next"}));
    assert_eq!(stepped["item"]["path"], json!(one.to_string_lossy()));
}

#[test]
fn the_served_surface_runs_the_same_playlist() {
    let scratch = Scratch::new("rpc");
    let root = scratch.path();
    let data = scratch.data();
    let one = root.join("one.mp4");
    write_movie(&one, 3);

    // The list is built over the command line first, so the served surface
    // reads the same shared store.
    cli_ok(&data, json!({"action": "create", "name": "Served"}));
    cli_ok(&data, json!({"action": "add_item", "name": "Served", "path": one.to_string_lossy()}));

    enable_mcp_settings(&data);
    let (_server, port, key) = start_serve(&data);

    // The operation is served with the schema the widget declares.
    let catalog = rpc_call(port, &key, "tools/list", json!({}));
    let tools = catalog["tools"].as_array().expect("the tools");
    let tool = tools
        .iter()
        .find(|t| t["name"] == "library_playlists")
        .unwrap_or_else(|| panic!("library_playlists is not served"));
    let schema = &tool["inputSchema"];
    let actions = schema["properties"]["action"]["enum"]
        .as_array()
        .expect("the action enum");
    for expected in [
        "status",
        "create",
        "rename",
        "delete",
        "duplicate",
        "move_playlist",
        "add_item",
        "remove_item",
        "move_item",
        "import",
        "export",
        "play",
        "next",
        "previous",
        "stop",
        "set_mode",
    ] {
        assert!(
            actions.iter().any(|a| a == expected),
            "{expected} is missing from the served action enum"
        );
    }

    let status = tool_call(port, &key, "library_playlists", json!({"action": "status", "name": "Served"}));
    assert_eq!(status["playlists"][0]["item_count"], json!(1));

    let played = tool_call(port, &key, "library_playlists", json!({"action": "play", "name": "Served"}));
    assert_eq!(played["playlist"], json!("Served"));
    assert_eq!(played["item"]["path"], json!(one.to_string_lossy()));

    let two = root.join("two.mp4");
    write_movie(&two, 2);
    let gone = root.join("missing.mp4");
    let call = |args| tool_call(port, &key, "library_playlists", args);
    call(json!({"action":"add_item","name":"Served","items":[gone,{"path":two}]}));
    let next = call(json!({"action":"next"}));
    assert_eq!(next["item"]["path"], json!(two));
    assert_eq!(next["skipped"][0]["path"], json!(gone));
    call(json!({"action":"duplicate","name":"Served","new_name":"Earlier"}));
    call(json!({"action":"move_playlist","name":"Earlier","to":0}));
    let status = cli_ok(&data, json!({"action":"status"}));
    assert_eq!(status["playlists"][0]["name"],"Earlier");
    assert_eq!(status["active"]["item"]["path"], json!(two));

    // A field the action does not read is refused by the served surface too.
    let refused = rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name": "library_playlists", "arguments": {"action": "stop", "name": "Served"}}),
    );
    assert_eq!(refused["result"]["isError"], json!(true), "{refused}");
}
