use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn scratch(tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!(
            "scene-collections-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn cli_error(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
    String::from_utf8_lossy(&output.stderr).trim().to_owned()
}

fn scene_op(dir: &Path, request: Value) -> Value {
    cli(dir, &["--scene-collections", &request.to_string()])
}

fn scene_error(dir: &Path, request: Value) -> String {
    cli_error(dir, &["--scene-collections", &request.to_string()])
}

fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn obs_collection_fixture(missing_media: &Path, missing_lut: &Path) -> Value {
    json!({
        "current_scene": "Live",
        "current_program_scene": "Live",
        "scene_order": [{"name": "BRB"}, {"name": "Live"}],
        "current_transitions": {
            "Fade": {"name": "fade", "duration": 300},
            "Cut": {"name": "cut", "duration": 0},
            "current_scene_transition": "Fade"
        },
        "transitions": [
            {"name": "Fade", "id": "fade_transition", "settings": {"duration": 300}}
        ],
        "hotkeys": {
            "OBSBasic.StartStreaming": [{"key": "Ctrl+F1"}],
            "OBSBasic.StopStreaming": [{"key": "Ctrl+F2"}]
        },
        "sources": [
            {
                "id": "scene",
                "name": "Live",
                "versioned_id": "scene",
                "settings": {
                    "id_counter": 3,
                    "items": [
                        {
                            "name": "Display",
                            "id": 1,
                            "visible": true,
                            "pos": {"x": 120, "y": 80},
                            "scale": {"x": 1.5, "y": 1.5},
                            "rot": 45.5,
                            "crop_left": 2,
                            "crop_top": 3,
                            "crop_right": 4,
                            "crop_bottom": 5,
                            "bounds": {"x": 1920, "y": 1080},
                            "custom": "kept"
                        },
                        {
                            "name": "Clip",
                            "id": 2,
                            "visible": false,
                            "pos": {"x": 10, "y": 20},
                            "scale": {"x": 0.5, "y": 0.5},
                            "rot": 0
                        },
                        {
                            "name": "Overlay",
                            "id": 3,
                            "visible": true,
                            "pos": {"x": 300, "y": 200},
                            "scale": {"x": 1.0, "y": 1.0},
                            "rot": 0
                        }
                    ]
                },
                "hotkeys": {}
            },
            {
                "id": "scene",
                "name": "BRB",
                "versioned_id": "scene",
                "settings": {"id_counter": 0, "items": [], "width": 1280, "height": 720},
                "hotkeys": {}
            },
            {
                "id": "monitor_capture",
                "name": "Display",
                "versioned_id": "monitor_capture",
                "settings": {"monitor": 0, "capture_cursor": true},
                "filters": [
                    {
                        "name": "LUT",
                        "id": "lut_filter",
                        "enabled": true,
                        "settings": {"lut": path_text(missing_lut)}
                    }
                ]
            },
            {
                "id": "ffmpeg_source",
                "name": "Clip",
                "versioned_id": "ffmpeg_source",
                "settings": {"local_file": path_text(missing_media), "looping": true},
                "hotkeys": {
                    "OBSBasic.StartReplayBuffer": [{"key": "Ctrl+F5"}]
                }
            },
            {
                "id": "browser_source",
                "name": "Overlay",
                "versioned_id": "browser_source",
                "settings": {"url": "https://example.invalid/scene", "width": 800, "height": 200},
                "filters": [
                    {"name": "Color", "id": "color_filter", "settings": {"color": 4278190080u64}}
                ]
            }
        ]
    })
}

#[test]
fn cli_collection_crud_obs_roundtrip_and_profiles() {
    let dir = scratch("crud");
    let collection_dir = path_text(&dir.join("collections"));
    let obs_path = dir.join("realistic-obs.json");
    let missing_media = dir.join("missing/show-clip.mp4");
    let missing_lut = dir.join("missing/cine.cube");
    write_json(
        &obs_path,
        &obs_collection_fixture(&missing_media, &missing_lut),
    );

    // Import the realistic OBS document under a chosen name.
    let imported = scene_op(
        &dir,
        json!({
            "action": "import",
            "path": path_text(&obs_path),
            "name": "Broadcast",
            "directory": collection_dir
        }),
    );
    assert_eq!(imported["format"], "obs-studio.scene-collection");
    assert_eq!(imported["name"], "Broadcast");
    assert_eq!(imported["scenes"], 2);
    assert_eq!(imported["sources"], 3);
    let unmapped = imported["unmapped_sources"].as_array().unwrap();
    assert_eq!(unmapped.len(), 1);
    assert_eq!(unmapped[0]["name"], "Overlay");
    assert_eq!(unmapped[0]["source_id"], "browser_source");
    assert_eq!(unmapped[0]["scene"], "Live");
    assert_eq!(imported["unassigned_sources"].as_array().unwrap().len(), 0);

    // Import refuses to replace an existing collection unless asked.
    let duplicate_import = scene_error(
        &dir,
        json!({
            "action": "import",
            "path": path_text(&obs_path),
            "name": "Broadcast",
            "directory": collection_dir
        }),
    );
    assert!(duplicate_import.contains("already exists"), "{duplicate_import}");
    let overwritten = scene_op(
        &dir,
        json!({
            "action": "import",
            "path": path_text(&obs_path),
            "name": "Broadcast",
            "overwrite": true,
            "directory": collection_dir
        }),
    );
    assert_eq!(overwritten["name"], "Broadcast");

    // List and show read the stored document.
    let listed = scene_op(&dir, json!({"action": "list", "directory": collection_dir}));
    assert_eq!(listed["count"], 1);
    assert_eq!(listed["collections"][0]["name"], "Broadcast");
    let shown = scene_op(
        &dir,
        json!({"action": "show", "collection": "Broadcast", "directory": collection_dir}),
    );
    assert_eq!(shown["collection"]["format"], "disc-library.scene-collection");
    assert_eq!(shown["active_scene"], "Live");
    let scenes = shown["collection"]["scenes"].as_array().unwrap();
    assert_eq!(scenes[0]["name"], "BRB");
    assert_eq!(scenes[1]["name"], "Live");
    let items = scenes[1]["items"].as_array().unwrap();
    assert_eq!(items.len(), 3);
    assert_eq!(items[0]["name"], "Display");
    assert_eq!(items[0]["kind"], "screen");
    assert_eq!(items[0]["position"], json!([120.0, 80.0]));
    assert_eq!(items[0]["rotation"], 45.5);
    assert_eq!(items[0]["crop"]["left"], 2);
    assert_eq!(items[0]["crop"]["bottom"], 5);
    assert_eq!(items[0]["item_preserved"]["custom"], "kept");
    assert_eq!(items[1]["visible"], false);
    assert_eq!(items[2]["kind"], "unrecorded");
    assert_eq!(items[2]["source_id"], "browser_source");
    let transitions = shown["collection"]["transitions"].as_array().unwrap();
    assert!(transitions.iter().any(|entry| entry["slot"] == "Fade" && entry["kind"] == "fade"));
    assert_eq!(shown["collection"]["active_transition"], "Fade");
    let hotkeys = shown["collection"]["hotkeys"].as_array().unwrap();
    assert!(hotkeys.iter().any(|entry| entry["target"] == "OBSBasic.StartStreaming" && entry["key"] == "Ctrl+F1"));

    // Export native and OBS JSON, and check both files.
    let native_path = dir.join("broadcast.native.json");
    let native = scene_op(
        &dir,
        json!({
            "action": "export",
            "collection": "Broadcast",
            "path": path_text(&native_path),
            "format": "native",
            "directory": collection_dir
        }),
    );
    assert_eq!(native["format"], "disc-library.scene-collection");
    assert!(native_path.is_file());
    let native_doc: Value = serde_json::from_slice(&fs::read(&native_path).unwrap()).unwrap();
    assert_eq!(native_doc["format"], "disc-library.scene-collection");
    assert_eq!(native_doc["version"], 1);

    let obs_out = dir.join("broadcast.obs.json");
    let exported = scene_op(
        &dir,
        json!({
            "action": "export",
            "collection": "Broadcast",
            "path": path_text(&obs_out),
            "format": "obs_json",
            "directory": collection_dir
        }),
    );
    assert_eq!(exported["format"], "obs-studio.scene-collection");
    assert_eq!(exported["sha256"].as_str().unwrap().len(), 64);
    let obs_doc: Value = serde_json::from_slice(&fs::read(&obs_out).unwrap()).unwrap();
    assert_eq!(obs_doc["current_scene"], "Live");
    assert_eq!(obs_doc["current_program_scene"], "Live");
    assert_eq!(obs_doc["scene_order"], json!([{"name":"BRB"},{"name":"Live"}]));
    assert_eq!(obs_doc["current_transitions"]["Fade"]["name"], "fade");
    assert_eq!(obs_doc["current_transitions"]["Fade"]["duration"], 300);
    assert_eq!(obs_doc["hotkeys"]["OBSBasic.StartStreaming"][0]["key"], "Ctrl+F1");
    let sources = obs_doc["sources"].as_array().unwrap();
    let live = sources
        .iter()
        .find(|source| source["name"] == "Live" && source["versioned_id"] == "scene")
        .unwrap();
    let live_items = live["settings"]["items"].as_array().unwrap();
    let display_item = live_items.iter().find(|item| item["name"] == "Display").unwrap();
    assert_eq!(display_item["pos"]["x"], 120.0);
    assert_eq!(display_item["pos"]["y"], 80.0);
    assert_eq!(display_item["rot"], 45.5);
    assert_eq!(display_item["crop_left"], 2);
    assert_eq!(display_item["crop_bottom"], 5);
    assert_eq!(display_item["visible"], true);
    assert_eq!(display_item["custom"], "kept");
    assert_eq!(display_item["scale"]["x"], 1.5);
    let clip = live_items.iter().find(|item| item["name"] == "Clip").unwrap();
    assert_eq!(clip["visible"], false);
    let browser = sources
        .iter()
        .find(|source| source["name"] == "Overlay")
        .unwrap();
    assert_eq!(browser["id"], "browser_source");
    assert_eq!(browser["versioned_id"], "browser_source");
    assert_eq!(browser["settings"]["url"], "https://example.invalid/scene");
    assert_eq!(browser["filters"][0]["name"], "Color");
    let clip_source = sources
        .iter()
        .find(|source| source["name"] == "Clip" && source["versioned_id"] == "ffmpeg_source")
        .unwrap();
    assert_eq!(clip_source["settings"]["local_file"], path_text(&missing_media));
    assert_eq!(clip_source["hotkeys"]["OBSBasic.StartReplayBuffer"][0]["key"], "Ctrl+F5");

    // The re-exported OBS document imports again without loss.
    let reimport = scene_op(
        &dir,
        json!({
            "action": "import",
            "path": path_text(&obs_out),
            "name": "Reimported",
            "directory": collection_dir
        }),
    );
    assert_eq!(reimport["scenes"], 2);
    assert_eq!(reimport["sources"], 3);
    assert_eq!(reimport["unmapped_sources"].as_array().unwrap().len(), 1);

    // Duplicate, rename, delete, with collisions refused.
    let duplicated = scene_op(
        &dir,
        json!({
            "action": "duplicate",
            "collection": "Broadcast",
            "new_name": "Broadcast Copy",
            "directory": collection_dir
        }),
    );
    assert_eq!(duplicated["name"], "Broadcast Copy");
    let collision = scene_error(
        &dir,
        json!({
            "action": "duplicate",
            "collection": "Broadcast",
            "new_name": "Broadcast Copy",
            "directory": collection_dir
        }),
    );
    assert!(collision.contains("already exists"), "{collision}");
    let renamed = scene_op(
        &dir,
        json!({
            "action": "rename",
            "collection": "Broadcast Copy",
            "new_name": "Final Cut",
            "directory": collection_dir
        }),
    );
    assert_eq!(renamed["name"], "Final Cut");
    assert!(!dir.join("collections/Broadcast Copy.json").exists());
    assert!(dir.join("collections/Final Cut.json").is_file());
    let deleted = scene_op(
        &dir,
        json!({"action": "delete", "collection": "Final Cut", "directory": collection_dir}),
    );
    assert_eq!(deleted["removed"], true);
    let missing_show = scene_error(
        &dir,
        json!({"action": "show", "collection": "Final Cut", "directory": collection_dir}),
    );
    assert!(missing_show.contains("does not exist"), "{missing_show}");

    // Invalid input is refused rather than ignored.
    let unknown = scene_error(
        &dir,
        json!({"action": "list", "directory": collection_dir, "bogus": 1}),
    );
    assert!(unknown.contains("Unknown scene_collections field 'bogus'"), "{unknown}");
    let bad_action = scene_error(
        &dir,
        json!({"action": "explode", "directory": collection_dir}),
    );
    assert!(bad_action.contains("not one of"), "{bad_action}");
    let bad_format = scene_error(
        &dir,
        json!({
            "action": "export",
            "collection": "Broadcast",
            "path": path_text(&dir.join("bad.out")),
            "format": "xml",
            "directory": collection_dir
        }),
    );
    assert!(bad_format.contains("not one of native or obs_json"), "{bad_format}");

    // Profile import, list, apply, detach-on-collection, and export.
    let profile_in = dir.join("stream-profile.json");
    write_json(
        &profile_in,
        &json!({
            "Video": {"BaseResolutionX": 2560, "BaseResolutionY": 1440, "FPSNum": 60, "FPSDen": 1},
            "Audio": {"SampleRate": 48000, "ChannelCount": 2, "Track1": true, "Track2": false},
            "SimpleOutput": {"VBitrate": 6000, "EncoderId": "x264", "Preset": "veryfast"},
            "Output": {"RecFilePath": "/outputs", "RecFormat": "mkv", "KeepFile": true}
        }),
    );
    let imported_profile = scene_op(
        &dir,
        json!({
            "action": "profiles_import",
            "path": path_text(&profile_in),
            "name": "Streaming 1440p",
            "directory": collection_dir
        }),
    );
    assert_eq!(imported_profile["name"], "Streaming 1440p");
    assert_eq!(imported_profile["profile"]["video"]["width"], 2560);
    assert_eq!(imported_profile["profile"]["video"]["height"], 1440);
    assert_eq!(imported_profile["profile"]["video"]["frame_rate_numerator"], 60);
    assert_eq!(imported_profile["profile"]["audio"]["sample_rate_hz"], 48000);
    assert_eq!(imported_profile["profile"]["audio"]["channels"], 2);
    assert_eq!(imported_profile["profile"]["audio"]["tracks"], json!([1]));
    assert_eq!(imported_profile["profile"]["encoder"]["codec"], "x264");
    assert_eq!(imported_profile["profile"]["encoder"]["video_bitrate_kbps"], 6000);
    assert_eq!(imported_profile["profile"]["encoder"]["preset"], "veryfast");
    assert_eq!(imported_profile["profile"]["output"]["directory"], "/outputs");
    let profile_dup = scene_error(
        &dir,
        json!({
            "action": "profiles_import",
            "path": path_text(&profile_in),
            "name": "Streaming 1440p",
            "directory": collection_dir
        }),
    );
    assert!(profile_dup.contains("already exists"), "{profile_dup}");

    let profiles = scene_op(
        &dir,
        json!({"action": "profiles_list", "directory": collection_dir}),
    );
    assert_eq!(profiles["count"], 1);
    assert_eq!(profiles["profiles"][0]["name"], "Streaming 1440p");

    let applied = scene_op(
        &dir,
        json!({
            "action": "profiles_apply",
            "collection": "Broadcast",
            "profile": "Streaming 1440p",
            "directory": collection_dir
        }),
    );
    assert_eq!(applied["active_profile"], "Streaming 1440p");
    assert_eq!(applied["video"]["width"], 2560);
    let shown_after = scene_op(
        &dir,
        json!({"action": "show", "collection": "Broadcast", "directory": collection_dir}),
    );
    assert_eq!(shown_after["active_profile"], "Streaming 1440p");
    assert_eq!(shown_after["collection"]["active_profile"], "Streaming 1440p");
    let embedded_profiles = shown_after["collection"]["profiles"].as_array().unwrap();
    assert_eq!(embedded_profiles.len(), 1);
    assert_eq!(embedded_profiles[0]["name"], "Streaming 1440p");
    assert_eq!(embedded_profiles[0]["encoder"]["video_bitrate_kbps"], 6000);

    let profile_obs = dir.join("streaming.obs.json");
    let exported_profile = scene_op(
        &dir,
        json!({
            "action": "profiles_export",
            "profile": "Streaming 1440p",
            "path": path_text(&profile_obs),
            "format": "obs_json",
            "directory": collection_dir
        }),
    );
    assert_eq!(exported_profile["format"], "obs-studio.profile");
    let profile_doc: Value = serde_json::from_slice(&fs::read(&profile_obs).unwrap()).unwrap();
    assert_eq!(profile_doc["Video"]["BaseResolutionX"], 2560);
    assert_eq!(profile_doc["Audio"]["SampleRate"], 48000);
    assert_eq!(profile_doc["SimpleOutput"]["VBitrate"], 6000);
    assert_eq!(profile_doc["Output"]["RecFormat"], "mkv");
    assert_eq!(profile_doc["Output"]["KeepFile"], true);

    let profile_native = dir.join("streaming.native.json");
    let native_profile = scene_op(
        &dir,
        json!({
            "action": "profiles_export",
            "profile": "Streaming 1440p",
            "path": path_text(&profile_native),
            "format": "native",
            "directory": collection_dir
        }),
    );
    assert_eq!(native_profile["format"], "disc-library.profile");
    let profile_native_doc: Value =
        serde_json::from_slice(&fs::read(&profile_native).unwrap()).unwrap();
    assert_eq!(profile_native_doc["name"], "Streaming 1440p");

    // A profile document cannot be imported as a scene collection.
    let wrong_kind = scene_error(
        &dir,
        json!({
            "action": "import",
            "path": path_text(&profile_native),
            "directory": collection_dir
        }),
    );
    assert!(wrong_kind.contains("profile"), "{wrong_kind}");

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn missing_file_detector_and_relinker_repair_and_report() {
    let dir = scratch("relink");
    let collection_dir = path_text(&dir.join("collections"));
    let obs_path = dir.join("show.json");
    let missing_media = dir.join("old-location/show-clip.mp4");
    let missing_lut = dir.join("old-location/cine.cube");
    write_json(
        &obs_path,
        &obs_collection_fixture(&missing_media, &missing_lut),
    );
    scene_op(
        &dir,
        json!({
            "action": "import",
            "path": path_text(&obs_path),
            "name": "Show",
            "directory": collection_dir
        }),
    );

    // Candidate files under a recursive search folder keyed by file names.
    let search = dir.join("search-root");
    let nested = search.join("nested");
    fs::create_dir_all(&nested).unwrap();
    fs::write(nested.join("show-clip.mp4"), b"video").unwrap();
    let replacement_lut = dir.join("replacement.cube");
    fs::write(&replacement_lut, b"cube").unwrap();

    let report = scene_op(
        &dir,
        json!({
            "action": "detect_missing",
            "collection": "Show",
            "search_folder": path_text(&search),
            "directory": collection_dir
        }),
    );
    assert_eq!(report["all_present"], false);
    assert_eq!(report["count"], 2);
    let missing = report["missing"].as_array().unwrap();
    let clip = missing.iter().find(|entry| entry["source"] == "Clip").unwrap();
    assert_eq!(clip["scene"], "Live");
    assert_eq!(clip["kind"], "media");
    assert_eq!(clip["field"], "settings.local_file");
    assert_eq!(clip["path"], path_text(&missing_media));
    assert_eq!(clip["candidate"], path_text(&nested.join("show-clip.mp4")));
    let lut = missing.iter().find(|entry| entry["source"] == "Display").unwrap();
    assert_eq!(lut["field"], "filters[0].settings.lut");
    assert_eq!(lut["path"], path_text(&missing_lut));
    assert!(lut.get("candidate").is_none());

    // Dry run reports without modifying the document.
    let before = fs::read_to_string(dir.join("collections/Show.json")).unwrap();
    let dry = scene_op(
        &dir,
        json!({
            "action": "relink",
            "collection": "Show",
            "search_folder": path_text(&search),
            "replacements": {path_text(&missing_lut): path_text(&replacement_lut)},
            "dry_run": true,
            "directory": collection_dir
        }),
    );
    assert_eq!(dry["dry_run"], true);
    assert_eq!(dry["fixed_count"], 2);
    assert!(dry["saved"].is_null());
    assert_eq!(
        before,
        fs::read_to_string(dir.join("collections/Show.json")).unwrap()
    );

    // Real relink repairs named replacements and folder-search matches.
    let repaired = scene_op(
        &dir,
        json!({
            "action": "relink",
            "collection": "Show",
            "search_folder": path_text(&search),
            "replacements": {path_text(&missing_lut): path_text(&replacement_lut)},
            "directory": collection_dir
        }),
    );
    assert_eq!(repaired["fixed_count"], 2);
    assert_eq!(repaired["remaining_count"], 0);
    assert_eq!(repaired["refused"].as_array().unwrap().len(), 0);
    assert!(repaired["saved"].as_str().unwrap().ends_with("Show.json"));
    let relinked = repaired["relinked"].as_array().unwrap();
    let clip_fix = relinked.iter().find(|entry| entry["source"] == "Clip").unwrap();
    assert_eq!(clip_fix["method"], "folder search");
    assert_eq!(clip_fix["to"], path_text(&nested.join("show-clip.mp4")));
    let lut_fix = relinked.iter().find(|entry| entry["source"] == "Display").unwrap();
    assert_eq!(lut_fix["method"], "named");
    assert_eq!(lut_fix["to"], path_text(&replacement_lut));

    let after = scene_op(
        &dir,
        json!({"action": "detect_missing", "collection": "Show", "directory": collection_dir}),
    );
    assert_eq!(after["all_present"], true);
    assert_eq!(after["count"], 0);
    let stored = fs::read_to_string(dir.join("collections/Show.json")).unwrap();
    assert!(stored.contains(&path_text(&nested.join("show-clip.mp4")).replace('/', "\\/")) || stored.contains(&path_text(&nested.join("show-clip.mp4"))));
    assert!(stored.contains(&path_text(&replacement_lut).replace('/', "\\/")) || stored.contains(&path_text(&replacement_lut)));

    // A replacement path that does not exist is refused and stays missing,
    // and a path with no candidate is still reported.
    let still_missing = dir.join("still-missing.mp4");
    let doc: Value = serde_json::from_str(&stored).unwrap();
    let mut raw = doc.clone();
    raw["scenes"][1]["items"][1]["settings"]["local_file"] = json!(path_text(&still_missing));
    fs::write(
        dir.join("collections/Show.json"),
        serde_json::to_vec_pretty(&raw).unwrap(),
    )
    .unwrap();
    let refused = scene_op(
        &dir,
        json!({
            "action": "relink",
            "collection": "Show",
            "replacements": {path_text(&still_missing): path_text(&dir.join("absent.mp4"))},
            "directory": collection_dir
        }),
    );
    assert_eq!(refused["fixed_count"], 0);
    assert_eq!(refused["remaining_count"], 1);
    let refused_paths = refused["refused"].as_array().unwrap();
    assert_eq!(refused_paths.len(), 1);
    assert!(refused_paths[0].as_str().unwrap().contains("absent.mp4"));
    assert_eq!(refused["still_missing"][0]["path"], path_text(&still_missing));
    assert_eq!(refused["still_missing"][0]["source"], "Clip");

    // A named replacement to an existing file completes the repair.
    let replacement_media = dir.join("replacement.mp4");
    fs::write(&replacement_media, b"video").unwrap();
    let fixed = scene_op(
        &dir,
        json!({
            "action": "relink",
            "collection": "Show",
            "replacements": {path_text(&still_missing): path_text(&replacement_media)},
            "directory": collection_dir
        }),
    );
    assert_eq!(fixed["fixed_count"], 1);
    assert_eq!(fixed["remaining_count"], 0);
    let final_report = scene_op(
        &dir,
        json!({"action": "detect_missing", "collection": "Show", "directory": collection_dir}),
    );
    assert_eq!(final_report["all_present"], true);

    fs::remove_dir_all(&dir).unwrap();
}

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Rpc {
    addr: String,
    key: String,
}

impl Rpc {
    fn start(dir: &Path) -> (Server, Rpc) {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut server = Server(
            process(dir)
                .args(["--serve", &port.to_string()])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let mut endpoint = String::new();
        BufReader::new(server.0.stdout.take().unwrap())
            .read_line(&mut endpoint)
            .unwrap();
        let addr = format!("127.0.0.1:{port}");
        assert_eq!(endpoint.trim(), format!("http://{addr}/mcp"));
        let key = fs::read_to_string(dir.join("harness-v2.key")).unwrap();
        (
            server,
            Rpc {
                addr,
                key: key.trim().to_owned(),
            },
        )
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key,
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let reply: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert!(reply.get("error").is_none(), "RPC error: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, args: Value) -> Value {
        self.rpc("tools/call", json!({"name": name, "arguments": args}))
    }
}

#[test]
fn settings_persist_and_are_honored_by_cli_rpc_and_gui_contract() {
    let dir = scratch("settings");
    let custom = dir.join("custom-collections");
    let search = dir.join("relink-root");
    let nested = search.join("deep");
    fs::create_dir_all(&custom).unwrap();
    fs::create_dir_all(&nested).unwrap();
    fs::write(nested.join("show-clip.mp4"), b"video").unwrap();
    let replacement_lut = dir.join("lut.cube");
    fs::write(&replacement_lut, b"cube").unwrap();
    fs::write(
        dir.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .unwrap();

    // Registry descriptors exist with the documented validation and defaults.
    let described = cli(&dir, &["--settings-describe"]);
    let entries = described.as_array().unwrap();
    let describe = |key: &str| -> Value {
        entries
            .iter()
            .find(|entry| entry["key"] == key)
            .unwrap_or_else(|| panic!("setting {key} is registered: {entries:?}"))
            .clone()
    };
    assert_eq!(describe("scene_collections.directory")["unit"], "path");
    assert_eq!(describe("scene_collections.relink_search_folder")["unit"], "path");
    assert_eq!(describe("scene_collections.export_format")["value"], "native");
    assert_eq!(
        describe("scene_collections.export_format")["unit"],
        "choice"
    );
    let ops = described.as_array().unwrap();
    assert!(ops.iter().any(|entry| entry["key"] == "scene_collections"));

    // Persist each setting through CLI and reject invalid choices.
    let settings: [(&str, String); 4] = [
        ("scene_collections.directory", path_text(&custom)),
        ("scene_collections.export_format", "obs_json".to_owned()),
        ("scene_collections.relink_search_folder", path_text(&search)),
        ("scene_collections.active_profile", "Streaming 1440p".to_owned()),
    ];
    for (key, value) in &settings {
        let out = cli(&dir, &["--settings-set", &format!("{key}={value}")]);
        assert_eq!(out["value"], *value, "{key}");
        let got = cli(&dir, &["--settings-get", key]);
        assert_eq!(got["value"], *value, "{key}");
        assert_eq!(got["origin"], "user override", "{key}");
    }
    let invalid = cli_error(&dir, &["--settings-set", "scene_collections.export_format=pdf"]);
    assert!(invalid.contains("native") && invalid.contains("obs_json"), "{invalid}");
    assert_eq!(
        cli(&dir, &["--settings-get", "scene_collections.export_format"])["value"],
        "obs_json"
    );

    // CLI import without a directory lands in the configured folder, and
    // export without a format uses the configured OBS JSON format.
    let obs_path = dir.join("obs.json");
    let missing_media = dir.join("old/show-clip.mp4");
    let missing_lut = dir.join("old/cine.cube");
    write_json(
        &obs_path,
        &obs_collection_fixture(&missing_media, &missing_lut),
    );
    let imported = cli(
        &dir,
        &[
            "--scene-collections",
            &json!({"action": "import", "path": path_text(&obs_path), "name": "Auto"}).to_string(),
        ],
    );
    assert_eq!(imported["saved"], path_text(&custom.join("Auto.json")));
    assert!(custom.join("Auto.json").is_file());

    // Show, detect_missing and export use active_collection and settings.
    cli(
        &dir,
        &["--settings-set", "scene_collections.active_collection=Auto"],
    );
    let shown = cli(&dir, &["--scene-collections", r#"{"action":"show"}"#]);
    assert_eq!(shown["name"], "Auto");
    let missing = cli(
        &dir,
        &["--scene-collections", r#"{"action":"detect_missing"}"#],
    );
    assert_eq!(missing["collection"], "Auto");
    assert_eq!(missing["search_folder"], path_text(&search));
    let clip = missing["missing"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["source"] == "Clip")
        .unwrap();
    assert_eq!(clip["candidate"], path_text(&nested.join("show-clip.mp4")));
    let auto_export = dir.join("auto-export.json");
    let exported = cli(
        &dir,
        &[
            "--scene-collections",
            &json!({"action": "export", "path": path_text(&auto_export)}).to_string(),
        ],
    );
    assert_eq!(exported["format"], "obs-studio.scene-collection");
    let export_doc: Value = serde_json::from_slice(&fs::read(&auto_export).unwrap()).unwrap();
    assert!(export_doc["sources"].is_array());

    // The operation form is a real dzv3 widget with a valid digest, the
    // scene_collections fields, and action choices the UI and RPC share.
    let widget_text = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("design/widgets/widget.disc-library.operations.dzv3"),
    )
    .unwrap();
    let widget: Value = serde_json::from_str(&widget_text).unwrap();
    let digest = widget["content_digest"].as_str().unwrap().to_owned();
    let mut canonical = widget.as_object().unwrap().clone();
    canonical.remove("content_digest");
    let canonical_text = serde_json::to_string(&Value::Object(canonical)).unwrap();
    let sha = {
        use sha2::{Digest, Sha256};
        format!("sha256:{:x}", Sha256::digest(canonical_text.as_bytes()))
    };
    assert_eq!(digest, sha, "widget content_digest is stale");
    let control = &widget["controls"]["scene_collections"];
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_str().unwrap())
        .collect();
    for action in [
        "list",
        "show",
        "export",
        "import",
        "duplicate",
        "rename",
        "delete",
        "switch",
        "detect_missing",
        "relink",
        "profiles_list",
        "profiles_export",
        "profiles_import",
        "profiles_apply",
    ] {
        assert!(actions.contains(&action), "widget action {action} missing");
    }
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_str().unwrap())
        .collect();
    for field in [
        "directory:path",
        "collection:text",
        "profile:text",
        "path:path",
        "format:choice:native|obs_json",
        "search_folder:path",
    ] {
        assert!(fields.contains(&field), "widget field {field} missing");
    }
    {
        // RPC list advertises scene_collections with the same actions.
        let (_server, rpc) = Rpc::start(&dir);
        let tools = rpc.rpc("tools/list", json!({}));
        let tools = tools["tools"].as_array().unwrap();
        let tool = tools
            .iter()
            .find(|tool| tool["name"] == "scene_collections")
            .expect("scene_collections tool is listed");
        let enum_actions: Vec<&str> = tool["inputSchema"]["properties"]["action"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry.as_str().unwrap())
            .collect();
        for action in &actions {
            assert!(enum_actions.contains(action), "RPC action {action} missing");
        }
        assert!(tool["inputSchema"]["properties"]["format"].is_object());
        assert!(tool["inputSchema"]["properties"]["search_folder"].is_object());

        // RPC settings_set/get persist and validate the same keys.
        let set = rpc.call(
            "settings_set",
            json!({"key": "scene_collections.active_profile", "value": "Rpc Profile"}),
        );
        assert_eq!(set["isError"], false, "{set}");
        let got = rpc.call(
            "settings_get",
            json!({"key": "scene_collections.active_profile"}),
        );
        assert_eq!(got["structuredContent"]["value"], "Rpc Profile");
        let bad = rpc.call(
            "settings_set",
            json!({"key": "scene_collections.export_format", "value": "xml"}),
        );
        assert_eq!(bad["isError"], true, "{bad}");

        // RPC operations accept both the JSON input envelope and direct args.
        let listed = rpc.call("scene_collections", json!({"action": "list"}));
        assert_eq!(listed["isError"], false, "{listed}");
        assert_eq!(listed["structuredContent"]["count"], 1);
        assert_eq!(listed["structuredContent"]["collections"][0]["name"], "Auto");
        let missing_rpc = rpc.call(
            "scene_collections",
            json!({"input": r#"{"action":"detect_missing","collection":"Auto"}"#}),
        );
        assert_eq!(missing_rpc["isError"], false, "{missing_rpc}");
        assert_eq!(missing_rpc["structuredContent"]["collection"], "Auto");
        assert_eq!(missing_rpc["structuredContent"]["count"], 2);
        let exported_rpc = rpc.call(
            "scene_collections",
            json!({"action": "export", "collection": "Auto", "path": path_text(&dir.join("rpc-export.json"))}),
        );
        assert_eq!(exported_rpc["isError"], false, "{exported_rpc}");
        assert_eq!(exported_rpc["structuredContent"]["format"], "obs-studio.scene-collection");
        let bad_rpc = rpc.call(
            "scene_collections",
            json!({"action": "list", "bogus": true}),
        );
        assert_eq!(bad_rpc["isError"], true, "{bad_rpc}");
        assert!(bad_rpc.to_string().contains("Unknown scene_collections field"));

        // Switching through RPC updates the persisted active collection and
        // loads the imported scenes into the live studio scene set.
        let switched = rpc.call(
            "scene_collections",
            json!({"action": "switch", "collection": "Auto"}),
        );
        assert_eq!(switched["isError"], false, "{switched}");
        assert_eq!(switched["structuredContent"]["name"], "Auto");
        let active = rpc.call(
            "settings_get",
            json!({"key": "scene_collections.active_collection"}),
        );
        assert_eq!(active["structuredContent"]["value"], "Auto");
        let status = rpc.call("studio_status", json!({}));
        assert_eq!(status["isError"], false, "{status}");
        let scene_state = &status["structuredContent"]["scene"];
        let names: Vec<&str> = scene_state["scenes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|scene| scene["name"].as_str().unwrap())
            .collect();
        assert!(names.contains(&"Live"), "{names:?}");
        assert!(names.contains(&"BRB"), "{names:?}");
        let live = scene_state["scenes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|scene| scene["name"] == "Live")
            .unwrap();
        let layers = live["layers"].as_array().unwrap();
        assert!(layers.iter().any(|layer| layer["name"] == "Display" && layer["kind"] == "screen"));
        assert!(layers.iter().any(|layer| layer["name"] == "Clip" && layer["visible"] == false));

        // Renaming the active collection keeps the setting consistent.
        let renamed = rpc.call(
            "scene_collections",
            json!({"action": "rename", "collection": "Auto", "new_name": "Auto Renamed"}),
        );
        assert_eq!(renamed["isError"], false, "{renamed}");
        let active = rpc.call(
            "settings_get",
            json!({"key": "scene_collections.active_collection"}),
        );
        assert_eq!(active["structuredContent"]["value"], "Auto Renamed");
        // Deleting the active collection clears the active setting.
        let deleted = rpc.call(
            "scene_collections",
            json!({"action": "delete", "collection": "Auto Renamed"}),
        );
        assert_eq!(deleted["isError"], false, "{deleted}");
        let active = rpc.call(
            "settings_get",
            json!({"key": "scene_collections.active_collection"}),
        );
        assert_eq!(active["structuredContent"]["value"], "");
    }
    fs::remove_dir_all(&dir).unwrap();
}
