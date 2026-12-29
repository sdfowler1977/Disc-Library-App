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
        .join("bloat")
        .join("tmp")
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
    assert_eq!(imported["format"], "interchange.scene-collection");
    assert_eq!(imported["name"], "Broadcast");
    assert_eq!(imported["scenes"], 2);
    assert_eq!(imported["sources"], 3);
    let unmapped = imported["unmapped_sources"].as_array().unwrap();
    assert_eq!(
        unmapped.len(),
        0,
        "browser_source must be mapped on import, not unmapped: {unmapped:?}"
    );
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
    assert!(
        duplicate_import.contains("already exists"),
        "{duplicate_import}"
    );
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
    assert_eq!(
        shown["collection"]["format"],
        "disc-library.scene-collection"
    );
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
    assert_eq!(items[2]["kind"], "browser");
    assert_eq!(items[2]["source_id"], "browser_source");
    let transitions = shown["collection"]["transitions"].as_array().unwrap();
    assert!(transitions
        .iter()
        .any(|entry| entry["slot"] == "Fade" && entry["kind"] == "fade"));
    assert_eq!(shown["collection"]["active_transition"], "Fade");
    let hotkeys = shown["collection"]["hotkeys"].as_array().unwrap();
    assert!(hotkeys
        .iter()
        .any(|entry| entry["target"] == "OBSBasic.StartStreaming" && entry["key"] == "Ctrl+F1"));

    // Export native and OBS JSON, and check both files.
    let studio_path = dir.join("broadcast.studio.json");
    let studio = scene_op(
        &dir,
        json!({
            "action": "export",
            "collection": "Broadcast",
            "path": path_text(&studio_path),
            "format": "studio_json",
            "directory": collection_dir
        }),
    );
    assert_eq!(studio["format"], "disc-library.scene-collection");
    assert!(studio_path.is_file());
    let studio_doc: Value = serde_json::from_slice(&fs::read(&studio_path).unwrap()).unwrap();
    assert_eq!(studio_doc["format"], "disc-library.scene-collection");
    assert_eq!(studio_doc["version"], 1);

    let obs_out = dir.join("broadcast.interchange.json");
    let exported = scene_op(
        &dir,
        json!({
            "action": "export",
            "collection": "Broadcast",
            "path": path_text(&obs_out),
            "format": "interchange_json",
            "directory": collection_dir
        }),
    );
    assert_eq!(exported["format"], "interchange.scene-collection");
    assert_eq!(exported["sha256"].as_str().unwrap().len(), 64);
    let obs_doc: Value = serde_json::from_slice(&fs::read(&obs_out).unwrap()).unwrap();
    assert_eq!(obs_doc["current_scene"], "Live");
    assert_eq!(obs_doc["current_program_scene"], "Live");
    assert_eq!(
        obs_doc["scene_order"],
        json!([{"name":"BRB"},{"name":"Live"}])
    );
    assert_eq!(obs_doc["current_transitions"]["Fade"]["name"], "fade");
    assert_eq!(obs_doc["current_transitions"]["Fade"]["duration"], 300);
    assert_eq!(
        obs_doc["hotkeys"]["OBSBasic.StartStreaming"][0]["key"],
        "Ctrl+F1"
    );
    let sources = obs_doc["sources"].as_array().unwrap();
    let live = sources
        .iter()
        .find(|source| source["name"] == "Live" && source["versioned_id"] == "scene")
        .unwrap();
    let live_items = live["settings"]["items"].as_array().unwrap();
    let display_item = live_items
        .iter()
        .find(|item| item["name"] == "Display")
        .unwrap();
    assert_eq!(display_item["pos"]["x"], 120.0);
    assert_eq!(display_item["pos"]["y"], 80.0);
    assert_eq!(display_item["rot"], 45.5);
    assert_eq!(display_item["crop_left"], 2);
    assert_eq!(display_item["crop_bottom"], 5);
    assert_eq!(display_item["visible"], true);
    assert_eq!(display_item["custom"], "kept");
    assert_eq!(display_item["scale"]["x"], 1.5);
    let clip = live_items
        .iter()
        .find(|item| item["name"] == "Clip")
        .unwrap();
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
    assert_eq!(
        clip_source["settings"]["local_file"],
        path_text(&missing_media)
    );
    assert_eq!(
        clip_source["hotkeys"]["OBSBasic.StartReplayBuffer"][0]["key"],
        "Ctrl+F5"
    );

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
    assert_eq!(reimport["unmapped_sources"].as_array().unwrap().len(), 0);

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
    assert!(
        unknown.contains("Unknown scene_collections field 'bogus'"),
        "{unknown}"
    );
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
    assert!(
        bad_format.contains("not one of studio_json or interchange_json"),
        "{bad_format}"
    );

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
    assert_eq!(
        imported_profile["profile"]["video"]["frame_rate_numerator"],
        60
    );
    assert_eq!(
        imported_profile["profile"]["audio"]["sample_rate_hz"],
        48000
    );
    assert_eq!(imported_profile["profile"]["audio"]["channels"], 2);
    assert_eq!(imported_profile["profile"]["audio"]["tracks"], json!([1]));
    assert_eq!(imported_profile["profile"]["encoder"]["codec"], "x264");
    assert_eq!(
        imported_profile["profile"]["encoder"]["video_bitrate_kbps"],
        6000
    );
    assert_eq!(imported_profile["profile"]["encoder"]["preset"], "veryfast");
    assert_eq!(
        imported_profile["profile"]["output"]["directory"],
        "/outputs"
    );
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
    assert_eq!(
        shown_after["collection"]["active_profile"],
        "Streaming 1440p"
    );
    let embedded_profiles = shown_after["collection"]["profiles"].as_array().unwrap();
    assert_eq!(embedded_profiles.len(), 1);
    assert_eq!(embedded_profiles[0]["name"], "Streaming 1440p");
    assert_eq!(embedded_profiles[0]["encoder"]["video_bitrate_kbps"], 6000);

    let profile_obs = dir.join("streaming.interchange.json");
    let exported_profile = scene_op(
        &dir,
        json!({
            "action": "profiles_export",
            "profile": "Streaming 1440p",
            "path": path_text(&profile_obs),
            "format": "interchange_json",
            "directory": collection_dir
        }),
    );
    assert_eq!(exported_profile["format"], "interchange.profile");
    let profile_doc: Value = serde_json::from_slice(&fs::read(&profile_obs).unwrap()).unwrap();
    assert_eq!(profile_doc["Video"]["BaseResolutionX"], 2560);
    assert_eq!(profile_doc["Audio"]["SampleRate"], 48000);
    assert_eq!(profile_doc["SimpleOutput"]["VBitrate"], 6000);
    assert_eq!(profile_doc["Output"]["RecFormat"], "mkv");
    assert_eq!(profile_doc["Output"]["KeepFile"], true);

    let profile_studio = dir.join("streaming.studio.json");
    let studio_profile = scene_op(
        &dir,
        json!({
            "action": "profiles_export",
            "profile": "Streaming 1440p",
            "path": path_text(&profile_studio),
            "format": "studio_json",
            "directory": collection_dir
        }),
    );
    assert_eq!(studio_profile["format"], "disc-library.profile");
    let profile_studio_doc: Value =
        serde_json::from_slice(&fs::read(&profile_studio).unwrap()).unwrap();
    assert_eq!(profile_studio_doc["name"], "Streaming 1440p");

    // A profile document cannot be imported as a scene collection.
    let wrong_kind = scene_error(
        &dir,
        json!({
            "action": "import",
            "path": path_text(&profile_studio),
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
    let clip = missing
        .iter()
        .find(|entry| entry["source"] == "Clip")
        .unwrap();
    assert_eq!(clip["scene"], "Live");
    assert_eq!(clip["kind"], "media");
    assert_eq!(clip["field"], "settings.local_file");
    assert_eq!(clip["path"], path_text(&missing_media));
    assert_eq!(clip["candidate"], path_text(&nested.join("show-clip.mp4")));
    let lut = missing
        .iter()
        .find(|entry| entry["source"] == "Display")
        .unwrap();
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
    let clip_fix = relinked
        .iter()
        .find(|entry| entry["source"] == "Clip")
        .unwrap();
    assert_eq!(clip_fix["method"], "folder search");
    assert_eq!(clip_fix["to"], path_text(&nested.join("show-clip.mp4")));
    let lut_fix = relinked
        .iter()
        .find(|entry| entry["source"] == "Display")
        .unwrap();
    assert_eq!(lut_fix["method"], "named");
    assert_eq!(lut_fix["to"], path_text(&replacement_lut));

    let after = scene_op(
        &dir,
        json!({"action": "detect_missing", "collection": "Show", "directory": collection_dir}),
    );
    assert_eq!(after["all_present"], true);
    assert_eq!(after["count"], 0);
    let stored = fs::read_to_string(dir.join("collections").join("Show.json")).unwrap();
    for path in [nested.join("show-clip.mp4"), replacement_lut] {
        assert!(stored.contains(&serde_json::to_string(&path_text(&path)).unwrap()));
    }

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
    assert_eq!(
        refused["still_missing"][0]["path"],
        path_text(&still_missing)
    );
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
        Self::start_with_cwd(dir, None)
    }

    fn start_with_cwd(dir: &Path, cwd: Option<&Path>) -> (Server, Rpc) {
        let mut cmd = process(dir);
        if let Some(work_dir) = cwd {
            cmd.current_dir(work_dir);
        }
        Self::start_command(dir, cmd)
    }

    fn start_command(dir: &Path, mut cmd: Command) -> (Server, Rpc) {
        if !dir.join("settings").is_file() {
            fs::write(
                dir.join("settings"),
                "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
            )
            .unwrap();
        }
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut server = Server(
            cmd.args(["--serve", &port.to_string()])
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
        let key = fs::read_to_string(dir.join("server.key")).unwrap();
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
fn unreadable_scenes_are_scoped_and_recoverable_in_one_server() {
    let dir = scratch("recovery");
    let standalone = dir.join("standalone");
    fs::create_dir(&standalone).unwrap();
    let binary = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let executable = standalone.join(binary.file_name().unwrap());
    fs::copy(binary, &executable).unwrap();
    let mut cmd = Command::new(executable);
    cmd.current_dir(&standalone).env("DISC_LIBRARY_DATA", &dir);
    let scenes = dir.join("capture-scenes");
    fs::write(&scenes, "not json at all").unwrap();
    let (server, rpc) = Rpc::start_command(&dir, cmd);
    let call = |name: &str, args: Value| {
        let result = rpc.call(name, args);
        assert_eq!(result["isError"], false, "{name}: {result}");
        result["structuredContent"].clone()
    };
    let scene_error = |name: &str, args: Value| {
        let result = rpc.call(name, args);
        assert_eq!(result["isError"], true, "{name}: {result}");
        assert!(
            result["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("unreadable JSON"),
            "{name}: {result}"
        );
    };
    scene_error("studio_status", json!({}));
    scene_error("capture_start", json!({"name":"sample"}));
    scene_error("scene_switch", json!({"scene":"0"}));
    scene_error("scene_new", json!({"name":"Replacement"}));
    let key = "audio.ceiling_db";
    assert_eq!(call("settings.get", json!({"key":key}))["value"], -1.0);
    call("settings.set", json!({"key":key,"value":-6.0}));
    assert_eq!(call("settings_get", json!({"key":key}))["value"], -6.0);
    call("settings_set", json!({"key":key,"value":-9.0}));
    assert_eq!(rpc.rpc("settings.get", json!({"key":key}))["value"], -9.0);
    call("memory_budget", json!({"action":"status"}));
    let shortcut = call(
        "hotkey_macros",
        json!({
            "stroke":"control+k", "bindings":{"control+k":{"kind":"toggle_source_mute"}}
        }),
    );
    assert_eq!(shortcut["actions_run"], 1);
    call("studio_events", json!({}));
    call(
        "restore_presets",
        json!({
            "action":"duplicate", "id":"film-grain", "new_id":"show-preset", "label":"Show preset"
        }),
    );
    call(
        "settings.set",
        json!({"key":"restore_presets.default_preset","value":"show-preset"}),
    );
    let reset = call(
        "restore_presets",
        json!({"action":"delete","id":"show-preset"}),
    );
    assert_eq!(reset["default_preset_reset"], true);
    let recovery = rpc.call("recover_recording", json!({"path":dir.join("missing.mp4")}));
    assert_eq!(recovery["isError"], true);
    let reason = recovery["content"][0]["text"].as_str().unwrap();
    assert!(
        !reason.is_empty() && !reason.contains("scene file"),
        "{reason}"
    );
    call("scene_collections", json!({"action":"list"}));
    call(
        "scene_collections",
        json!({"action":"create","name":"Standby"}),
    );
    let source = dir.join("show.json");
    write_json(
        &source,
        &obs_collection_fixture(&dir.join("clip.mp4"), &dir.join("lut.cube")),
    );
    call(
        "scene_collections",
        json!({"action":"import","path":source,"name":"Show"}),
    );
    scene_error("studio_status", json!({}));
    assert_eq!(fs::read_to_string(&scenes).unwrap(), "not json at all");
    call(
        "scene_collections",
        json!({"action":"switch","collection":"Show"}),
    );
    let status = call("studio_status", json!({}));
    assert_eq!(status["scene"]["count"], 2);
    call("scene_switch", json!({"scene":"BRB"}));
    assert_eq!(call("studio_status", json!({}))["scene"]["name"], "BRB");
    assert_eq!(call("settings.get", json!({"key":key}))["value"], -9.0);
    // Re-read edits made after a healthy snapshot, including a repair in place.
    let valid = fs::read(&scenes).unwrap();
    fs::write(&scenes, "[").unwrap();
    scene_error("scene_switch", json!({"scene":"0"}));
    call("memory_budget", json!({}));
    fs::write(&scenes, valid).unwrap();
    assert_eq!(call("studio_status", json!({}))["scene"]["name"], "BRB");
    drop(server);
    fs::remove_dir_all(dir).unwrap();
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
    assert_eq!(
        describe("scene_collections.relink_search_folder")["unit"],
        "path"
    );
    assert_eq!(
        describe("scene_collections.export_format")["value"],
        "studio_json"
    );
    assert_eq!(
        describe("scene_collections.export_format")["unit"],
        "choice"
    );
    let ops = described.as_array().unwrap();
    assert!(ops.iter().any(|entry| entry["key"] == "scene_collections"));

    // Persist each setting through CLI and reject invalid choices.
    let settings: [(&str, String); 4] = [
        ("scene_collections.directory", path_text(&custom)),
        (
            "scene_collections.export_format",
            "interchange_json".to_owned(),
        ),
        ("scene_collections.relink_search_folder", path_text(&search)),
        (
            "scene_collections.active_profile",
            "Streaming 1440p".to_owned(),
        ),
    ];
    for (key, value) in &settings {
        let out = cli(&dir, &["--settings-set", &format!("{key}={value}")]);
        assert_eq!(out["value"], *value, "{key}");
        let got = cli(&dir, &["--settings-get", key]);
        assert_eq!(got["value"], *value, "{key}");
        assert_eq!(got["origin"], "user override", "{key}");
    }
    let invalid = cli_error(
        &dir,
        &["--settings-set", "scene_collections.export_format=pdf"],
    );
    assert!(
        invalid.contains("studio_json") && invalid.contains("interchange_json"),
        "{invalid}"
    );
    assert_eq!(
        cli(&dir, &["--settings-get", "scene_collections.export_format"])["value"],
        "interchange_json"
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
    assert_eq!(exported["format"], "interchange.scene-collection");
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
        "create",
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
        "profiles_create",
        "profiles_duplicate",
        "profiles_rename",
        "profiles_delete",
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
        "name:text",
        "new_name:text",
        "profile:text",
        "path:path",
        "format:choice:studio_json|interchange_json",
        "search_folder:path",
        "overwrite:bool",
        "dry_run:bool",
        "active_collection:text",
        "active_profile:text",
        "export_format:choice:studio_json|interchange_json",
        "relink_search_folder:path",
        "replacements:list:from.path|to.path",
    ] {
        assert!(fields.contains(&field), "widget field {field} missing");
    }
    {
        // RPC list advertises scene_collections with strict schema and matching actions/fields.
        let (_server, rpc) = Rpc::start(&dir);
        let tools = rpc.rpc("tools/list", json!({}));
        let tools = tools["tools"].as_array().unwrap();
        let tool = tools
            .iter()
            .find(|tool| tool["name"] == "scene_collections")
            .expect("scene_collections tool is listed");
        assert_eq!(
            tool["inputSchema"]["additionalProperties"], false,
            "scene_collections MCP schema must set additionalProperties: false"
        );
        let enum_actions: Vec<&str> = tool["inputSchema"]["properties"]["action"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry.as_str().unwrap())
            .collect();
        for action in &actions {
            assert!(enum_actions.contains(action), "RPC action {action} missing");
        }
        for prop in [
            "directory",
            "collection",
            "name",
            "new_name",
            "profile",
            "path",
            "format",
            "search_folder",
            "overwrite",
            "dry_run",
            "active_collection",
            "active_profile",
            "export_format",
            "relink_search_folder",
            "replacements",
        ] {
            assert!(
                tool["inputSchema"]["properties"][prop].is_object(),
                "RPC property {prop} missing"
            );
        }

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
        assert_eq!(
            listed["structuredContent"]["collections"][0]["name"],
            "Auto"
        );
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
        assert_eq!(
            exported_rpc["structuredContent"]["format"],
            "interchange.scene-collection"
        );
        let bad_rpc = rpc.call(
            "scene_collections",
            json!({"action": "list", "bogus": true}),
        );
        assert_eq!(bad_rpc["isError"], true, "{bad_rpc}");
        assert!(bad_rpc
            .to_string()
            .contains("Unknown scene_collections field"));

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
        assert!(layers
            .iter()
            .any(|layer| layer["name"] == "Display" && layer["kind"] == "screen"));
        assert!(layers
            .iter()
            .any(|layer| layer["name"] == "Clip" && layer["visible"] == false));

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
        // Deleting the active / last collection is refused and preserves the file.
        let refused_delete = rpc.call(
            "scene_collections",
            json!({"action": "delete", "collection": "Auto Renamed"}),
        );
        assert_eq!(refused_delete["isError"], true, "{refused_delete}");
        assert!(
            custom.join("Auto Renamed.json").is_file(),
            "active/last collection must remain on disk"
        );
        let active = rpc.call(
            "settings_get",
            json!({"key": "scene_collections.active_collection"}),
        );
        assert_eq!(active["structuredContent"]["value"], "Auto Renamed");

        // Creating a second collection and switching to it allows safely archiving the first.
        let created = rpc.call(
            "scene_collections",
            json!({"action": "create", "name": "Standby"}),
        );
        assert_eq!(created["isError"], false, "{created}");
        let switched_standby = rpc.call(
            "scene_collections",
            json!({"action": "switch", "collection": "Standby"}),
        );
        assert_eq!(switched_standby["isError"], false, "{switched_standby}");
        let archived = rpc.call(
            "scene_collections",
            json!({"action": "delete", "collection": "Auto Renamed"}),
        );
        assert_eq!(archived["isError"], false, "{archived}");
        let archived_path = PathBuf::from(
            archived["structuredContent"]["archived"]
                .as_str()
                .expect("archived path returned"),
        );
        assert!(
            archived_path.is_file(),
            "archived collection must exist at {archived_path:?}"
        );
        assert!(!custom.join("Auto Renamed.json").exists());
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn basic_ini_profile_import_export_and_apply_propagates_studio_settings() {
    let dir = scratch("basic-ini-apply");
    let collection_dir = dir.join("collections");
    fs::create_dir_all(&collection_dir).unwrap();
    let rec_dir = dir.join("recordings");
    fs::create_dir_all(&rec_dir).unwrap();

    // Real OBS basic.ini profile using OBS's real section keys and FPSType=0.
    let ini_path = dir.join("basic.ini");
    fs::write(
        &ini_path,
        format!(
            "[General]\n\
Name=Streaming Real\n\
\n\
[Video]\n\
BaseCX=2560\n\
BaseCY=1440\n\
OutputCX=1920\n\
OutputCY=1080\n\
FPSType=0\n\
FPSCommon=60\n\
FPSNum=30\n\
FPSDen=1\n\
ScaleType=lanczos\n\
\n\
[Audio]\n\
SampleRate=48000\n\
ChannelSetup=Stereo\n\
\n\
[Output]\n\
Mode=Simple\n\
FilenameFormatting=%CCYY-%MM-%DD_%hh-%mm-%ss\n\
\n\
[SimpleOutput]\n\
FilePath={}\n\
VBitrate=6500\n\
StreamEncoder=obs_x264\n\
RecFormat2=mkv\n\
Preset=veryfast\n",
            path_text(&rec_dir)
        ),
    )
    .unwrap();

    scene_op(
        &dir,
        json!({"action": "create", "name": "Live Show", "directory": path_text(&collection_dir)}),
    );
    let imported = scene_op(
        &dir,
        json!({
            "action": "profiles_import",
            "path": path_text(&ini_path),
            "directory": path_text(&collection_dir)
        }),
    );
    assert_eq!(imported["name"], "Streaming Real");
    assert_eq!(imported["profile"]["video"]["width"], 2560);
    assert_eq!(imported["profile"]["video"]["height"], 1440);
    assert_eq!(imported["profile"]["video"]["output_width"], 1920);
    assert_eq!(imported["profile"]["video"]["output_height"], 1080);
    assert_eq!(imported["profile"]["video"]["frame_rate_numerator"], 60);
    assert_eq!(imported["profile"]["audio"]["sample_rate_hz"], 48000);
    assert_eq!(imported["profile"]["audio"]["channels"], 2);
    assert_eq!(imported["profile"]["encoder"]["video_bitrate_kbps"], 6500);
    assert_eq!(imported["profile"]["encoder"]["rate_control"], "");
    assert_eq!(
        imported["profile"]["output"]["directory"],
        path_text(&rec_dir)
    );
    assert_eq!(
        imported["profile"]["output"]["file_name"],
        "%CCYY-%MM-%DD_%hh-%mm-%ss"
    );
    assert_eq!(imported["profile"]["output"]["container"], "mkv");

    // Re-exporting preserves real keys without FilePath -> RecFilePath or invented RateControl.
    let reexport = dir.join("streaming-real.obs.json");
    scene_op(
        &dir,
        json!({
            "action": "profiles_export",
            "profile": "Streaming Real",
            "path": path_text(&reexport),
            "format": "interchange_json",
            "directory": path_text(&collection_dir)
        }),
    );
    let doc: Value = serde_json::from_slice(&fs::read(&reexport).unwrap()).unwrap();
    assert_eq!(doc["Video"]["BaseCX"], 2560);
    assert_eq!(doc["Video"]["BaseCY"], 1440);
    assert_eq!(doc["Video"]["OutputCX"], 1920);
    assert_eq!(doc["Video"]["OutputCY"], 1080);
    assert_eq!(doc["Video"]["FPSCommon"], 60);
    assert_eq!(doc["Audio"]["ChannelSetup"], "Stereo");
    assert_eq!(doc["SimpleOutput"]["FilePath"], path_text(&rec_dir));
    assert!(doc["SimpleOutput"].get("RecFilePath").is_none());
    assert!(doc["SimpleOutput"].get("RateControl").is_none());
    assert_eq!(
        doc["Output"]["FilenameFormatting"],
        "%CCYY-%MM-%DD_%hh-%mm-%ss"
    );

    // Apply via MCP and confirm settings propagate into both studio.json and live studio_status.
    let (_server, rpc) = Rpc::start(&dir);
    let applied = rpc.call(
        "scene_collections",
        json!({
            "action": "profiles_apply",
            "collection": "Live Show",
            "profile": "Streaming Real",
            "directory": path_text(&collection_dir)
        }),
    );
    assert_eq!(applied["isError"], false, "{applied}");
    let get = |key: &str| -> Value {
        let r = rpc.call("settings_get", json!({"key": key}));
        assert_eq!(r["isError"], false, "{key}: {r}");
        r["structuredContent"]["value"].clone()
    };
    assert_eq!(get("scene_collections.active_profile"), "Streaming Real");
    assert_eq!(get("video.canvas_width"), 2560);
    assert_eq!(get("video.canvas_height"), 1440);
    assert_eq!(get("video.output_width"), 1920);
    assert_eq!(get("video.output_height"), 1080);
    assert_eq!(get("video.fps_num"), 60);
    assert_eq!(get("video.fps_den"), 1);
    assert_eq!(get("audio.sample_rate_hz"), 48000);
    assert_eq!(get("audio.channels"), "stereo");
    assert_eq!(get("output.video_encoder"), "h264");
    assert_eq!(get("output.video_bitrate_kbps"), 6500);
    assert_eq!(get("output.encoder_preset"), "fast");
    assert_eq!(get("output.container"), "mkv");
    assert_eq!(get("output.filename_template"), "%CCYY-%MM-%DD_%hh-%mm-%ss");
    assert_eq!(get("output.directory"), path_text(&rec_dir));

    let status = rpc.call("studio_status", json!({}));
    assert_eq!(status["isError"], false, "{status}");
    assert_eq!(status["structuredContent"]["capture_settings"]["fps"], 60);
    assert_eq!(
        status["structuredContent"]["capture_settings"]["bitrate_kbps"],
        6500
    );
    assert_eq!(
        status["structuredContent"]["capture_settings"]["codec"],
        "h264"
    );
    assert_eq!(status["structuredContent"]["workspace"]["container"], "mkv");

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn obs_xshm_group_switch_hotkeys_roundtrip_and_lut_image_path_relink() {
    let dir = scratch("xshm-group-lut");
    let collection_dir = dir.join("collections");
    fs::create_dir_all(&collection_dir).unwrap();
    let missing_lut = dir.join("missing").join("grade.cube");
    let found_lut = dir.join("found").join("grade.cube");
    fs::create_dir_all(found_lut.parent().unwrap()).unwrap();
    fs::write(&found_lut, b"TITLE \"Grade\"\n").unwrap();

    let obs_path = dir.join("linux-obs.json");
    write_json(
        &obs_path,
        &json!({
            "name": "Linux Studio",
            "current_scene": "Main",
            "current_program_scene": "Main",
            "scene_order": [{"name": "Main"}],
            "sources": [
                {
                    "id": "scene",
                    "versioned_id": "scene",
                    "name": "Main",
                    "settings": {
                        "items": [
                            {"name": "Desktop X11", "visible": true, "pos": {"x": 0, "y": 0}},
                            {"name": "Desktop X11 Two", "visible": true, "pos": {"x": 10, "y": 10}},
                            {"name": "HUD Group", "visible": true, "pos": {"x": 100, "y": 50}},
                            {"name": "Empty Group", "visible": true, "pos": {"x": 0, "y": 0}}
                        ]
                    },
                    "hotkeys": {
                        "OBSBasic.SelectScene": [{"key": "OBS_KEY_F4"}]
                    }
                },
                {
                    "id": "xshm_input",
                    "name": "Desktop X11",
                    "settings": {"screen": 0},
                    "filters": [
                        {
                            "name": "Film LUT",
                            "id": "clut_filter",
                            "enabled": true,
                            "settings": {"image_path": path_text(&missing_lut)}
                        }
                    ]
                },
                {
                    "id": "xshm_input_v2",
                    "name": "Desktop X11 Two",
                    "settings": {"screen": 1}
                },
                {
                    "id": "group",
                    "name": "HUD Group",
                    "settings": {
                        "items": [
                            {"name": "HUD Color", "visible": true, "pos": {"x": 12, "y": 18}}
                        ]
                    }
                },
                {
                    "id": "group",
                    "name": "Empty Group",
                    "settings": {"items": []}
                },
                {
                    "id": "color_source",
                    "name": "HUD Color",
                    "settings": {"color": 4278190080u64, "width": 400, "height": 100}
                }
            ]
        }),
    );

    let imported = scene_op(
        &dir,
        json!({
            "action": "import",
            "path": path_text(&obs_path),
            "name": "Linux Studio",
            "directory": path_text(&collection_dir)
        }),
    );
    assert_eq!(
        imported["unmapped_sources"].as_array().unwrap().len(),
        0,
        "xshm_input, xshm_input_v2, and group must be mapped: {imported}"
    );
    assert_eq!(
        imported["unassigned_sources"].as_array().unwrap().len(),
        0,
        "group children must not be unassigned: {imported}"
    );

    // clut_filter image_path is detected and relinked.
    let missing = scene_op(
        &dir,
        json!({
            "action": "detect_missing",
            "collection": "Linux Studio",
            "search_folder": path_text(found_lut.parent().unwrap()),
            "directory": path_text(&collection_dir)
        }),
    );
    assert_eq!(missing["count"], 1, "{missing}");
    assert_eq!(
        missing["missing"][0]["field"],
        "filters[0].settings.image_path"
    );
    assert_eq!(missing["missing"][0]["candidate"], path_text(&found_lut));

    let relinked = scene_op(
        &dir,
        json!({
            "action": "relink",
            "collection": "Linux Studio",
            "search_folder": path_text(found_lut.parent().unwrap()),
            "directory": path_text(&collection_dir)
        }),
    );
    assert_eq!(relinked["fixed_count"], 1, "{relinked}");
    assert_eq!(relinked["remaining_count"], 0, "{relinked}");

    // Export back to OBS JSON preserves scene hotkeys and group settings.items.
    let exported_path = dir.join("roundtrip-linux.obs.json");
    scene_op(
        &dir,
        json!({
            "action": "export",
            "collection": "Linux Studio",
            "path": path_text(&exported_path),
            "format": "interchange_json",
            "directory": path_text(&collection_dir)
        }),
    );
    let doc: Value = serde_json::from_slice(&fs::read(&exported_path).unwrap()).unwrap();
    let sources = doc["sources"].as_array().unwrap();
    let main_scene = sources
        .iter()
        .find(|s| s["name"] == "Main" && s["id"] == "scene")
        .unwrap();
    assert_eq!(
        main_scene["hotkeys"]["OBSBasic.SelectScene"][0]["key"],
        "OBS_KEY_F4"
    );
    let hud_group = sources.iter().find(|s| s["name"] == "HUD Group").unwrap();
    assert_eq!(hud_group["settings"]["items"][0]["name"], "HUD Color");
    assert!(sources.iter().any(|s| s["name"] == "HUD Color"));

    // Switch through MCP loads xshm_input, xshm_input_v2, group child, and empty group into Studio.
    let (_server, rpc) = Rpc::start(&dir);
    let switched = rpc.call(
        "scene_collections",
        json!({
            "action": "switch",
            "collection": "Linux Studio",
            "directory": path_text(&collection_dir)
        }),
    );
    assert_eq!(switched["isError"], false, "{switched}");
    let status = rpc.call("studio_status", json!({}));
    assert_eq!(status["isError"], false, "{status}");
    let layers = status["structuredContent"]["scene"]["scenes"][0]["layers"]
        .as_array()
        .unwrap();
    assert!(
        layers
            .iter()
            .any(|l| l["name"] == "Desktop X11" && l["kind"] == "screen"),
        "xshm_input dropped on switch: {layers:?}"
    );
    assert!(
        layers
            .iter()
            .any(|l| l["name"] == "Desktop X11 Two" && l["kind"] == "screen"),
        "xshm_input_v2 dropped on switch: {layers:?}"
    );
    assert!(
        layers
            .iter()
            .any(|l| l["name"] == "HUD Color" && l["kind"] == "color"),
        "group child dropped on switch: {layers:?}"
    );
    assert!(
        layers.iter().any(|l| l["name"] == "Empty Group"),
        "empty group dropped on switch: {layers:?}"
    );

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn crud_security_validation_traversal_and_operation_defaults_guards() {
    let dir = scratch("security-crud");
    let collection_dir = dir.join("collections");
    fs::create_dir_all(&collection_dir).unwrap();
    let dir_str = path_text(&collection_dir);

    // 1. Blank collection create + full profile CRUD lifecycle on CLI & MCP.
    let created = scene_op(
        &dir,
        json!({"action": "create", "name": "Starter", "directory": dir_str}),
    );
    assert_eq!(created["name"], "Starter");
    assert_eq!(created["scenes"], 1);

    let prof_created = scene_op(
        &dir,
        json!({"action": "profiles_create", "profile": "Base Profile", "directory": dir_str}),
    );
    assert_eq!(prof_created["name"], "Base Profile");
    let prof_dup = scene_op(
        &dir,
        json!({
            "action": "profiles_duplicate",
            "profile": "Base Profile",
            "new_name": "Base Copy",
            "directory": dir_str
        }),
    );
    assert_eq!(prof_dup["name"], "Base Copy");
    let prof_ren = scene_op(
        &dir,
        json!({
            "action": "profiles_rename",
            "profile": "Base Copy",
            "new_name": "Base Renamed",
            "directory": dir_str
        }),
    );
    assert_eq!(prof_ren["name"], "Base Renamed");

    // Apply "Base Profile", verify active profile cannot be deleted, while non-active is archived.
    scene_op(
        &dir,
        json!({
            "action": "profiles_apply",
            "collection": "Starter",
            "profile": "Base Profile",
            "directory": dir_str
        }),
    );
    let active_del_err = scene_error(
        &dir,
        json!({"action": "profiles_delete", "profile": "Base Profile", "directory": dir_str}),
    );
    assert!(
        active_del_err.contains("active profile"),
        "{active_del_err}"
    );

    let prof_del = scene_op(
        &dir,
        json!({"action": "profiles_delete", "profile": "Base Renamed", "directory": dir_str}),
    );
    assert_eq!(prof_del["removed"], true);
    let prof_arch = PathBuf::from(prof_del["archived"].as_str().unwrap());
    assert!(prof_arch.is_file());

    // 2. Export path traversal refused on CLI and writes nothing outside target directory.
    let escape_target = dir.parent().unwrap().join("evil_export.json");
    let _ = fs::remove_file(&escape_target);
    for bad_export in [
        "../../evil_export.json",
        "sub/../../evil_export.json",
        "..\\..\\evil_export.json",
    ] {
        let err = scene_error(
            &dir,
            json!({
                "action": "export",
                "collection": "Starter",
                "path": bad_export,
                "directory": dir_str
            }),
        );
        assert!(
            err.contains(".."),
            "expected traversal refusal for {bad_export}: {err}"
        );
        let prof_err = scene_error(
            &dir,
            json!({
                "action": "profiles_export",
                "profile": "Base Profile",
                "path": bad_export,
                "directory": dir_str
            }),
        );
        assert!(prof_err.contains(".."), "{prof_err}");
    }
    assert!(!escape_target.exists());
    assert!(!Path::new("/tmp/evil_export.json").exists());

    // 3. Unsafe traversal/absolute names refused instead of sanitized and stored.
    for bad_name in ["../escape", "/tmp/evil", "sub/dir", "..\\escape"] {
        assert!(!scene_error(
            &dir,
            json!({"action": "create", "name": bad_name, "directory": dir_str})
        )
        .is_empty());
        assert!(!scene_error(
            &dir,
            json!({"action": "profiles_create", "profile": bad_name, "directory": dir_str})
        )
        .is_empty());
    }

    // 4. Invalid directory, null/empty action, and cross-action extraneous fields refused on CLI & MCP.
    for bad_req in [
        json!({"action": "list", "directory": null}),
        json!({"action": "list", "directory": ""}),
        json!({"action": "list", "directory": "   "}),
        json!({"action": "list", "directory": 123}),
        json!({"action": null, "directory": dir_str}),
        json!({"action": "", "directory": dir_str}),
        json!({"action": "   ", "directory": dir_str}),
        json!({"action": "show", "collection": "Starter", "overwrite": true, "directory": dir_str}),
        json!({"action": "list", "path": path_text(&dir.join("x.json")), "directory": dir_str}),
    ] {
        let err = scene_error(&dir, bad_req.clone());
        assert!(!err.is_empty(), "CLI must refuse {bad_req}");
    }

    // 5. Saved scene_collections defaults validated on BOTH CLI --settings-set and MCP settings_set.
    let studio_json = dir.join("studio.json");
    let before_studio = fs::read_to_string(&studio_json).unwrap();
    for bad_default in [
        r#"{"bogus":1}"#,
        r#"{"overwrite":"yes"}"#,
        r#"{"directory":5}"#,
        r#"{"format":"xml"}"#,
        "{broken",
    ] {
        let err = cli_error(
            &dir,
            &[
                "--settings-set",
                &format!("scene_collections={bad_default}"),
            ],
        );
        assert!(!err.is_empty(), "CLI must refuse default {bad_default}");
        assert_eq!(
            fs::read_to_string(&studio_json).unwrap(),
            before_studio,
            "studio.json mutated after CLI rejected {bad_default}"
        );
    }

    let (_server, rpc) = Rpc::start(&dir);
    for bad_default in [
        r#"{"bogus":1}"#,
        r#"{"overwrite":"yes"}"#,
        r#"{"directory":5}"#,
        r#"{"format":"xml"}"#,
    ] {
        let resp = rpc.call(
            "settings_set",
            json!({"key": "scene_collections", "value": bad_default}),
        );
        assert_eq!(
            resp["isError"], true,
            "MCP must refuse default {bad_default}: {resp}"
        );
        assert_eq!(
            fs::read_to_string(&studio_json).unwrap(),
            before_studio,
            "studio.json mutated after MCP rejected {bad_default}"
        );
    }
    // Check MCP direct, wrapped object, and wrapped string forms all refuse invalid directory/action/cross-action.
    for bad_mcp in [
        json!({"action": "list", "directory": null}),
        json!({"action": "list", "directory": ""}),
        json!({"action": "list", "directory": "   "}),
        json!({"action": "list", "directory": 9}),
        json!({"input": {"action": "list", "directory": null}}),
        json!({"input": {"action": "list", "directory": "   "}}),
        json!({"input": r#"{"action":"list","directory":""}"#}),
        json!({"action": null}),
        json!({"action": ""}),
        json!({"input": {"action": null}}),
        json!({"input": r#"{"action":""}"#}),
        json!({"action": "show", "collection": "Starter", "overwrite": true, "directory": dir_str}),
        json!({"action": "list", "path": "/tmp/x.json", "directory": dir_str}),
        json!({"action": "export", "collection": "Starter", "path": "../../evil_export.json", "directory": dir_str}),
    ] {
        let resp = rpc.call("scene_collections", bad_mcp.clone());
        assert_eq!(resp["isError"], true, "MCP must refuse {bad_mcp}: {resp}");
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn export_overwrite_protection_and_relative_export_no_list_pollution_cli_and_rpc() {
    let dir = scratch("export-overwrite-rel");
    let caller_cwd = dir.join("caller-cwd");
    fs::create_dir_all(&caller_cwd).unwrap();

    let scene_op_in = |cwd: &Path, request: Value| -> Value {
        let output = process(&dir)
            .current_dir(cwd)
            .args(["--scene-collections", &request.to_string()])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{request}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    };
    let scene_err_in = |cwd: &Path, request: Value| -> String {
        let output = process(&dir)
            .current_dir(cwd)
            .args(["--scene-collections", &request.to_string()])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{request} unexpectedly succeeded");
        String::from_utf8_lossy(&output.stderr).trim().to_owned()
    };

    // Seed two collections and two standalone profiles in the default `<data>/scene-collections`.
    let default_col_dir = dir.join("scene-collections");
    scene_op_in(
        &caller_cwd,
        json!({"action": "create", "name": "Blank One"}),
    );
    scene_op_in(
        &caller_cwd,
        json!({"action": "create", "name": "Blank Two"}),
    );
    scene_op_in(
        &caller_cwd,
        json!({"action": "profiles_create", "profile": "Profile One"}),
    );
    scene_op_in(
        &caller_cwd,
        json!({"action": "profiles_create", "profile": "Profile Two"}),
    );

    // 1. CLI relative export writes to `caller_cwd`, NEVER inside `scene-collections/` or `profiles/`.
    let exported = scene_op_in(
        &caller_cwd,
        json!({
            "action": "export",
            "collection": "Blank Two",
            "path": "blank_two_export.json"
        }),
    );
    let expected_col_export = caller_cwd.join("blank_two_export.json");
    assert_eq!(exported["path"], path_text(&expected_col_export));
    assert!(expected_col_export.is_file());
    assert!(
        !default_col_dir.join("blank_two_export.json").exists(),
        "relative export must NOT land inside scene-collections/"
    );

    let prof_exported = scene_op_in(
        &caller_cwd,
        json!({
            "action": "profiles_export",
            "profile": "Profile Two",
            "path": "profile_two_export.json"
        }),
    );
    let expected_prof_export = caller_cwd.join("profile_two_export.json");
    assert_eq!(prof_exported["path"], path_text(&expected_prof_export));
    assert!(expected_prof_export.is_file());
    assert!(
        !default_col_dir
            .join("profiles")
            .join("profile_two_export.json")
            .exists()
            && !default_col_dir.join("profile_two_export.json").exists(),
        "relative profile export must NOT land inside scene-collections/ or profiles/"
    );

    // `list` and `profiles_list` counts are completely unpolluted (no duplicates),
    // and `show` / `delete` cannot hit the export file.
    let listed = scene_op_in(&caller_cwd, json!({"action": "list"}));
    assert_eq!(listed["count"], 2, "CLI list polluted: {listed}");
    let names: Vec<&str> = listed["collections"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["Blank One", "Blank Two"]);

    let prof_listed = scene_op_in(&caller_cwd, json!({"action": "profiles_list"}));
    assert_eq!(
        prof_listed["count"], 2,
        "CLI profiles_list polluted: {prof_listed}"
    );

    let show_export_err = scene_err_in(
        &caller_cwd,
        json!({"action": "show", "collection": "blank_two_export"}),
    );
    assert!(
        show_export_err.contains("does not exist"),
        "{show_export_err}"
    );
    let del_export_err = scene_err_in(
        &caller_cwd,
        json!({"action": "delete", "collection": "blank_two_export"}),
    );
    assert!(
        del_export_err.contains("does not exist"),
        "{del_export_err}"
    );

    let shown_real = scene_op_in(
        &caller_cwd,
        json!({"action": "show", "collection": "Blank Two"}),
    );
    assert_eq!(shown_real["name"], "Blank Two");
    assert_eq!(
        shown_real["path"],
        path_text(&default_col_dir.join("Blank Two.json"))
    );

    // Even if the caller `cd`s directly into `scene-collections/`, a relative export
    // writes to `<data>/exports/` outside `scene-collections/` and leaves `list` at 2.
    let from_inside = scene_op_in(
        &default_col_dir,
        json!({
            "action": "export",
            "collection": "Blank Two",
            "path": "from_inside_export.json"
        }),
    );
    assert!(
        !Path::new(from_inside["path"].as_str().unwrap()).starts_with(&default_col_dir),
        "export when cwd=scene-collections must not write inside scene-collections: {from_inside}"
    );
    assert_eq!(
        scene_op_in(&caller_cwd, json!({"action": "list"}))["count"],
        2
    );

    // Explicit paths targeting `scene-collections/` or `profiles/` are refused.
    for bad_inside in [
        default_col_dir.join("pollute.json"),
        default_col_dir.join("profiles").join("pollute_prof.json"),
    ] {
        let err = scene_err_in(
            &caller_cwd,
            json!({
                "action": "export",
                "collection": "Blank One",
                "path": path_text(&bad_inside)
            }),
        );
        assert!(err.contains("must not write inside"), "{err}");
    }

    // 2. CLI `export` and `profiles_export` refuse silent overwrite unless `overwrite: true`.
    let before_col = fs::read_to_string(&expected_col_export).unwrap();
    for bad_col_overwrite in [
        json!({
            "action": "export",
            "collection": "Blank One",
            "path": "blank_two_export.json"
        }),
        json!({
            "action": "export",
            "collection": "Blank One",
            "path": "blank_two_export.json",
            "overwrite": false
        }),
    ] {
        let err = scene_err_in(&caller_cwd, bad_col_overwrite);
        assert!(err.contains("already exists"), "{err}");
        assert_eq!(
            fs::read_to_string(&expected_col_export).unwrap(),
            before_col
        );
    }
    scene_op_in(
        &caller_cwd,
        json!({
            "action": "export",
            "collection": "Blank One",
            "path": "blank_two_export.json",
            "overwrite": true
        }),
    );
    let updated_col: Value =
        serde_json::from_str(&fs::read_to_string(&expected_col_export).unwrap()).unwrap();
    assert_eq!(updated_col["name"], "Blank One");

    let before_prof = fs::read_to_string(&expected_prof_export).unwrap();
    for bad_prof_overwrite in [
        json!({
            "action": "profiles_export",
            "profile": "Profile One",
            "path": "profile_two_export.json"
        }),
        json!({
            "action": "profiles_export",
            "profile": "Profile One",
            "path": "profile_two_export.json",
            "overwrite": false
        }),
    ] {
        let err = scene_err_in(&caller_cwd, bad_prof_overwrite);
        assert!(err.contains("already exists"), "{err}");
        assert_eq!(
            fs::read_to_string(&expected_prof_export).unwrap(),
            before_prof
        );
    }
    scene_op_in(
        &caller_cwd,
        json!({
            "action": "profiles_export",
            "profile": "Profile One",
            "path": "profile_two_export.json",
            "overwrite": true
        }),
    );
    let updated_prof: Value =
        serde_json::from_str(&fs::read_to_string(&expected_prof_export).unwrap()).unwrap();
    assert_eq!(updated_prof["name"], "Profile One");

    // 3. `--serve` RPC + MCP `tools/list` schema parity for `overwrite` and relative export.
    {
        let (_server, rpc) = Rpc::start_with_cwd(&dir, Some(&caller_cwd));
        let tools = rpc.rpc("tools/list", json!({}));
        let sc_tool = tools["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == "scene_collections")
            .expect("scene_collections listed");
        assert_eq!(
            sc_tool["inputSchema"]["properties"]["overwrite"]["type"],
            "boolean"
        );
        assert_eq!(
            sc_tool["inputSchema"]["properties"]["overwrite"]["default"],
            false
        );

        let rpc_rel_col = rpc.call(
            "scene_collections",
            json!({
                "action": "export",
                "collection": "Blank Two",
                "path": "rpc_rel_col.json"
            }),
        );
        assert_eq!(rpc_rel_col["isError"], false, "{rpc_rel_col}");
        assert!(caller_cwd.join("rpc_rel_col.json").is_file());
        assert!(!default_col_dir.join("rpc_rel_col.json").exists());

        // Second RPC export without overwrite is refused; with `overwrite: true` succeeds.
        let rpc_col_refused = rpc.call(
            "scene_collections",
            json!({
                "action": "export",
                "collection": "Blank One",
                "path": "rpc_rel_col.json"
            }),
        );
        assert_eq!(rpc_col_refused["isError"], true, "{rpc_col_refused}");
        assert!(rpc_col_refused.to_string().contains("already exists"));

        let rpc_col_overwritten = rpc.call(
            "scene_collections",
            json!({
                "action": "export",
                "collection": "Blank One",
                "path": "rpc_rel_col.json",
                "overwrite": true
            }),
        );
        assert_eq!(
            rpc_col_overwritten["isError"], false,
            "{rpc_col_overwritten}"
        );

        let rpc_rel_prof = rpc.call(
            "scene_collections",
            json!({
                "action": "profiles_export",
                "profile": "Profile Two",
                "path": "rpc_rel_prof.json"
            }),
        );
        assert_eq!(rpc_rel_prof["isError"], false, "{rpc_rel_prof}");
        assert!(caller_cwd.join("rpc_rel_prof.json").is_file());

        let rpc_prof_refused = rpc.call(
            "scene_collections",
            json!({
                "action": "profiles_export",
                "profile": "Profile One",
                "path": "rpc_rel_prof.json"
            }),
        );
        assert_eq!(rpc_prof_refused["isError"], true, "{rpc_prof_refused}");
        assert!(rpc_prof_refused.to_string().contains("already exists"));

        let rpc_prof_overwritten = rpc.call(
            "scene_collections",
            json!({
                "action": "profiles_export",
                "profile": "Profile One",
                "path": "rpc_rel_prof.json",
                "overwrite": true
            }),
        );
        assert_eq!(
            rpc_prof_overwritten["isError"], false,
            "{rpc_prof_overwritten}"
        );

        // RPC `list` still reports exact count 2, and deleting `Blank Two` archives only
        // the real collection while leaving the exported files untouched.
        let rpc_list = rpc.call("scene_collections", json!({"action": "list"}));
        assert_eq!(rpc_list["isError"], false, "{rpc_list}");
        assert_eq!(rpc_list["structuredContent"]["count"], 2);

        let rpc_deleted = rpc.call(
            "scene_collections",
            json!({"action": "delete", "collection": "Blank Two"}),
        );
        assert_eq!(rpc_deleted["isError"], false, "{rpc_deleted}");
        let rpc_list_after = rpc.call("scene_collections", json!({"action": "list"}));
        assert_eq!(rpc_list_after["structuredContent"]["count"], 1);
        assert_eq!(
            rpc_list_after["structuredContent"]["collections"][0]["name"],
            "Blank One"
        );
        assert!(expected_col_export.is_file());
        assert!(caller_cwd.join("rpc_rel_col.json").is_file());
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn switch_preserves_network_stream_source_and_layer_filters_in_studio_scenes() {
    let dir = scratch("network-stream-switch");
    let col_dir = dir.join("scene-collections");
    fs::create_dir_all(&col_dir).unwrap();
    let import_file = dir.join("stream-collection.json");
    write_json(
        &import_file,
        &json!({
            "name": "Stream Desk",
            "current_program_scene": "Live Feed",
            "scene_order": [{"name": "Live Feed"}],
            "sources": [
                {
                    "id": "scene",
                    "name": "Live Feed",
                    "settings": {
                        "width": 1920,
                        "height": 1080,
                        "items": [
                            {
                                "name": "Remote Camera",
                                "visible": true,
                                "pos": {"x": 16, "y": 24},
                                "width": 1280,
                                "height": 720,
                                "fit": "fill"
                            }
                        ]
                    }
                },
                {
                    "id": "network_stream",
                    "name": "Remote Camera",
                    "settings": {
                        "url": "rtsp://127.0.0.1:8554/live",
                        "fit": "fill"
                    },
                    "filters": [
                        {
                            "name": "Key Green",
                            "id": "chroma_key_filter_v2",
                            "enabled": true,
                            "settings": {"similarity": 350, "smoothness": 120}
                        },
                        {
                            "name": "Grade",
                            "id": "color_correction",
                            "enabled": true,
                            "settings": {"brightness": 0.15, "contrast": 1.2, "gamma": 1.1, "saturation": 1.05}
                        }
                    ]
                }
            ]
        }),
    );

    let imported = scene_op(
        &dir,
        json!({
            "action": "import",
            "directory": path_text(&col_dir),
            "path": path_text(&import_file),
            "name": "Stream Desk"
        }),
    );
    assert_eq!(imported["unmapped_sources"].as_array().unwrap().len(), 0);

    let switched = scene_op(
        &dir,
        json!({
            "action": "switch",
            "directory": path_text(&col_dir),
            "collection": "Stream Desk"
        }),
    );
    assert_eq!(switched["name"], "Stream Desk");

    let capture_scenes: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("capture-scenes")).unwrap()).unwrap();
    let layers = capture_scenes["scenes"][0]["layers"].as_array().unwrap();
    assert_eq!(layers.len(), 1, "network_stream layer must not be dropped");
    assert_eq!(layers[0]["source"]["kind"], "network_stream");
    assert_eq!(layers[0]["source"]["id"], "rtsp://127.0.0.1:8554/live");
    assert_eq!(layers[0]["fit"], "fill");
    assert!(
        (layers[0]["chroma_key"]["similarity"].as_f64().unwrap() - 0.35).abs() < 1e-4,
        "{:?}",
        layers[0]["chroma_key"]
    );
    assert!(
        (layers[0]["color"]["contrast"].as_f64().unwrap() - 1.2).abs() < 1e-4,
        "{:?}",
        layers[0]["color"]
    );

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn neutral_format_identifiers_and_legacy_alias_compatibility_across_cli_settings_and_rpc() {
    let dir = scratch("neutral-formats-e2e");
    let col_dir = dir.join("scene-collections");
    fs::create_dir_all(&col_dir).unwrap();
    scene_op(
        &dir,
        json!({
            "action": "create",
            "directory": path_text(&col_dir),
            "name": "Main Show"
        }),
    );

    // 1. Existing studio.json written with legacy `obs_json` loads cleanly and
    // canonicalizes to `interchange_json` without writing the legacy token back.
    write_json(
        &dir.join("studio.json"),
        &json!({
            "mode": "professional",
            "overrides": {
                "scene_collections.directory": path_text(&col_dir),
                "scene_collections.export_format": "obs_json"
            }
        }),
    );
    assert_eq!(
        cli(&dir, &["--settings-get", "scene_collections.export_format"])["value"],
        "interchange_json"
    );
    // Saving a setting through CLI migrates legacy `native` -> `studio_json`
    // and legacy `obs_json` -> `interchange_json` on disk.
    let set_legacy_studio = cli(
        &dir,
        &["--settings-set", "scene_collections.export_format=native"],
    );
    assert_eq!(set_legacy_studio["value"], "studio_json");
    let studio_text = fs::read_to_string(dir.join("studio.json")).unwrap();
    assert!(
        studio_text.contains("\"studio_json\"") && !studio_text.contains("\"native\""),
        "legacy token survived roundtrip in studio.json: {studio_text}"
    );
    let set_legacy_interchange = cli(
        &dir,
        &["--settings-set", "scene_collections.export_format=obs_json"],
    );
    assert_eq!(set_legacy_interchange["value"], "interchange_json");

    // 2. CLI export accepts bounded legacy aliases and emits neutral receipt formats.
    let legacy_cli_out = dir.join("legacy-cli-export.json");
    let legacy_cli_receipt = scene_op(
        &dir,
        json!({
            "action": "export",
            "directory": path_text(&col_dir),
            "collection": "Main Show",
            "path": path_text(&legacy_cli_out),
            "format": "obs_json"
        }),
    );
    assert_eq!(legacy_cli_receipt["format"], "interchange.scene-collection");

    // 3. MCP tools/list advertises only neutral format choices, while RPC calls
    // still honor bounded legacy aliases and reject unknown format strings.
    {
        let (_server, rpc) = Rpc::start(&dir);
        let tools = rpc.rpc("tools/list", json!({}));
        let tool = tools["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == "scene_collections")
            .expect("scene_collections MCP tool");
        assert_eq!(
            tool["inputSchema"]["properties"]["format"]["enum"],
            json!(["studio_json", "interchange_json"])
        );
        assert_eq!(
            tool["inputSchema"]["properties"]["export_format"]["enum"],
            json!(["studio_json", "interchange_json"])
        );

        let rpc_legacy = rpc.call(
            "scene_collections",
            json!({
                "action": "export",
                "collection": "Main Show",
                "path": path_text(&dir.join("rpc-legacy-export.json")),
                "format": "obs_json"
            }),
        );
        assert_eq!(rpc_legacy["isError"], false, "{rpc_legacy}");
        assert_eq!(
            rpc_legacy["structuredContent"]["format"],
            "interchange.scene-collection"
        );

        let rpc_legacy_studio = rpc.call(
            "scene_collections",
            json!({
                "action": "export",
                "collection": "Main Show",
                "path": path_text(&dir.join("rpc-legacy-studio.json")),
                "format": "native"
            }),
        );
        assert_eq!(rpc_legacy_studio["isError"], false, "{rpc_legacy_studio}");
        assert_eq!(
            rpc_legacy_studio["structuredContent"]["format"],
            "disc-library.scene-collection"
        );

        let rpc_bad = rpc.call(
            "scene_collections",
            json!({
                "action": "export",
                "collection": "Main Show",
                "path": path_text(&dir.join("rpc-bad.json")),
                "format": "xml"
            }),
        );
        assert_eq!(rpc_bad["isError"], true, "{rpc_bad}");
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn obs_browser_source_imports_as_live_browser_layer_and_preserves_unknown_plugins() {
    let dir = scratch("browser-import");
    let col_dir = dir.join("collections");
    let overlay_dir = dir.join("overlay");
    fs::create_dir_all(&overlay_dir).unwrap();
    let html_path = overlay_dir.join("alert.html");
    fs::write(
        &html_path,
        "<!doctype html><html><body><div class='alert'>LIVE</div></body></html>",
    )
    .unwrap();

    let obs_path = dir.join("browser-obs.json");
    write_json(
        &obs_path,
        &json!({
            "current_scene": "Main",
            "current_program_scene": "Main",
            "scene_order": [{"name": "Main"}],
            "sources": [
                {
                    "id": "scene",
                    "name": "Main",
                    "versioned_id": "scene",
                    "settings": {
                        "items": [
                            {"name": "Remote Alert", "visible": true, "pos": {"x": 20, "y": 30}, "scale": {"x": 1.0, "y": 1.0}},
                            {"name": "Local Overlay", "visible": true, "pos": {"x": 40, "y": 60}, "scale": {"x": 1.0, "y": 1.0}},
                            {"name": "Unknown Widget", "visible": true, "pos": {"x": 0, "y": 0}, "scale": {"x": 1.0, "y": 1.0}}
                        ]
                    }
                },
                {
                    "id": "browser_source",
                    "name": "Remote Alert",
                    "versioned_id": "browser_source",
                    "settings": {
                        "url": "https://alerts.example.invalid?channel=main&theme=dark",
                        "width": 640,
                        "height": 180,
                        "css": "body { background: transparent; }"
                    }
                },
                {
                    "id": "browser_source",
                    "name": "Local Overlay",
                    "versioned_id": "browser_source",
                    "settings": {
                        "is_local_file": true,
                        "local_file": path_text(&html_path),
                        "width": 400,
                        "height": 120
                    }
                },
                {
                    "id": "vendor_unknown_plugin",
                    "name": "Unknown Widget",
                    "versioned_id": "vendor_unknown_plugin",
                    "settings": {"custom_flag": true}
                }
            ]
        }),
    );

    let imported = scene_op(
        &dir,
        json!({
            "action": "import",
            "path": path_text(&obs_path),
            "name": "Stream Overlays",
            "directory": path_text(&col_dir)
        }),
    );
    assert_eq!(imported["scenes"], 1);
    assert_eq!(imported["sources"], 3);
    // Only the genuinely unknown foreign plugin is unmapped; both browser_source entries are mapped.
    let unmapped = imported["unmapped_sources"].as_array().unwrap();
    assert_eq!(unmapped.len(), 1, "{unmapped:?}");
    assert_eq!(unmapped[0]["name"], "Unknown Widget");
    assert_eq!(unmapped[0]["source_id"], "vendor_unknown_plugin");

    let shown = scene_op(
        &dir,
        json!({
            "action": "show",
            "collection": "Stream Overlays",
            "directory": path_text(&col_dir)
        }),
    );
    let items = shown["collection"]["scenes"][0]["items"]
        .as_array()
        .unwrap();
    assert_eq!(items[0]["kind"], "browser");
    assert_eq!(items[0]["source_id"], "browser_source");
    assert_eq!(items[1]["kind"], "browser");
    assert_eq!(items[1]["source_id"], "browser_source");
    assert_eq!(items[2]["kind"], "unrecorded");
    assert_eq!(items[2]["source_id"], "vendor_unknown_plugin");

    // Switching to the imported collection loads both browser_source items into
    // Capture Studio's live scenes.json as live "browser" layers with full settings.
    let _switched = scene_op(
        &dir,
        json!({
            "action": "switch",
            "collection": "Stream Overlays",
            "directory": path_text(&col_dir)
        }),
    );
    let studio_scenes_path = dir.join("capture-scenes");
    let scenes_doc: Value =
        serde_json::from_slice(&fs::read(&studio_scenes_path).expect("capture-scenes")).unwrap();
    let layers = scenes_doc["scenes"][0]["layers"].as_array().unwrap();
    assert_eq!(
        layers.len(),
        2,
        "both browser_source items must load as live studio layers: {layers:?}"
    );
    assert_eq!(layers[0]["name"], "Remote Alert");
    assert_eq!(layers[0]["source"]["kind"], "browser");
    assert_eq!(layers[0]["width"], 640);
    assert_eq!(layers[0]["height"], 180);
    let remote_spec: Value =
        serde_json::from_str(layers[0]["source"]["id"].as_str().unwrap()).unwrap();
    assert_eq!(
        remote_spec["url"],
        "https://alerts.example.invalid?channel=main&theme=dark"
    );
    assert_eq!(remote_spec["css"], "body { background: transparent; }");

    assert_eq!(layers[1]["name"], "Local Overlay");
    assert_eq!(layers[1]["source"]["kind"], "browser");
    assert_eq!(layers[1]["width"], 400);
    assert_eq!(layers[1]["height"], 120);
    let local_spec: Value =
        serde_json::from_str(layers[1]["source"]["id"].as_str().unwrap()).unwrap();
    assert_eq!(local_spec["url"], path_text(&html_path));

    // Exporting back to OBS interchange JSON preserves browser_source ids and settings.
    let exported_obs = dir.join("exported-browser.json");
    let _exp = scene_op(
        &dir,
        json!({
            "action": "export",
            "collection": "Stream Overlays",
            "path": path_text(&exported_obs),
            "format": "interchange_json",
            "directory": path_text(&col_dir)
        }),
    );
    let obs_doc: Value = serde_json::from_slice(&fs::read(&exported_obs).unwrap()).unwrap();
    let sources = obs_doc["sources"].as_array().unwrap();
    let remote = sources
        .iter()
        .find(|s| s["name"] == "Remote Alert")
        .unwrap();
    assert_eq!(remote["id"], "browser_source");
    assert_eq!(remote["versioned_id"], "browser_source");
    assert_eq!(
        remote["settings"]["url"],
        "https://alerts.example.invalid?channel=main&theme=dark"
    );

    fs::remove_dir_all(&dir).unwrap();
}
