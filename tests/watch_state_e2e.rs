//! Independent app processes, real timed media and the loopback server all
//! share one isolated local library.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;
#[allow(dead_code)]
#[path = "support/remote_disc.rs"]
mod remote_disc;

use disc_library::media_pipeline::{
    mp4::{Mp4Brand, Mp4Writer},
    types::MediaTags,
};
use movie_rpc::{enable_mcp_settings, rpc_call, start_serve, tool_call};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

struct Library(PathBuf);
impl Library {
    fn new(label: &str) -> Self {
        let root = std::env::temp_dir().join(format!("viewing-{label}-{}", std::process::id()));
        fs::create_dir_all(root.join("movies")).unwrap();
        Self(root)
    }
    fn movie_at(path: &Path) -> PathBuf {
        let mut writer = Mp4Writer::create(path, 48, 32, 10, &MediaTags::default(), &[]).unwrap();
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
        for index in 0..20u16 {
            let pixel = [u16::MAX, index * 2500, 12000, 48000 - index * 2000]
                .into_iter()
                .flat_map(u16::to_be_bytes)
                .collect::<Vec<_>>();
            writer
                .write_video_sample(&pixel.repeat(48 * 32), true)
                .unwrap();
        }
        writer.finish().unwrap();
        path.to_path_buf()
    }
    fn movie(&self, name: &str) -> PathBuf {
        Self::movie_at(&self.0.join("movies").join(name))
    }
    fn run(&self, args: &[&str], expected: bool) -> String {
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args(args)
            .output()
            .unwrap();
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.status.success(), expected, "{args:?} {text}");
        String::from_utf8(output.stdout).unwrap()
    }
    fn watch(&self, action: &str, fields: Value) -> Value {
        let s = self.run(&["--watch-state", action, &fields.to_string()], true);
        serde_json::from_str(&s).unwrap_or_else(|e| panic!("{s} {e}"))
    }
    fn remote(&self, disc: &Path, mut fields: Value) -> Value {
        fields["source"] = json!(disc);
        serde_json::from_str(&self.run(&["--dvd-remote", &fields.to_string()], true)).unwrap()
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        if fs::remove_dir_all(&self.0).is_err() {
            #[cfg(windows)]
            if let Ok(canon) = fs::canonicalize(&self.0) {
                let _ = fs::remove_dir_all(canon);
            }
        }
    }
}

#[test]
fn files_catalog_clear_and_threshold_survive_restarts_without_viewer_records() {
    let lib = Library::new("files");
    let path = lib.movie("First.mov");
    let other = lib.movie("Second.mov");
    let before = fs::read(&path).unwrap();
    lib.run(
        &["--settings-set", "watch_state.threshold_percent=75"],
        true,
    );
    lib.run(
        &["--settings-set", "watch_state.threshold_percent=101"],
        false,
    );
    let item = json!({"source":path});
    let first = lib.watch("update", json!({"source":path,"position_ms":835}));
    assert_eq!(first["item"]["duration_ms"], 2000);
    assert_eq!(first["item"]["watched"], false);
    assert!(first.get("profile").is_none());
    assert!(first.get("active_profile").is_none());
    assert!(first["item"].get("last_watched_ms").is_none());
    lib.watch("update", json!({"source":other,"position_ms":420}));
    let list = lib.watch("continue", json!({}));
    assert_eq!(list["items"][0]["source"], json!(other));
    assert_eq!(list["items"][1], first["item"]);
    let resumed = lib.watch("resume", item.clone());
    assert_eq!(resumed["start_ms"], 835);
    assert_eq!(resumed["playback"]["time_ms"], 800);
    assert_eq!(resumed["playback"]["frame_index"], 8);
    lib.run(
        &[
            "--library-catalog",
            &json!({"action":"scan","root":lib.0.join("movies")}).to_string(),
        ],
        true,
    );
    let catalog = lib.watch("library", json!({}));
    assert!(
        catalog["items"]
            .as_array()
            .unwrap()
            .contains(&first["item"]),
        "{catalog}"
    );
    // Persisted watch-state.json must never contain a named viewer map or identifying fields.
    let persisted = fs::read_to_string(lib.0.join("watch-state.json")).unwrap();
    for forbidden in [
        "profiles",
        "active_profile",
        "\"active\"",
        "\"profile\"",
        "viewer",
        "last_watched_ms",
    ] {
        assert!(!persisted.contains(forbidden), "unexpected {forbidden} in {persisted}");
    }
    // Named viewer actions and profile parameters must be rejected.
    lib.run(
        &["--watch-state", "select", r#"{"profile":"Evening"}"#],
        false,
    );
    lib.run(&["--watch-state", "profiles", "{}"], false);
    lib.run(
        &["--watch-state", "continue", r#"{"profile":"Default"}"#],
        false,
    );
    let done = lib.watch("update", json!({"source":path,"position_ms":1500}));
    assert_eq!(done["item"]["watched"], true);
    assert_eq!(lib.watch("resume", item.clone())["start_ms"], 0);
    let cont_after_done = lib.watch("continue", json!({}));
    assert_eq!(cont_after_done["items"].as_array().unwrap().len(), 1);
    assert_eq!(cont_after_done["items"][0]["source"], json!(other));
    let reset = lib.watch("unwatched", item.clone());
    assert_eq!(reset["item"]["position_ms"], 0);
    assert_eq!(reset["item"]["watched"], false);
    assert_eq!(lib.watch("watched", item.clone())["item"]["watched"], true);
    lib.run(
        &[
            "--watch-state",
            "update",
            &json!({"source":path,"position_ms":2001}).to_string(),
        ],
        false,
    );
    lib.run(
        &["--watch-state", "resume", r#"{"source":"missing.mov"}"#],
        false,
    );
    // Clear one item and confirm the other remains, then clear all.
    let cleared_one = lib.watch("clear", json!({"source":path}));
    assert_eq!(cleared_one["cleared"], 1);
    assert_eq!(cleared_one["remaining"], 1);
    let remaining = lib.watch("continue", json!({}));
    assert_eq!(remaining["items"].as_array().unwrap().len(), 1);
    assert_eq!(remaining["items"][0]["source"], json!(other));
    let cleared_all = lib.watch("clear", json!({}));
    assert_eq!(cleared_all["cleared"], 1);
    assert_eq!(cleared_all["remaining"], 0);
    assert_eq!(lib.watch("continue", json!({}))["items"], json!([]));
    assert_eq!(lib.watch("history", json!({}))["items"], json!([]));
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn served_watch_state_scopes_failures_and_reopens_saved_media() {
    let lib = Library::new("served");
    let source = lib.movie("Show.mov");
    enable_mcp_settings(&lib.0);
    let (server, port, key) = start_serve(&lib.0);
    let tools = rpc_call(port, &key, "tools/list", json!({}));
    let descriptor = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "watch_state")
        .unwrap();
    assert_eq!(
        descriptor["inputSchema"]["properties"]["threshold_percent"]["maximum"],
        100
    );
    assert!(descriptor["inputSchema"]["properties"].get("profile").is_none());
    let good = tool_call(
        port,
        &key,
        "watch_state",
        json!({"input":{"action":"update","source":source,"position_ms":750}}),
    );
    assert_eq!(good["resume_ms"], 750);
    assert!(good.get("profile").is_none());
    let connection = lib.0.join("connection");
    fs::write(&connection, format!("127.0.0.1:{port}\n{key}\n")).unwrap();
    let studio: Value = serde_json::from_str(&lib.run(
        &[
            "--studio",
            connection.to_str().unwrap(),
            "watch_state",
            r#"{"action":"continue"}"#,
        ],
        true,
    ))
    .unwrap();
    assert_eq!(studio["items"][0], good["item"]);
    for arguments in [
        json!({"action":"update","source":source,"position_ms":3000}),
        json!({"action":"select","profile":"Room"}),
        json!({"action":"profiles"}),
        json!({"action":"continue","profile":"Room"}),
        json!({"action":"update","source":source,"position_ms":0,"typo":true}),
    ] {
        let result = rpc_call(
            port,
            &key,
            "tools/call",
            json!({"name":"watch_state","arguments":arguments}),
        );
        assert_eq!(result["isError"], true, "{result}");
    }
    assert_eq!(
        tool_call(port, &key, "watch_state", json!({"action":"continue"}))["items"][0],
        good["item"]
    );
    assert_eq!(
        tool_call(port, &key, "library_catalog", json!({"action":"status"}))["action"],
        "status"
    );
    let recording = std::env::var_os("DISC_TEST_WATCH_MEDIA").map(PathBuf::from);
    let saved = recording.as_ref().map(|path| {
        let duration = disc_library::watch_state::file_duration(path).unwrap();
        let position = duration / 2;
        let progress = tool_call(
            port,
            &key,
            "watch_state",
            json!({"action":"update","source":path,"position_ms":position}),
        );
        assert_eq!(progress["resume_ms"], position);
        progress["item"].clone()
    });
    drop(server);
    let (_server, port, key) = start_serve(&lib.0);
    if let Some(item) = saved {
        let reply = tool_call(
            port,
            &key,
            "watch_state",
            json!({"action":"resume","source":item["source"]}),
        );
        assert_eq!(reply["item"], item);
        assert_eq!(reply["start_ms"], item["position_ms"]);
        assert!(reply["playback"]["frame_index"].as_u64().unwrap() > 0);
        assert!(reply["playback"]["time_ms"].as_u64().unwrap() > 0);
    }
    let resumed = tool_call(
        port,
        &key,
        "watch_state",
        json!({"action":"resume","source":source}),
    );
    assert!(resumed.get("profile").is_none());
    assert_eq!(resumed["playback"]["frame_index"], 7);
    assert_eq!(
        lib.watch("status", json!({"source":source}))["item"],
        good["item"]
    );
    let cleared = tool_call(
        port,
        &key,
        "watch_state",
        json!({"action":"clear"}),
    );
    assert_eq!(cleared["remaining"], 0);
    assert_eq!(
        tool_call(port, &key, "watch_state", json!({"action":"continue"}))["items"],
        json!([])
    );
}

#[test]
fn disc_titles_use_separate_clocks_and_keep_the_original_remote_session() {
    let lib = Library::new("disc");
    let disc = remote_disc::disc_fixture(&lib.0);
    let play = lib.remote(&disc, json!({"action":"press","button":"enter"}));
    assert_eq!(play["playback"]["media_backed"], true);
    assert!(play.get("profile").is_none());
    let jump = lib.remote(&disc, json!({"action":"jump","chapter":2}));
    assert_eq!(jump["position_ms"], 60060);
    let legacy = Library::new("existing-session");
    fs::copy(
        lib.0.join("dvd-remote-session.json"),
        legacy.0.join("dvd-remote-session.json"),
    )
    .unwrap();
    let recovered = legacy.watch("continue", json!({}));
    assert_eq!(recovered["items"][0]["position_ms"], 60060);
    legacy.watch("unwatched", json!({"source":disc, "title":1}));
    assert_eq!(legacy.watch("continue", json!({}))["items"], json!([]));
    let saved = lib.watch("continue", json!({}));
    assert_eq!(saved["items"][0]["title"], 1, "{saved} {jump}");
    assert_eq!(saved["items"][0]["position_ms"], 60060);
    let old = lib.remote(
        &disc,
        json!({"action":"inspect","resume_last_position":true}),
    );
    assert_eq!(old["current_chapter"], 2);
    lib.watch(
        "update",
        json!({"source":disc,"title":1,"position_ms":60160}),
    );
    let resumed = lib.watch("resume", json!({"source":disc,"title":1}));
    assert_eq!(resumed["playback"]["current_chapter"], 2);
    assert_eq!(resumed["playback"]["position_ms"], 60160);
    assert!(
        resumed["playback"]["playback"]["current_frame_index"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert_ne!(
        resumed["playback"]["playback"]["frame_digest"],
        jump["playback"]["frame_digest"]
    );
    enable_mcp_settings(&lib.0);
    let (server, port, key) = start_serve(&lib.0);
    let opened = tool_call(
        port,
        &key,
        "dvd_remote",
        json!({"source":disc,"action":"status"}),
    );
    assert_eq!(
        opened["playback"]["frame_digest"],
        resumed["playback"]["playback"]["frame_digest"]
    );
    let switched = tool_call(
        port,
        &key,
        "dvd_remote",
        json!({"source":disc, "action":"press", "button":"angle"}),
    );
    assert_eq!(switched["current_angle"], 2);
    assert_eq!(switched["playback"]["active_cell"], 4);
    assert_eq!(switched["playback"]["current_frame_index"], 0);
    assert!(switched["position_ms"].as_u64().unwrap() >= 60160);
    drop(server);
    lib.watch("watched", json!({"source":disc,"title":2}));
    assert_eq!(
        lib.watch("continue", json!({}))["items"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    // Clearing a disc title removes it and keeps it cleared from Continue Watching.
    let cleared = lib.watch("clear", json!({"source":disc,"title":1}));
    assert_eq!(cleared["cleared"], 1);
    assert_eq!(lib.watch("continue", json!({}))["items"], json!([]));
    let session_text = fs::read_to_string(lib.0.join("dvd-remote-session.json")).unwrap();
    assert!(!session_text.contains("profile"), "{session_text}");
    assert!(!session_text.contains("viewer"), "{session_text}");
}

#[test]
fn long_paths_and_windows_prefix_forms_round_trip_through_cli_and_rpc() {
    let lib = Library::new("longpath");
    let normal = lib.movie("Normal.mov");

    // Build a deeply nested directory whose movie path exceeds Windows MAX_PATH (260).
    let mut deep_plain = lib.0.join("movies");
    let mut step = 0usize;
    while deep_plain.join("LongPathClip.mov").to_string_lossy().len() < 285 {
        step += 1;
        deep_plain = deep_plain.join(format!("nested_segment_{step:02}_archive_collection"));
    }
    let long_plain = deep_plain.join("LongPathClip.mov");
    assert!(
        long_plain.to_string_lossy().len() >= 285,
        "expected >285-char path, got {}",
        long_plain.display()
    );

    #[cfg(windows)]
    let (deep_create, long_expected) = {
        let abs_dir = std::path::absolute(&deep_plain).unwrap();
        let abs_str = abs_dir.to_str().unwrap();
        let verbatim_dir = if abs_str.starts_with(r"\\?\") {
            abs_dir
        } else {
            PathBuf::from(format!(r"\\?\{abs_str}"))
        };
        let verbatim_file = verbatim_dir.join("LongPathClip.mov");
        (verbatim_dir, verbatim_file)
    };
    #[cfg(not(windows))]
    let (deep_create, long_expected) = (deep_plain.clone(), long_plain.clone());

    fs::create_dir_all(&deep_create).unwrap();
    let long_movie = Library::movie_at(&long_expected);
    let before = fs::read(&long_movie).unwrap();

    // 1. Normal path must never leak an unnecessary \\?\ prefix on Windows,
    //    and querying via explicit \\?\ resolves to the exact same normal entry.
    let saved_normal = lib.watch("update", json!({"source": normal, "position_ms": 620}));
    assert_eq!(saved_normal["item"]["source"], json!(normal));
    #[cfg(windows)]
    {
        let normal_str = normal.to_str().unwrap();
        assert!(!normal_str.starts_with(r"\\?\"));
        let verbatim_normal = format!(r"\\?\{normal_str}");
        let by_verbatim = lib.watch("status", json!({"source": verbatim_normal}));
        assert_eq!(by_verbatim["item"], saved_normal["item"]);
    }

    // 2. Extended-length (>285-char) path works through CLI update, status,
    //    continue, and resume—including when supplied WITHOUT \\?\ on Windows.
    let saved_long = lib.watch(
        "update",
        json!({"source": long_plain, "position_ms": 910}),
    );
    assert_eq!(saved_long["item"]["duration_ms"], 2000);
    assert_eq!(saved_long["resume_ms"], 910);
    #[cfg(windows)]
    assert!(
        saved_long["item"]["source"]
            .as_str()
            .unwrap()
            .starts_with(r"\\?\"),
        "long Windows path should preserve verbatim prefix: {}",
        saved_long["item"]["source"]
    );
    #[cfg(not(windows))]
    assert_eq!(
        saved_long["item"]["source"],
        json!(fs::canonicalize(&long_movie).unwrap())
    );

    let status_via_plain = lib.watch("status", json!({"source": long_plain}));
    assert_eq!(status_via_plain["item"], saved_long["item"]);
    let status_via_exact = lib.watch("status", json!({"source": long_movie}));
    assert_eq!(status_via_exact["item"], saved_long["item"]);

    let resumed = lib.watch("resume", json!({"source": long_plain}));
    assert_eq!(resumed["start_ms"], 910);
    assert_eq!(resumed["playback"]["frame_index"], 9);
    assert_eq!(resumed["playback"]["time_ms"], 900);

    // 3. Served RPC reproduces both ordinary long-path resume and scoped failure isolation.
    enable_mcp_settings(&lib.0);
    let (_server, port, key) = start_serve(&lib.0);
    let rpc_resumed = tool_call(
        port,
        &key,
        "watch_state",
        json!({"action": "resume", "source": long_plain}),
    );
    assert_eq!(rpc_resumed["item"], saved_long["item"]);
    assert_eq!(rpc_resumed["playback"]["frame_index"], 9);

    let scoped_err = rpc_call(
        port,
        &key,
        "tools/call",
        json!({
            "name": "watch_state",
            "arguments": {"action": "update", "source": long_plain, "position_ms": 9999}
        }),
    );
    assert_eq!(scoped_err["isError"], true, "{scoped_err}");

    let still_ok = tool_call(
        port,
        &key,
        "watch_state",
        json!({"action": "continue"}),
    );
    assert_eq!(still_ok["items"][0], saved_long["item"]);
    assert_eq!(still_ok["items"][1], saved_normal["item"]);
    assert_eq!(fs::read(&long_movie).unwrap(), before);
}
