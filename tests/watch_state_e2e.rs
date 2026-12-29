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
    fn movie(&self, name: &str) -> PathBuf {
        let path = self.0.join("movies").join(name);
        let mut writer = Mp4Writer::create(&path, 48, 32, 10, &MediaTags::default(), &[]).unwrap();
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
        path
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
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn files_profiles_catalog_and_threshold_survive_restarts() {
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
    assert!(first["item"]["last_watched_ms"].as_u64().unwrap() > 0);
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
    lib.watch("select", json!({"profile":"Evening"}));
    assert_eq!(
        lib.watch("profiles", json!({}))["profiles"],
        json!(["Default", "Evening"])
    );
    assert_eq!(lib.watch("continue", json!({}))["items"], json!([]));
    assert_eq!(
        lib.watch("status", item.clone())["item"]["last_watched_ms"],
        Value::Null
    );
    let done = lib.watch("update", json!({"source":path,"position_ms":1500}));
    assert_eq!(done["item"]["watched"], true);
    assert_eq!(lib.watch("resume", item.clone())["start_ms"], 0);
    assert_eq!(lib.watch("continue", json!({}))["items"], json!([]));
    let reset = lib.watch("unwatched", item.clone());
    assert_eq!(reset["item"]["position_ms"], 0);
    assert_eq!(reset["item"]["watched"], false);
    assert_eq!(
        reset["item"]["last_watched_ms"],
        done["item"]["last_watched_ms"]
    );
    assert_eq!(lib.watch("watched", item.clone())["item"]["watched"], true);
    lib.watch("select", json!({"profile":"Default"}));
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
    assert_eq!(lib.watch("status", item)["item"], first["item"]);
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
    tool_call(
        port,
        &key,
        "watch_state",
        json!({"action":"select","profile":"Room"}),
    );
    let good = tool_call(
        port,
        &key,
        "watch_state",
        json!({"input":{"action":"update","source":source,"position_ms":750}}),
    );
    assert_eq!(good["resume_ms"], 750);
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
        json!({"action":"select","profile":" "}),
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
    assert_eq!(resumed["profile"], "Room");
    assert_eq!(resumed["playback"]["frame_index"], 7);
    assert_eq!(
        lib.watch("status", json!({"source":source}))["item"],
        good["item"]
    );
}

#[test]
fn disc_titles_use_separate_clocks_and_keep_the_original_remote_session() {
    let lib = Library::new("disc");
    let disc = remote_disc::disc_fixture(&lib.0);
    let play = lib.remote(&disc, json!({"action":"press","button":"enter"}));
    assert_eq!(play["playback"]["media_backed"], true);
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
    assert_eq!(recovered["items"][0]["last_watched_ms"], Value::Null);
    legacy.watch("unwatched", json!({"source":disc, "title":1}));
    assert_eq!(legacy.watch("continue", json!({}))["items"], json!([]));
    let saved = lib.watch("continue", json!({}));
    assert_eq!(saved["items"][0]["title"], 1, "{saved} {jump}");
    assert_eq!(saved["items"][0]["position_ms"], 60060);
    lib.watch("select", json!({"profile":"Guest"}));
    let fresh = lib.remote(&disc, json!({"action":"status"}));
    assert_eq!(fresh["in_title"], false);
    assert_eq!(lib.watch("continue", json!({}))["items"], json!([]));
    lib.watch("select", json!({"profile":"Default"}));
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
}
