//! Exercise the shipped command and loopback server with the radio song
//! history. PCM samples are encoded and decoded in files only. The loopback
//! stream is silent and no test opens an audio output device.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::audio_track_splitter::audio_codecs::PcmTrack;
use disc_library::audio_track_splitter::stream::{decode_input, detect_format, write_wav};
use serde_json::{json, Value};
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

const OP: &str = "radio_song_history";
const FLAG: &str = "--radio-song-history";

struct Files(PathBuf);
impl Files {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "song-history-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    /// The radio state directory holding the history store and audio copies.
    fn state(&self) -> PathBuf {
        self.0.join("radio-podcast")
    }
    fn store(&self) -> PathBuf {
        self.state().join("radio_song_history.json")
    }
    fn song_audio(&self) -> PathBuf {
        self.state().join("song-audio")
    }
    fn cli(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .current_dir(&self.0)
            .env("DISC_LIBRARY_DATA", &self.0)
            .output()
            .unwrap()
    }
    fn success(&self, args: &[&str]) -> Value {
        let out = self.cli(args);
        assert!(out.status.success(), "{}", message(&out));
        serde_json::from_slice(&out.stdout).unwrap_or_else(|_| panic!("{}", message(&out)))
    }
    fn run(&self, x: Value) -> Value {
        self.success(&[FLAG, &x.to_string()])
    }
    fn failure(&self, x: Value) -> String {
        let out = self.cli(&[FLAG, &x.to_string()]);
        assert!(!out.status.success(), "unexpected success for {x}");
        message(&out)
    }
    /// A mono PCM ramp makes missing or zeroed samples detectable.
    fn recording(&self, name: &str, frames: usize) -> PathBuf {
        let path = self.file(name);
        let samples = (0..frames)
            .map(|i| i as f32 / frames as f32 - 0.5)
            .collect();
        let track = PcmTrack::new(8000, 1, samples);
        fs::write(&path, write_wav(&track).unwrap()).unwrap();
        path
    }
    /// Record one song at a fixed start time; ends 180 seconds later.
    fn record(&self, title: &str, artist: &str, started: u64) -> Value {
        self.run(json!({
            "action": "record",
            "station_id": "jazz-fm",
            "station_name": "Jazz FM",
            "url": "http://radio.example/jazz",
            "title": title,
            "artist": artist,
            "genre": "Jazz",
            "started_epoch_secs": started,
            "ended_epoch_secs": started + 180,
        }))
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn message(output: &Output) -> String {
    format!(
        "{} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// A minimal Icecast-style endpoint announcing two silent songs. The first
/// announcement labels the opening chunk; the second splits it, exactly like
/// a live DJ show.
fn spawn_silent_icecast() -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let url = format!("http://{addr}/live.pcm");
    let handle = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            // Read the complete request, including fragmented TCP headers.
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                stream.read_exact(&mut byte).unwrap();
                request.push(byte[0]);
            }
            let metaint = 4096usize;
            let hdr = format!(
                "ICY 200 OK\r\nContent-Type: audio/pcm\r\nicy-name: Silent Jazz FM\r\nicy-genre: Jazz\r\nicy-br: 320\r\nicy-metaint: {metaint}\r\n\r\n"
            );
            let _ = stream.write_all(hdr.as_bytes());
            let meta = |title: &str| -> Vec<u8> {
                let payload = format!("StreamTitle='{title}';");
                // ICY metadata length is one byte counting 16-byte blocks.
                let blocks = payload.len().div_ceil(16);
                let mut out = vec![0u8; 1 + blocks * 16];
                out[0] = u8::try_from(blocks).unwrap();
                out[1..1 + payload.len()].copy_from_slice(payload.as_bytes());
                out
            };
            let silent = vec![0u8; metaint * 2];
            let _ = stream.write_all(&silent[..metaint]);
            let _ = stream.write_all(&meta("Miles Davis - So What"));
            let _ = stream.write_all(&silent[metaint..]);
            let _ = stream.write_all(&meta("John Coltrane - Blue Train"));
            let _ = stream.write_all(&silent);
            let _ = stream.flush();
        }
    });
    (url, handle)
}

#[test]
fn cli_records_browses_searches_filters_exports_and_clears() {
    let f = Files::new();
    let first = f.record("Blue Train", "John Coltrane", 1000);
    assert_eq!(first["action"], "record");
    assert_eq!(first["entry"]["id"], 0);
    assert_eq!(first["entry"]["duration_secs"], 180);
    assert_eq!(first["entry"]["station_name"], "Jazz FM");
    assert_eq!(first["entry"]["genre"], "Jazz");
    assert_eq!(first["entry"]["source"], "manual");
    assert_eq!(first["pruned"], 0);
    assert_eq!(first["retained"], 0);
    assert_eq!(first["entries"], 1);

    let second = f.record("So What", "Miles Davis", 2000);
    assert_eq!(second["entry"]["id"], 1);

    // The store is a real file inside the radio state directory.
    assert!(f.store().is_file());
    let document: Value = serde_json::from_str(&fs::read_to_string(f.store()).unwrap()).unwrap();
    assert_eq!(document["entries"].as_array().unwrap().len(), 2);

    let listed = f.run(json!({"action": "list", "limit": 10}));
    assert_eq!(listed["action"], "list");
    assert_eq!(listed["total"], 2);
    assert_eq!(listed["returned"], 2);
    // Newest first.
    assert_eq!(listed["entries"][0]["title"], "So What");
    assert_eq!(listed["entries"][1]["title"], "Blue Train");

    // Pagination walks the same order.
    let page = f.run(json!({"action": "list", "offset": 1, "limit": 1}));
    assert_eq!(page["total"], 2);
    assert_eq!(page["returned"], 1);
    assert_eq!(page["entries"][0]["id"], 0);

    let found = f.run(json!({"action": "search", "query": "so what"}));
    assert_eq!(found["total"], 1);
    assert_eq!(found["entries"][0]["title"], "So What");

    let by_station = f.run(json!({"action": "filter", "station_name": "jazz"}));
    assert_eq!(by_station["total"], 2);
    let no_audio = f.run(json!({"action": "filter", "has_audio": false}));
    assert_eq!(no_audio["total"], 2);
    let by_query = f.run(json!({"action": "filter", "query": "blue"}));
    assert_eq!(by_query["total"], 1);
    assert_eq!(by_query["entries"][0]["artist"], "John Coltrane");

    let status = f.run(json!({"action": "status"}));
    assert_eq!(status["action"], "status");
    assert_eq!(status["entries"], 2);
    assert_eq!(status["stations"], 1);
    assert_eq!(status["retained_audio_files"], 0);
    assert_eq!(Path::new(status["store"].as_str().unwrap()), f.store());
    assert_eq!(status["oldest_started_epoch_secs"], 1000);
    assert_eq!(status["newest_started_epoch_secs"], 2000);

    // The default action is status.
    let bare = f.run(json!({}));
    assert_eq!(bare["action"], "status");

    let output = f.file("exports").join("history.json");
    let exported = f.run(json!({"action": "export", "output": output.display().to_string()}));
    assert_eq!(exported["count"], 2);
    assert!(output.is_file());
    let written: Value = serde_json::from_str(&fs::read_to_string(&output).unwrap()).unwrap();
    assert_eq!(written["count"], 2);
    assert_eq!(written["entries"][0]["title"], "So What");

    // Exporting over the file needs overwrite.
    let clash = f.failure(json!({"action": "export", "output": output.display().to_string()}));
    assert!(clash.contains("already exists"), "{clash}");
    let overwritten = f.run(
        json!({"action": "export", "output": output.display().to_string(), "overwrite": true}),
    );
    assert_eq!(overwritten["count"], 2);

    let removed = f.run(json!({"action": "remove", "entry_id": 1}));
    assert_eq!(removed["entry"]["title"], "So What");
    assert_eq!(f.run(json!({"action": "list"}))["total"], 1);

    let cleared = f.run(json!({"action": "clear"}));
    assert_eq!(cleared["removed"], 1);
    assert_eq!(cleared["retained"], 0);
    assert_eq!(cleared["entries"], 0);
    assert_eq!(f.run(json!({"action": "list"}))["total"], 0);
}

#[test]
fn cli_refuses_unknown_actions_fields_and_incomplete_requests() {
    let f = Files::new();
    let unknown = f.failure(json!({"action": "frobnicate"}));
    assert!(unknown.contains("unknown action"), "{unknown}");

    let unknown_field = f.failure(json!({"action": "list", "bogus": 1}));
    assert!(
        unknown_field.contains("Unknown radio_song_history field"),
        "{unknown_field}"
    );

    // A field that belongs to another action is refused here too.
    let misplaced = f.failure(json!({"action": "search", "entry_id": 0}));
    assert!(
        misplaced.contains("Unknown radio_song_history field"),
        "{misplaced}"
    );

    let no_title = f.failure(json!({"action": "record"}));
    assert!(no_title.contains("needs a title"), "{no_title}");

    let bad_window = f.failure(json!({
        "action": "record",
        "title": "So What",
        "started_epoch_secs": 500,
        "ended_epoch_secs": 400,
    }));
    assert!(bad_window.contains("before started"), "{bad_window}");

    let no_output = f.failure(json!({"action": "export"}));
    assert!(no_output.contains("needs an output path"), "{no_output}");

    let no_query = f.failure(json!({"action": "search"}));
    assert!(no_query.contains("needs a query"), "{no_query}");

    let no_entry = f.failure(json!({"action": "save_audio"}));
    assert!(no_entry.contains("needs an entry_id"), "{no_entry}");

    // Nothing was written by any refused request.
    assert_eq!(f.run(json!({"action": "status"}))["entries"], 0);
}

#[test]
fn saved_settings_drive_retention_and_audio_retention() {
    let f = Files::new();
    let recording = f.recording("recording.wav", 4000);

    f.success(&[
        "--settings-set",
        "radio_song_history.retention_seconds=3600",
    ]);
    f.success(&["--settings-set", "radio_song_history.keep_audio=true"]);

    let got = f.success(&["--settings-get", "radio_song_history.retention_seconds"]);
    let retention = match got["value"].as_str() {
        Some(text) => text.parse::<i64>().unwrap(),
        None => got["value"].as_i64().unwrap(),
    };
    assert_eq!(retention, 3600);

    // A record without explicit timing picks the saved retention and keeps a
    // copy of the audio because keep_audio is on.
    let recorded = f.run(json!({
        "action": "record",
        "station_name": "Jazz FM",
        "title": "So What",
        "artist": "Miles Davis",
        "audio_path": recording.display().to_string(),
    }));
    assert_eq!(recorded["retention_seconds"], 3600);
    assert_eq!(recorded["pruned"], 0);
    let audio_path = recorded["entry"]["audio_path"].as_str().unwrap().to_owned();
    assert!(!Path::new(&audio_path).is_absolute());
    assert!(f.song_audio().join(&audio_path).is_file());
    assert!(recording.is_file());
    assert_eq!(recorded["entry"]["audio_saved"], true);

    // Filtering by has_audio and audio_saved finds the kept-audio entry.
    let saved_filter = f.run(json!({
        "action": "filter",
        "has_audio": true,
        "audio_saved": true,
    }));
    assert_eq!(saved_filter["total"], 1);
    assert_eq!(saved_filter["entries"][0]["title"], "So What");
    let unsaved_filter = f.run(json!({
        "action": "filter",
        "audio_saved": false,
    }));
    assert_eq!(unsaved_filter["total"], 0);

    // An explicit request field outranks the saved setting.
    let explicit = f.run(json!({
        "action": "record",
        "station_name": "Jazz FM",
        "title": "Blue Train",
        "artist": "John Coltrane",
        "retention_seconds": 0,
        "keep_audio": false,
        "audio_path": recording.display().to_string(),
    }));
    assert_eq!(explicit["retention_seconds"], 0);
    assert_eq!(explicit["entry"]["audio_path"], Value::Null);

    // The history survives in the store with the saved retention applied.
    let status = f.run(json!({"action": "status"}));
    assert_eq!(status["entries"], 2);
    assert_eq!(status["retention_seconds"], 3600);
    assert_eq!(status["keep_audio"], true);

    // Describing the settings validates the saved default for the operation.
    let described = f.success(&["--settings-describe"]);
    let rows = described.as_array().unwrap();
    let row = rows
        .iter()
        .find(|row| row["key"] == OP)
        .unwrap_or_else(|| panic!("the operation setting is described: {described}"));
    assert_eq!(row["value"], "{}");
    let retention_row = rows
        .iter()
        .find(|row| row["key"] == "radio_song_history.retention_seconds")
        .expect("the retention descriptor is described");
    assert_eq!(retention_row["unit"], "seconds");
}

#[test]
fn worker_counts_are_honored_and_the_results_stay_the_same() {
    let f = Files::new();
    for index in 0..6u64 {
        f.record(&format!("Song {index}"), "Miles Davis", 1_000 + index * 180);
    }

    // An explicit worker count is honored and does not change the answer.
    let one = f.run(json!({"action": "search", "query": "song", "workers": 1}));
    let many = f.run(json!({"action": "search", "query": "song", "workers": 6}));
    assert_eq!(one["workers"], 1);
    assert_eq!(many["workers"], 6);
    assert_eq!(one["entries"], many["entries"]);
    assert_eq!(one["total"], 6);

    // Without an explicit count the history spreads the work over the cores.
    let automatic = f.run(json!({"action": "search", "query": "song"}));
    assert!(automatic["workers"].as_u64().unwrap() >= 1);
    assert_eq!(automatic["entries"], one["entries"]);

    // A saved worker count is honored, and an explicit count outranks it.
    f.success(&["--settings-set", "radio_song_history.workers=2"]);
    let saved = f.run(json!({"action": "search", "query": "song"}));
    assert_eq!(saved["workers"], 2);
    assert_eq!(saved["entries"], one["entries"]);
    let explicit = f.run(json!({"action": "search", "query": "song", "workers": 5}));
    assert_eq!(explicit["workers"], 5);
    assert_eq!(explicit["entries"], one["entries"]);

    // The saved count reaches the other actions too.
    let status = f.run(json!({"action": "status"}));
    assert_eq!(status["workers"], 2);
    let listed = f.run(json!({"action": "list"}));
    assert_eq!(listed["workers"], 2);

    // A worker count of zero is treated as no explicit count, so the saved
    // count still applies and the run is never left without workers.
    let zero = f.run(json!({"action": "search", "query": "song", "workers": 0}));
    assert!(zero["workers"].as_u64().unwrap() >= 1);
    assert_eq!(zero["entries"], one["entries"]);
}

#[test]
fn late_audio_is_saved_and_prune_only_touches_owned_copies() {
    let f = Files::new();
    let first_recording = f.recording("first-recording.wav", 4000);
    let second_recording = f.recording("second-recording.wav", 4000);

    let old = f.record("Blue Train", "John Coltrane", 1000);
    let old_id = old["entry"]["id"].as_u64().unwrap();
    let recent = f.record("So What", "Miles Davis", 9000);
    let recent_id = recent["entry"]["id"].as_u64().unwrap();
    assert_eq!(old_id, 0);
    assert_eq!(recent_id, 1);

    // A song that already finished playing can have its retained recording
    // attached later.
    let saved = f.run(json!({
        "action": "save_audio",
        "entry_id": old_id,
        "audio_path": first_recording.display().to_string(),
    }));
    assert_eq!(saved["action"], "save_audio");
    assert_eq!(saved["entry"]["audio_saved"], true);
    assert_eq!(saved["moved"], false);
    let owned = saved["audio_path"].as_str().unwrap().to_owned();
    assert!(!Path::new(&owned).is_absolute());
    assert!(f.song_audio().join(&owned).is_file());
    assert!(first_recording.is_file());
    let copy = f.song_audio().join(&owned);
    let bytes = fs::read(&copy).unwrap();
    assert_eq!(bytes, fs::read(&first_recording).unwrap());
    let audio = decode_input(detect_format(&bytes).unwrap(), &bytes, &copy).unwrap();
    assert_eq!(
        (audio.sample_rate, audio.channels, audio.frames()),
        (8000, 1, 4000)
    );
    assert!(audio.samples.first().unwrap() < &0.0 && audio.samples.last().unwrap() > &0.0);
    assert_eq!(
        saved["audio_bytes"],
        fs::metadata(f.song_audio().join(&owned)).unwrap().len()
    );

    // Attaching again needs replace.
    let clash = f.failure(json!({
        "action": "save_audio",
        "entry_id": old_id,
        "audio_path": second_recording.display().to_string(),
    }));
    assert!(clash.contains("already has audio"), "{clash}");

    // An unknown entry is refused.
    let missing = f.failure(json!({
        "action": "save_audio",
        "entry_id": 99,
        "audio_path": second_recording.display().to_string(),
    }));
    assert!(missing.contains("no entry with id 99"), "{missing}");

    // Replace swaps the owned copy; the recording itself stays put.
    let replaced = f.run(json!({
        "action": "save_audio",
        "entry_id": old_id,
        "audio_path": second_recording.display().to_string(),
        "replace": true,
    }));
    assert_eq!(replaced["replaced"], true);
    assert_eq!(replaced["entry"]["audio_path"], replaced["audio_path"]);
    assert!(!f.song_audio().join(&owned).exists());
    let replaced_owned = replaced["audio_path"].as_str().unwrap().to_owned();
    assert!(f.song_audio().join(&replaced_owned).is_file());
    assert!(second_recording.is_file());

    // Move consumes the source after copying it into the history.
    let movable = f.recording("movable.wav", 2000);
    let moved = f.run(json!({
        "action": "save_audio",
        "entry_id": recent_id,
        "audio_path": movable.display().to_string(),
        "move": true,
    }));
    assert_eq!(moved["moved"], true);
    assert!(!movable.exists());
    let moved_owned = moved["audio_path"].as_str().unwrap().to_owned();
    assert!(f.song_audio().join(&moved_owned).is_file());

    // Pruning removes the old entry and the copies the history owns; the
    // recordings the history only references survive.
    let pruned = f.run(json!({
        "action": "prune",
        "retention_seconds": 5000,
        "now_epoch_secs": 10_000,
    }));
    assert_eq!(pruned["pruned"], 1);
    assert_eq!(pruned["entries"], 1);
    assert!(!f.song_audio().join(&replaced_owned).exists());
    assert!(f.song_audio().join(&moved_owned).is_file());
    let listed = f.run(json!({"action": "list"}));
    assert_eq!(listed["total"], 1);
    assert_eq!(listed["entries"][0]["id"], recent_id);
    let kept_audio = listed["entries"][0]["audio_path"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(f.song_audio().join(&kept_audio).is_file());
    assert!(first_recording.is_file());
    assert!(second_recording.is_file());

    // A zero retention keeps everything.
    let kept = f.run(json!({"action": "prune", "retention_seconds": 0}));
    assert_eq!(kept["pruned"], 0);
    assert_eq!(kept["retained"], 0);
    assert_eq!(kept["entries"], 1);
}

#[test]
fn remove_distinguishes_missing_audio_from_an_empty_file() {
    let f = Files::new();
    let source = f.recording("source.wav", 24);
    for missing in [true, false] {
        let saved = f.run(json!({
            "action": "record", "title": "Signal", "keep_audio": true,
            "audio_path": source,
        }));
        let entry = &saved["entry"];
        let path = f.song_audio().join(entry["audio_path"].as_str().unwrap());
        assert_eq!(fs::read(&path).unwrap(), fs::read(&source).unwrap());
        if missing {
            fs::remove_file(&path).unwrap();
        } else {
            fs::write(&path, []).unwrap();
        }
        let result = f.run(json!({"action": "remove", "entry_id": entry["id"]}));
        assert_eq!(result["removed_audio"], !missing);
        assert_eq!(result["removed_audio_bytes"], 0);
        assert!(!path.exists());
        assert_eq!(f.run(json!({"action": "list"}))["total"], 0);
    }
}

#[test]
fn served_rpc_covers_every_action_and_refuses_bad_requests() {
    let f = Files::new();
    let recording = f.recording("recording.wav", 4000);
    movie_rpc::enable_mcp_settings(&f.0);
    let (_guard, port, key) = movie_rpc::start_serve(&f.0);

    let list = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = list["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == OP)
        .expect("the radio_song_history tool is published");
    let props = &tool["inputSchema"]["properties"];
    assert!(props["query"]["description"]
        .as_str()
        .unwrap()
        .contains("stream URL"));
    let recorder = list["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "radio_recorder")
        .unwrap();
    let limit = &recorder["inputSchema"]["properties"]["limit"];
    assert_eq!(limit["minimum"], 0);
    assert!(limit.get("maximum").is_none());
    assert_eq!(tool["inputSchema"]["additionalProperties"], json!(false));
    let actions = tool["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .unwrap()
        .clone();
    for action in [
        "status",
        "record",
        "list",
        "search",
        "filter",
        "export",
        "save_audio",
        "prune",
        "remove",
        "clear",
    ] {
        assert!(actions.iter().any(|a| a == action), "{action}");
    }

    // Every field the operations widget declares is published by the tool.
    let widget: Value = serde_json::from_str(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .unwrap();
    for field in widget["controls"][OP]["fields"].as_array().unwrap() {
        let key = field.as_str().unwrap().split(':').next().unwrap();
        assert!(props[key].is_object(), "{key}");
    }

    let first = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"action": "record", "station_name": "Jazz FM", "url": "http://relay.example/live",
            "title": "Blue Train", "artist": "John Coltrane",
            "started_epoch_secs": 1000, "ended_epoch_secs": 1180}),
    );
    assert_eq!(first["entry"]["id"], 0);
    let second = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"action": "record", "station_id": "jazz-fm", "station_name": "Jazz FM",
            "title": "So What", "artist": "Miles Davis",
            "started_epoch_secs": 2000, "ended_epoch_secs": 2180,
            "audio_path": recording.display().to_string(), "keep_audio": true}),
    );
    assert_eq!(second["entry"]["audio_saved"], true);
    let owned = second["entry"]["audio_path"].as_str().unwrap().to_owned();
    assert!(f.song_audio().join(&owned).is_file());

    // Limit schema has no uncited 1000 cap; high limits and 0 are accepted.
    assert!(
        props["limit"].get("maximum").is_none(),
        "{}",
        props["limit"]
    );
    let high_limit = movie_rpc::tool_call(port, &key, OP, json!({"action": "list", "limit": 1500}));
    assert_eq!(high_limit["total"], 2);
    assert_eq!(high_limit["returned"], 2);
    let saved_only = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"action": "filter", "has_audio": true, "audio_saved": true}),
    );
    assert_eq!(saved_only["total"], 1);
    assert_eq!(saved_only["entries"][0]["title"], "So What");

    let listed = movie_rpc::tool_call(port, &key, OP, json!({"action": "list", "limit": 5}));
    assert_eq!(listed["total"], 2);
    let found = movie_rpc::tool_call(port, &key, OP, json!({"action": "search", "query": "blue"}));
    assert_eq!(found["total"], 1);
    for action in ["search", "filter"] {
        let by_url = movie_rpc::tool_call(
            port,
            &key,
            OP,
            json!({"action": action, "query": "RELAY.EXAMPLE"}),
        );
        assert_eq!(by_url["total"], 1);
        assert_eq!(by_url["entries"][0]["id"], first["entry"]["id"]);
    }
    let filtered = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"action": "filter", "has_audio": true}),
    );
    assert_eq!(filtered["total"], 1);
    let status = movie_rpc::tool_call(port, &key, OP, json!({"action": "status"}));
    assert_eq!(status["entries"], 2);

    let output = f.file("rpc-export.json");
    let exported = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"action": "export", "output": output.display().to_string()}),
    );
    assert_eq!(exported["count"], 2);
    let written: Value = serde_json::from_str(&fs::read_to_string(&output).unwrap()).unwrap();
    assert_eq!(written["entries"][0]["title"], "So What");

    // The default action is status when a request omits it.
    let implicit = movie_rpc::tool_call(port, &key, OP, json!({}));
    assert_eq!(implicit["action"], "status");

    // Refusals stay scoped: the refusal names the problem and nothing changes.
    for args in [
        json!({"action": "frobnicate"}),
        json!({"action": "list", "bogus": 1}),
        json!({"action": "record", "title": "So What", "limit": 5}),
    ] {
        let refused = movie_rpc::rpc_call(
            port,
            &key,
            "tools/call",
            json!({
                "name": OP, "arguments": args
            }),
        );
        assert_eq!(refused["isError"], true, "{args}: {refused}");
        let text = refused.to_string();
        assert!(
            text.contains("unknown action") || text.contains("Unknown radio_song_history field"),
            "{text}"
        );
    }
    assert_eq!(
        movie_rpc::tool_call(port, &key, OP, json!({"action": "list"}))["total"],
        2
    );
    let shared = movie_rpc::tool_call(
        port,
        &key,
        "radio_recorder",
        json!({"action": "history", "limit": 0}),
    );
    assert_eq!(shared["count"], 2);

    let removed = movie_rpc::tool_call(port, &key, OP, json!({"action": "remove", "entry_id": 0}));
    assert_eq!(removed["entry"]["title"], "Blue Train");
    let pruned = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"action": "prune", "retention_seconds": 5000, "now_epoch_secs": 10_000}),
    );
    assert_eq!(pruned["pruned"], 1);
    assert!(!f.song_audio().join(&owned).exists());
    let third = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"action": "record", "station_name": "Jazz FM",
            "title": "Ghost of a Rose", "started_epoch_secs": 3000,
            "ended_epoch_secs": 3180}),
    );
    assert_eq!(third["entry"]["id"], 2);
    let cleared = movie_rpc::tool_call(port, &key, OP, json!({"action": "clear"}));
    assert_eq!(cleared["removed"], 1);
    assert_eq!(
        movie_rpc::tool_call(port, &key, OP, json!({"action": "list"}))["total"],
        0
    );
}

#[test]
fn recording_a_station_adds_every_played_song_to_the_history() {
    let f = Files::new();
    let (url, server) = spawn_silent_icecast();

    let receipt = f.success(&[
        "--radio-recorder",
        &json!({
            "action": "record",
            "store_path": f.file("radio_store.json").display().to_string(),
            "station_id": "silent-jazz",
            "stream_url": url,
            "output_dir": "recordings",
            "output_format": "flac",
            "duration_secs": 5,
            "split_songs": true,
            "max_tracks": 2,
            "write_tags": false,
        })
        .to_string(),
    ]);
    server.join().unwrap();
    assert_eq!(receipt["receipt"]["tracks_saved"], 2);

    let listed = f.run(json!({"action": "list", "limit": 10}));
    assert_eq!(listed["total"], 2);
    for entry in listed["entries"].as_array().unwrap() {
        assert_eq!(entry["source"], "radio_recorder");
        assert_eq!(entry["station_name"], "Silent Jazz FM");
        // The station the recording was made from travels with the entry,
        // so the history can be filtered by that station id.
        assert_eq!(entry["station_id"], "silent-jazz");
        assert_eq!(entry["genre"], "Jazz");
        assert_eq!(entry["wishlist_matched"], false);
        let started = entry["started_epoch_secs"].as_u64().unwrap();
        let ended = entry["ended_epoch_secs"].as_u64().unwrap();
        assert!(started > 0 && ended >= started);
        // The recorded file is a reference the history never deletes.
        let path = Path::new(entry["audio_path"].as_str().unwrap());
        assert!(path.is_file(), "{}", path.display());
        assert!(path.is_absolute());
        assert_eq!(entry["audio_saved"], false);
    }
    let titles: Vec<&str> = listed["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["title"].as_str().unwrap())
        .collect();
    assert!(titles.contains(&"So What"), "{titles:?}");
    assert!(titles.contains(&"Blue Train"), "{titles:?}");
    let artists: Vec<&str> = listed["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["artist"].as_str().unwrap())
        .collect();
    assert!(artists.contains(&"Miles Davis"), "{artists:?}");
    assert!(artists.contains(&"John Coltrane"), "{artists:?}");

    // The recording survives removal of its history entry.
    let first_id = listed["entries"][0]["id"].as_u64().unwrap();
    let first_path = listed["entries"][0]["audio_path"]
        .as_str()
        .unwrap()
        .to_owned();
    let removed = f.run(json!({"action": "remove", "entry_id": first_id}));
    assert_eq!(removed["removed_audio"], false);
    assert!(Path::new(&first_path).is_file());
    assert_eq!(f.run(json!({"action": "list"}))["total"], 1);
}

#[test]
fn radio_recorder_history_and_song_history_share_one_consistent_store() {
    let f = Files::new();

    // 1. Legacy radio_podcast `record_station` route writes to the unified store.
    let (url1, server1) = spawn_silent_icecast();
    let rec1 = f.success(&[
        "--radio-recorder",
        "record_station",
        &json!({
            "url": url1,
            "name": "Silent Jazz FM",
            "output_dir": f.file("rec-podcast").display().to_string(),
            "output_format": "source",
            "duration_seconds": 5,
            "split_on_metadata": true,
            "write_tags": false,
        })
        .to_string(),
    ]);
    server1.join().unwrap();
    assert_eq!(rec1["tracks_written"], 2, "{rec1}");

    let song_before = f.run(json!({"action": "list"}));
    let legacy_before = f.success(&["--radio-recorder", "history"]);
    let status_before = f.success(&["--radio-recorder", "status"]);
    assert_eq!(song_before["total"], 2, "{song_before}");
    assert_eq!(legacy_before["total"], 2, "{legacy_before}");
    assert_eq!(legacy_before["count"], 2, "{legacy_before}");
    assert_eq!(status_before["history_count"], 2, "{status_before}");

    // 2. Clearing via `radio_song_history clear` clears BOTH views together.
    let cleared = f.run(json!({"action": "clear"}));
    assert_eq!(cleared["removed"], 2, "{cleared}");
    let song_after = f.run(json!({"action": "list"}));
    let legacy_after = f.success(&["--radio-recorder", "history"]);
    let status_after = f.success(&["--radio-recorder", "status"]);
    assert_eq!(song_after["total"], 0, "{song_after}");
    assert_eq!(legacy_after["total"], 0, "{legacy_after}");
    assert_eq!(legacy_after["count"], 0, "{legacy_after}");
    assert_eq!(status_after["history_count"], 0, "{status_after}");

    // 3. Store-backed `radio_recorder record` route populates BOTH views too.
    let (url2, server2) = spawn_silent_icecast();
    let rec2 = f.success(&[
        "--radio-recorder",
        &json!({
            "action": "record",
            "store_path": f.file("radio_store.json").display().to_string(),
            "stream_url": url2,
            "output_dir": f.file("rec-store").display().to_string(),
            "output_format": "flac",
            "duration_secs": 5,
            "split_songs": true,
            "max_tracks": 2,
            "write_tags": false,
        })
        .to_string(),
    ]);
    server2.join().unwrap();
    assert_eq!(rec2["receipt"]["tracks_saved"], 2, "{rec2}");

    let song_store = f.run(json!({"action": "list"}));
    let legacy_store = f.success(&["--radio-recorder", "history"]);
    assert_eq!(song_store["total"], 2, "{song_store}");
    assert_eq!(legacy_store["total"], 2, "{legacy_store}");
    assert_eq!(legacy_store["count"], 2, "{legacy_store}");
}

#[test]
fn cli_list_and_filter_do_not_truncate_at_fifty_or_cap_at_thousand() {
    let f = Files::new();
    for i in 0..55u64 {
        f.record(&format!("Song {i:03}"), "Miles Davis", 10_000 + i * 200);
    }

    let omitted = f.run(json!({"action": "list"}));
    assert_eq!(omitted["total"], 55);
    assert_eq!(omitted["returned"], 55);

    let high_limit = f.run(json!({"action": "list", "limit": 2000}));
    assert_eq!(high_limit["total"], 55);
    assert_eq!(high_limit["returned"], 55);
}

#[test]
fn automatic_entries_keep_the_station_id_of_the_station_that_played_them() {
    let f = Files::new();
    let (url, server) = spawn_silent_icecast();

    // The station the user knows by id.
    let station = f.success(&[
        "--radio-recorder",
        "station_add",
        &json!({
            "name": "Silent Jazz FM",
            "url": url,
            "genre": "Jazz",
        })
        .to_string(),
    ]);
    assert_eq!(station["station"]["id"], "silent-jazz-fm", "{station}");

    let rec = f.success(&[
        "--radio-recorder",
        "record_station",
        &json!({
            "station_id": "silent-jazz-fm",
            "output_dir": f.file("rec-station").display().to_string(),
            "output_format": "source",
            "duration_seconds": 5,
            "split_on_metadata": true,
            "write_tags": false,
        })
        .to_string(),
    ]);
    server.join().unwrap();
    assert_eq!(rec["tracks_written"], 2, "{rec}");

    // Every song the station played carries that station id.
    let listed = f.run(json!({"action": "list"}));
    assert_eq!(listed["total"], 2, "{listed}");
    for entry in listed["entries"].as_array().unwrap() {
        assert_eq!(entry["station_id"], "silent-jazz-fm");
        assert_eq!(entry["station_name"], "Silent Jazz FM");
        assert_eq!(entry["genre"], "Jazz");
    }

    // So the history can be filtered by the station id.
    let matched = f.run(json!({"action": "filter", "station_id": "silent-jazz-fm"}));
    assert_eq!(matched["total"], 2, "{matched}");
    let other = f.run(json!({"action": "filter", "station_id": "other-station"}));
    assert_eq!(other["total"], 0, "{other}");
}

#[test]
fn a_failed_audio_deletion_is_reported_and_the_entry_is_kept() {
    let f = Files::new();
    let recording = f.recording("kept-recording.wav", 24);
    let recorded = f.record("So What", "Miles Davis", 1000);
    let entry_id = recorded["entry"]["id"].as_u64().unwrap();

    let saved = f.run(json!({
        "action": "save_audio",
        "entry_id": entry_id,
        "audio_path": recording.display().to_string(),
    }));
    let owned = saved["audio_path"].as_str().unwrap().to_owned();
    let owned_path = f.song_audio().join(&owned);
    assert!(owned_path.is_file());

    // A directory at the owned path makes remove_file fail on every host,
    // including when the process can bypass file permission checks.
    let held = f.file("held.wav");
    fs::rename(&owned_path, &held).unwrap();
    fs::create_dir(&owned_path).unwrap();
    let refused = f.failure(json!({"action": "remove", "entry_id": entry_id}));

    // The removal is refused instead of reported as a success, and the
    // entry keeps its audio so the file is not orphaned.
    assert!(refused.contains("could not be deleted"), "{refused}");
    assert!(refused.contains("the entry was kept"), "{refused}");
    let listed = f.run(json!({"action": "list"}));
    assert_eq!(listed["total"], 1, "{listed}");
    assert_eq!(listed["entries"][0]["id"], entry_id);
    assert_eq!(listed["entries"][0]["audio_path"], owned);
    assert_eq!(fs::read(&held).unwrap(), fs::read(&recording).unwrap());

    // Retry against the original file.
    fs::remove_dir(&owned_path).unwrap();
    fs::rename(&held, &owned_path).unwrap();
    let removed = f.run(json!({"action": "remove", "entry_id": entry_id}));
    assert_eq!(removed["removed_audio"], true, "{removed}");
    assert!(!owned_path.exists());
    assert_eq!(f.run(json!({"action": "list"}))["total"], 0);
}
