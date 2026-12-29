//! End-to-end ownership of the MIDI control surface: the shipped binary is
//! driven through the command line and the served local RPC surface, a
//! recorded standard MIDI session is replayed against the mapping, and the
//! registry, widget and digest contracts that carry the operation are held
//! to the same mapping.

use disc_library::settings_registry::{self, Origin, SettingsRegistry};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// The recorded session the test replays: a standard MIDI file carrying a
/// pad, a knob and a program change on the first channel and a second pad
/// on the second channel.
fn recording() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/midi/control-surface-session.mid")
}

struct Workspace(PathBuf);

impl std::ops::Deref for Workspace {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn workspace(name: &str) -> Workspace {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the system clock runs")
        .as_micros();
    let root = std::env::temp_dir().join(format!(
        "midi-control-{name}-{}-{stamp}",
        std::process::id()
    ));
    fs::create_dir_all(&root).expect("the workspace is created");
    Workspace(root)
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

fn run_cli(data: &Path, args: &[String]) -> std::process::Output {
    fs::create_dir_all(data).expect("the command data directory");
    Command::new(binary())
        .current_dir(data)
        .args(args)
        .env("DISC_LIBRARY_DATA", data)
        .output()
        .expect("the product binary runs")
}

/// Runs one control-surface action and reads the answer.
fn control(data: &Path, action: &str, body: Value) -> Value {
    let mut args = vec!["--midi-control".to_owned(), action.to_owned()];
    if !body.as_object().expect("the body is an object").is_empty() {
        args.push(body.to_string());
    }
    let output = run_cli(data, &args);
    assert!(
        output.status.success(),
        "command {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("the answer is JSON")
}

/// Runs one control-surface action that must be refused.
fn control_error(data: &Path, action: &str, body: Value) -> String {
    let mut args = vec!["--midi-control".to_owned(), action.to_owned()];
    if !body.as_object().expect("the body is an object").is_empty() {
        args.push(body.to_string());
    }
    let output = run_cli(data, &args);
    assert!(
        !output.status.success(),
        "command {args:?} must refuse: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).trim().to_owned()
}

/// The served product surface: one HTTP request per connection, bearer key
/// from the data directory, Host header naming the port.
struct Serve {
    child: Child,
    port: u16,
    key: String,
    stderr_log: PathBuf,
}

impl Serve {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).expect("the data directory is created");
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n\nadv.serve_acp=true\nadv.serve_a2a=true\n",
        )
        .expect("the settings enable MCP");
        let stderr_log = data.join("serve.stderr.log");
        let stderr_file = fs::File::create(&stderr_log).expect("stderr log file");
        let child = Command::new(binary())
            .current_dir(data)
            .arg("--serve")
            .arg("0")
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::from(stderr_file))
            .spawn()
            .expect("the RPC server starts");
        let mut server = Self {
            child,
            port: 0,
            key: String::new(),
            stderr_log,
        };
        let mut address = String::new();
        BufReader::new(
            server
                .child
                .stdout
                .take()
                .expect("the server prints its address"),
        )
        .read_line(&mut address)
        .expect("the address line is read");
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server printed {address:?}"
        );
        server.port = address
            .trim()
            .strip_prefix("http://127.0.0.1:")
            .and_then(|rest| rest.split('/').next())
            .and_then(|port| port.parse::<u16>().ok())
            .expect("the printed server address carries a valid port");
        server.key = fs::read_to_string(data.join("server.key")).expect("the server key exists");
        server
    }

    fn rpc(&self, route: &str, method: &str, params: Value) -> Value {
        let request =
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        write!(
            stream,
            "POST /{route} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            request.len(),
            request
        )
        .expect("the request is written");
        let mut response = Vec::new();
        if let Err(err) = stream.read_to_end(&mut response) {
            let log = fs::read_to_string(&self.stderr_log).unwrap_or_default();
            panic!(
                "the reply is read: {err:?} (partial={} bytes: {:?}; server stderr: {log:?})",
                response.len(),
                String::from_utf8_lossy(&response)
            );
        }
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the reply has headers");
        serde_json::from_slice(&response[split + 4..]).expect("the JSON-RPC reply")
    }

    fn request(&self, method: &str, params: Value) -> Value {
        let reply = self.rpc("mcp", method, params);
        assert!(reply.get("error").is_none(), "RPC failed: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.request("tools/call", json!({"name": name, "arguments": arguments}))
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn a_bound_trigger_fires_its_action_when_the_recorded_session_is_replayed() {
    let space = workspace("replay");
    let data = space.join("data");

    control(&data, "profile_save", json!({"name": "Live"}));
    let bound = control(
        &data,
        "bind",
        json!({
            "profile": "Live",
            "trigger": "note:36",
            "target": "toggle_recording",
        }),
    );
    // The answer names the profile the binding landed in and the binding
    // itself.
    assert_eq!(bound["profile"], "Live", "{bound}");
    assert_eq!(bound["binding"]["trigger"], "note:36", "{bound}");
    assert_eq!(
        bound["binding"]["action"]["kind"], "toggle_recording",
        "{bound}"
    );

    let replay = control(
        &data,
        "run",
        json!({"path": recording().display().to_string()}),
    );
    let fired = replay["fired"].as_array().expect("the fired actions");
    assert_eq!(fired.len(), 1, "{replay}");
    assert_eq!(fired[0]["action"]["kind"], "toggle_recording", "{replay}");
    assert_eq!(fired[0]["trigger"], "note:36", "{replay}");
    assert_eq!(fired[0]["profile"], "Live", "{replay}");
    // The recording carries six channel messages; the mapping answers the
    // one that matches the binding.
    assert_eq!(replay["messages"], 6, "{replay}");
}

#[test]
fn a_pad_can_drive_a_library_action() {
    let space = workspace("library");
    let data = space.join("data");

    control(&data, "profile_save", json!({"name": "Live"}));
    // The recording's second pad sits on the second channel, so the binding
    // names that channel and the first channel's pad stays its own.
    let bound = control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "note:40@2", "target": "library_report"}),
    );
    assert_eq!(
        bound["binding"]["action"]["kind"], "library_report",
        "{bound}"
    );

    let replay = control(
        &data,
        "run",
        json!({"path": recording().display().to_string()}),
    );
    let fired = replay["fired"].as_array().expect("the fired actions");
    assert_eq!(fired.len(), 1, "{replay}");
    assert_eq!(fired[0]["action"]["kind"], "library_report", "{replay}");
    assert_eq!(fired[0]["trigger"], "note:40@2", "{replay}");
    // The library answered the pad.
    assert!(fired[0]["result"].is_object(), "{replay}");
}

#[test]
fn the_knob_and_the_program_change_fire_their_own_bindings() {
    let space = workspace("knob");
    let data = space.join("data");

    control(&data, "profile_save", json!({"name": "Live"}));
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "cc:74", "target": "toggle_streaming"}),
    );
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "prog:5", "target": "flush_replay_buffer"}),
    );

    let replay = control(
        &data,
        "run",
        json!({"path": recording().display().to_string()}),
    );
    let fired = replay["fired"].as_array().expect("the fired actions");
    let kinds: Vec<&str> = fired
        .iter()
        .filter_map(|entry| entry["action"]["kind"].as_str())
        .collect();
    assert!(kinds.contains(&"toggle_streaming"), "{replay}");
    assert!(kinds.contains(&"flush_replay_buffer"), "{replay}");
}

#[test]
fn learn_binds_the_next_message_the_surface_sends() {
    let space = workspace("learn");
    let data = space.join("data");

    control(&data, "profile_save", json!({"name": "Live"}));
    control(
        &data,
        "learn_start",
        json!({"profile": "Live", "target": "toggle_source_mute"}),
    );
    let learned = control(&data, "run", json!({"bytes": "144,74,120"}));
    let bindings = learned["learned"].as_array().expect("the learned bindings");
    assert_eq!(bindings.len(), 1, "{learned}");
    // The learned trigger carries the channel the surface sent the note on,
    // so a pad on another channel stays its own binding.
    assert_eq!(bindings[0]["trigger"], "note:74@1", "{learned}");
    assert_eq!(
        bindings[0]["action"]["kind"], "toggle_source_mute",
        "{learned}"
    );

    // The learned binding now fires the action it was learned for.
    let replay = control(&data, "run", json!({"bytes": "144,74,120"}));
    let fired = replay["fired"].as_array().expect("the fired actions");
    assert_eq!(fired.len(), 1, "{replay}");
    assert_eq!(fired[0]["action"]["kind"], "toggle_source_mute", "{replay}");
}

#[test]
fn a_binding_can_be_removed_and_a_learn_can_be_cancelled() {
    let space = workspace("unbind");
    let data = space.join("data");

    control(&data, "profile_save", json!({"name": "Live"}));
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "note:36", "target": "toggle_recording"}),
    );
    control(
        &data,
        "unbind",
        json!({"profile": "Live", "trigger": "note:36"}),
    );
    let replay = control(&data, "run", json!({"bytes": "144,36,100"}));
    assert!(
        replay["fired"]
            .as_array()
            .expect("the fired actions")
            .is_empty(),
        "{replay}"
    );

    control(
        &data,
        "learn_start",
        json!({"profile": "Live", "target": "toggle_recording"}),
    );
    let cancelled = control(&data, "learn_cancel", json!({}));
    assert_eq!(cancelled["cancelled"], true, "{cancelled}");
    let after = control(&data, "run", json!({"bytes": "144,36,100"}));
    assert!(
        after["learned"]
            .as_array()
            .expect("the learned bindings")
            .is_empty(),
        "{after}"
    );
}

#[test]
fn a_profile_survives_an_export_and_an_import() {
    let space = workspace("export");
    let data = space.join("data");
    let exported = space.join("live.json");

    control(&data, "profile_save", json!({"name": "Live"}));
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "note:36", "target": "toggle_recording"}),
    );
    control(
        &data,
        "profile_export",
        json!({"name": "Live", "path": exported.display().to_string()}),
    );
    assert!(exported.is_file(), "the profile was exported");

    control(&data, "profile_delete", json!({"name": "Live"}));
    let profiles = control(&data, "profiles", json!({}));
    assert!(
        !profiles["profiles"]
            .as_array()
            .expect("the profile list")
            .iter()
            .any(|profile| profile["name"] == "Live"),
        "{profiles}"
    );

    control(
        &data,
        "profile_import",
        json!({"path": exported.display().to_string()}),
    );
    let replay = control(&data, "run", json!({"bytes": "144,36,100"}));
    let fired = replay["fired"].as_array().expect("the fired actions");
    assert_eq!(fired.len(), 1, "{replay}");
    assert_eq!(fired[0]["action"]["kind"], "toggle_recording", "{replay}");
}

#[test]
fn the_feedback_switch_reaches_the_surface() {
    let space = workspace("feedback");
    let data = space.join("data");

    control(&data, "profile_save", json!({"name": "Live"}));
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "note:36", "target": "toggle_recording"}),
    );
    control(&data, "feedback", json!({"enabled": true, "lights": true}));
    let lit = control(&data, "run", json!({"bytes": "144,36,100"}));
    let feedback = lit["feedback"].as_array().expect("the feedback bytes");
    assert!(!feedback.is_empty(), "{lit}");

    control(&data, "feedback", json!({"enabled": false}));
    let dark = control(&data, "run", json!({"bytes": "144,36,100"}));
    assert!(
        dark["feedback"]
            .as_array()
            .expect("the feedback bytes")
            .is_empty(),
        "{dark}"
    );
}

#[test]
fn the_mapping_reports_its_ports_its_profiles_and_its_state() {
    let space = workspace("state");
    let data = space.join("data");

    let devices = control(&data, "devices", json!({}));
    assert!(devices["inputs"].is_array(), "{devices}");
    assert!(devices["outputs"].is_array(), "{devices}");

    control(&data, "profile_save", json!({"name": "Live"}));
    let profiles = control(&data, "profiles", json!({}));
    let names: Vec<&str> = profiles["profiles"]
        .as_array()
        .expect("the profile list")
        .iter()
        .filter_map(|profile| profile["name"].as_str())
        .collect();
    assert!(names.contains(&"Live"), "{profiles}");

    let state = control(&data, "state", json!({}));
    assert_eq!(state["active"], "Live", "{state}");
}

#[test]
fn the_mapping_refuses_a_binding_it_cannot_honour() {
    let space = workspace("refuse");
    let data = space.join("data");

    control(&data, "profile_save", json!({"name": "Live"}));
    let error = control_error(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "note:36", "target": "fly_a_kite"}),
    );
    assert!(error.contains("fly_a_kite"), "{error}");

    let missing = control_error(&data, "profile_activate", json!({"name": "Nowhere"}));
    assert!(missing.contains("Nowhere"), "{missing}");
}

#[test]
fn the_served_surface_carries_the_operation() {
    let space = workspace("rpc");
    let data = space.join("data");
    let server = Serve::start(&data);

    let tools = server.request("tools/list", json!({}));
    let names: Vec<&str> = tools["tools"]
        .as_array()
        .expect("the tool list")
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    assert!(names.contains(&"midi_control"), "{tools:?}");

    control(&data, "profile_save", json!({"name": "Live"}));
    let answer = server.call("midi_control", json!({"action": "profiles"}));
    assert_eq!(answer["isError"], false, "{answer}");
    let structured = &answer["structuredContent"];
    let listed: Vec<&str> = structured["profiles"]
        .as_array()
        .expect("the profile list")
        .iter()
        .filter_map(|profile| profile["name"].as_str())
        .collect();
    assert!(listed.contains(&"Live"), "{answer}");
}

#[test]
fn the_registry_carries_the_operation_and_its_settings() {
    let names: Vec<&str> = settings_registry::OPERATIONS
        .iter()
        .map(|operation| operation.0)
        .collect();
    assert!(names.contains(&"midi_control"), "{names:?}");

    let registry = SettingsRegistry::new();
    let descriptors = registry.descriptors();
    for (key, kind) in [
        ("midi.input_device", settings_registry::ValueType::Text),
        ("midi.output_device", settings_registry::ValueType::Text),
        ("midi.feedback_enabled", settings_registry::ValueType::Bool),
        ("midi.active_profile", settings_registry::ValueType::Text),
        ("midi.learn_timeout_ms", settings_registry::ValueType::Int),
        ("midi.note_hold_ms", settings_registry::ValueType::Int),
    ] {
        let descriptor = descriptors
            .iter()
            .find(|descriptor| descriptor.key == key)
            .unwrap_or_else(|| panic!("the registry carries {key}"));
        assert_eq!(descriptor.kind, kind, "{key}");
        // The settings carry no ceiling the program invented.
        assert_eq!(
            descriptor.upper_bound,
            settings_registry::UpperBound::Unbounded,
            "{key}"
        );
    }
    let feedback = descriptors
        .iter()
        .find(|descriptor| descriptor.key == "midi.feedback_enabled")
        .expect("the feedback switch is registered");
    assert_eq!(feedback.kind, settings_registry::ValueType::Bool);
    assert_eq!(feedback.rule, settings_registry::Rule::Boolean);
    assert_eq!(
        feedback.default,
        settings_registry::SettingValue::Bool(true)
    );
}

#[test]
fn the_saved_mapping_is_a_named_document_the_product_owns() {
    let space = workspace("document");
    let data = space.join("data");

    control(&data, "profile_save", json!({"name": "Live"}));
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "note:36", "target": "toggle_recording"}),
    );
    let saved: Value = serde_json::from_slice(
        &fs::read(data.join("midi-control.json")).expect("the mapping was saved"),
    )
    .expect("the mapping is a document");
    assert_eq!(saved["format"], "midi-control", "{saved}");
    assert_eq!(saved["active"], "Live", "{saved}");
    let profiles = saved["profiles"].as_array().expect("the profile list");
    assert_eq!(profiles.len(), 1, "{saved}");
    assert_eq!(
        profiles[0]["bindings"]
            .as_array()
            .expect("the bindings")
            .len(),
        1
    );
    // The port the surface sends from is a setting the host owns, so a
    // saved mapping and the settings registry agree on what they mean.
    let mut registry = SettingsRegistry::new();
    registry
        .set(
            "midi.input_device",
            settings_registry::SettingValue::Text(String::new()),
            Origin::UserOverride,
        )
        .expect("the port setting takes a text value");
    let (_, origin) = registry
        .get_with_origin("midi.input_device")
        .expect("the port setting is known");
    assert_eq!(origin, Origin::UserOverride);
}

#[test]
fn saving_an_existing_profile_by_name_preserves_its_bindings() {
    let space = workspace("preserve-bindings");
    let data = space.join("data");

    control(&data, "profile_save", json!({"name": "Live"}));
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "note:36", "target": "toggle_recording"}),
    );
    let resaved = control(&data, "profile_save", json!({"name": "Live"}));
    assert_eq!(
        resaved["profile"]["bindings"]
            .as_array()
            .expect("bindings")
            .len(),
        1,
        "{resaved}"
    );
    let replay = control(&data, "run", json!({"bytes": "144,36,100"}));
    assert_eq!(replay["fired"].as_array().unwrap().len(), 1, "{replay}");
}

#[test]
fn zero_data_system_status_and_song_triggers_work_end_to_end() {
    let space = workspace("system-status");
    let data = space.join("data");

    control(&data, "profile_save", json!({"name": "Live"}));
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "note:36", "target": "toggle_recording"}),
    );
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "sys:song_position=261", "target": "toggle_streaming"}),
    );
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "sys:song_select=7", "target": "library_status"}),
    );

    // 0xF6 (Tune Request) must not stall subsequent Note On, Song Position 261, or Song Select 7.
    let replay = control(
        &data,
        "run",
        json!({"bytes": [0xF6, 0x90, 36, 100, 0xF2, 0x05, 0x02, 0xF3, 7]}),
    );
    let fired = replay["fired"].as_array().expect("fired actions");
    assert_eq!(fired.len(), 3, "{replay}");
    assert_eq!(fired[0]["trigger"], "note:36");
    assert_eq!(fired[1]["trigger"], "sys:song_position=261");
    assert_eq!(fired[2]["trigger"], "sys:song_select=7");

    // Non-matching song position / song select values must not fire.
    let miss = control(&data, "run", json!({"bytes": [0xF2, 0x00, 0x00, 0xF3, 0]}));
    assert!(miss["fired"].as_array().unwrap().is_empty(), "{miss}");
}

#[test]
fn learn_start_emits_learning_feedback_and_fired_note_emits_note_off() {
    let space = workspace("feedback-wired");
    let data = space.join("data");

    control(&data, "profile_save", json!({"name": "Live"}));
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "note:36", "target": "toggle_recording"}),
    );

    let armed = control(
        &data,
        "learn_start",
        json!({"profile": "Live", "target": "toggle_streaming"}),
    );
    assert_eq!(
        armed["feedback"],
        json!([176, 16, 127, 176, 17, 127, 176, 18, 0]),
        "{armed}"
    );
    let cancelled = control(&data, "learn_cancel", json!({}));
    assert_eq!(
        cancelled["feedback"],
        json!([176, 16, 0, 176, 17, 0, 176, 18, 0]),
        "{cancelled}"
    );

    let fired = control(&data, "run", json!({"bytes": "144,36,100"}));
    let fb: Vec<u64> = fired["feedback"]
        .as_array()
        .expect("feedback bytes")
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    // Includes Note On [144, 36, 100], fired green light, AND Note Off [128, 36, 0].
    assert!(fb.windows(3).any(|w| w == [144, 36, 100]), "{fb:?}");
    assert!(fb.windows(3).any(|w| w == [128, 36, 0]), "{fb:?}");
}

#[test]
fn recorded_fixture_is_valid_format_one_and_running_status_multitrack_smf_replays_in_tick_order() {
    let parsed = disc_library::midi_file::MidiFile::from_path(&recording())
        .expect("shipped fixture parses cleanly");
    assert_eq!(parsed.format, 1, "shipped 2-track fixture must be Format 1");
    assert_eq!(parsed.events.len(), 6);

    // Build a real Format 1 2-track SMF with running status and interleaved timestamps.
    let space = workspace("smf-format1-running");
    let data = space.join("data");
    let midi_path = space.join("interleaved.mid");
    let mut smf = Vec::new();
    smf.extend_from_slice(b"MThd");
    smf.extend_from_slice(&6u32.to_be_bytes());
    smf.extend_from_slice(&1u16.to_be_bytes()); // Format 1
    smf.extend_from_slice(&2u16.to_be_bytes()); // 2 tracks
    smf.extend_from_slice(&96u16.to_be_bytes());
    // Track 0: note 36 at tick 48, running-status note 37 at tick 96
    let t0: Vec<u8> = vec![
        0x30, 0x90, 36, 100, 0x30, 37, 100, // running status!
        0x00, 0xFF, 0x2F, 0x00,
    ];
    // Track 1: CC 74 at tick 24 (earlier than track 0's tick 48!)
    let t1: Vec<u8> = vec![0x18, 0xB0, 74, 127, 0x00, 0xFF, 0x2F, 0x00];
    for track in [&t0, &t1] {
        smf.extend_from_slice(b"MTrk");
        smf.extend_from_slice(&(track.len() as u32).to_be_bytes());
        smf.extend_from_slice(track);
    }
    fs::write(&midi_path, &smf).expect("write multi-track SMF");

    control(&data, "profile_save", json!({"name": "Live"}));
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "cc:74", "target": "toggle_streaming"}),
    );
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "note:36", "target": "toggle_recording"}),
    );
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "note:37", "target": "toggle_source_mute"}),
    );

    let replay = control(
        &data,
        "run",
        json!({"path": midi_path.display().to_string()}),
    );
    let kinds: Vec<&str> = replay["fired"]
        .as_array()
        .expect("fired")
        .iter()
        .map(|entry| entry["action"]["kind"].as_str().unwrap())
        .collect();
    assert_eq!(
        kinds,
        vec!["toggle_streaming", "toggle_recording", "toggle_source_mute"],
        "Format 1 tracks must replay in chronological tick order (24, 48, 96): {replay}"
    );
}

#[test]
fn windows_device_names_and_mcp_strict_midi_contract_work_end_to_end() {
    let space = workspace("mcp-strict-midi");
    let data = space.join("data");
    let server = Serve::start(&data);

    let devs = server.call("midi_control", json!({"action": "devices"}));
    assert_eq!(devs["isError"], false, "{devs}");
    for port in devs["structuredContent"]["outputs"]
        .as_array()
        .expect("outputs")
    {
        let name = port["name"].as_str().unwrap_or_default();
        assert!(
            !name.starts_with("MIDI port ("),
            "Windows port name must not be corrupted: {name:?}"
        );
    }

    // Structured bindings & byte array must be accepted by the strict MCP contract.
    let saved = server.call(
        "midi_control",
        json!({
            "action": "profile_save",
            "name": "Live",
            "bindings": [{"trigger": "note:36", "action": {"kind": "toggle_recording"}}]
        }),
    );
    assert_eq!(saved["isError"], false, "{saved}");

    let ran = server.call(
        "midi_control",
        json!({"action": "run", "bytes": [144, 36, 100]}),
    );
    assert_eq!(ran["isError"], false, "{ran}");
    assert_eq!(
        ran["structuredContent"]["fired"].as_array().unwrap().len(),
        1
    );

    // Unknown key must be rejected by the strict MCP schema.
    let bad = server.call(
        "midi_control",
        json!({"action": "profiles", "bogus_key": true}),
    );
    assert_eq!(bad["isError"], true, "{bad}");
}

#[test]
fn actions_command_exposes_catalog_over_cli_and_replays_catalog_entry_on_real_smf() {
    let space = workspace("actions-cli");
    let data = space.join("data");

    // Positional CLI form advertised in usage: `--midi-control actions`.
    let by_arg = control(&data, "actions", json!({}));
    assert_eq!(
        by_arg["actions"],
        disc_library::midi_control::action_catalog(),
        "{by_arg}"
    );
    assert_eq!(
        by_arg["triggers"],
        disc_library::midi_control::trigger_catalog(),
        "{by_arg}"
    );

    // JSON-body CLI form: `--midi-control '{"action":"actions"}'`.
    let raw = run_cli(
        &data,
        &[
            "--midi-control".to_owned(),
            r#"{"action":"actions"}"#.to_owned(),
        ],
    );
    assert!(
        raw.status.success(),
        "JSON-body actions failed: {}",
        String::from_utf8_lossy(&raw.stderr)
    );
    let by_json: Value = serde_json::from_slice(&raw.stdout).expect("valid JSON");
    assert_eq!(by_json, by_arg);

    // Scoped failure: unknown extra field is refused locally without breaking subsequent calls.
    let err = control_error(&data, "actions", json!({"unexpected": true}));
    assert!(err.contains("unexpected"), "{err}");

    // Discover a real action and trigger kind from the catalog output, bind them,
    // and replay the real Standard MIDI File fixture end to end.
    let discovered_action = by_arg["actions"]
        .as_array()
        .expect("actions array")
        .iter()
        .find_map(|entry| {
            let kind = entry["kind"].as_str()?;
            (kind == "library_report").then_some(kind.to_owned())
        })
        .expect("catalog exposes library_report");
    let discovered_trigger_kind = by_arg["triggers"]["note"]["kind"]
        .as_str()
        .expect("catalog exposes note trigger kind");
    assert_eq!(discovered_trigger_kind, "note");

    control(&data, "profile_save", json!({"name": "CatalogLive"}));
    control(
        &data,
        "bind",
        json!({
            "profile": "CatalogLive",
            "trigger": format!("{discovered_trigger_kind}:40@2"),
            "target": discovered_action,
        }),
    );
    let replay = control(
        &data,
        "run",
        json!({"path": recording().display().to_string()}),
    );
    let fired = replay["fired"].as_array().expect("fired actions");
    assert_eq!(fired.len(), 1, "{replay}");
    assert_eq!(fired[0]["action"]["kind"], "library_report", "{replay}");
    assert!(fired[0]["result"].is_object(), "{replay}");
}

#[test]
fn actions_command_is_advertised_and_callable_over_mcp_rpc() {
    let space = workspace("actions-mcp");
    let data = space.join("data");
    let server = Serve::start(&data);

    // Verify `tools/list` advertises `"actions"` in the `midi_control` inputSchema enum.
    let tools = server.request("tools/list", json!({}));
    let midi_tool = tools["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .find(|tool| tool["name"] == "midi_control")
        .expect("midi_control tool present");
    let action_enum = midi_tool["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .expect("midi_control action enum");
    assert!(
        action_enum.iter().any(|value| value == "actions"),
        "midi_control MCP schema must advertise 'actions': {action_enum:?}"
    );

    // Invoke `midi_control` with `{"action": "actions"}` over MCP JSON-RPC.
    let reply = server.call("midi_control", json!({"action": "actions"}));
    assert_eq!(reply["isError"], false, "{reply}");
    let structured = &reply["structuredContent"];
    assert_eq!(
        structured["actions"],
        disc_library::midi_control::action_catalog(),
        "{reply}"
    );
    assert_eq!(
        structured["triggers"],
        disc_library::midi_control::trigger_catalog(),
        "{reply}"
    );

    // Scoped failure on unknown field must stay local and not affect subsequent calls.
    let bad = server.call(
        "midi_control",
        json!({"action": "actions", "unknown_field": 1}),
    );
    assert_eq!(bad["isError"], true, "{bad}");
    let after = server.call("midi_control", json!({"action": "actions"}));
    assert_eq!(after["isError"], false, "{after}");
    assert_eq!(after["structuredContent"], *structured);
}

#[test]
fn runtime_midi_timings_are_configurable_over_cli_settings_and_mcp_on_real_smf() {
    let space = workspace("runtime-timings");
    let data = space.join("data");

    // 1. Verify merged operations catalog preserves both midi_control and master operations,
    //    exposes learn_timeout_ms & note_hold_ms, and carries a valid canonical content_digest.
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops_doc: Value = serde_json::from_str(&fs::read_to_string(&ops_path).expect("read ops"))
        .expect("parse operations.dzv3");
    for required_op in [
        "midi_control",
        "per_app_audio",
        "timecode_slate",
        "preview_viewport",
        "stream_health",
        "time_remap",
    ] {
        assert!(
            ops_doc["controls"][required_op].is_object(),
            "operations.dzv3 must preserve {required_op}"
        );
    }
    let midi_fields = ops_doc["controls"]["midi_control"]["fields"]
        .as_array()
        .expect("midi_control fields");
    assert!(
        midi_fields.iter().any(|v| v == "learn_timeout_ms:uint"),
        "{midi_fields:?}"
    );
    assert!(
        midi_fields.iter().any(|v| v == "note_hold_ms:uint"),
        "{midi_fields:?}"
    );

    // 2. Configure note_hold_ms via CLI `feedback` action and replay real SMF fixture.
    control(&data, "profile_save", json!({"name": "Live"}));
    control(
        &data,
        "bind",
        json!({"profile": "Live", "trigger": "note:36", "target": "toggle_recording"}),
    );
    let fb = control(&data, "feedback", json!({"note_hold_ms": 210}));
    assert_eq!(fb["note_hold_ms"], 210, "{fb}");
    let replay_saved = control(
        &data,
        "run",
        json!({"path": recording().display().to_string()}),
    );
    assert_eq!(replay_saved["note_hold_ms"], 210, "{replay_saved}");
    assert_eq!(replay_saved["fired"].as_array().unwrap().len(), 1);

    // 3. Configure midi.note_hold_ms and midi.learn_timeout_ms via CLI `--settings-set`.
    let set_hold = run_cli(
        &data,
        &[
            "--settings-set".to_owned(),
            "midi.note_hold_ms=85".to_owned(),
        ],
    );
    assert!(
        set_hold.status.success(),
        "settings-set midi.note_hold_ms failed: {}",
        String::from_utf8_lossy(&set_hold.stderr)
    );
    let set_learn = run_cli(
        &data,
        &[
            "--settings-set".to_owned(),
            "midi.learn_timeout_ms=12000".to_owned(),
        ],
    );
    assert!(
        set_learn.status.success(),
        "settings-set midi.learn_timeout_ms failed: {}",
        String::from_utf8_lossy(&set_learn.stderr)
    );

    let replay_setting = control(
        &data,
        "run",
        json!({"path": recording().display().to_string()}),
    );
    assert_eq!(replay_setting["note_hold_ms"], 85, "{replay_setting}");

    let replay_explicit = control(
        &data,
        "run",
        json!({"path": recording().display().to_string(), "note_hold_ms": 35}),
    );
    assert_eq!(replay_explicit["note_hold_ms"], 35, "{replay_explicit}");

    let armed_setting = control(
        &data,
        "learn_start",
        json!({"profile": "Live", "target": "toggle_streaming"}),
    );
    assert_eq!(armed_setting["learn_timeout_ms"], 12_000, "{armed_setting}");
    let armed_explicit = control(
        &data,
        "learn_start",
        json!({"profile": "Live", "target": "toggle_streaming", "learn_timeout_ms": 4_500}),
    );
    assert_eq!(
        armed_explicit["learn_timeout_ms"], 4_500,
        "{armed_explicit}"
    );
    control(&data, "learn_cancel", json!({}));

    let bad_zero = control_error(
        &data,
        "learn_start",
        json!({"profile": "Live", "target": "toggle_streaming", "learn_timeout_ms": 0}),
    );
    assert!(
        bad_zero.contains("greater than zero")
            || bad_zero.contains("out of range")
            || bad_zero.contains("minimum"),
        "{bad_zero}"
    );

    // 4. Verify live MCP surface advertises and honors both runtime timing fields.
    let server = Serve::start(&data);
    let tools = server.request("tools/list", json!({}));
    let midi_tool = tools["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .find(|tool| tool["name"] == "midi_control")
        .expect("midi_control tool");
    assert!(midi_tool["inputSchema"]["properties"]["learn_timeout_ms"].is_object());
    assert!(midi_tool["inputSchema"]["properties"]["note_hold_ms"].is_object());

    let mcp_run = server.call(
        "midi_control",
        json!({
            "action": "run",
            "path": recording().display().to_string(),
            "note_hold_ms": 65,
        }),
    );
    assert_eq!(mcp_run["isError"], false, "{mcp_run}");
    assert_eq!(
        mcp_run["structuredContent"]["note_hold_ms"], 65,
        "{mcp_run}"
    );

    let mcp_learn = server.call(
        "midi_control",
        json!({
            "action": "learn_start",
            "profile": "Live",
            "target": "toggle_streaming",
            "learn_timeout_ms": 6_000,
        }),
    );
    assert_eq!(mcp_learn["isError"], false, "{mcp_learn}");
    assert_eq!(
        mcp_learn["structuredContent"]["learn_timeout_ms"], 6_000,
        "{mcp_learn}"
    );

    let mcp_bad = server.call(
        "midi_control",
        json!({
            "action": "learn_start",
            "profile": "Live",
            "target": "toggle_streaming",
            "learn_timeout_ms": 0,
        }),
    );
    assert_eq!(mcp_bad["isError"], true, "{mcp_bad}");
}

#[test]
fn large_smf_replay_is_linear_and_coalesces_repeated_pad_note_offs() {
    let space = workspace("large-smf-coalesce");
    let data = space.join("data");
    control(&data, "profile_save", json!({"name": "Live"}));
    control(
        &data,
        "bind",
        json!({
            "profile": "Live",
            "trigger": "note:36",
            "target": "toggle_recording",
        }),
    );

    // Build a real 10,000-event Format 0 Standard MIDI File with 5 repeated presses of note 36.
    const TOTAL_EVENTS: usize = 10_000;
    let mut track = Vec::with_capacity(TOTAL_EVENTS * 4 + 4);
    for index in 0..TOTAL_EVENTS {
        let note = if index % 2_000 == 0 {
            36u8
        } else {
            (40 + (index % 80)) as u8
        };
        track.push(0x01);
        track.push(0x90);
        track.push(note);
        track.push(100);
    }
    track.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);
    let mut smf = Vec::with_capacity(22 + track.len());
    smf.extend_from_slice(b"MThd");
    smf.extend_from_slice(&6u32.to_be_bytes());
    smf.extend_from_slice(&0u16.to_be_bytes());
    smf.extend_from_slice(&1u16.to_be_bytes());
    smf.extend_from_slice(&480u16.to_be_bytes());
    smf.extend_from_slice(b"MTrk");
    smf.extend_from_slice(&(track.len() as u32).to_be_bytes());
    smf.extend_from_slice(&track);

    let midi_path = space.join("large-session.mid");
    fs::write(&midi_path, &smf).expect("write large SMF fixture");

    let replay = control(
        &data,
        "run",
        json!({"path": midi_path.display().to_string(), "note_hold_ms": 120}),
    );
    assert_eq!(replay["messages"], TOTAL_EVENTS, "{replay}");
    assert_eq!(replay["fired"].as_array().expect("fired array").len(), 5);
    let fb: Vec<u8> = replay["feedback"]
        .as_array()
        .expect("feedback array")
        .iter()
        .map(|v| v.as_u64().expect("byte") as u8)
        .collect();
    let note_on_count = fb.windows(3).filter(|w| *w == [0x90, 36, 100]).count();
    let note_off_count = fb.windows(3).filter(|w| *w == [0x80, 36, 0]).count();
    assert_eq!(note_on_count, 5, "all 5 pad echoes transmit Note On");
    assert_eq!(
        note_off_count, 1,
        "repeated pad echoes coalesce pending Note Offs into a single Note Off"
    );
}
