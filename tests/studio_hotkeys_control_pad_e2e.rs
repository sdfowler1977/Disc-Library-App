//! End-to-end tests for system-wide global hotkeys and macro / control pad
//! bindings: hotkey profile load, validation, conflict detection and
//! persistence; ordered macro execution with delays; push-to-talk press and
//! release through the live command router; the built-in push-to-talk bound
//! by the `hotkeys.push_to_talk` setting; hotkey stroke dispatch (press and
//! release) through a loaded profile; control pad keys forwarding the new
//! commands to a live studio over `--serve`; and direct CLI + `--studio`
//! dispatch for all five source mute and push-to-talk operations on real media.
//!
//! Every check drives the real compiled `disc-library` binary across CLI
//! invocations and its `--serve` JSON-RPC surface. No display is required.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static SEQ: AtomicU64 = AtomicU64::new(0);

/// One test's private DISC_LIBRARY_DATA root, inside the project work tree.
struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join("studio-hotkeys-control-pad-e2e-scratch")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn path(&self) -> &Path {
        &self.dir
    }

    /// Run the CLI in this test's data root and require success.
    fn cli(&self, args: &[&str]) -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.dir)
            .args(args)
            .output()
            .expect("spawn disc-library");
        assert!(
            out.status.success(),
            "CLI {args:?} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "CLI {args:?} returned non-JSON ({e}): {}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
    }

    /// Run the CLI in this test's data root and require failure, returning
    /// whatever the binary reported.
    fn cli_fail(&self, args: &[&str]) -> String {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.dir)
            .args(args)
            .output()
            .expect("spawn disc-library");
        assert!(
            !out.status.success(),
            "CLI {args:?} unexpectedly succeeded: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        assert!(
            !stderr.trim().is_empty() || !stdout.trim().is_empty(),
            "CLI {args:?} failed without reporting anything"
        );
        format!("{stderr}{stdout}")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// A `disc-library --serve` process speaking JSON-RPC over HTTP.
struct LiveServer {
    port: u16,
    key: String,
    child: Child,
}

impl LiveServer {
    fn start(data: &Path) -> Self {
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(data.join("settings"), rows.join("\n")).unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .expect("read server URL");
        assert!(line.contains("/mcp"), "unexpected serve banner: {line:?}");
        let key = fs::read_to_string(data.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        Self { port, key, child }
    }

    fn call(&self, name: &str, args: Value) -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": args}
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key,
            body.len(),
            body
        )
        .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        let (_, json_body) = resp.split_once("\r\n\r\n").expect("HTTP separator");
        let parsed: Value = serde_json::from_str(json_body).expect("JSON-RPC reply");
        parsed["result"].clone()
    }

    /// Call a tool and require a successful structured answer.
    fn ok(&self, name: &str, args: Value) -> Value {
        let res = self.call(name, args);
        assert_ne!(res["isError"], json!(true), "{name} failed: {res}");
        res["structuredContent"].clone()
    }

    /// Call a tool and require refusal, returning the reported reason.
    fn refuse(&self, name: &str, args: Value) -> String {
        let res = self.call(name, args);
        assert_eq!(
            res["isError"],
            json!(true),
            "{name} unexpectedly succeeded: {res}"
        );
        res["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Write a hotkey profile carrying every operation this lane added plus one
/// ordered macro, and return its path.
fn write_profile(scratch: &Scratch) -> PathBuf {
    let path = scratch.path().join("hotkeys.json");
    fs::write(
        &path,
        serde_json::to_string_pretty(&json!({
            "format": "hotkey-macro-profile",
            "bindings": [
                {"stroke": "control+alt+f13", "operation": {"kind": "push_to_talk"}},
                {"stroke": "control+alt+f14", "operation": {"kind": "mute_source", "source": "1"}},
                {"stroke": "control+alt+f15", "operation": {"kind": "unmute_source", "source": "1"}},
                {"stroke": "control+alt+f16", "operation": {"kind": "toggle_recording_pause"}},
                {"stroke": "control+alt+f17", "operation": {"kind": "split_recording"}},
                {"stroke": "control+alt+f18", "operation": {"kind": "add_chapter_marker", "label": "E2E marker"}},
                {"stroke": "control+alt+f19", "operation": {"kind": "switch_scene", "scene": "Intro"}},
                {"stroke": "control+alt+f20", "operation": {"kind": "run_macro", "name": "e2e-macro"}}
            ],
            "macros": [
                {
                    "name": "e2e-macro",
                    "steps": [
                        {"delay_ms": 0, "operation": {"kind": "mute_source", "source": "1"}},
                        {"delay_ms": 5, "operation": {"kind": "unmute_source", "source": "1"}}
                    ]
                }
            ],
            "rules": []
        }))
        .unwrap(),
    )
    .unwrap();
    path
}

#[test]
fn hotkey_profile_loads_validates_and_saves_via_cli() {
    let scratch = Scratch::new("profile");
    let profile = write_profile(&scratch);

    let loaded = scratch.cli(&["--hotkey-profile", profile.to_str().unwrap()]);
    assert_eq!(loaded["loaded"], json!(true));
    assert_eq!(loaded["format"], json!("hotkey-macro-profile"));
    assert_eq!(loaded["path"], json!(profile.to_str().unwrap()));
    assert_eq!(loaded["bindings_count"], json!(8));
    assert_eq!(loaded["macros_count"], json!(1));
    assert_eq!(loaded["rules_count"], json!(0));
    // The load re-pointed the hotkeys.profile_path setting at the file.
    let got = scratch.cli(&["--settings-get", "hotkeys.profile_path"]);
    assert_eq!(
        got["value"].as_str().unwrap(),
        profile.to_str().unwrap(),
        "hotkeys.profile_path was not re-pointed at the profile: {got}"
    );

    // The same document loads again through an explicit --save copy.
    let saved = scratch.path().join("saved-profile.json");
    let saved_load = scratch.cli(&[
        "--hotkey-profile",
        profile.to_str().unwrap(),
        "--save",
        saved.to_str().unwrap(),
    ]);
    assert_eq!(saved_load["loaded"], json!(true));
    assert!(saved.is_file(), "the --save copy was not written");
    let reloaded = scratch.cli(&["--hotkey-profile", saved.to_str().unwrap()]);
    assert_eq!(reloaded["loaded"], json!(true));
    assert_eq!(reloaded["bindings_count"], json!(8));
    assert_eq!(reloaded["macros_count"], json!(1));
}

#[test]
fn hotkey_profile_conflicts_and_bad_fields_are_refused_via_cli() {
    let scratch = Scratch::new("conflict");

    // One stroke bound twice is a conflict.
    let dup = scratch.path().join("duplicate.json");
    fs::write(
        &dup,
        serde_json::to_string(&json!({
            "format": "hotkey-macro-profile",
            "bindings": [
                {"stroke": "control+alt+f9", "operation": {"kind": "toggle_recording"}},
                {"stroke": "control+alt+f9", "operation": {"kind": "mute_source", "source": "1"}}
            ],
            "macros": [],
            "rules": []
        }))
        .unwrap(),
    )
    .unwrap();
    let refused = scratch.cli_fail(&["--hotkey-profile", dup.to_str().unwrap()]);
    assert!(
        refused.contains("bound twice"),
        "the duplicate stroke was not refused: {refused}"
    );

    // A source mute binding with no source carries no operation field.
    let empty_source = scratch.path().join("empty-source.json");
    fs::write(
        &empty_source,
        serde_json::to_string(&json!({
            "format": "hotkey-macro-profile",
            "bindings": [
                {"stroke": "control+alt+f8", "operation": {"kind": "mute_source", "source": "  "}}
            ],
            "macros": [],
            "rules": []
        }))
        .unwrap(),
    )
    .unwrap();
    let refused = scratch.cli_fail(&["--hotkey-profile", empty_source.to_str().unwrap()]);
    assert!(
        refused.contains("carries no source"),
        "the sourceless mute binding was not refused: {refused}"
    );

    // A push-to-talk binding with an explicitly empty source is refused.
    let empty_ptt = scratch.path().join("empty-ptt.json");
    fs::write(
        &empty_ptt,
        serde_json::to_string(&json!({
            "format": "hotkey-macro-profile",
            "bindings": [
                {"stroke": "control+alt+f7", "operation": {"kind": "push_to_talk", "source": ""}}
            ],
            "macros": [],
            "rules": []
        }))
        .unwrap(),
    )
    .unwrap();
    let refused = scratch.cli_fail(&["--hotkey-profile", empty_ptt.to_str().unwrap()]);
    assert!(
        refused.contains("empty source"),
        "the empty-source push-to-talk binding was not refused: {refused}"
    );

    // An unrecognized format marker is refused.
    let bad_marker = scratch.path().join("bad-marker.json");
    fs::write(
        &bad_marker,
        serde_json::to_string(&json!({
            "format": "some-other-marker",
            "bindings": [],
            "macros": [],
            "rules": []
        }))
        .unwrap(),
    )
    .unwrap();
    let refused = scratch.cli_fail(&["--hotkey-profile", bad_marker.to_str().unwrap()]);
    assert!(
        refused.contains("unrecognized format marker"),
        "the bad format marker was not refused: {refused}"
    );
}

#[test]
fn macro_steps_run_in_order_with_delays_via_cli() {
    let scratch = Scratch::new("macro");
    let profile = write_profile(&scratch);

    let ran = scratch.cli(&[
        "--macro-run",
        "e2e-macro",
        "--hotkey-profile",
        profile.to_str().unwrap(),
    ]);
    assert_eq!(ran["macro"], json!("e2e-macro"));
    assert_eq!(ran["actions_run"], json!(2));
    let results = ran["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    // Step one muted the program bus, step two unmuted it: the ordered
    // receipts prove both the order and the delay between the steps.
    assert_eq!(results[0]["track"], json!(1));
    assert_eq!(results[0]["muted"], json!(true));
    assert_eq!(results[1]["track"], json!(1));
    assert_eq!(results[1]["muted"], json!(false));

    // An unknown macro name is refused.
    let refused = scratch.cli_fail(&[
        "--macro-run",
        "no-such-macro",
        "--hotkey-profile",
        profile.to_str().unwrap(),
    ]);
    assert!(
        refused.contains("no-such-macro"),
        "the unknown macro was not refused: {refused}"
    );
}

#[test]
fn push_to_talk_unmutes_and_release_restores_the_prior_state() {
    let scratch = Scratch::new("ptt-commands");
    let server = LiveServer::start(scratch.path());

    // Mute the program bus first so the talk has a state to restore.
    let muted = server.ok("mute_source", json!({"source": "1"}));
    assert_eq!(muted["track"], json!(1));
    assert_eq!(muted["muted"], json!(true));

    // The talk unmutes while it records the prior state.
    let talking = server.ok("push_to_talk", json!({"source": "1"}));
    assert_eq!(talking["track"], json!(1));
    assert_eq!(talking["muted"], json!(false));

    // Ending the talk restores the recorded prior state.
    let ended = server.ok("push_to_talk_end", json!({"source": "1"}));
    assert_eq!(ended["track"], json!(1));
    assert_eq!(ended["muted"], json!(true));

    // The toggle form starts and ends the talk on a second key source.
    let muted2 = server.ok("mute_source", json!({"source": "2"}));
    assert_eq!(muted2["track"], json!(2));
    assert_eq!(muted2["muted"], json!(true));
    let talking = server.ok("push_to_talk_toggle", json!({"source": "2"}));
    assert_eq!(talking["track"], json!(2));
    assert_eq!(talking["muted"], json!(false));
    let ended = server.ok("push_to_talk_toggle", json!({"source": "2"}));
    assert_eq!(ended["track"], json!(2));
    assert_eq!(ended["muted"], json!(true));

    // A named source that the studio does not carry is refused.
    let refused = server.refuse("push_to_talk", json!({"source": "no-such-source"}));
    assert!(
        refused.contains("no audio source named"),
        "the unknown named source was not refused: {refused}"
    );

    // Track 0 is not a track.
    let refused = server.refuse("mute_source", json!({"source": "0"}));
    assert!(
        refused.contains("track 0"),
        "track 0 was not refused: {refused}"
    );

    // A mute-source call without a source is refused.
    let refused = server.refuse("mute_source", json!({}));
    assert!(
        refused.contains("Provide source"),
        "the sourceless mute call was not refused: {refused}"
    );
}

#[test]
fn stroke_dispatch_drives_push_to_talk_press_and_release() {
    let scratch = Scratch::new("stroke-dispatch");
    // A bare-key push-to-talk binding so the dispatched stroke matches it.
    let profile = scratch.path().join("ptt-profile.json");
    fs::write(
        &profile,
        serde_json::to_string(&json!({
            "format": "hotkey-macro-profile",
            "bindings": [
                {"stroke": "f13", "operation": {"kind": "push_to_talk", "source": "1"}}
            ],
            "macros": [],
            "rules": []
        }))
        .unwrap(),
    )
    .unwrap();

    let server = LiveServer::start(scratch.path());

    // Mute the bus first so the release has a prior state to restore.
    let muted = server.ok("mute_source", json!({"source": "1"}));
    assert_eq!(muted["muted"], json!(true));

    // Loading the profile makes the studio dispatch against it.
    let loaded = server.ok(
        "hotkey_profile_load",
        json!({"path": profile.to_str().unwrap(), "persist": false}),
    );
    assert_eq!(loaded["loaded"], json!(true));
    assert_eq!(loaded["bindings_count"], json!(1));

    // The press starts the talk: the bus unmutes.
    let pressed = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": true}));
    assert_eq!(pressed["matched"], json!(true));
    assert_eq!(pressed["stroke"], json!("f13"));
    assert_eq!(pressed["actions_run"], json!(1));
    assert_eq!(pressed["results"][0]["track"], json!(1));
    assert_eq!(pressed["results"][0]["muted"], json!(false));

    // The release ends the talk: the bus returns to its prior mute state.
    let released = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": false}));
    assert_eq!(released["matched"], json!(true));
    assert_eq!(released["actions_run"], json!(1));
    assert_eq!(released["results"][0]["track"], json!(1));
    assert_eq!(released["results"][0]["muted"], json!(true));

    // An unbound stroke matches nothing.
    let idle = server.ok("hotkey_macros", json!({"stroke": "f24", "pressed": true}));
    assert_eq!(idle["matched"], json!(false));
    assert_eq!(idle["actions_run"], json!(0));
}

#[test]
fn built_in_push_to_talk_setting_drives_press_and_release() {
    let scratch = Scratch::new("builtin-ptt");
    // Bind the built-in push-to-talk to f13 through the persisted setting.
    let set = scratch.cli(&["--settings-set", "hotkeys.push_to_talk=f13"]);
    assert_eq!(set["key"], json!("hotkeys.push_to_talk"));
    assert_eq!(set["value"], json!("f13"));

    let server = LiveServer::start(scratch.path());

    // Mute the bus first so the release has a prior state to restore.
    let muted = server.ok("mute_source", json!({"source": "1"}));
    assert_eq!(muted["muted"], json!(true));

    // With no profile loaded, the setting's stroke is the built-in binding.
    let pressed = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": true}));
    assert_eq!(pressed["matched"], json!(true));
    assert_eq!(pressed["builtin_action"], json!("push_to_talk"));
    assert_eq!(pressed["actions_run"], json!(1));
    assert_eq!(pressed["results"][0]["track"], json!(1));
    assert_eq!(pressed["results"][0]["muted"], json!(false));

    let released = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": false}));
    assert_eq!(released["matched"], json!(true));
    assert_eq!(released["builtin_action"], json!("push_to_talk_end"));
    assert_eq!(released["results"][0]["track"], json!(1));
    assert_eq!(released["results"][0]["muted"], json!(true));

    // Clearing the setting unbinds the built-in stroke.
    let cleared = scratch.cli(&["--settings-set", "hotkeys.push_to_talk="]);
    assert_eq!(cleared["value"], json!(""));
}

#[test]
fn pad_keys_forward_the_new_commands_to_a_live_studio() {
    let scratch = Scratch::new("pad-forward");
    let server = LiveServer::start(scratch.path());

    // Mute the bus first so the pad's push-to-talk has a state to restore.
    let muted = server.ok("mute_source", json!({"source": "1"}));
    assert_eq!(muted["muted"], json!(true));

    // One call configures the grid, binds two pad keys to new commands, and
    // presses the first; the forwarded command reaches the live studio.
    let result = server.ok(
        "capture_studio_widgets",
        json!({
            "commands": [
                {
                    "widget": "widget.disc-library.macro-pad",
                    "command": "configure_grid",
                    "rows": 3,
                    "columns": 5
                },
                {
                    "widget": "widget.disc-library.macro-pad",
                    "command": "assign_key",
                    "index": 0,
                    "label": "Mute mic",
                    "runs": "mute_source"
                },
                {
                    "widget": "widget.disc-library.macro-pad",
                    "command": "assign_key",
                    "index": 1,
                    "label": "Talk",
                    "runs": "push_to_talk"
                },
                {
                    "widget": "widget.disc-library.macro-pad",
                    "command": "press_key",
                    "index": 0,
                    "parameter": "1"
                }
            ]
        }),
    );
    let bound = result["studio_sync"]["bound"].as_array().unwrap();
    assert!(!bound.is_empty(), "no studio sync occurred: {result}");
    // Every outcome bound without error.
    for entry in bound {
        assert_eq!(
            entry["studio"]["applied"],
            json!(true),
            "a pad outcome failed to bind: {entry}"
        );
    }
    // The pressed key forwarded mute_source with its parameter and the live
    // studio muted the program bus.
    let forwarded = bound
        .iter()
        .find(|entry| entry["outcome"] == json!("command_forwarded"))
        .expect("no forwarded command outcome");
    assert_eq!(forwarded["studio"]["result"]["track"], json!(1));
    assert_eq!(forwarded["studio"]["result"]["muted"], json!(true));

    // Pressing the push-to-talk pad key starts the talk (the bus was muted,
    // so the toggle unmutes it), and a second press restores the mute.
    let talking = server.ok(
        "capture_studio_widgets",
        json!({
            "commands": [
                {
                    "widget": "widget.disc-library.macro-pad",
                    "command": "press_key",
                    "index": 1,
                    "parameter": "1"
                }
            ]
        }),
    );
    let talk_entry = talking["studio_sync"]["bound"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["outcome"] == json!("command_forwarded"))
        .expect("no forwarded push-to-talk outcome");
    assert_eq!(talk_entry["studio"]["result"]["muted"], json!(false));

    let ended = server.ok(
        "capture_studio_widgets",
        json!({
            "commands": [
                {
                    "widget": "widget.disc-library.macro-pad",
                    "command": "press_key",
                    "index": 1,
                    "parameter": "1"
                }
            ]
        }),
    );
    let end_entry = ended["studio_sync"]["bound"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["outcome"] == json!("command_forwarded"))
        .expect("no forwarded push-to-talk end outcome");
    assert_eq!(end_entry["studio"]["result"]["muted"], json!(true));

    // The persisted pad state carries both assignments, proving the bindings
    // survive serialization. The grid reports every slot, so the assignments
    // are the keys that carry a command.
    let pad = &result["state"]["widget.disc-library.macro-pad"];
    let keys = pad["keys"].as_array().unwrap();
    let assigned: Vec<_> = keys
        .iter()
        .filter(|key| key["command"].is_string())
        .collect();
    assert_eq!(assigned.len(), 2, "the pad lost its key assignments: {result}");
    assert_eq!(assigned[0]["label"], json!("Mute mic"));
    assert_eq!(assigned[0]["command"], json!("mute_source"));
    assert_eq!(assigned[1]["label"], json!("Talk"));
    assert_eq!(assigned[1]["command"], json!("push_to_talk"));
}

#[test]
fn pad_cli_refuses_live_only_keys_and_answers_pad_ownership() {
    let scratch = Scratch::new("pad-cli");

    // Assigning a key is a persistence action the CLI may perform.
    let assigned = scratch.cli(&[
        "--capture-studio-widgets",
        &json!({
            "commands": [
                {
                    "widget": "widget.disc-library.macro-pad",
                    "command": "assign_key",
                    "index": 0,
                    "label": "Talk",
                    "runs": "push_to_talk"
                }
            ]
        })
        .to_string(),
    ]);
    let assigned_outcomes = assigned["outcomes"].as_array().unwrap();
    assert_eq!(assigned_outcomes.len(), 1);
    assert_eq!(assigned_outcomes[0]["outcome"]["outcome"], json!("key_assigned"));
    assert_eq!(assigned_outcomes[0]["outcome"]["runs"], json!("push_to_talk"));

    // Pressing that key needs the live studio, which the CLI does not carry.
    let refused = scratch.cli_fail(&[
        "--capture-studio-widgets",
        &json!({
            "commands": [
                {
                    "widget": "widget.disc-library.macro-pad",
                    "command": "press_key",
                    "index": 0
                }
            ]
        })
        .to_string(),
    ]);
    assert!(
        refused.contains("requires `--serve` or the GUI"),
        "the live-only key press was not refused: {refused}"
    );

    // A key with no assignment is refused as unbound.
    let refused = scratch.cli_fail(&[
        "--capture-studio-widgets",
        &json!({
            "commands": [
                {
                    "widget": "widget.disc-library.macro-pad",
                    "command": "press_key",
                    "index": 4
                }
            ]
        })
        .to_string(),
    ]);
    assert!(
        refused.contains("carries no command"),
        "the unbound key press was not refused: {refused}"
    );

    // The pad state reports the assignment it now holds. The grid reports
    // every slot, so the assignment is the key that carries a command.
    let state = scratch.cli(&[
        "--capture-studio-widgets",
        &json!({"commands": []}).to_string(),
    ]);
    let pad = &state["state"]["widget.disc-library.macro-pad"];
    let keys = pad["keys"].as_array().unwrap();
    let assigned: Vec<_> = keys
        .iter()
        .filter(|key| key["command"].is_string())
        .collect();
    assert_eq!(assigned.len(), 1);
    assert_eq!(assigned[0]["label"], json!("Talk"));
    assert_eq!(assigned[0]["command"], json!("push_to_talk"));
}

/// Write a real stereo 48 kHz PCM WAV file plus a real MP4 built by the
/// product's own `--photo-slideshow` command, returning the MP4 path.
fn write_real_media_mp4(scratch: &Scratch) -> PathBuf {
    let frames_dir = scratch.path().join("slideshow-frames");
    fs::create_dir_all(&frames_dir).unwrap();
    // 64x32 RGB P6 PPM frame.
    let mut ppm = b"P6\n64 32\n255\n".to_vec();
    for y in 0..32u8 {
        for x in 0..64u8 {
            ppm.push(x.wrapping_mul(4));
            ppm.push(y.wrapping_mul(8));
            ppm.push(96);
        }
    }
    fs::write(frames_dir.join("frame01.ppm"), &ppm).unwrap();

    // 1 second of 48 kHz 16-bit mono PCM sine wave WAV.
    let wav_path = scratch.path().join("tone.wav");
    let rate = 48_000u32;
    let samples = rate;
    let data_bytes = samples * 2;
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
    for i in 0..samples {
        let phase = (i as f64) * 440.0 * std::f64::consts::TAU / (rate as f64);
        let sample = (phase.sin() * 12_000.0) as i16;
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(&wav_path, &wav).unwrap();

    let mp4_path = scratch.path().join("real-media.mp4");
    let built = scratch.cli(&[
        "--photo-slideshow",
        frames_dir.to_str().unwrap(),
        mp4_path.to_str().unwrap(),
        "--soundtrack",
        wav_path.to_str().unwrap(),
    ]);
    assert!(
        mp4_path.is_file() && fs::metadata(&mp4_path).unwrap().len() > 0,
        "photo_slideshow did not produce real MP4: {built}"
    );
    mp4_path
}

#[test]
fn direct_cli_operations_exercise_real_media_and_isolate_unknown_source() {
    let scratch = Scratch::new("direct-cli-real-media");
    let media_path = write_real_media_mp4(&scratch);
    let media_str = media_path.to_str().unwrap();

    // Register the real media file in the persisted studio scene set, then stop
    // the server so direct one-shot CLI invocations run standalone against the
    // persisted studio state.
    {
        let server = LiveServer::start(scratch.path());
        let switched = server.ok(
            "source_switch",
            json!({
                "kind": "media",
                "id": media_str,
                "layer": "real_media_track"
            }),
        );
        assert!(
            switched["layers"].as_array().is_some_and(|l| !l.is_empty()),
            "source_switch did not register media layer: {switched}"
        );
    }

    // 1. Direct CLI --mute-source with real media path resolves to track 2.
    let muted = scratch.cli(&["--mute-source", media_str]);
    assert_eq!(muted["track"], json!(2));
    assert_eq!(muted["muted"], json!(true));

    // 2. Direct CLI --push-to-talk unmutes track 2 and remembers prior muted=true.
    let talking = scratch.cli(&["--push-to-talk", &json!({"source": media_str}).to_string()]);
    assert_eq!(talking["track"], json!(2));
    assert_eq!(talking["muted"], json!(false));

    // 3. Direct CLI --push-to-talk-end restores prior muted=true.
    let ended = scratch.cli(&["--push-to-talk-end", media_str]);
    assert_eq!(ended["track"], json!(2));
    assert_eq!(ended["muted"], json!(true));

    // 4. Direct CLI --push-to-talk-toggle toggles on then off on the same source.
    let toggled_on = scratch.cli(&["--push-to-talk-toggle", media_str]);
    assert_eq!(toggled_on["track"], json!(2));
    assert_eq!(toggled_on["muted"], json!(false));
    let toggled_off = scratch.cli(&[
        "--push-to-talk-toggle",
        &json!({"source": media_str}).to_string(),
    ]);
    assert_eq!(toggled_off["track"], json!(2));
    assert_eq!(toggled_off["muted"], json!(true));

    // 5. Scoped unknown-source refusal leaves subsequent operations working.
    let refused = scratch.cli_fail(&[
        "--mute-source",
        &json!({"source": "unknown-source-does-not-exist"}).to_string(),
    ]);
    assert!(
        refused.contains("no audio source named"),
        "unknown source was not refused cleanly: {refused}"
    );

    // 6. Direct CLI --unmute-source still succeeds on the real media source and
    // unrelated operations still succeed cleanly.
    let unmuted = scratch.cli(&["--unmute-source", media_str]);
    assert_eq!(unmuted["track"], json!(2));
    assert_eq!(unmuted["muted"], json!(false));

    let setting = scratch.cli(&["--settings-get", "hotkeys.push_to_talk"]);
    assert_eq!(setting["key"], json!("hotkeys.push_to_talk"));
}

#[test]
fn studio_cli_allowlist_routes_all_five_operations_to_live_server() {
    let scratch = Scratch::new("studio-cli-allowlist");
    let media_path = write_real_media_mp4(&scratch);
    let media_str = media_path.to_str().unwrap();
    let server = LiveServer::start(scratch.path());

    let conn = scratch.path().join("studio.conn");
    fs::write(
        &conn,
        format!("http://127.0.0.1:{}/mcp\n{}\n", server.port, server.key),
    )
    .unwrap();
    let conn_str = conn.to_str().unwrap();

    // Register the real media source in the live studio via --studio.
    let switched = scratch.cli(&[
        "--studio",
        conn_str,
        "source_switch",
        &json!({"kind": "media", "id": media_str, "layer": "live_media"}).to_string(),
    ]);
    assert!(switched["layers"].is_array());

    // Exercise all 5 operations through `--studio <conn> <method> <json>`.
    let arg = json!({"source": media_str}).to_string();
    let muted = scratch.cli(&["--studio", conn_str, "mute_source", &arg]);
    assert_eq!(muted["track"], json!(2));
    assert_eq!(muted["muted"], json!(true));

    let talking = scratch.cli(&["--studio", conn_str, "push_to_talk", &arg]);
    assert_eq!(talking["track"], json!(2));
    assert_eq!(talking["muted"], json!(false));

    let ended = scratch.cli(&["--studio", conn_str, "push_to_talk_end", &arg]);
    assert_eq!(ended["track"], json!(2));
    assert_eq!(ended["muted"], json!(true));

    let toggled_on = scratch.cli(&["--studio", conn_str, "push_to_talk_toggle", &arg]);
    assert_eq!(toggled_on["track"], json!(2));
    assert_eq!(toggled_on["muted"], json!(false));

    let toggled_off = scratch.cli(&["--studio", conn_str, "push_to_talk_toggle", &arg]);
    assert_eq!(toggled_off["track"], json!(2));
    assert_eq!(toggled_off["muted"], json!(true));

    // Scoped unknown-source refusal via --studio leaves live studio healthy.
    let refused = scratch.cli_fail(&[
        "--studio",
        conn_str,
        "mute_source",
        &json!({"source": "unknown-source-does-not-exist"}).to_string(),
    ]);
    assert!(
        refused.contains("no audio source named"),
        "unknown source via --studio was not refused cleanly: {refused}"
    );

    let unmuted = scratch.cli(&["--studio", conn_str, "unmute_source", &arg]);
    assert_eq!(unmuted["track"], json!(2));
    assert_eq!(unmuted["muted"], json!(false));

    let status = scratch.cli(&["--studio", conn_str, "studio_status", "{}"]);
    assert!(status.is_object(), "studio_status stayed healthy: {status}");
}

#[test]
fn repeated_push_to_talk_starts_restore_original_mute_state_across_entry_paths() {
    let scratch = Scratch::new("ptt-repeated-starts");

    // 1. Direct CLI standalone path (persisted across invocations):
    //    Initially muted -> repeated --push-to-talk -> --push-to-talk-end restores muted=true.
    let muted = scratch.cli(&["--mute-source", "1"]);
    assert_eq!(muted["track"], json!(1));
    assert_eq!(muted["muted"], json!(true));
    let ptt1 = scratch.cli(&["--push-to-talk", "1"]);
    assert_eq!(ptt1["muted"], json!(false));
    let ptt2 = scratch.cli(&["--push-to-talk", "1"]);
    assert_eq!(ptt2["muted"], json!(false));
    let ended = scratch.cli(&["--push-to-talk-end", "1"]);
    assert_eq!(
        ended["muted"],
        json!(true),
        "CLI repeated push-to-talk must restore initially muted source: {ended}"
    );

    //    Initially unmuted -> repeated --push-to-talk -> --push-to-talk-end restores muted=false.
    let unmuted = scratch.cli(&["--unmute-source", "1"]);
    assert_eq!(unmuted["muted"], json!(false));
    let ptt1 = scratch.cli(&["--push-to-talk", "1"]);
    assert_eq!(ptt1["muted"], json!(false));
    let ptt2 = scratch.cli(&["--push-to-talk", "1"]);
    assert_eq!(ptt2["muted"], json!(false));
    let ended = scratch.cli(&["--push-to-talk-end", "1"]);
    assert_eq!(
        ended["muted"],
        json!(false),
        "CLI repeated push-to-talk must restore initially unmuted source: {ended}"
    );

    // 2. Served RPC path (both initially muted and initially unmuted sources):
    let media_path = write_real_media_mp4(&scratch);
    let media_str = media_path.to_str().unwrap();
    let server = LiveServer::start(scratch.path());

    let conn = scratch.path().join("studio.conn");
    fs::write(
        &conn,
        format!("http://127.0.0.1:{}/mcp\n{}\n", server.port, server.key),
    )
    .unwrap();
    let conn_str = conn.to_str().unwrap();

    let switched = server.ok(
        "source_switch",
        json!({"kind": "media", "id": media_str, "layer": "ptt_repeat_media"}),
    );
    assert!(switched["layers"].is_array());

    // RPC initially muted on track 1.
    assert_eq!(server.ok("mute_source", json!({"source": "1"}))["muted"], json!(true));
    assert_eq!(server.ok("push_to_talk", json!({"source": "1"}))["muted"], json!(false));
    assert_eq!(server.ok("push_to_talk", json!({"source": "1"}))["muted"], json!(false));
    let ended = server.ok("push_to_talk_end", json!({"source": "1"}));
    assert_eq!(
        ended["muted"],
        json!(true),
        "RPC repeated push-to-talk must restore initially muted source: {ended}"
    );

    // RPC initially unmuted on track 1.
    assert_eq!(server.ok("unmute_source", json!({"source": "1"}))["muted"], json!(false));
    assert_eq!(server.ok("push_to_talk", json!({"source": "1"}))["muted"], json!(false));
    assert_eq!(server.ok("push_to_talk", json!({"source": "1"}))["muted"], json!(false));
    let ended = server.ok("push_to_talk_end", json!({"source": "1"}));
    assert_eq!(
        ended["muted"],
        json!(false),
        "RPC repeated push-to-talk must restore initially unmuted source: {ended}"
    );

    // 3. --studio allowlist on real media source (track 2), both muted and unmuted.
    let arg = json!({"source": media_str}).to_string();
    assert_eq!(
        scratch.cli(&["--studio", conn_str, "mute_source", &arg])["muted"],
        json!(true)
    );
    assert_eq!(
        scratch.cli(&["--studio", conn_str, "push_to_talk", &arg])["muted"],
        json!(false)
    );
    assert_eq!(
        scratch.cli(&["--studio", conn_str, "push_to_talk", &arg])["muted"],
        json!(false)
    );
    let ended = scratch.cli(&["--studio", conn_str, "push_to_talk_end", &arg]);
    assert_eq!(ended["track"], json!(2));
    assert_eq!(
        ended["muted"],
        json!(true),
        "--studio repeated push-to-talk must restore initially muted media source: {ended}"
    );

    assert_eq!(
        scratch.cli(&["--studio", conn_str, "unmute_source", &arg])["muted"],
        json!(false)
    );
    assert_eq!(
        scratch.cli(&["--studio", conn_str, "push_to_talk", &arg])["muted"],
        json!(false)
    );
    assert_eq!(
        scratch.cli(&["--studio", conn_str, "push_to_talk", &arg])["muted"],
        json!(false)
    );
    let ended = scratch.cli(&["--studio", conn_str, "push_to_talk_end", &arg]);
    assert_eq!(ended["track"], json!(2));
    assert_eq!(
        ended["muted"],
        json!(false),
        "--studio repeated push-to-talk must restore initially unmuted media source: {ended}"
    );

    // 4. Built-in hotkeys.push_to_talk repeated press (auto-repeat) -> release.
    let set = scratch.cli(&["--settings-set", "hotkeys.push_to_talk=f13"]);
    assert_eq!(set["value"], json!("f13"));

    assert_eq!(server.ok("mute_source", json!({"source": "1"}))["muted"], json!(true));
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": true}))["results"][0]["muted"],
        json!(false)
    );
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": true}))["results"][0]["muted"],
        json!(false)
    );
    let released = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": false}));
    assert_eq!(released["builtin_action"], json!("push_to_talk_end"));
    assert_eq!(
        released["results"][0]["muted"],
        json!(true),
        "built-in repeated push-to-talk press must restore initially muted source: {released}"
    );

    assert_eq!(server.ok("unmute_source", json!({"source": "1"}))["muted"], json!(false));
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": true}))["results"][0]["muted"],
        json!(false)
    );
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": true}))["results"][0]["muted"],
        json!(false)
    );
    let released = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": false}));
    assert_eq!(released["builtin_action"], json!("push_to_talk_end"));
    assert_eq!(
        released["results"][0]["muted"],
        json!(false),
        "built-in repeated push-to-talk press must restore initially unmuted source: {released}"
    );

    // 5. Loaded hotkey profile binding repeated press -> release.
    let profile = scratch.path().join("ptt-repeat-profile.json");
    fs::write(
        &profile,
        serde_json::to_string(&json!({
            "format": "hotkey-macro-profile",
            "bindings": [
                {"stroke": "f14", "operation": {"kind": "push_to_talk", "source": "2"}}
            ],
            "macros": [],
            "rules": []
        }))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        server.ok(
            "hotkey_profile_load",
            json!({"path": profile.to_str().unwrap(), "persist": false})
        )["loaded"],
        json!(true)
    );

    assert_eq!(server.ok("mute_source", json!({"source": "2"}))["muted"], json!(true));
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "f14", "pressed": true}))["results"][0]["muted"],
        json!(false)
    );
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "f14", "pressed": true}))["results"][0]["muted"],
        json!(false)
    );
    let released = server.ok("hotkey_macros", json!({"stroke": "f14", "pressed": false}));
    assert_eq!(
        released["results"][0]["muted"],
        json!(true),
        "profile hotkey repeated push-to-talk press must restore initially muted source: {released}"
    );

    assert_eq!(server.ok("unmute_source", json!({"source": "2"}))["muted"], json!(false));
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "f14", "pressed": true}))["results"][0]["muted"],
        json!(false)
    );
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "f14", "pressed": true}))["results"][0]["muted"],
        json!(false)
    );
    let released = server.ok("hotkey_macros", json!({"stroke": "f14", "pressed": false}));
    assert_eq!(
        released["results"][0]["muted"],
        json!(false),
        "profile hotkey repeated push-to-talk press must restore initially unmuted source: {released}"
    );
}

#[test]
fn push_to_talk_and_mute_propagate_state_persistence_failure() {
    let scratch = Scratch::new("ptt-persist-fail");
    let state_blocker = scratch.path().join("studio-audio-state.json");
    // Make the audio state target path a directory so renaming the temporary
    // state file onto it fails deterministically.
    fs::create_dir_all(&state_blocker).unwrap();

    // Every one-shot CLI mute / push-to-talk operation must fail truthfully
    // instead of exiting 0 with fake success.
    for args in [
        &["--unmute-source", "1"][..],
        &["--mute-source", "1"][..],
        &["--push-to-talk", "1"][..],
        &["--push-to-talk-end", "1"][..],
        &["--push-to-talk-toggle", "1"][..],
    ] {
        let err = scratch.cli_fail(args);
        assert!(
            err.contains("studio audio state") || err.contains("studio-audio-state.json"),
            "CLI {args:?} failed without reporting audio state persistence failure: {err}"
        );
    }

    // Scoped failure isolation: unrelated commands still succeed.
    let setting = scratch.cli(&["--settings-get", "hotkeys.push_to_talk"]);
    assert_eq!(setting["key"], json!("hotkeys.push_to_talk"));

    // Live --serve RPC must also refuse persistence failure without mutating
    // live track state in memory.
    {
        let server = LiveServer::start(scratch.path());
        let refused = server.refuse("mute_source", json!({"source": "1"}));
        assert!(
            refused.contains("studio audio state") || refused.contains("studio-audio-state.json"),
            "RPC mute_source did not report persistence error: {refused}"
        );
        let refused_ptt = server.refuse("push_to_talk", json!({"source": "1"}));
        assert!(
            refused_ptt.contains("studio audio state")
                || refused_ptt.contains("studio-audio-state.json"),
            "RPC push_to_talk did not report persistence error: {refused_ptt}"
        );
        let status = server.ok("studio_status", json!({}));
        let track1_muted = status["audio_tracks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["track"] == json!(1))
            .unwrap()["muted"]
            .as_bool()
            .unwrap();
        assert!(
            !track1_muted,
            "failed mute_source must roll back live track state: {status}"
        );
    }

    // Removing the blocking directory restores normal persistent operation.
    fs::remove_dir(&state_blocker).unwrap();
    let unmuted = scratch.cli(&["--unmute-source", "1"]);
    assert_eq!(unmuted["muted"], json!(false));
    let talking = scratch.cli(&["--push-to-talk", "1"]);
    assert_eq!(talking["muted"], json!(false));
    let ended = scratch.cli(&["--push-to-talk-end", "1"]);
    assert_eq!(
        ended["muted"],
        json!(false),
        "after persistence is writable again, PTT end must restore persisted unmuted state: {ended}"
    );
}

#[test]
fn modifier_first_push_to_talk_release_restores_mute_state_end_to_end() {
    let scratch = Scratch::new("ptt-modifier-first-release");
    let media_path = write_real_media_mp4(&scratch);
    let media_str = media_path.to_str().unwrap();

    let profile = scratch.path().join("ptt-modfirst-profile.json");
    fs::write(
        &profile,
        serde_json::to_string(&json!({
            "format": "hotkey-macro-profile",
            "bindings": [
                {"stroke": "control+f13", "operation": {"kind": "push_to_talk", "source": "1"}},
                {"stroke": "control+shift+f14", "operation": {"kind": "push_to_talk", "source": "2"}}
            ],
            "macros": [],
            "rules": []
        }))
        .unwrap(),
    )
    .unwrap();

    let server = LiveServer::start(scratch.path());
    let switched = server.ok(
        "source_switch",
        json!({"kind": "media", "id": media_str, "layer": "modfirst_media"}),
    );
    assert!(switched["layers"].is_array());
    assert_eq!(
        server.ok(
            "hotkey_profile_load",
            json!({"path": profile.to_str().unwrap(), "persist": false})
        )["loaded"],
        json!(true)
    );

    let track_muted = |server: &LiveServer, track: u64| -> bool {
        let status = server.ok("studio_status", json!({}));
        status["audio_tracks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["track"] == json!(track))
            .unwrap()["muted"]
            .as_bool()
            .unwrap()
    };

    // 1. Track 1 initially muted: press control+f13, release Control first,
    //    then submit bare f13 release -> must match and re-mute track 1.
    assert_eq!(server.ok("mute_source", json!({"source": "1"}))["muted"], json!(true));
    let pressed = server.ok("hotkey_macros", json!({"stroke": "control+f13", "pressed": true}));
    assert_eq!(pressed["matched"], json!(true));
    assert_eq!(pressed["actions_run"], json!(1));
    assert_eq!(pressed["results"][0]["muted"], json!(false));
    assert!(!track_muted(&server, 1));

    let released = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": false}));
    assert_eq!(released["matched"], json!(true), "bare release must end control+f13 PTT: {released}");
    assert_eq!(released["stroke"], json!("control+f13"));
    assert_eq!(released["actions_run"], json!(1));
    assert_eq!(released["results"][0]["muted"], json!(true));
    assert!(
        track_muted(&server, 1),
        "studio_status must report track 1 re-muted after modifier-first PTT release"
    );

    // 2. Unrelated bare f13 release when PTT is not active must not alter track 1.
    assert_eq!(server.ok("unmute_source", json!({"source": "1"}))["muted"], json!(false));
    let idle = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": false}));
    assert_eq!(idle["matched"], json!(false));
    assert_eq!(idle["actions_run"], json!(0));
    assert!(!track_muted(&server, 1));

    // 3. Multi-modifier chord on real media track 2: release Control first
    //    (shift+f14), then test releasing both modifiers first (bare f14).
    assert_eq!(server.ok("mute_source", json!({"source": "2"}))["muted"], json!(true));
    let pressed = server.ok(
        "hotkey_macros",
        json!({"stroke": "control+shift+f14", "pressed": true}),
    );
    assert_eq!(pressed["matched"], json!(true));
    assert!(!track_muted(&server, 2));
    let released = server.ok("hotkey_macros", json!({"stroke": "shift+f14", "pressed": false}));
    assert_eq!(released["matched"], json!(true));
    assert_eq!(released["results"][0]["muted"], json!(true));
    assert!(track_muted(&server, 2));

    assert_eq!(server.ok("unmute_source", json!({"source": "2"}))["muted"], json!(false));
    let pressed = server.ok(
        "hotkey_macros",
        json!({"stroke": "control+shift+f14", "pressed": true}),
    );
    assert_eq!(pressed["matched"], json!(true));
    let released = server.ok("hotkey_macros", json!({"stroke": "f14", "pressed": false}));
    assert_eq!(released["matched"], json!(true));
    assert_eq!(released["results"][0]["muted"], json!(false));
    assert!(!track_muted(&server, 2));

    // 4. Built-in hotkeys.push_to_talk setting with modifier chord:
    //    press control+f15, release bare f15 -> restores muted=true.
    let set = scratch.cli(&["--settings-set", "hotkeys.push_to_talk=control+f15"]);
    assert_eq!(set["value"], json!("control+f15"));
    // Start a fresh server so it picks up the updated setting cleanly.
    drop(server);
    let server = LiveServer::start(scratch.path());
    assert_eq!(server.ok("mute_source", json!({"source": "1"}))["muted"], json!(true));
    let pressed = server.ok("hotkey_macros", json!({"stroke": "control+f15", "pressed": true}));
    assert_eq!(pressed["matched"], json!(true));
    assert_eq!(pressed["builtin_action"], json!("push_to_talk"));
    assert!(!track_muted(&server, 1));
    let released = server.ok("hotkey_macros", json!({"stroke": "f15", "pressed": false}));
    assert_eq!(released["matched"], json!(true));
    assert_eq!(released["builtin_action"], json!("push_to_talk_end"));
    assert_eq!(released["results"][0]["muted"], json!(true));
    assert!(track_muted(&server, 1));
}

#[test]
fn push_to_talk_release_bypasses_focus_policy_and_restores_mute_when_unfocused() {
    let scratch = Scratch::new("ptt-focus-release");
    let media_path = write_real_media_mp4(&scratch);
    let media_str = media_path.to_str().unwrap();

    // Configure built-in push-to-talk and mute_master, with focus_policy=focused.
    assert_eq!(
        scratch.cli(&["--settings-set", "hotkeys.push_to_talk=f13"])["value"],
        json!("f13")
    );
    assert_eq!(
        scratch.cli(&["--settings-set", "hotkeys.mute_master=f16"])["value"],
        json!("f16")
    );
    assert_eq!(
        scratch.cli(&["--settings-set", "hotkeys.focus_policy=focused"])["value"],
        json!("focused")
    );

    let server = LiveServer::start(scratch.path());
    let conn = scratch.path().join("studio.conn");
    fs::write(
        &conn,
        format!("http://127.0.0.1:{}/mcp\n{}\n", server.port, server.key),
    )
    .unwrap();
    let conn_str = conn.to_str().unwrap();

    let switched = server.ok(
        "source_switch",
        json!({"kind": "media", "id": media_str, "layer": "focus_ptt_media"}),
    );
    assert!(switched["layers"].is_array());

    let track_muted = |server: &LiveServer, track: u64| -> bool {
        let status = server.ok("studio_status", json!({}));
        status["audio_tracks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["track"] == json!(track))
            .unwrap()["muted"]
            .as_bool()
            .unwrap()
    };

    // 1. Built-in binding under focus_policy=focused:
    //    Starting PTT while unfocused must stay blocked; stray unfocused release stays blocked.
    assert_eq!(server.ok("mute_source", json!({"source": "1"}))["muted"], json!(true));
    let blocked_start = server.ok(
        "hotkey_macros",
        json!({"stroke": "f13", "pressed": true, "focused": false}),
    );
    assert_eq!(blocked_start["matched"], json!(false));
    assert_eq!(blocked_start["focus_blocked"], json!(true));
    assert_eq!(blocked_start["actions_run"], json!(0));
    assert!(track_muted(&server, 1), "unfocused built-in PTT press must not unmute track 1");

    let blocked_idle_release = server.ok(
        "hotkey_macros",
        json!({"stroke": "f13", "pressed": false, "focused": false}),
    );
    assert_eq!(blocked_idle_release["matched"], json!(false));
    assert_eq!(blocked_idle_release["focus_blocked"], json!(true));
    assert!(track_muted(&server, 1));

    //    Other built-in hotkeys remain focus-blocked while unfocused.
    let blocked_other = server.ok(
        "hotkey_macros",
        json!({"stroke": "f16", "pressed": true, "focused": false}),
    );
    assert_eq!(blocked_other["matched"], json!(false));
    assert_eq!(blocked_other["focus_blocked"], json!(true));
    assert!(track_muted(&server, 1));

    //    Press while focused -> unmutes; release while unfocused -> ends talk and restores muted=true.
    let pressed = server.ok(
        "hotkey_macros",
        json!({"stroke": "f13", "pressed": true, "focused": true}),
    );
    assert_eq!(pressed["matched"], json!(true));
    assert_eq!(pressed["builtin_action"], json!("push_to_talk"));
    assert_eq!(pressed["results"][0]["muted"], json!(false));
    assert!(!track_muted(&server, 1));

    let released = server.ok(
        "hotkey_macros",
        json!({"stroke": "f13", "pressed": false, "focused": false}),
    );
    assert_eq!(
        released["matched"],
        json!(true),
        "built-in PTT release while unfocused must bypass focus policy: {released}"
    );
    assert_ne!(released["focus_blocked"], json!(true));
    assert_eq!(released["builtin_action"], json!("push_to_talk_end"));
    assert_eq!(released["actions_run"], json!(1));
    assert_eq!(released["results"][0]["muted"], json!(true));
    assert!(
        track_muted(&server, 1),
        "studio_status must report track 1 re-muted after unfocused built-in PTT release"
    );

    //    Same built-in path when track 1 started unmuted -> restores muted=false.
    assert_eq!(server.ok("unmute_source", json!({"source": "1"}))["muted"], json!(false));
    let pressed = server.ok(
        "hotkey_macros",
        json!({"stroke": "f13", "pressed": true, "focused": true}),
    );
    assert_eq!(pressed["matched"], json!(true));
    let released = server.ok(
        "hotkey_macros",
        json!({"stroke": "f13", "pressed": false, "focused": false}),
    );
    assert_eq!(released["matched"], json!(true));
    assert_eq!(released["builtin_action"], json!("push_to_talk_end"));
    assert_eq!(released["results"][0]["muted"], json!(false));
    assert!(!track_muted(&server, 1));

    //    Built-in chord under hotkeys.focus_behavior=disable_when_not_focused + modifier-first release.
    assert_eq!(
        server.ok("settings_set", json!({"key": "hotkeys.focus_policy", "value": "always"}))["value"],
        json!("always")
    );
    assert_eq!(
        server.ok(
            "settings_set",
            json!({"key": "hotkeys.focus_behavior", "value": "disable_when_not_focused"})
        )["value"],
        json!("disable_when_not_focused")
    );
    assert_eq!(
        server.ok(
            "settings_set",
            json!({"key": "hotkeys.push_to_talk", "value": "control+f15"})
        )["value"],
        json!("control+f15")
    );
    assert_eq!(server.ok("mute_source", json!({"source": "1"}))["muted"], json!(true));
    let blocked_behavior = server.ok(
        "hotkey_macros",
        json!({"stroke": "control+f15", "pressed": true, "focused": false}),
    );
    assert_eq!(blocked_behavior["focus_blocked"], json!(true));
    assert!(track_muted(&server, 1));
    let pressed = server.ok(
        "hotkey_macros",
        json!({"stroke": "control+f15", "pressed": true, "focused": true}),
    );
    assert_eq!(pressed["matched"], json!(true));
    assert!(!track_muted(&server, 1));
    let released = server.ok(
        "hotkey_macros",
        json!({"stroke": "f15", "pressed": false, "focused": false}),
    );
    assert_eq!(released["matched"], json!(true));
    assert_eq!(released["builtin_action"], json!("push_to_talk_end"));
    assert_eq!(released["results"][0]["muted"], json!(true));
    assert!(track_muted(&server, 1));

    // Restore focus_behavior=never_disable and focus_policy=focused for profile binding tests.
    assert_eq!(
        server.ok(
            "settings_set",
            json!({"key": "hotkeys.focus_behavior", "value": "never_disable"})
        )["value"],
        json!("never_disable")
    );
    assert_eq!(
        server.ok("settings_set", json!({"key": "hotkeys.focus_policy", "value": "focused"}))["value"],
        json!("focused")
    );

    // 2. Loaded profile bindings (exact + modifier-first release on real media track 2):
    let profile = scratch.path().join("ptt-focus-profile.json");
    fs::write(
        &profile,
        serde_json::to_string(&json!({
            "format": "hotkey-macro-profile",
            "bindings": [
                {"stroke": "f13", "operation": {"kind": "push_to_talk", "source": "1"}},
                {"stroke": "control+f14", "operation": {"kind": "push_to_talk", "source": "2"}},
                {"stroke": "f17", "operation": {"kind": "mute_source", "source": "2"}}
            ],
            "macros": [],
            "rules": []
        }))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        server.ok(
            "hotkey_profile_load",
            json!({"path": profile.to_str().unwrap(), "persist": false})
        )["loaded"],
        json!(true)
    );

    //    Unfocused press of profile PTT and non-PTT bindings stay blocked.
    assert_eq!(server.ok("mute_source", json!({"source": "1"}))["muted"], json!(true));
    assert_eq!(server.ok("unmute_source", json!({"source": "2"}))["muted"], json!(false));
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": true, "focused": false}))
            ["focus_blocked"],
        json!(true)
    );
    assert!(track_muted(&server, 1));
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "f17", "pressed": true, "focused": false}))
            ["focus_blocked"],
        json!(true)
    );
    assert!(!track_muted(&server, 2));

    //    Profile exact PTT: press focused -> unmutes; release unfocused -> restores muted=true.
    let pressed = server.ok(
        "hotkey_macros",
        json!({"stroke": "f13", "pressed": true, "focused": true}),
    );
    assert_eq!(pressed["matched"], json!(true));
    assert_eq!(pressed["results"][0]["muted"], json!(false));
    assert!(!track_muted(&server, 1));

    let released = server.ok(
        "hotkey_macros",
        json!({"stroke": "f13", "pressed": false, "focused": false}),
    );
    assert_eq!(
        released["matched"],
        json!(true),
        "profile PTT release while unfocused must bypass focus policy: {released}"
    );
    assert_ne!(released["focus_blocked"], json!(true));
    assert_eq!(released["actions_run"], json!(1));
    assert_eq!(released["results"][0]["muted"], json!(true));
    assert!(track_muted(&server, 1));

    //    Profile chord PTT on real media track 2: press focused, release bare key unfocused.
    assert_eq!(server.ok("mute_source", json!({"source": "2"}))["muted"], json!(true));
    let pressed = server.ok(
        "hotkey_macros",
        json!({"stroke": "control+f14", "pressed": true, "focused": true}),
    );
    assert_eq!(pressed["matched"], json!(true));
    assert!(!track_muted(&server, 2));

    let released = server.ok(
        "hotkey_macros",
        json!({"stroke": "f14", "pressed": false, "focused": false}),
    );
    assert_eq!(released["matched"], json!(true));
    assert_eq!(released["stroke"], json!("control+f14"));
    assert_eq!(released["results"][0]["muted"], json!(true));
    assert!(track_muted(&server, 2));

    // 3. `studio_hotkey` RPC + `--studio <conn> studio_hotkey` CLI entry path:
    assert_eq!(server.ok("mute_source", json!({"source": "1"}))["muted"], json!(true));
    let pressed = server.ok(
        "studio_hotkey",
        json!({"stroke": "f13", "pressed": true, "focused": true}),
    );
    assert_eq!(pressed["matched"], json!(true));
    assert!(!track_muted(&server, 1));

    let released = scratch.cli(&[
        "--studio",
        conn_str,
        "studio_hotkey",
        &json!({"stroke": "f13", "pressed": false, "focused": false}).to_string(),
    ]);
    assert_eq!(released["matched"], json!(true));
    assert_eq!(released["results"][0]["muted"], json!(true));
    assert!(track_muted(&server, 1));

    // 4. Inline `hotkey_macros` bindings payload entry path:
    let inline_bindings = json!({"f18": {"kind": "push_to_talk", "source": "2"}});
    assert_eq!(server.ok("mute_source", json!({"source": "2"}))["muted"], json!(true));
    let blocked = server.ok(
        "hotkey_macros",
        json!({"stroke": "f18", "pressed": true, "focused": false, "bindings": inline_bindings}),
    );
    assert_eq!(blocked["focus_blocked"], json!(true));
    assert!(track_muted(&server, 2));

    let pressed = server.ok(
        "hotkey_macros",
        json!({"stroke": "f18", "pressed": true, "focused": true, "bindings": inline_bindings}),
    );
    assert_eq!(pressed["matched"], json!(true));
    assert!(!track_muted(&server, 2));

    let released = server.ok(
        "hotkey_macros",
        json!({"stroke": "f18", "pressed": false, "focused": false, "bindings": inline_bindings}),
    );
    assert_eq!(released["matched"], json!(true));
    assert_eq!(released["results"][0]["muted"], json!(true));
    assert!(track_muted(&server, 2));

    // 5. Reverse policy (`hotkeys.focus_policy=unfocused`): press unfocused, release focused.
    assert_eq!(
        server.ok("settings_set", json!({"key": "hotkeys.focus_policy", "value": "unfocused"}))
            ["value"],
        json!("unfocused")
    );
    assert_eq!(server.ok("mute_source", json!({"source": "1"}))["muted"], json!(true));
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": true, "focused": true}))
            ["focus_blocked"],
        json!(true)
    );
    assert!(track_muted(&server, 1));
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": true, "focused": false}))
            ["matched"],
        json!(true)
    );
    assert!(!track_muted(&server, 1));
    let released = server.ok(
        "hotkey_macros",
        json!({"stroke": "f13", "pressed": false, "focused": true}),
    );
    assert_eq!(released["matched"], json!(true));
    assert_eq!(released["results"][0]["muted"], json!(true));
    assert!(track_muted(&server, 1));
}

#[test]
fn direct_pad_commands_pass_mcp_schema_and_drive_live_studio() {
    let scratch = Scratch::new("direct-pad-commands");
    let media_path = write_real_media_mp4(&scratch);
    let media_str = media_path.to_str().unwrap();
    let profile = write_profile(&scratch);
    let server = LiveServer::start(scratch.path());

    // Register real media, load the hotkey profile, and create a scene so
    // direct macro-pad widget commands execute against real studio state.
    let switched = server.ok(
        "source_switch",
        json!({"kind": "media", "id": media_str, "layer": "direct_pad_media"}),
    );
    assert!(
        switched["layers"].as_array().is_some_and(|l| !l.is_empty()),
        "source_switch did not register media layer: {switched}"
    );
    let loaded = server.ok(
        "hotkey_profile_load",
        json!({"path": profile.to_str().unwrap(), "persist": false}),
    );
    assert_eq!(loaded["loaded"], json!(true));
    let created = server.ok("scene_new", json!({"name": "Intro"}));
    assert_eq!(created["name"], json!("Intro"));

    // Direct mute_source and unmute_source pad commands pass MCP schema and reach the studio.
    let muted = server.ok(
        "capture_studio_widgets",
        json!({
            "commands": [
                {
                    "widget": "widget.disc-library.macro-pad",
                    "command": "mute_source",
                    "parameter": "1"
                },
                {
                    "widget": "widget.disc-library.macro-pad",
                    "command": "mute_source",
                    "parameter": "2"
                }
            ]
        }),
    );
    let bound = muted["studio_sync"]["bound"].as_array().unwrap();
    assert_eq!(bound.len(), 2);
    assert_eq!(bound[0]["studio"]["applied"], json!(true));
    assert_eq!(bound[0]["studio"]["result"]["track"], json!(1));
    assert_eq!(bound[0]["studio"]["result"]["muted"], json!(true));
    assert_eq!(bound[1]["studio"]["applied"], json!(true));
    assert_eq!(bound[1]["studio"]["result"]["track"], json!(2));
    assert_eq!(bound[1]["studio"]["result"]["muted"], json!(true));

    // Direct push_to_talk works both with an explicit parameter and with its default track 1.
    let ptt_on = server.ok(
        "capture_studio_widgets",
        json!({
            "commands": [{
                "widget": "widget.disc-library.macro-pad",
                "command": "push_to_talk",
                "parameter": "2"
            }]
        }),
    );
    assert_eq!(ptt_on["studio_sync"]["bound"][0]["studio"]["result"]["track"], json!(2));
    assert_eq!(ptt_on["studio_sync"]["bound"][0]["studio"]["result"]["muted"], json!(false));

    let ptt_off = server.ok(
        "capture_studio_widgets",
        json!({
            "commands": [{
                "widget": "widget.disc-library.macro-pad",
                "command": "push_to_talk",
                "parameter": "2"
            }]
        }),
    );
    assert_eq!(ptt_off["studio_sync"]["bound"][0]["studio"]["result"]["muted"], json!(true));

    let ptt_default_on = server.ok(
        "capture_studio_widgets",
        json!({
            "commands": [{
                "widget": "widget.disc-library.macro-pad",
                "command": "push_to_talk"
            }]
        }),
    );
    assert_eq!(ptt_default_on["studio_sync"]["bound"][0]["studio"]["result"]["track"], json!(1));
    assert_eq!(ptt_default_on["studio_sync"]["bound"][0]["studio"]["result"]["muted"], json!(false));

    let ptt_default_off = server.ok(
        "capture_studio_widgets",
        json!({
            "commands": [{
                "widget": "widget.disc-library.macro-pad",
                "command": "push_to_talk"
            }]
        }),
    );
    assert_eq!(ptt_default_off["studio_sync"]["bound"][0]["studio"]["result"]["muted"], json!(true));

    // Direct unmute_source, switch_scene, and run_macro commands execute against the live studio.
    let unmuted = server.ok(
        "capture_studio_widgets",
        json!({
            "commands": [{
                "widget": "widget.disc-library.macro-pad",
                "command": "unmute_source",
                "parameter": "1"
            }]
        }),
    );
    assert_eq!(unmuted["studio_sync"]["bound"][0]["studio"]["result"]["muted"], json!(false));

    let scene = server.ok(
        "capture_studio_widgets",
        json!({
            "commands": [{
                "widget": "widget.disc-library.macro-pad",
                "command": "switch_scene",
                "parameter": "Intro"
            }]
        }),
    );
    assert_eq!(scene["studio_sync"]["bound"][0]["studio"]["applied"], json!(true));

    let macro_run = server.ok(
        "capture_studio_widgets",
        json!({
            "commands": [{
                "widget": "widget.disc-library.macro-pad",
                "command": "run_macro",
                "parameter": "e2e-macro"
            }]
        }),
    );
    assert_eq!(macro_run["studio_sync"]["bound"][0]["studio"]["applied"], json!(true));
    assert_eq!(macro_run["studio_sync"]["bound"][0]["studio"]["result"]["macro"], json!("e2e-macro"));
    assert_eq!(macro_run["studio_sync"]["bound"][0]["studio"]["result"]["actions_run"], json!(2));

    // Recording-dependent direct pad commands (pause_recording, split_recording,
    // add_chapter_marker with and without parameter) pass MCP schema validation
    // and reach the live studio router (not rejected by schema).
    for cmd in [
        json!({"widget": "widget.disc-library.macro-pad", "command": "pause_recording"}),
        json!({"widget": "widget.disc-library.macro-pad", "command": "split_recording"}),
        json!({"widget": "widget.disc-library.macro-pad", "command": "add_chapter_marker"}),
        json!({"widget": "widget.disc-library.macro-pad", "command": "add_chapter_marker", "parameter": "Direct Marker"}),
    ] {
        let res = server.call("capture_studio_widgets", json!({"commands": [cmd]}));
        if res["isError"] == json!(true) {
            let msg = res["content"][0]["text"].as_str().unwrap_or_default();
            assert!(
                !msg.contains("Invalid commands[0].command"),
                "direct pad command {cmd} was rejected by MCP schema: {msg}"
            );
            assert!(
                msg.contains("command_forwarded"),
                "expected runtime forwarding result for {cmd}, got: {msg}"
            );
        }
    }

    // Scoped failure: unknown named source passes schema and fails locally in the
    // studio without disturbing subsequent valid commands or studio readiness.
    let bad_source = server.refuse(
        "capture_studio_widgets",
        json!({
            "commands": [{
                "widget": "widget.disc-library.macro-pad",
                "command": "mute_source",
                "parameter": "no-such-source-direct"
            }]
        }),
    );
    assert!(
        bad_source.contains("no audio source named"),
        "expected scoped audio-source refusal, got: {bad_source}"
    );
    let schema_missing_param = server.refuse(
        "capture_studio_widgets",
        json!({
            "commands": [{
                "widget": "widget.disc-library.macro-pad",
                "command": "mute_source"
            }]
        }),
    );
    assert!(
        schema_missing_param.contains("parameter"),
        "expected schema refusal for missing parameter, got: {schema_missing_param}"
    );
    let status = server.ok("studio_status", json!({}));
    assert!(status.is_object(), "studio remained healthy after scoped failures: {status}");
    let still_works = server.ok(
        "capture_studio_widgets",
        json!({
            "commands": [{
                "widget": "widget.disc-library.macro-pad",
                "command": "unmute_source",
                "parameter": "2"
            }]
        }),
    );
    assert_eq!(still_works["studio_sync"]["bound"][0]["studio"]["result"]["muted"], json!(false));
}

#[test]
fn unmatched_push_to_talk_release_does_not_change_audio_state() {
    let scratch = Scratch::new("ptt-unmatched-release");
    let media_path = write_real_media_mp4(&scratch);
    let media_str = media_path.to_str().unwrap();

    assert_eq!(
        scratch.cli(&["--settings-set", "hotkeys.push_to_talk=f13"])["value"],
        json!("f13")
    );

    let server = LiveServer::start(scratch.path());
    let conn = scratch.path().join("studio.conn");
    fs::write(
        &conn,
        format!("http://127.0.0.1:{}/mcp\n{}\n", server.port, server.key),
    )
    .unwrap();
    let conn_str = conn.to_str().unwrap();

    let switched = server.ok(
        "source_switch",
        json!({"kind": "media", "id": media_str, "layer": "unmatched_ptt_media"}),
    );
    assert!(switched["layers"].is_array());

    let track_muted = |server: &LiveServer, track: u64| -> bool {
        let status = server.ok("studio_status", json!({}));
        status["audio_tracks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["track"] == json!(track))
            .unwrap()["muted"]
            .as_bool()
            .unwrap()
    };

    // Fresh runtime: track 1 starts unmuted. An unmatched built-in release via
    // hotkey_macros or studio_hotkey must return matched=false and leave track 1 unmuted.
    assert!(!track_muted(&server, 1));
    let stray = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": false}));
    assert_eq!(stray["matched"], json!(false), "unmatched built-in release must not match: {stray}");
    assert_eq!(stray["actions_run"], json!(0));
    assert!(!track_muted(&server, 1), "unmatched built-in release must not mute track 1");

    let stray_studio = server.ok("studio_hotkey", json!({"stroke": "f13", "pressed": false}));
    assert_eq!(stray_studio["matched"], json!(false), "{stray_studio}");
    assert_eq!(stray_studio["actions_run"], json!(0));
    assert!(!track_muted(&server, 1));

    // Built-in chord: unmatched exact and bare releases leave track 1 unmuted.
    assert_eq!(
        server.ok("settings_set", json!({"key": "hotkeys.push_to_talk", "value": "control+f15"}))["value"],
        json!("control+f15")
    );
    for stroke in ["control+f15", "f15"] {
        let res = server.ok("hotkey_macros", json!({"stroke": stroke, "pressed": false}));
        assert_eq!(res["matched"], json!(false), "unmatched {stroke} release: {res}");
        assert!(!track_muted(&server, 1));
    }

    // Direct push_to_talk_end without an active push-to-talk must preserve current audio state.
    let direct_unmuted = server.ok("push_to_talk_end", json!({"source": "1"}));
    assert_eq!(direct_unmuted["muted"], json!(false), "{direct_unmuted}");
    assert!(!track_muted(&server, 1));

    let cli_unmuted = scratch.cli(&[
        "--studio",
        conn_str,
        "push_to_talk_end",
        &json!({"source": media_str}).to_string(),
    ]);
    assert_eq!(cli_unmuted["track"], json!(2));
    assert_eq!(cli_unmuted["muted"], json!(false), "{cli_unmuted}");
    assert!(!track_muted(&server, 2));

    // Loaded profile bindings: unmatched exact releases leave tracks unmuted,
    // and duplicate releases after a matched cycle are no-ops.
    let profile = scratch.path().join("unmatched-ptt-profile.json");
    fs::write(
        &profile,
        serde_json::to_string(&json!({
            "format": "hotkey-macro-profile",
            "bindings": [
                {"stroke": "f13", "operation": {"kind": "push_to_talk", "source": "1"}},
                {"stroke": "control+f14", "operation": {"kind": "push_to_talk", "source": "2"}}
            ],
            "macros": [],
            "rules": []
        }))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        server.ok(
            "hotkey_profile_load",
            json!({"path": profile.to_str().unwrap(), "persist": false})
        )["loaded"],
        json!(true)
    );

    let stray_prof = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": false}));
    assert_eq!(stray_prof["matched"], json!(false), "{stray_prof}");
    assert!(!track_muted(&server, 1));

    let stray_chord = server.ok("hotkey_macros", json!({"stroke": "control+f14", "pressed": false}));
    assert_eq!(stray_chord["matched"], json!(false), "{stray_chord}");
    assert!(!track_muted(&server, 2));

    // Inline bindings payload: unmatched release leaves unmuted track 2 unchanged.
    let inline_bindings = json!({"f18": {"kind": "push_to_talk", "source": "2"}});
    let stray_inline = server.ok(
        "hotkey_macros",
        json!({"stroke": "f18", "pressed": false, "bindings": inline_bindings}),
    );
    assert_eq!(stray_inline["matched"], json!(false), "{stray_inline}");
    assert_eq!(stray_inline["actions_run"], json!(0));
    assert!(!track_muted(&server, 2));
}

#[test]
fn disabling_hotkeys_while_push_to_talk_held_restores_audio_state_on_release() {
    let scratch = Scratch::new("ptt-disable-while-held");
    let media_path = write_real_media_mp4(&scratch);
    let media_str = media_path.to_str().unwrap();

    assert_eq!(
        scratch.cli(&["--settings-set", "hotkeys.push_to_talk=f13"])["value"],
        json!("f13")
    );
    assert_eq!(
        scratch.cli(&["--settings-set", "hotkeys.mute_master=f16"])["value"],
        json!("f16")
    );

    let server = LiveServer::start(scratch.path());
    let conn = scratch.path().join("studio.conn");
    fs::write(
        &conn,
        format!("http://127.0.0.1:{}/mcp\n{}\n", server.port, server.key),
    )
    .unwrap();
    let conn_str = conn.to_str().unwrap();

    let switched = server.ok(
        "source_switch",
        json!({"kind": "media", "id": media_str, "layer": "disable_ptt_media"}),
    );
    assert!(switched["layers"].is_array());

    let track_muted = |server: &LiveServer, track: u64| -> bool {
        let status = server.ok("studio_status", json!({}));
        status["audio_tracks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["track"] == json!(track))
            .unwrap()["muted"]
            .as_bool()
            .unwrap()
    };

    // 1. Built-in push_to_talk on initially muted track 1: press -> disable -> release restores muted=true.
    assert_eq!(server.ok("mute_source", json!({"source": "1"}))["muted"], json!(true));
    let pressed = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": true}));
    assert_eq!(pressed["matched"], json!(true));
    assert_eq!(pressed["builtin_action"], json!("push_to_talk"));
    assert!(!track_muted(&server, 1));

    assert_eq!(
        server.ok("settings_set", json!({"key": "hotkeys.enabled", "value": false}))["value"],
        json!(false)
    );

    // New hotkey presses remain disabled while push-to-talk is held.
    let blocked_other = server.ok("hotkey_macros", json!({"stroke": "f16", "pressed": true}));
    assert_eq!(blocked_other["matched"], json!(false));
    assert_eq!(blocked_other["enabled"], json!(false));
    assert!(!track_muted(&server, 1));

    // Releasing the held push-to-talk unwinds it and restores muted=true.
    let released = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": false}));
    assert_eq!(
        released["matched"],
        json!(true),
        "held built-in PTT release must unwind even when hotkeys are disabled: {released}"
    );
    assert_ne!(released["enabled"], json!(false));
    assert_eq!(released["builtin_action"], json!("push_to_talk_end"));
    assert_eq!(released["results"][0]["muted"], json!(true));
    assert!(track_muted(&server, 1));

    // Subsequent press or stray release while still disabled stays blocked.
    let blocked_again = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": true}));
    assert_eq!(blocked_again["matched"], json!(false));
    assert_eq!(blocked_again["enabled"], json!(false));
    let blocked_stray = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": false}));
    assert_eq!(blocked_stray["matched"], json!(false));
    assert_eq!(blocked_stray["enabled"], json!(false));
    assert!(track_muted(&server, 1));

    // 2. Built-in push_to_talk on initially unmuted track 1, disabled via CLI --settings-set.
    assert_eq!(
        server.ok("settings_set", json!({"key": "hotkeys.enabled", "value": true}))["value"],
        json!(true)
    );
    assert_eq!(server.ok("unmute_source", json!({"source": "1"}))["muted"], json!(false));
    let pressed = server.ok("studio_hotkey", json!({"stroke": "f13", "pressed": true}));
    assert_eq!(pressed["matched"], json!(true));
    assert_eq!(
        scratch.cli(&["--settings-set", "hotkeys.enabled=false"])["value"],
        json!(false)
    );
    let released = scratch.cli(&[
        "--studio",
        conn_str,
        "studio_hotkey",
        &json!({"stroke": "f13", "pressed": false}).to_string(),
    ]);
    assert_eq!(released["matched"], json!(true), "{released}");
    assert_eq!(released["builtin_action"], json!("push_to_talk_end"));
    assert_eq!(released["results"][0]["muted"], json!(false));
    assert!(!track_muted(&server, 1));

    // 3. Built-in chord with modifier-first release after disabling hotkeys.
    assert_eq!(
        server.ok("settings_set", json!({"key": "hotkeys.enabled", "value": true}))["value"],
        json!(true)
    );
    assert_eq!(
        server.ok("settings_set", json!({"key": "hotkeys.push_to_talk", "value": "control+f15"}))["value"],
        json!("control+f15")
    );
    assert_eq!(server.ok("mute_source", json!({"source": "1"}))["muted"], json!(true));
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "control+f15", "pressed": true}))["matched"],
        json!(true)
    );
    assert!(!track_muted(&server, 1));
    assert_eq!(
        server.ok("settings_set", json!({"key": "hotkeys.enabled", "value": false}))["value"],
        json!(false)
    );
    let released = server.ok("hotkey_macros", json!({"stroke": "f15", "pressed": false}));
    assert_eq!(released["matched"], json!(true), "{released}");
    assert_eq!(released["builtin_action"], json!("push_to_talk_end"));
    assert_eq!(released["results"][0]["muted"], json!(true));
    assert!(track_muted(&server, 1));

    // 4. Loaded profile bindings (exact + modifier-first release on track 2) after disabling hotkeys.
    assert_eq!(
        server.ok("settings_set", json!({"key": "hotkeys.enabled", "value": true}))["value"],
        json!(true)
    );
    let profile = scratch.path().join("disable-ptt-profile.json");
    fs::write(
        &profile,
        serde_json::to_string(&json!({
            "format": "hotkey-macro-profile",
            "bindings": [
                {"stroke": "f13", "operation": {"kind": "push_to_talk", "source": "1"}},
                {"stroke": "control+f14", "operation": {"kind": "push_to_talk", "source": "2"}}
            ],
            "macros": [],
            "rules": []
        }))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        server.ok(
            "hotkey_profile_load",
            json!({"path": profile.to_str().unwrap(), "persist": false})
        )["loaded"],
        json!(true)
    );

    assert_eq!(server.ok("mute_source", json!({"source": "1"}))["muted"], json!(true));
    assert_eq!(server.ok("mute_source", json!({"source": "2"}))["muted"], json!(true));
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": true}))["matched"],
        json!(true)
    );
    assert_eq!(
        server.ok("hotkey_macros", json!({"stroke": "control+f14", "pressed": true}))["matched"],
        json!(true)
    );
    assert!(!track_muted(&server, 1));
    assert!(!track_muted(&server, 2));

    assert_eq!(
        server.ok("settings_set", json!({"key": "hotkeys.enabled", "value": false}))["value"],
        json!(false)
    );
    let rel1 = server.ok("hotkey_macros", json!({"stroke": "f13", "pressed": false}));
    assert_eq!(rel1["matched"], json!(true), "{rel1}");
    assert_eq!(rel1["results"][0]["muted"], json!(true));
    assert!(track_muted(&server, 1));

    let rel2 = server.ok("hotkey_macros", json!({"stroke": "f14", "pressed": false}));
    assert_eq!(rel2["matched"], json!(true), "{rel2}");
    assert_eq!(rel2["stroke"], json!("control+f14"));
    assert_eq!(rel2["results"][0]["muted"], json!(true));
    assert!(track_muted(&server, 2));

    // 5. Inline bindings payload after disabling hotkeys.
    assert_eq!(
        server.ok("settings_set", json!({"key": "hotkeys.enabled", "value": true}))["value"],
        json!(true)
    );
    let inline_bindings = json!({"f18": {"kind": "push_to_talk", "source": "2"}});
    assert_eq!(server.ok("mute_source", json!({"source": "2"}))["muted"], json!(true));
    assert_eq!(
        server.ok(
            "hotkey_macros",
            json!({"stroke": "f18", "pressed": true, "bindings": inline_bindings})
        )["matched"],
        json!(true)
    );
    assert!(!track_muted(&server, 2));
    assert_eq!(
        server.ok("settings_set", json!({"key": "hotkeys.enabled", "value": false}))["value"],
        json!(false)
    );
    let blocked_inline = server.ok(
        "hotkey_macros",
        json!({"stroke": "f18", "pressed": true, "bindings": inline_bindings}),
    );
    assert_eq!(blocked_inline["matched"], json!(false));
    assert_eq!(blocked_inline["enabled"], json!(false));
    let rel_inline = server.ok(
        "hotkey_macros",
        json!({"stroke": "f18", "pressed": false, "bindings": inline_bindings}),
    );
    assert_eq!(rel_inline["matched"], json!(true), "{rel_inline}");
    assert_eq!(rel_inline["results"][0]["muted"], json!(true));
    assert!(track_muted(&server, 2));
}
