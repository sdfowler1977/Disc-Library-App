//! End-to-end integration tests for Bar-Audit FAIL-003 (capture_playbooks),
//! FAIL-007 (hotkey_macros), FAIL-012 (media_organizer), and Bar #5 items.
//!
//! Exercises the real compiled `disc-library` binary across CLI invocations,
//! `--serve` JSON-RPC calls, live studio event-driven trigger evaluation,
//! capture-analysis scene switching, format-marker migration, magic-signature
//! content probing (DVD IFO/BUP + DV), configurable unified media formats,
//! catalog scanning, duplicate ranking, and watch-folder IngestScheduler.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static SEQ: AtomicU64 = AtomicU64::new(0);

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
            .join("target")
            .join("bar5-e2e-scratch")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn path(&self) -> &Path {
        &self.dir
    }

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
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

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
        let key = fs::read_to_string(data.join("harness-v2.key"))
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

    fn ok(&self, name: &str, args: Value) -> Value {
        let res = self.call(name, args);
        assert_ne!(res["isError"], json!(true), "{name} failed: {res}");
        res["structuredContent"].clone()
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn playbooks_cli_uncapped_listing_auto_event_triggers_and_clean_export() {
    let scratch = Scratch::new("playbooks");
    let pb_dir = scratch.path().join("capture-playbooks");
    fs::create_dir_all(&pb_dir).unwrap();

    // Create 72 playbooks (> old 64 cap) to prove listing is uncapped by default.
    for i in 0..72 {
        fs::write(pb_dir.join(format!("book_{i:03}.md")), format!("# Book {i}\n")).unwrap();
    }

    // Write a playbook with trigger + runtime variables and test CLI --playbook-list / --playbook-run.
    let cli_pb = "\
# CLI Playbook

```trigger
name: codec-switch
when: capture.running == false and container == \"mp4\"
```

```action
encode_profile codec=hevc preference=software
```
";
    fs::write(pb_dir.join("cli_action.md"), cli_pb).unwrap();

    // CLI --playbook-list returns all 73 playbooks uncapped.
    let listed = scratch.cli(&["--playbook-list"]);
    assert_eq!(listed["count"], json!(73));
    assert_eq!(listed["playbooks"].as_array().unwrap().len(), 73);

    // CLI --playbook-run executes real studio action and persists capture-profile.
    let ran = scratch.cli(&["--playbook-run", "cli_action"]);
    assert_eq!(ran["playbook"], json!("CLI Playbook"));
    assert_eq!(ran["triggers_fired"], json!(["codec-switch"]));
    assert_eq!(ran["actions_run"], json!(1));
    assert_eq!(ran["failures"], json!([]));
    let saved_prof = fs::read_to_string(scratch.path().join("capture-profile")).unwrap();
    assert_eq!(saved_prof.trim(), "hevc software");

    // Clean out the 72 filler books before testing live auto-triggering over --serve.
    for i in 0..72 {
        let _ = fs::remove_file(pb_dir.join(format!("book_{i:03}.md")));
    }
    let _ = fs::remove_file(pb_dir.join("cli_action.md"));

    // Write an event-driven playbook referencing scene, encoder, container, audio/video metrics, and event.kind!
    let auto_pb = "\
# Live Event Automation

```trigger
name: live-room-duck
when: scene == \"LiveRoom\" and encoder.codec == \"hevc\" and capture.container == \"mp4\" and video.mean_luma >= 40 and audio.level >= 0.25 and event.kind == \"scene_switched\"
```

```action
audio_gain track=2 gain_db=\"-9\"
audio_mute track=3 mute=true
```
";
    fs::write(pb_dir.join("live_auto.md"), auto_pb).unwrap();

    let server = LiveServer::start(scratch.path());
    let rpc_list = server.ok("playbook_list", json!({}));
    assert_eq!(rpc_list["count"], json!(1));
    assert_eq!(rpc_list["playbooks"][0]["title"], json!("Live Event Automation"));
    assert_eq!(rpc_list["playbooks"][0]["triggers"], json!(1));

    // Create LiveRoom scene (active becomes LiveRoom), switch back to Untitled first.
    server.ok("scene_new", json!({"name": "LiveRoom", "width": 1280, "height": 720}));
    server.ok("scene_switch", json!({"scene": "Untitled"}));

    // Feed real capture analysis metrics via scene_observe (-6 dBFS -> ~0.5 linear audio_level, luma 88).
    server.ok(
        "scene_observe",
        json!({
            "now_ms": 1000,
            "visual": "active_video",
            "mean_luma": 88,
            "motion_energy": 14,
            "audio_rms_dbfs_tenths": -60
        }),
    );

    // Track 2 should still be at default 0 dB (not yet adjusted) before switching into LiveRoom.
    let before = server.ok("studio_status", json!({}));
    let before_gain = before["audio_tracks"]
        .get(1)
        .and_then(|t| t["gain_db"].as_f64())
        .unwrap_or(0.0);
    assert_eq!(before_gain, 0.0);

    // Switch scene to LiveRoom -> event stream MUST automatically evaluate live_auto.md!
    server.ok("scene_switch", json!({"scene": "LiveRoom"}));

    let after = server.ok("studio_status", json!({}));
    assert_eq!(after["audio_tracks"][1]["gain_db"].as_f64(), Some(-9.0));
    assert_eq!(after["audio_tracks"][2]["muted"], json!(true));
    let events = server.ok("studio_events", json!({}));
    let auto_ran = events["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["kind"] == "playbook_auto_ran" && e["detail"].as_str().unwrap_or("").contains("live_auto"));
    assert!(auto_ran, "expected playbook_auto_ran event in {events}");

    // Verify studio_export carries ZERO exported_at_ms timestamp trail.
    let export = server.ok("studio_export", json!({}));
    let exported_bytes = fs::read_to_string(export["exported"].as_str().unwrap()).unwrap();
    let exported_doc: Value = serde_json::from_str(&exported_bytes).unwrap();
    assert!(exported_doc.get("exported_at_ms").is_none());
    assert!(!exported_bytes.contains("exported_at_ms"));
}

#[test]
fn hotkeys_legacy_marker_cli_rpc_macros_and_capture_analysis_scene_rules() {
    let scratch = Scratch::new("hotkeys");

    // 1. Legacy "disc-hotkey-macro-profile" marker must load cleanly, and saving writes "hotkey-macro-profile".
    let legacy_path = scratch.path().join("legacy-profile.json");
    let legacy_doc = json!({
        "format": "disc-hotkey-macro-profile",
        "bindings": [
            {"stroke": "control+shift+f6", "operation": {"kind": "run_macro", "name": "go_live"}}
        ],
        "macros": [
            {
                "name": "go_live",
                "steps": [
                    {"delay_ms": 0, "operation": {"kind": "switch_scene", "scene": "StudioA"}},
                    {"delay_ms": 0, "operation": {"kind": "toggle_source_mute"}}
                ]
            }
        ],
        "rules": [
            {
                "id": "loud-voice",
                "priority": 100,
                "scene": "VoiceCam",
                "hold_ms": 500,
                "release_ms": 1000,
                "trigger": {"kind": "audio_level", "enter_at": 0.4, "exit_at": 0.1}
            }
        ]
    });
    fs::write(&legacy_path, serde_json::to_string_pretty(&legacy_doc).unwrap()).unwrap();

    let migrated_path = scratch.path().join("migrated-profile.json");
    let loaded = scratch.cli(&[
        "--hotkey-profile",
        legacy_path.to_str().unwrap(),
        "--save",
        migrated_path.to_str().unwrap(),
    ]);
    assert_eq!(loaded["loaded"], json!(true));
    assert_eq!(loaded["format"], json!("hotkey-macro-profile"));
    assert_eq!(loaded["bindings_count"], json!(1));
    assert_eq!(loaded["macros_count"], json!(1));
    assert_eq!(loaded["rules_count"], json!(1));

    let migrated_text = fs::read_to_string(&migrated_path).unwrap();
    assert!(migrated_text.contains("\"hotkey-macro-profile\""));
    assert!(!migrated_text.contains("disc-hotkey-macro-profile"));

    // Start --serve and test hotkey_profile_load, macro_run, and capture-analysis -> scene_observe -> auto scene switch -> playbook chain!
    let pb_dir = scratch.path().join("capture-playbooks");
    fs::create_dir_all(&pb_dir).unwrap();
    fs::write(
        pb_dir.join("on_voice_cam.md"),
        "# VoiceCam Auto\n\n```trigger\nname: voice-cam-entered\nwhen: scene == \"VoiceCam\" and event.kind == \"scene_switched\"\n```\n\n```action\naudio_gain track=1 gain_db=\"-4\"\n```\n",
    )
    .unwrap();

    let server = LiveServer::start(scratch.path());
    server.ok("scene_new", json!({"name": "StudioA", "width": 1280, "height": 720}));
    server.ok("scene_new", json!({"name": "VoiceCam", "width": 1280, "height": 720}));
    server.ok("scene_switch", json!({"scene": "Untitled"}));

    // Load migrated profile into live server via RPC hotkey_profile_load.
    let rpc_load = server.ok(
        "hotkey_profile_load",
        json!({"path": migrated_path.to_str().unwrap()}),
    );
    assert_eq!(rpc_load["loaded"], json!(true));
    assert_eq!(rpc_load["format"], json!("hotkey-macro-profile"));

    // Run macro directly via RPC macro_run -> switches to StudioA and mutes track 1.
    let rpc_macro = server.ok("macro_run", json!({"name": "go_live"}));
    assert_eq!(rpc_macro["macro"], json!("go_live"));
    assert_eq!(rpc_macro["actions_run"], json!(2));
    let status = server.ok("studio_status", json!({}));
    assert_eq!(status["scene"]["name"], json!("StudioA"));
    assert_eq!(status["audio_tracks"][0]["muted"], json!(true));

    // Feed capture analysis observations into automatic scene rule `loud-voice` (hold_ms=500):
    // Observation 1 at t=1000ms (-6 dBFS -> ~0.5 linear >= 0.4 enter_at): starts hold timer, not yet switched.
    let obs1 = server.ok(
        "scene_observe",
        json!({
            "now_ms": 1000,
            "visual": "active_video",
            "mean_luma": 120,
            "motion_energy": 20,
            "audio_rms_dbfs_tenths": -60
        }),
    );
    assert_eq!(obs1["switched"], json!(false));

    // Observation 2 at t=1600ms (elapsed 600ms >= 500ms hold): fires `loud-voice`, switches to `VoiceCam`,
    // AND triggers `on_voice_cam.md` playbook automatically setting track 1 gain to -4 dB!
    let obs2 = server.ok(
        "scene_observe",
        json!({
            "now_ms": 1600,
            "visual": "active_video",
            "mean_luma": 120,
            "motion_energy": 20,
            "audio_rms_dbfs_tenths": -60
        }),
    );
    assert_eq!(obs2["switched"], json!(true));
    assert_eq!(obs2["rule_id"], json!("loud-voice"));
    assert_eq!(obs2["scene"], json!("VoiceCam"));
    assert_eq!(obs2["scene_applied"], json!(true));

    let status = server.ok("studio_status", json!({}));
    assert_eq!(status["scene"]["name"], json!("VoiceCam"));
    assert_eq!(status["audio_tracks"][0]["gain_db"].as_f64(), Some(-4.0));

    // Also test CLI --macro-run standalone (reading persisted hotkeys.profile_path!).
    let cli_macro = scratch.cli(&["--macro-run", "go_live"]);
    assert_eq!(cli_macro["macro"], json!("go_live"));
    assert_eq!(cli_macro["actions_run"], json!(2));
}

#[test]
fn organizer_unified_formats_magic_probes_cli_rpc_catalog_and_ingest() {
    let scratch = Scratch::new("organizer");
    let media_dir = scratch.path().join("media");
    fs::create_dir_all(&media_dir).unwrap();

    // 1. Legacy "disc-media-catalog" loads cleanly and saves as "media-catalog".
    let legacy_cat = scratch.path().join("legacy-catalog.json");
    let sample_tags = disc_library::media_organizer::auto_tag_stem("Classic Film 1995");
    let sample_key = disc_library::media_organizer::identity_key(&sample_tags);
    fs::write(
        &legacy_cat,
        json!({
            "format": "disc-media-catalog",
            "entries": [{
                "key": sample_key,
                "file_name": "Classic Film (1995).mkv",
                "tags": {"kind": "movie", "title": "Classic Film", "year": 1995}
            }]
        })
        .to_string(),
    )
    .unwrap();
    let loaded_cat = disc_library::media_organizer::MediaCatalog::load(&legacy_cat).unwrap();
    assert_eq!(loaded_cat.len(), 1);
    let saved_cat = scratch.path().join("migrated-catalog.json");
    loaded_cat.save(&saved_cat).unwrap();
    let saved_text = fs::read_to_string(&saved_cat).unwrap();
    assert!(saved_text.contains("\"media-catalog\""));
    assert!(!saved_text.contains("disc-media-catalog"));

    // 2. Write diverse unified formats (OBS/Premiere/Audials/Disc/Tape) + magic-probed extensionless DVD IFO/BUP & DV files!
    fs::write(
        media_dir.join("Arrival.2016.1080p.x264.mkv"),
        b"\x1A\x45\xDF\xA3mkv-low",
    )
    .unwrap();
    fs::write(
        media_dir.join("Arrival.2016.2160p.HEVC.m2ts"),
        b"placeholder-m2ts-bigger-payload-0123456789",
    )
    .unwrap();
    fs::write(media_dir.join("VIDEO_TS.IFO"), b"DVDVIDEO-VMG\x00\x00\x00\x00").unwrap();
    fs::write(media_dir.join("VTS_01_0.BUP"), b"DVDVIDEO-VTS\x00\x00\x00\x00").unwrap();
    fs::write(
        media_dir.join("camcorder.dv"),
        &[0x1F, 0x07, 0x00, 0x3F, 0x78, 0x78, 0x78, 0x78, 0x00, 0x00],
    )
    .unwrap();
    fs::write(media_dir.join("intro.bik"), b"BIKi\x00\x00\x00\x00").unwrap();
    fs::write(media_dir.join("song.alac"), b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00").unwrap();
    // Extensionless files detected purely by content-probe magic signatures!
    fs::write(media_dir.join("unknown_vmg"), b"DVDVIDEO-VMG\x00\x00\x00\x00").unwrap();
    fs::write(
        media_dir.join("unknown_dv"),
        &[0x1F, 0x07, 0x00, 0xBF, 0x78, 0x78, 0x78, 0x78],
    )
    .unwrap();
    fs::write(media_dir.join("readme.txt"), b"not media").unwrap();

    // 3. CLI --catalog-scan recognizes all 9 media files (including 2 magic-probed extensionless files) and ignores readme.txt!
    let cat_file = scratch.path().join("scanned-catalog.json");
    let scan = scratch.cli(&[
        "--catalog-scan",
        media_dir.to_str().unwrap(),
        "--catalog",
        cat_file.to_str().unwrap(),
    ]);
    assert_eq!(scan["catalog_format"], json!("media-catalog"));
    assert_eq!(scan["files_scanned"], json!(9), "scan result: {scan}");
    assert_eq!(scan["probed_by_magic"], json!(2));
    assert_eq!(scan["duplicate_groups"].as_array().unwrap().len(), 1);
    assert_eq!(
        scan["duplicate_groups"][0]["keeper"],
        json!("Arrival.2016.2160p.HEVC.m2ts")
    );
    let entries = scan["entries"].as_array().unwrap();
    assert!(entries
        .iter()
        .any(|e| e["file_name"] == "VIDEO_TS.IFO" && e["signature"] == "dvd-vmg"));
    assert!(entries
        .iter()
        .any(|e| e["file_name"] == "VTS_01_0.BUP" && e["signature"] == "dvd-vts"));
    assert!(entries
        .iter()
        .any(|e| e["file_name"] == "camcorder.dv" && e["signature"] == "dv"));
    assert!(entries
        .iter()
        .any(|e| e["file_name"] == "unknown_vmg" && e["signature"] == "dvd-vmg"));
    assert!(entries
        .iter()
        .any(|e| e["file_name"] == "unknown_dv" && e["signature"] == "dv"));

    // 4. Configurable extensions via CLI --extensions and settings_registry!
    let filtered = scratch.cli(&[
        "--catalog-scan",
        media_dir.to_str().unwrap(),
        "--extensions",
        "dv,bik",
        "--no-probe",
    ]);
    assert_eq!(filtered["files_scanned"], json!(2));

    scratch.cli(&["--settings-set", "organizer.extensions=bik,alac"]);
    scratch.cli(&["--settings-set", "organizer.probe_content=false"]);
    let from_settings = scratch.cli(&["--catalog-scan", media_dir.to_str().unwrap()]);
    assert_eq!(from_settings["files_scanned"], json!(2));
    // Restore unified extensions + probe_content.
    scratch.cli(&[
        "--settings-set",
        &format!(
            "organizer.extensions={}",
            disc_library::media_organizer::default_extensions_csv()
        ),
    ]);
    scratch.cli(&["--settings-set", "organizer.probe_content=true"]);

    // 5. CLI --organize dry-run and --apply.
    let org_dir = scratch.path().join("organize-me");
    fs::create_dir_all(&org_dir).unwrap();
    fs::write(
        org_dir.join("Dune.2021.1080p.x264.mkv"),
        b"\x1A\x45\xDF\xA3dune-data",
    )
    .unwrap();
    let dry = scratch.cli(&["--organize", org_dir.to_str().unwrap()]);
    assert_eq!(dry["applied"], json!(false));
    assert_eq!(dry["proposed_renames"][0]["to"], json!("Dune - (2021).mkv"));
    assert!(org_dir.join("Dune.2021.1080p.x264.mkv").exists());

    let applied = scratch.cli(&["--organize", org_dir.to_str().unwrap(), "--apply"]);
    assert_eq!(applied["applied"], json!(true));
    assert!(org_dir.join("Dune - (2021).mkv").exists());
    assert!(!org_dir.join("Dune.2021.1080p.x264.mkv").exists());

    // 6. --serve RPC routes: organizer_scan, organizer_organize, organizer_ingest (IngestScheduler).
    let server = LiveServer::start(scratch.path());
    let rpc_scan = server.ok(
        "organizer_scan",
        json!({"directory": media_dir.to_str().unwrap()}),
    );
    assert_eq!(rpc_scan["files_scanned"], json!(9));

    let rpc_org = server.ok(
        "organizer_organize",
        json!({"directory": org_dir.to_str().unwrap(), "apply": false}),
    );
    assert_eq!(rpc_org["scanned"], json!(1));

    // IngestScheduler holds files before stability window (elapsed=5 < stability=15) and enqueues at elapsed=20 >= 15!
    let held = server.ok(
        "organizer_ingest",
        json!({
            "directory": org_dir.to_str().unwrap(),
            "poll_seconds": 5,
            "stability_seconds": 15,
            "elapsed_seconds": 5
        }),
    );
    assert_eq!(held["admitted"], json!(true));
    assert_eq!(held["enqueued"].as_array().unwrap().len(), 0);
    assert_eq!(held["held"].as_array().unwrap().len(), 1);

    let ready = server.ok(
        "organizer_ingest",
        json!({
            "directory": org_dir.to_str().unwrap(),
            "poll_seconds": 5,
            "stability_seconds": 15,
            "elapsed_seconds": 20
        }),
    );
    assert_eq!(ready["admitted"], json!(true));
    assert_eq!(ready["enqueued"].as_array().unwrap().len(), 1);
    assert_eq!(ready["enqueued"][0]["file_name"], json!("Dune - (2021).mkv"));
}
