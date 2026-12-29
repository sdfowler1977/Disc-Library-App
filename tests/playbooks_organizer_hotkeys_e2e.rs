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
        fs::write(
            pb_dir.join(format!("book_{i:03}.md")),
            format!("# Book {i}\n"),
        )
        .unwrap();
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
    assert_eq!(
        rpc_list["playbooks"][0]["title"],
        json!("Live Event Automation")
    );
    assert_eq!(rpc_list["playbooks"][0]["triggers"], json!(1));

    // Create LiveRoom scene (active becomes LiveRoom), switch back to Untitled first.
    server.ok(
        "scene_new",
        json!({"name": "LiveRoom", "width": 1280, "height": 720}),
    );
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
    let auto_ran = events["events"].as_array().unwrap().iter().any(|e| {
        e["kind"] == "playbook_auto_ran" && e["detail"].as_str().unwrap_or("").contains("live_auto")
    });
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
    fs::write(
        &legacy_path,
        serde_json::to_string_pretty(&legacy_doc).unwrap(),
    )
    .unwrap();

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
    server.ok(
        "scene_new",
        json!({"name": "StudioA", "width": 1280, "height": 720}),
    );
    server.ok(
        "scene_new",
        json!({"name": "VoiceCam", "width": 1280, "height": 720}),
    );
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
    fs::write(
        media_dir.join("VIDEO_TS.IFO"),
        b"DVDVIDEO-VMG\x00\x00\x00\x00",
    )
    .unwrap();
    fs::write(
        media_dir.join("VTS_01_0.BUP"),
        b"DVDVIDEO-VTS\x00\x00\x00\x00",
    )
    .unwrap();
    fs::write(
        media_dir.join("camcorder.dv"),
        &[0x1F, 0x07, 0x00, 0x3F, 0x78, 0x78, 0x78, 0x78, 0x00, 0x00],
    )
    .unwrap();
    fs::write(media_dir.join("intro.bik"), b"BIKi\x00\x00\x00\x00").unwrap();
    fs::write(
        media_dir.join("song.alac"),
        b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00",
    )
    .unwrap();
    // Extensionless files detected purely by content-probe magic signatures!
    fs::write(
        media_dir.join("unknown_vmg"),
        b"DVDVIDEO-VMG\x00\x00\x00\x00",
    )
    .unwrap();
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
    assert_eq!(
        ready["enqueued"][0]["file_name"],
        json!("Dune - (2021).mkv")
    );
}

#[test]
fn organizer_protects_dvd_bdmv_recursively_dedups_by_path_and_undoes_renames_cli_and_rpc() {
    let scratch = Scratch::new("disc-protect-undo");
    let root = scratch.path().join("library");
    let video_ts = root.join("MovieDVD").join("VIDEO_TS");
    let bdmv_dir = root.join("MovieBD").join("BDMV");
    let bdmv_stream = bdmv_dir.join("STREAM");
    let sub_a = root.join("ArchiveA");
    let sub_b = root.join("ArchiveB");
    let show_dir = root.join("Series").join("Season1");
    for d in [&video_ts, &bdmv_stream, &sub_a, &sub_b, &show_dir] {
        fs::create_dir_all(d).unwrap();
    }

    // Real DVD-Video structure with byte-identical VIDEO_TS.IFO and VIDEO_TS.BUP + VTS files.
    let vmg_bytes = b"DVDVIDEO-VMG\x00\x01\x02\x03identical-ifo-and-bup-header";
    let vts_bytes = b"DVDVIDEO-VTS\x00\x01\x02\x03identical-vts-ifo-and-bup";
    fs::write(video_ts.join("VIDEO_TS.IFO"), vmg_bytes).unwrap();
    fs::write(video_ts.join("VIDEO_TS.BUP"), vmg_bytes).unwrap();
    fs::write(
        video_ts.join("VIDEO_TS.VOB"),
        b"\x00\x00\x01\xba\x44\x00\x04\x00menu",
    )
    .unwrap();
    fs::write(video_ts.join("VTS_01_0.IFO"), vts_bytes).unwrap();
    fs::write(video_ts.join("VTS_01_0.BUP"), vts_bytes).unwrap();
    fs::write(
        video_ts.join("VTS_01_1.VOB"),
        b"\x00\x00\x01\xba\x44\x00\x04\x00feature",
    )
    .unwrap();

    // Real BDMV structure.
    fs::write(bdmv_dir.join("index.bdmv"), b"INDX0200\x00\x00\x00\x00").unwrap();
    fs::write(
        bdmv_dir.join("MovieObject.bdmv"),
        b"MOBJ0200\x00\x00\x00\x00",
    )
    .unwrap();
    fs::write(bdmv_stream.join("00000.m2ts"), b"bdmv-stream-m2ts-payload").unwrap();

    // Two subdirectories carrying the EXACT same filename (full-path duplicate catalog check!)
    // plus nested messy movie and episode filenames.
    fs::write(
        sub_a.join("Metropolis (1927).mkv"),
        b"\x1A\x45\xDF\xA3small-copy",
    )
    .unwrap();
    fs::write(
        sub_b.join("Metropolis (1927).mkv"),
        b"\x1A\x45\xDF\xA3much-larger-remastered-copy-payload-0123456789",
    )
    .unwrap();
    fs::write(
        sub_a.join("Blade.Runner.1982.1080p.x264.mkv"),
        b"\x1A\x45\xDF\xA3blade-runner",
    )
    .unwrap();
    fs::write(
        show_dir.join("Cosmos.S01E03.720p.HEVC.mp4"),
        b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00cosmos",
    )
    .unwrap();

    // 1. Recursive --catalog-scan keys entries by full path (both Metropolis copies retained)
    // and never groups VIDEO_TS.IFO/.BUP as duplicates.
    let scan = scratch.cli(&["--catalog-scan", root.to_str().unwrap()]);
    let entries = scan["entries"].as_array().unwrap();
    let metro_entries: Vec<&Value> = entries
        .iter()
        .filter(|e| e["file_name"] == "Metropolis (1927).mkv")
        .collect();
    assert_eq!(
        metro_entries.len(),
        2,
        "same-filename copies in different subfolders must both remain in catalog: {scan}"
    );
    let dups = scan["duplicate_groups"].as_array().unwrap();
    assert_eq!(
        dups.len(),
        1,
        "only Metropolis should form a duplicate group (never VIDEO_TS.IFO/.BUP): {dups:?}"
    );
    assert!(
        dups[0]["keeper_path"]
            .as_str()
            .unwrap()
            .contains("ArchiveB"),
        "larger ArchiveB copy must rank as keeper: {:?}",
        dups[0]
    );

    // 2. CLI --organize --apply renames all 4 nested loose media files recursively while leaving
    // EVERY DVD-Video and BDMV file untouched!
    let applied = scratch.cli(&["--organize", root.to_str().unwrap(), "--apply"]);
    assert_eq!(applied["applied"], json!(true));
    assert_eq!(applied["renamed"].as_array().unwrap().len(), 4);
    assert!(sub_a.join("Metropolis - (1927).mkv").exists());
    assert!(sub_b.join("Metropolis - (1927).mkv").exists());
    assert!(sub_a.join("Blade Runner - (1982).mkv").exists());
    assert!(!sub_a.join("Blade.Runner.1982.1080p.x264.mkv").exists());
    assert!(show_dir.join("Cosmos - S01E03.mp4").exists());
    assert!(!show_dir.join("Cosmos.S01E03.720p.HEVC.mp4").exists());

    for untouched in [
        video_ts.join("VIDEO_TS.IFO"),
        video_ts.join("VIDEO_TS.BUP"),
        video_ts.join("VIDEO_TS.VOB"),
        video_ts.join("VTS_01_0.IFO"),
        video_ts.join("VTS_01_0.BUP"),
        video_ts.join("VTS_01_1.VOB"),
        bdmv_dir.join("index.bdmv"),
        bdmv_dir.join("MovieObject.bdmv"),
        bdmv_stream.join("00000.m2ts"),
    ] {
        assert!(
            untouched.exists(),
            "reserved disc structure file was renamed or lost: {}",
            untouched.display()
        );
    }

    // 3. CLI --organize DIR --undo reverses the applied renames cleanly from the persistent journal!
    let undone = scratch.cli(&["--organize", root.to_str().unwrap(), "--undo"]);
    assert_eq!(undone["undone"], json!(true));
    assert_eq!(undone["restored_count"], json!(4));
    assert!(sub_a.join("Metropolis (1927).mkv").exists());
    assert!(sub_b.join("Metropolis (1927).mkv").exists());
    assert!(sub_a.join("Blade.Runner.1982.1080p.x264.mkv").exists());
    assert!(!sub_a.join("Blade Runner - (1982).mkv").exists());
    assert!(show_dir.join("Cosmos.S01E03.720p.HEVC.mp4").exists());
    assert!(!show_dir.join("Cosmos - S01E03.mp4").exists());

    // 4. Repeat over --serve RPC: organizer_organize(apply=true), recursive organizer_ingest, and organizer_undo!
    let server = LiveServer::start(scratch.path());
    let rpc_apply = server.ok(
        "organizer_organize",
        json!({"directory": root.to_str().unwrap(), "apply": true}),
    );
    assert_eq!(rpc_apply["applied"], json!(true));
    assert_eq!(rpc_apply["renamed"].as_array().unwrap().len(), 4);
    assert!(sub_a.join("Blade Runner - (1982).mkv").exists());
    assert!(video_ts.join("VIDEO_TS.IFO").exists());
    assert!(bdmv_stream.join("00000.m2ts").exists());

    let rpc_ingest = server.ok(
        "organizer_ingest",
        json!({
            "directory": root.to_str().unwrap(),
            "poll_seconds": 1,
            "stability_seconds": 5,
            "elapsed_seconds": 10
        }),
    );
    let enqueued = rpc_ingest["enqueued"].as_array().unwrap();
    assert!(
        enqueued
            .iter()
            .any(|item| item["file_name"] == "Blade Runner - (1982).mkv"),
        "recursive ingest must find nested organized movie: {rpc_ingest}"
    );
    assert!(
        enqueued
            .iter()
            .any(|item| item["file_name"] == "Cosmos - S01E03.mp4"),
        "recursive ingest must find nested organized episode: {rpc_ingest}"
    );

    let rpc_undo = server.ok(
        "organizer_undo",
        json!({"directory": root.to_str().unwrap()}),
    );
    assert_eq!(rpc_undo["undone"], json!(true));
    assert_eq!(rpc_undo["restored_count"], json!(4));
    assert!(sub_a.join("Metropolis (1927).mkv").exists());
    assert!(sub_b.join("Metropolis (1927).mkv").exists());
    assert!(sub_a.join("Blade.Runner.1982.1080p.x264.mkv").exists());
    assert!(show_dir.join("Cosmos.S01E03.720p.HEVC.mp4").exists());
}

#[test]
fn honest_playbook_errors_rpc_var_forwarding_atomic_macro_rollback_and_profile_persistence() {
    let scratch = Scratch::new("honest-errors-vars-rollback");
    let pb_dir = scratch.path().join("capture-playbooks");
    fs::create_dir_all(&pb_dir).unwrap();

    // 1. Invalid playbooks: unknown command, missing required arg, non-boolean `when`, syntax error.
    fs::write(
        pb_dir.join("bad_cmd.md"),
        "# Bad Command\n\n```action\nnonexistent_studio_cmd foo=1\n```\n",
    )
    .unwrap();
    fs::write(
        pb_dir.join("bad_arg.md"),
        "# Missing Scene\n\n```action\nscene_switch\n```\n",
    )
    .unwrap();
    fs::write(
        pb_dir.join("bad_when.md"),
        "# Non Boolean When\n\n```trigger\nname: bad\nwhen: 42\n```\n\n```action\naudio_mute track=1 mute=true\n```\n",
    )
    .unwrap();
    fs::write(
        pb_dir.join("bad_syntax.md"),
        "# Bad Syntax\n\n```trigger\nwhen: ==\n```\n",
    )
    .unwrap();
    // Playbook valid statically, but fails dynamically when target scene does not exist.
    fs::write(
        pb_dir.join("runtime_fail.md"),
        "# Runtime Fail\n\n```action\nscene_switch scene=NoSuchScene\n```\n",
    )
    .unwrap();
    // Parameterized playbook driven by --var over --connection and RPC `vars`.
    fs::write(
        pb_dir.join("var_driven.md"),
        "# Var Driven\n\n```trigger\nname: remote-cut\nwhen: mode == \"live\" and target_gain == -7\n```\n\n```action\nscene_switch scene={target_scene}\naudio_gain track=1 gain_db=\"{target_gain}\"\n```\n",
    )
    .unwrap();

    // CLI --playbook-list must NEVER mark invalid playbooks valid: true!
    let cli_list = scratch.cli(&["--playbook-list"]);
    for stem in ["bad_cmd", "bad_arg", "bad_when", "bad_syntax"] {
        let row = cli_list["playbooks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["stem"] == stem)
            .unwrap_or_else(|| panic!("missing {stem} in {cli_list}"));
        assert_eq!(
            row["valid"],
            json!(false),
            "{stem} marked valid on CLI: {row}"
        );
        assert!(
            row["error"].as_str().is_some_and(|s| !s.is_empty()),
            "{stem} missing error detail: {row}"
        );

        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", scratch.path())
            .args(["--playbook-run", stem])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "CLI --playbook-run {stem} unexpectedly exited 0"
        );
    }
    // Dynamic action failure must ALSO exit non-zero on CLI!
    let dyn_fail = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", scratch.path())
        .args(["--playbook-run", "runtime_fail"])
        .output()
        .unwrap();
    assert!(
        !dyn_fail.status.success(),
        "CLI --playbook-run runtime_fail unexpectedly exited 0"
    );

    // Start --serve #1 to verify RPC `playbook_list`, `isError: true` on `playbook_run`,
    // `--var` forwarding over `--connection`, atomic macro rollback, and RPC profile persistence!
    let server = LiveServer::start(scratch.path());
    let rpc_list = server.ok("playbook_list", json!({}));
    for stem in ["bad_cmd", "bad_arg", "bad_when", "bad_syntax"] {
        let row = rpc_list["playbooks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["stem"] == stem)
            .unwrap();
        assert_eq!(
            row["valid"],
            json!(false),
            "{stem} marked valid on RPC: {row}"
        );
        let err_res = server.call("playbook_run", json!({"name": stem}));
        assert_eq!(
            err_res["isError"],
            json!(true),
            "RPC playbook_run {stem} must return isError: true: {err_res}"
        );
    }
    let dyn_rpc = server.call("playbook_run", json!({"name": "runtime_fail"}));
    assert_eq!(
        dyn_rpc["isError"],
        json!(true),
        "RPC runtime_fail must return isError: true: {dyn_rpc}"
    );

    // 2. Forward --var over --connection AND direct RPC `vars`!
    server.ok(
        "scene_new",
        json!({"name": "RemoteStage", "width": 1280, "height": 720}),
    );
    server.ok(
        "scene_new",
        json!({"name": "RollbackStage", "width": 1280, "height": 720}),
    );
    server.ok("scene_switch", json!({"scene": "Untitled"}));

    let conn_file = scratch.path().join("rpc-conn.txt");
    fs::write(
        &conn_file,
        format!("http://127.0.0.1:{}/mcp\n{}\n", server.port, server.key),
    )
    .unwrap();

    let via_conn = scratch.cli(&[
        "--playbook-run",
        "var_driven",
        "--var",
        "mode=live",
        "--var",
        "target_scene=RemoteStage",
        "--var",
        "target_gain=-7",
        "--connection",
        conn_file.to_str().unwrap(),
    ]);
    assert_eq!(via_conn["triggers_fired"], json!(["remote-cut"]));
    assert_eq!(via_conn["actions_run"], json!(2));
    let st_after_conn = server.ok("studio_status", json!({}));
    assert_eq!(st_after_conn["scene"]["name"], json!("RemoteStage"));
    assert_eq!(
        st_after_conn["audio_tracks"][0]["gain_db"].as_f64(),
        Some(-7.0)
    );

    // Also verify direct RPC `vars` object on `playbook_run`.
    server.ok("scene_switch", json!({"scene": "Untitled"}));
    let via_rpc_vars = server.ok(
        "playbook_run",
        json!({
            "name": "var_driven",
            "vars": {
                "mode": "live",
                "target_scene": "RemoteStage",
                "target_gain": -7
            }
        }),
    );
    assert_eq!(via_rpc_vars["actions_run"], json!(2));

    // 3. Atomic mid-sequence macro rollback + RPC hotkey_profile_load persistence + focus policy!
    server.ok("scene_switch", json!({"scene": "Untitled"}));
    server.ok("audio_mute", json!({"track": 1, "mute": false}));

    let atomic_profile = json!({
        "format": "hotkey-macro-profile",
        "bindings": [
            {"stroke": "control+shift+f9", "operation": {"kind": "run_macro", "name": "fail_midway"}},
            {"stroke": "control+shift+f10", "operation": {"kind": "toggle_source_mute"}}
        ],
        "macros": [
            {
                "name": "fail_midway",
                "steps": [
                    {"delay_ms": 0, "operation": {"kind": "switch_scene", "scene": "RollbackStage"}},
                    {"delay_ms": 0, "operation": {"kind": "toggle_source_mute"}},
                    {"delay_ms": 0, "operation": {"kind": "switch_scene", "scene": "MissingScene"}}
                ]
            },
            {
                "name": "clean_switch",
                "steps": [
                    {"delay_ms": 0, "operation": {"kind": "switch_scene", "scene": "RollbackStage"}}
                ]
            }
        ],
        "rules": []
    });
    let loaded = server.ok("hotkey_profile_load", json!({"profile": atomic_profile}));
    assert_eq!(loaded["loaded"], json!(true));

    // Failing macro on RPC `macro_run` must return `isError: true` and roll back step 1 (scene) & step 2 (mute)!
    let macro_err = server.call("macro_run", json!({"name": "fail_midway"}));
    assert_eq!(
        macro_err["isError"],
        json!(true),
        "failing macro must return isError: true: {macro_err}"
    );
    let st_rolled_back = server.ok("studio_status", json!({}));
    assert_eq!(
        st_rolled_back["scene"]["name"],
        json!("Untitled"),
        "partial scene switch must roll back on macro failure"
    );
    assert_eq!(
        st_rolled_back["audio_tracks"][0]["muted"],
        json!(false),
        "partial mute must roll back on macro failure"
    );

    // Failing macro dispatched via RPC `hotkey_macros` stroke must ALSO roll back atomically!
    let stroke_err = server.call(
        "hotkey_macros",
        json!({"stroke": "control+shift+f9", "pressed": true}),
    );
    assert_eq!(stroke_err["isError"], json!(true));
    let st_rolled_back_2 = server.ok("studio_status", json!({}));
    assert_eq!(st_rolled_back_2["scene"]["name"], json!("Untitled"));
    assert_eq!(st_rolled_back_2["audio_tracks"][0]["muted"], json!(false));

    // Focus policy gating via settings_set + RPC hotkey_macros (`focused: false` vs `focused: true`).
    scratch.cli(&["--settings-set", "hotkeys.focus_policy=focused"]);
    let blocked_unfocused = server.ok(
        "hotkey_macros",
        json!({"stroke": "control+shift+f10", "pressed": true, "focused": false}),
    );
    assert_eq!(blocked_unfocused["blocked_by_focus_policy"], json!(true));
    assert_eq!(blocked_unfocused["actions_run"], json!(0));
    assert_eq!(
        server.ok("studio_status", json!({}))["audio_tracks"][0]["muted"],
        json!(false)
    );
    let allowed_focused = server.ok(
        "hotkey_macros",
        json!({"stroke": "control+shift+f10", "pressed": true, "focused": true}),
    );
    assert_eq!(allowed_focused["actions_run"], json!(1));
    assert_eq!(
        server.ok("studio_status", json!({}))["audio_tracks"][0]["muted"],
        json!(true)
    );
    scratch.cli(&["--settings-set", "hotkeys.focus_policy=always"]);

    // Drop server #1 and start brand-new server #2 on same DISC_LIBRARY_DATA:
    // hotkey profile loaded via RPC in server #1 MUST persist across restart!
    drop(server);
    let server2 = LiveServer::start(scratch.path());
    let persisted_macro = server2.ok("macro_run", json!({"name": "clean_switch"}));
    assert_eq!(persisted_macro["actions_run"], json!(1));
    assert_eq!(
        server2.ok("studio_status", json!({}))["scene"]["name"],
        json!("RollbackStage")
    );

    // CLI --macro-run fail_midway must ALSO exit non-zero and leave RollbackStage intact!
    let cli_fail_macro = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", scratch.path())
        .args(["--macro-run", "fail_midway"])
        .output()
        .unwrap();
    assert!(!cli_fail_macro.status.success());
    drop(server2);
    let server3 = LiveServer::start(scratch.path());
    assert_eq!(
        server3.ok("studio_status", json!({}))["scene"]["name"],
        json!("RollbackStage"),
        "CLI macro failure must not corrupt persisted scenes.json"
    );
}

#[test]
fn cli_rejects_unknown_flags_and_four_new_dzv3_declarations_verify_digests() {
    let scratch = Scratch::new("cli-flags-and-dzv3");
    let media_dir = scratch.path().join("media");
    fs::create_dir_all(&media_dir).unwrap();

    // 1. Unknown or conflicting CLI flags must exit non-zero instead of silently succeeding.
    for bad_args in [
        &["--organize", media_dir.to_str().unwrap(), "--bogus-flag"][..],
        &[
            "--organize",
            media_dir.to_str().unwrap(),
            "--apply",
            "--undo",
        ][..],
        &[
            "--organize",
            media_dir.to_str().unwrap(),
            "extra-positional",
        ][..],
        &[
            "--catalog-scan",
            media_dir.to_str().unwrap(),
            "--unknown-typo",
        ][..],
        &[
            "--catalog-scan",
            media_dir.to_str().unwrap(),
            "extra-positional",
        ][..],
        &["--playbook-list", "--typo"][..],
        &["--playbook-run", "demo", "--unknown-flag"][..],
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", scratch.path())
            .args(bad_args)
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "CLI {bad_args:?} unexpectedly succeeded with stdout: {}",
            String::from_utf8_lossy(&out.stdout)
        );
    }

    // 2. Foreground window probe is real OS FFI (never fabricates scene names; safe in headless env).
    if let Some((title, _proc_name)) = disc_os_ffi::capture_devices::active_window_info() {
        assert!(!title.trim().is_empty());
    }

    // 3. All 4 new .dzv3 widget declarations exist on disk and match their canonical sha256 content_digest.
    use sha2::{Digest, Sha256};
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for (file, expected_id) in [
        (
            "design/widgets/widget.disc-library.capture-playbooks.dzv3",
            "widget.disc-library.capture-playbooks",
        ),
        (
            "design/widgets/widget.disc-library.hotkey-macros.dzv3",
            "widget.disc-library.hotkey-macros",
        ),
        (
            "design/widgets/widget.disc-library.organizer-catalog.dzv3",
            "widget.disc-library.organizer-catalog",
        ),
        (
            "design/widgets/widget.disc-library.library-formats.dzv3",
            "widget.disc-library.library-formats",
        ),
    ] {
        let raw = fs::read_to_string(manifest_dir.join(file)).unwrap();
        assert!(
            !raw.contains("/home/"),
            "{file} contains hardcoded host path"
        );
        let doc: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(doc["id"], json!(expected_id));
        assert_eq!(doc["format"], json!("dazzle.source.v3"));
        let declared = doc["content_digest"].as_str().unwrap().to_owned();
        let mut body = doc.clone();
        body.as_object_mut().unwrap().remove("content_digest");
        let canonical = serde_json::to_string(&body).unwrap();
        let mut hasher = Sha256::new();
        hasher.update(canonical.as_bytes());
        let digest_hex: String = hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(
            declared,
            format!("sha256:{digest_hex}"),
            "digest mismatch in {file}"
        );
    }
}
