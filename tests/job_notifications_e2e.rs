//! Jobs run through the shipped binary, with an isolated local settings store.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::audio_codecs::{flac, PcmTrack};
use movie_rpc::{enable_mcp_settings, rpc_call, start_serve, tool_call};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

struct Library(PathBuf);

impl Library {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("notices-{label}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn cli(&self, args: &[&str], success: bool) -> Output {
        let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .current_dir(&self.0)
            .env("DISC_LIBRARY_DATA", &self.0)
            .env(
                "DBUS_SESSION_BUS_ADDRESS",
                "unix:path=/nonexistent/disc-test-bus",
            )
            .args(args)
            .output()
            .unwrap();
        assert_eq!(result.status.success(), success, "{args:?}: {result:?}");
        result
    }
    fn json(&self, args: &[&str]) -> Value {
        let result = self.cli(args, true);
        serde_json::from_slice(&result.stdout).unwrap_or_else(|e| panic!("{e}: {result:?}"))
    }
    fn history(&self) -> Value {
        self.json(&["--job-notifications", "history"])
    }
    fn sample(&self, filename: &str) -> PathBuf {
        let track = PcmTrack::new(
            48000,
            1,
            (0..4800)
                .map(|i| ((i as f32) * 0.035).sin() * 0.5)
                .collect(),
        );
        let path = self.0.join(filename);
        fs::write(&path, flac::encode_flac(&track).unwrap()).unwrap();
        path
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn path(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn shortcut_policy_round_trips_through_cli_and_resists_invalid_patches() {
    let lib = Library::new("shortcut-policy");
    let patch = json!({
        "shortcut_path_units": u64::MAX,
        "shortcut_retries": u64::MAX,
        "shortcut_retry_delay_ms": u64::MAX,
    });
    let changed = lib.json(&["--job-notifications", "configure", &patch.to_string()]);
    for key in patch.as_object().unwrap().keys() {
        assert_eq!(changed["settings"][key], patch[key]);
        let invalid = json!({key: -1, "sound": true});
        lib.cli(
            &["--job-notifications", "configure", &invalid.to_string()],
            false,
        );
    }
    assert_eq!(lib.history()["settings"], changed["settings"]);
    lib.cli(
        &["--settings-set", "job_notifications.shortcut_path_units=0"],
        true,
    );
    lib.cli(
        &[
            "--job-notifications",
            "configure",
            r#"{"shortcut_retries":0,"shortcut_retry_delay_ms":0}"#,
        ],
        true,
    );
    let settings = lib.history();
    for key in patch.as_object().unwrap().keys() {
        assert_eq!(settings["settings"][key], 0);
    }
    let sample = lib.sample("Music.flac");
    let output = lib.0.join("Music.wav");
    lib.cli(&["--convert", path(&sample), path(&output)], true);
    assert_eq!(&fs::read(output).unwrap()[..4], b"RIFF");
    assert_eq!(lib.history()["entries"][0]["delivery"], "history_only");
}

#[test]
fn conversions_survive_desktop_and_history_failures_and_respect_quiet_hours() {
    let lib = Library::new("conversion");
    let source = lib.sample("Track & mix.flac");
    let output = lib.0.join("track.wav");
    let corrupt = lib.0.join("truncated.flac");
    fs::write(&corrupt, &fs::read(&source).unwrap()[..16]).unwrap();
    let failed = lib.0.join("failed.wav");
    assert_eq!(lib.history()["total"], 0);
    let set = lib.json(&["--job-notifications","configure",
        r#"{"desktop":true,"sound":true,"quiet_enabled":true,"quiet_start":"13:30","quiet_end":"13:30"}"#]);
    assert_eq!(set["settings"]["sound"], true);
    lib.cli(&["--convert", path(&source), path(&output)], true);
    let wave = fs::read(&output).unwrap();
    assert_eq!(&wave[..4], b"RIFF");
    assert_eq!(&wave[8..12], b"WAVE");
    assert!(wave.len() >= 9600 && wave[44..].iter().any(|&s| s != 0));
    lib.cli(&["--convert", path(&corrupt), path(&failed)], false);
    assert!(!failed.exists());
    let history = lib.history();
    let entries = history["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0]["event"], "failure");
    assert_eq!(entries[1]["event"], "success");
    assert_eq!(entries[1]["name"], "Track & mix.flac");
    assert!(!history.to_string().contains(path(&lib.0)));
    for item in entries {
        assert_eq!(item["delivery"], "quiet");
        assert_eq!(item["kind"], "conversion");
        assert_eq!(item["sound_requested"], false);
        assert!(item["time_ms"].as_u64().unwrap() > 0);
    }
    lib.cli(
        &[
            "--job-notifications",
            "configure",
            r#"{"sound":false,"quiet_end":"27:00"}"#,
        ],
        false,
    );
    assert_eq!(lib.history()["settings"], set["settings"]);
    lib.cli(
        &["--settings-set", "job_notifications.quiet_start=9:30"],
        false,
    );
    lib.cli(&["--settings-set", "job_notifications.failure=false"], true);
    lib.cli(&["--convert", path(&corrupt), path(&failed)], false);
    assert_eq!(lib.history()["total"], 2);
    let page = lib.json(&[
        "--job-notifications",
        r#"{"action":"history","offset":1,"limit":1}"#,
    ]);
    assert_eq!(page["entries"], json!([entries[1]]));
    #[cfg(target_os = "linux")]
    {
        lib.cli(
            &["--settings-set", "job_notifications.quiet_enabled=false"],
            true,
        );
        let next = lib.0.join("next.wav");
        lib.cli(&["--convert", path(&source), path(&next)], true);
        assert_eq!(fs::read(&next).unwrap(), wave);
        let history = lib.history();
        assert_eq!(history["entries"][0]["delivery"], "unavailable");
        assert_eq!(history["entries"][0]["sound_requested"], true);
    }
    lib.cli(&["--job-notifications", "clear"], false);
    lib.cli(
        &["--job-notifications", "configure", r#"{"desktop":false}"#],
        true,
    );
    let count = lib.history()["total"].clone();
    let cleared = lib.json(&["--job-notifications", "clear", r#"{"confirm_clear":true}"#]);
    assert_eq!(cleared["cleared"], count);
    assert_eq!(lib.history()["total"], 0);
    let folder = lib.0.join("notifications");
    fs::remove_dir(&folder).unwrap();
    fs::write(&folder, b"blocked").unwrap();
    let last = lib.0.join("last.wav");
    lib.cli(&["--convert", path(&source), path(&last)], true);
    assert_eq!(fs::read(last).unwrap(), wave);
    assert_eq!(fs::read(&folder).unwrap(), b"blocked");
}

#[test]
fn damaged_preferences_keep_jobs_and_local_history_available() {
    let lib = Library::new("preferences");
    let path = lib.0.join("studio.json");
    let source = lib.sample("Session.flac");
    let dest = lib.0.join("Preview.wav");
    fs::write(&path, r#"{"overrides":{"job_notifications.desktop":true,"job_notifications.quiet_start":"invalid"}}"#).unwrap();
    lib.cli(
        &[
            "--convert",
            source.to_str().unwrap(),
            dest.to_str().unwrap(),
        ],
        true,
    );
    assert_eq!(&fs::read(dest).unwrap()[..4], b"RIFF");
    let history = lib.history();
    assert_eq!(history["settings_unavailable"], true);
    let item = &history["entries"][0];
    assert_eq!(item["event"], "success");
    assert_eq!(item["delivery"], "settings_unavailable");
    assert_eq!(item["sound_requested"], false);
    let iso = lib.0.join("Disc.iso");
    let request = json!({"source":source,"output":iso,"volume_label":"AUDIO"});
    let image = lib.json(&["--disc-mastering", "master_iso", &request.to_string()]);
    assert_eq!(image["verified"], true);
    assert_eq!(
        lib.history()["entries"][0]["delivery"],
        "settings_unavailable"
    );
    let repaired = lib.json(&[
        "--job-notifications",
        "configure",
        r#"{"quiet_start":"23:15"}"#,
    ]);
    assert_eq!(repaired["settings"]["desktop"], false);
    assert_eq!(repaired["settings"]["quiet_start"], "23:15");
    fs::write(
        &path,
        r#"{"overrides":{"job_notifications.success":false,"compute.parallel_encodes":"invalid"}}"#,
    )
    .unwrap();
    let history = lib.history();
    assert_eq!(history["settings"]["success"], false);
    assert_eq!(history["total"], 2);
}

#[test]
fn served_disc_jobs_emit_once_and_refusals_stay_scoped() {
    let lib = Library::new("served");
    let source = lib.sample("Sound.flac");
    let iso = lib.0.join("session.iso");
    enable_mcp_settings(&lib.0);
    let (_server, port, key) = start_serve(&lib.0);
    let tools = rpc_call(port, &key, "tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == "job_notifications")
        .unwrap();
    assert_eq!(
        tool["inputSchema"]["properties"]["desktop"]["type"],
        "boolean"
    );
    let policy = json!({
        "shortcut_path_units": 131073,
        "shortcut_retries": 12,
        "shortcut_retry_delay_ms": 0
    });
    for key in policy.as_object().unwrap().keys() {
        assert_eq!(tool["inputSchema"]["properties"][key]["type"], "integer");
    }
    let mut configure = policy.clone();
    configure["action"] = json!("configure");
    configure["desktop"] = json!(false);
    configure["failure"] = json!(true);
    let settings = tool_call(port, &key, "job_notifications", json!({"input":configure}));
    assert_eq!(settings["settings"]["failure"], true);
    for key in policy.as_object().unwrap().keys() {
        assert_eq!(settings["settings"][key], policy[key]);
    }
    let master = json!({"action":"master_iso","source":source,"output":iso,"volume_label":"SOUND"});
    let ok = tool_call(port, &key, "disc_mastering", master.clone());
    assert_eq!(ok["verified"], true);
    let image = fs::read(&iso).unwrap();
    assert!(image.windows(5).any(|w| w == b"CD001"));
    let refused = |name: &str, args: Value| {
        let result = rpc_call(
            port,
            &key,
            "tools/call",
            json!({"name":name,"arguments":args}),
        );
        assert_eq!(result["isError"], true, "{result}");
    };
    refused("disc_mastering", master);
    assert_eq!(fs::read(&iso).unwrap(), image);
    let history = tool_call(port, &key, "job_notifications", json!({"action":"history"}));
    assert_eq!(history["settings"], settings["settings"]);
    assert_eq!(history["total"], 2, "{history}");
    assert_eq!(history["entries"][0]["event"], "failure");
    assert_eq!(history["entries"][1]["event"], "success");
    assert_eq!(history["entries"][1]["kind"], "disc");
    assert_eq!(history["entries"][0]["delivery"], "history_only");
    refused(
        "job_notifications",
        json!({"action":"configure","quiet_start":"24:01"}),
    );
    refused(
        "job_notifications",
        json!({"action":"configure","shortcut_retries":-1,"desktop":true}),
    );
    refused(
        "job_notifications",
        json!({"action":"clear","confirm_clear":false}),
    );
    assert_eq!(lib.history(), history);
    let verified = tool_call(
        port,
        &key,
        "disc_mastering",
        json!({"action":"verify","path":iso}),
    );
    assert_eq!(verified["verified"], true);
    let page = tool_call(
        port,
        &key,
        "job_notifications",
        json!({"input":r#"{"action":"history","limit":1}"#}),
    );
    assert_eq!(page["entries"].as_array().unwrap().len(), 1);
    assert_eq!(page["total"], 3);
    assert_eq!(page["entries"][0]["phase"], "verify");
    let cleared = tool_call(
        port,
        &key,
        "job_notifications",
        json!({"action":"clear","confirm_clear":true}),
    );
    assert_eq!(cleared["cleared"], 3);
    assert_eq!(fs::read(iso).unwrap(), image);
    assert_eq!(lib.history()["total"], 0);
}

#[test]
fn local_cue_sheet_is_verified_and_ripped_once_per_job() {
    let lib = Library::new("cue");
    let source = lib.sample("Recording.flac");
    let audio = lib.0.join("Recording.wav");
    lib.cli(&["--convert", path(&source), path(&audio)], true);
    let master = json!({"output":"Album.cue","tracks":[{"source":audio,"title":"Recording"}]});
    let made = lib.json(&["--disc-mastering", "author_cdda", &master.to_string()]);
    assert_eq!(made["verified"], true);
    let info = lib.json(&["--cd-rip", r#"{"action":"inspect","source":"Album.cue"}"#]);
    assert_eq!(info["action"], "inspect");
    assert_eq!(lib.history()["total"], 2);
    let rip = json!({"action":"rip","source":"Album.cue","output_dir":lib.0.join("library"),"output_format":"wav"});
    let result = lib.json(&["--cd-rip", &rip.to_string()]);
    assert_eq!(result["written"], 1);
    let album = Path::new(result["output_dir"].as_str().unwrap());
    let track = album.join("01 - Recording.wav");
    let bytes = fs::read(&track).unwrap();
    assert_eq!(&bytes[..4], b"RIFF");
    assert!(bytes.len() > 9600);
    lib.cli(&["--cd-rip", &rip.to_string()], false);
    assert_eq!(fs::read(&track).unwrap(), bytes);
    let history = lib.history();
    assert_eq!(history["total"], 4);
    for (index, phase) in ["rip", "rip", "author_cdda"].iter().enumerate() {
        let entry = &history["entries"][index];
        assert_eq!(entry["kind"], "disc");
        assert_eq!(entry["phase"], *phase);
        assert_eq!(
            entry["event"],
            if index == 0 { "failure" } else { "success" }
        );
        assert_eq!(entry["name"], "Album.cue");
    }
}

#[test]
fn queued_disc_failure_keeps_job_status_and_eject_setting() {
    let lib = Library::new("queue");
    let disc = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/book_of_life");
    let dest = lib.0.join("movies");
    fs::create_dir(&dest).unwrap();
    lib.cli(&["--settings-set", "disc.eject_after=true"], true);
    let settings = lib.0.join("settings");
    let original = format!("{}\n1080\nfalse\ntrue\nfalse\nfalse\n", dest.display());
    fs::write(&settings, &original).unwrap();
    // Real IFOs with the video objects absent. This must finish in the
    // queue's attention state without changing the saved drive preference.
    lib.cli(
        &[
            "--import",
            path(&disc),
            path(&dest),
            "source",
            "--cpu",
            "--name",
            "Disc",
            "--title",
            "1",
        ],
        false,
    );
    let history = lib.history();
    assert_eq!(history["total"], 1, "{history}");
    let entry = &history["entries"][0];
    assert_eq!(entry["kind"], "disc");
    assert_eq!(entry["event"], "failure");
    let job = lib
        .0
        .join("cache")
        .join(entry["job_id"].as_str().unwrap())
        .join("job");
    let status = fs::read_to_string(&job).unwrap();
    assert_eq!(status.lines().nth(5), Some("Attention"));
    assert_eq!(entry["phase"], "Attention");
    assert_eq!(
        lib.json(&["--settings-get", "disc.eject_after"])["value"],
        true
    );
    lib.cli(
        &["--job-notifications", "clear", r#"{"confirm_clear":true}"#],
        true,
    );
    assert_eq!(fs::read_to_string(job).unwrap(), status);
    assert_eq!(fs::read_to_string(settings).unwrap(), original);
}

#[test]
fn concurrent_batch_jobs_report_each_item_without_replaying_filtered_events() {
    let lib = Library::new("batch");
    let src = lib.0.join("input");
    fs::create_dir(&src).unwrap();
    for i in 0..4 {
        lib.sample(&format!("input/{i}.flac"));
    }
    fs::write(src.join("bad.flac"), b"fLaC").unwrap();
    let out = lib.0.join("output");
    lib.cli(
        &[
            "--settings-set",
            r#"job_notifications={"success":false,"desktop":false}"#,
        ],
        true,
    );
    let report = lib.json(&["--convert", path(&src), path(&out), "--format", "wav"]);
    assert_eq!(report["converted"], 4);
    assert_eq!(report["failed"], 1);
    assert_eq!(lib.history()["total"], 1);
    lib.cli(&["--settings-set", "job_notifications.success=true"], true);
    let second = lib.0.join("second");
    lib.cli(
        &["--convert", path(&src), path(&second), "--format", "wav"],
        true,
    );
    let items = lib.history();
    let entries = items["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 6, "{items}");
    assert_eq!(
        entries.iter().filter(|v| v["event"] == "success").count(),
        4
    );
    assert_eq!(
        entries.iter().filter(|v| v["name"] == "bad.flac").count(),
        2
    );
}

#[test]
fn render_retries_publish_only_the_terminal_result_and_honor_explicit_workers() {
    let lib = Library::new("render");
    lib.cli(&["--settings-set", "memory_budget.mode=yolo"], true);
    let source = lib.sample("Session.flac");
    let rendered = lib.0.join("Mix.wav");
    let run = lib.json(&[
        "--render-queue",
        "render",
        &json!({"source": source, "output": rendered, "workers":1,"max_attempts":1}).to_string(),
    ]);
    assert_eq!(run["workers"], 1);
    assert_eq!(run["state"], "completed");
    assert_eq!(run["frames"], 4800);
    assert_eq!(&fs::read(rendered).unwrap()[..4], b"RIFF");
    let failed = lib.0.join("Missing.wav");
    let queued = lib.json(&[
        "--render-queue",
        "submit",
        &json!({"source":source,"output":failed,"workers":1}).to_string(),
    ]);
    assert_eq!(queued["state"], "queued");
    assert_eq!(lib.history()["total"], 1);
    fs::rename(&source, lib.0.join("Moved.flac")).unwrap();
    lib.cli(
        &[
            "--render-queue",
            "run",
            r#"{"workers":1,"max_attempts":2,"base_ms":1}"#,
        ],
        false,
    );
    assert!(!failed.exists());
    let status = lib.json(&[
        "--render-queue",
        "status",
        &json!({"id": queued["id"],"workers":1}).to_string(),
    ]);
    assert_eq!(status["state"], "dead-lettered");
    assert_eq!(status["attempts"], 2);
    let history = lib.history();
    assert_eq!(history["total"], 2);
    for (i, (job, event)) in [(&status, "failure"), (&run, "success")]
        .into_iter()
        .enumerate()
    {
        let record = &history["entries"][i];
        assert_eq!(record["job_id"], job["id"].to_string());
        assert_eq!(record["event"], event);
        assert_eq!(record["phase"], job["state"]);
    }
}

#[cfg(windows)]
#[test]
fn windows_desktop_toast_creates_verifies_shortcut_and_delivers() {
    use disc_os_ffi::notifications::{
        clear_windows_toast_history, verify_windows_shortcut, windows_shortcut_path,
        windows_toast_history, windows_toast_setting, WindowsNotificationSetting,
        WINDOWS_APP_USER_MODEL_ID,
    };

    struct ShortcutRestoreGuard {
        path: PathBuf,
        original: Option<Vec<u8>>,
    }
    impl ShortcutRestoreGuard {
        fn capture(path: PathBuf) -> Self {
            let original = fs::read(&path).ok();
            Self { path, original }
        }
    }
    impl Drop for ShortcutRestoreGuard {
        fn drop(&mut self) {
            let _ = clear_windows_toast_history();
            match &self.original {
                Some(bytes) => {
                    let _ = fs::write(&self.path, bytes);
                }
                None => {
                    let _ = fs::remove_file(&self.path);
                }
            }
        }
    }

    let shortcut = windows_shortcut_path().expect("Start Menu Programs path");
    let _restore = ShortcutRestoreGuard::capture(shortcut.clone());
    let _ = clear_windows_toast_history();
    if shortcut.exists() {
        fs::remove_file(&shortcut).expect("remove existing shortcut for fresh-creation check");
    }
    assert!(!shortcut.exists());

    let lib = Library::new("win-toast");
    let source = lib.sample("Surface Delivery.flac");
    let output = lib.0.join("Surface Delivery.wav");
    let corrupt = lib.0.join("Truncated Delivery.flac");
    fs::write(&corrupt, &fs::read(&source).unwrap()[..16]).unwrap();
    let failed = lib.0.join("Truncated Delivery.wav");

    let cfg = lib.json(&[
        "--job-notifications",
        "configure",
        r#"{"desktop":true,"sound":false,"quiet_enabled":false,"shortcut_path_units":8,"shortcut_retries":6,"shortcut_retry_delay_ms":1}"#,
    ]);
    assert_eq!(cfg["settings"]["desktop"], true);
    assert_eq!(cfg["settings"]["quiet_enabled"], false);
    assert_eq!(cfg["settings"]["shortcut_path_units"], 8);
    assert_eq!(cfg["settings"]["shortcut_retries"], 6);
    assert_eq!(cfg["settings"]["shortcut_retry_delay_ms"], 1);

    // 1. Ordinary successful conversion creates and verifies the Start menu shortcut
    // carrying System.AppUserModel.ID, then submits a real Windows toast.
    lib.cli(&["--convert", path(&source), path(&output)], true);
    let wave = fs::read(&output).unwrap();
    assert_eq!(&wave[..4], b"RIFF");
    assert_eq!(&wave[8..12], b"WAVE");
    assert!(wave.len() >= 9600 && wave[44..].iter().any(|&s| s != 0));

    let verified = verify_windows_shortcut(&shortcut).expect("verified Start menu shortcut");
    assert_eq!(
        verified.app_user_model_id.as_deref(),
        Some(WINDOWS_APP_USER_MODEL_ID)
    );
    let expected_exe = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    assert_eq!(
        fs::canonicalize(&verified.target).unwrap(),
        fs::canonicalize(expected_exe).unwrap(),
        "shortcut target must point at the running disc-library binary"
    );

    let history = lib.history();
    assert_eq!(history["total"], 1, "{history}");
    assert_eq!(history["entries"][0]["event"], "success");
    assert_eq!(history["entries"][0]["delivery"], "submitted");
    assert_eq!(history["entries"][0]["sound_requested"], false);
    assert_eq!(history["entries"][0]["name"], "Surface Delivery.flac");

    let setting = windows_toast_setting().expect("query ToastNotifier.Setting");
    assert_ne!(
        setting,
        WindowsNotificationSetting::DisabledByManifest,
        "AUMID must be accepted by Windows notification service"
    );
    let wait_for_history = |needle: &str| {
        for _ in 0..20 {
            let items = windows_toast_history().expect("query ToastNotificationHistory");
            if items.iter().any(|xml| xml.contains(needle)) {
                return items;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        windows_toast_history().expect("query ToastNotificationHistory")
    };
    if setting == WindowsNotificationSetting::Enabled {
        let items = wait_for_history("Surface Delivery.flac");
        assert!(
            items
                .iter()
                .any(|xml| xml.contains("Conversion finished") && xml.contains("Surface Delivery.flac")),
            "expected delivered success toast in Windows notification history: {items:?}"
        );
    }

    // 2. Corrupt the shortcut on disk and trigger a scoped conversion failure with sound=true;
    // the app must repair and re-verify the shortcut before delivering the failure toast.
    fs::write(&shortcut, b"corrupted-shortcut-bytes").unwrap();
    assert!(verify_windows_shortcut(&shortcut).is_err());
    lib.cli(&["--settings-set", "job_notifications.sound=true"], true);
    lib.cli(&["--convert", path(&corrupt), path(&failed)], false);
    assert!(!failed.exists());

    let repaired = verify_windows_shortcut(&shortcut).expect("repaired Start menu shortcut");
    assert_eq!(
        repaired.app_user_model_id.as_deref(),
        Some(WINDOWS_APP_USER_MODEL_ID)
    );
    assert_eq!(
        fs::canonicalize(&repaired.target).unwrap(),
        fs::canonicalize(expected_exe).unwrap()
    );

    let history = lib.history();
    assert_eq!(history["total"], 2, "{history}");
    assert_eq!(history["entries"][0]["event"], "failure");
    assert_eq!(history["entries"][0]["delivery"], "submitted");
    assert_eq!(history["entries"][0]["sound_requested"], true);
    assert_eq!(history["entries"][0]["name"], "Truncated Delivery.flac");

    if setting == WindowsNotificationSetting::Enabled {
        let items = wait_for_history("Truncated Delivery.flac");
        assert!(
            items
                .iter()
                .any(|xml| xml.contains("Conversion failed") && xml.contains("Truncated Delivery.flac")),
            "expected delivered failure toast in Windows notification history: {items:?}"
        );
    }
}
