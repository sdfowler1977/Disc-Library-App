//! End-to-end tests for the unified Studio GUI shell, Dazzle `.dzv3` widget &
//! page declarations, full broadcast/NLE/Disc-Library settings union, and
//! CLI / headless RPC workspace parity.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use disc_library::capture_studio_widgets::{validate_declaration, BindingError};
use disc_library::settings_registry::{
    setting_category, Mode, Origin, SettingValue, SettingsRegistry, MODE_KEY,
};
use disc_library::studio_shell::{
    pro_studio_workspace_declaration, settings_page_declaration, settings_studio_json_declaration,
    studio_header_chrome_declaration, studio_page_declaration, validate_page_declaration,
    validate_shipped_studio_shell, PRO_STUDIO_WORKSPACE_COMMANDS, PRO_STUDIO_WORKSPACE_SOURCE,
    PRO_STUDIO_WORKSPACE_WIDGET, PRO_WORKSPACE_LAYOUTS, SETTINGS_CATEGORIES, SETTINGS_PAGE_ID,
    SETTINGS_PAGE_SOURCE, SETTINGS_STUDIO_JSON_COMMANDS, SETTINGS_STUDIO_JSON_SOURCE,
    SETTINGS_STUDIO_JSON_WIDGET, STUDIO_HEADER_CHROME_COMMANDS, STUDIO_HEADER_CHROME_SOURCE,
    STUDIO_HEADER_CHROME_WIDGET, STUDIO_PAGE_ID, STUDIO_PAGE_SOURCE,
};
use serde_json::Value;

static SCRATCH_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("unified-studio-gui-e2e")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_disc-library"))
}

#[test]
fn shipped_studio_shell_widgets_and_pages_validate_cleanly() {
    validate_shipped_studio_shell().expect("all shipped studio shell declarations must validate");

    let header = studio_header_chrome_declaration().expect("header chrome widget");
    assert_eq!(header["id"], STUDIO_HEADER_CHROME_WIDGET);
    assert_eq!(header["declaration_kind"], "widget");
    assert_eq!(header["consumer_policy_authorizes_web"], false);

    let pro = pro_studio_workspace_declaration().expect("pro studio workspace widget");
    assert_eq!(pro["id"], PRO_STUDIO_WORKSPACE_WIDGET);
    assert_eq!(pro["declaration_kind"], "widget");

    let settings = settings_studio_json_declaration().expect("studio settings widget");
    assert_eq!(settings["id"], SETTINGS_STUDIO_JSON_WIDGET);
    assert_eq!(settings["declaration_kind"], "widget");

    let studio_page = studio_page_declaration().expect("studio page");
    assert_eq!(studio_page["id"], STUDIO_PAGE_ID);
    assert_eq!(studio_page["web_policy"]["authorizes_web"], false);
    for layout in PRO_WORKSPACE_LAYOUTS {
        let layouts = studio_page["layout"]["layouts"].as_array().unwrap();
        assert!(
            layouts.iter().any(|v| v.as_str() == Some(layout)),
            "studio page missing layout {layout}"
        );
    }

    let settings_page = settings_page_declaration().expect("settings page");
    assert_eq!(settings_page["id"], SETTINGS_PAGE_ID);
    assert_eq!(settings_page["title"], "Settings");
    let settings_desc = settings_page["description"].as_str().unwrap();
    assert!(settings_desc.contains("studio.json"));
    assert!(!settings_desc
        .to_ascii_lowercase()
        .contains(concat!("live", " config")));
    for category in SETTINGS_CATEGORIES {
        let cats = settings_page["layout"]["categories"].as_array().unwrap();
        assert!(
            cats.iter().any(|v| v.as_str() == Some(category)),
            "settings page missing category {category}"
        );
    }
}

#[test]
fn studio_shell_declarations_refuse_tampering_and_web_projection() {
    // 1. Tampered digest on each widget must be refused.
    for (source, id, cmds) in [
        (
            STUDIO_HEADER_CHROME_SOURCE,
            STUDIO_HEADER_CHROME_WIDGET,
            &STUDIO_HEADER_CHROME_COMMANDS[..],
        ),
        (
            PRO_STUDIO_WORKSPACE_SOURCE,
            PRO_STUDIO_WORKSPACE_WIDGET,
            &PRO_STUDIO_WORKSPACE_COMMANDS[..],
        ),
        (
            SETTINGS_STUDIO_JSON_SOURCE,
            SETTINGS_STUDIO_JSON_WIDGET,
            &SETTINGS_STUDIO_JSON_COMMANDS[..],
        ),
    ] {
        let mut doc: Value = serde_json::from_str(source).unwrap();
        doc["description"] = Value::String("Tampered summary".into());
        let err = validate_declaration(&doc.to_string(), id, cmds).unwrap_err();
        assert!(
            matches!(err, BindingError::Digest { .. }),
            "expected digest refusal for {id}, got {err:?}"
        );
    }

    // 2. Tampered digest and web authorization on pages must be refused.
    for (source, page_id) in [
        (STUDIO_PAGE_SOURCE, STUDIO_PAGE_ID),
        (SETTINGS_PAGE_SOURCE, SETTINGS_PAGE_ID),
    ] {
        let mut doc: Value = serde_json::from_str(source).unwrap();
        doc["title"] = Value::String("Tampered Title".into());
        let err = validate_page_declaration(&doc.to_string(), page_id).unwrap_err();
        assert!(
            matches!(err, BindingError::Digest { .. }),
            "expected digest refusal for {page_id}, got {err:?}"
        );

        let mut web_doc: Value = serde_json::from_str(source).unwrap();
        web_doc["web_policy"]["authorizes_web"] = Value::Bool(true);
        let recomputed =
            disc_library::capture_studio_widgets::canonical_digest(&web_doc.to_string());
        web_doc["content_digest"] = Value::String(recomputed);
        let err = validate_page_declaration(&web_doc.to_string(), page_id).unwrap_err();
        assert!(
            matches!(err, BindingError::Field { ref field, .. } if field == "web_policy.authorizes_web"),
            "expected web_policy refusal for {page_id}, got {err:?}"
        );
    }
}

#[test]
fn settings_registry_covers_full_broadcast_nle_and_disc_library_union() {
    let mut reg = SettingsRegistry::new();

    // Basic Mode default: streamlined, standard MP4 default, studio mode off.
    assert_eq!(reg.mode(), Mode::Standard);
    assert_eq!(reg.get_text("output.container").unwrap(), "mp4");
    assert!(!reg.get_bool("studio.studio_mode").unwrap());
    assert_eq!(reg.get_int("video.fps_num").unwrap(), 30);
    assert_eq!(reg.get_int("audio.bit_depth").unwrap(), 16);

    // Every registered key has a valid category and passes audit with zero findings.
    assert!(
        reg.descriptors().len() >= 200,
        "expected comprehensive settings union, found {}",
        reg.descriptors().len()
    );
    assert!(reg.audit().is_empty(), "audit findings: {:?}", reg.audit());
    for desc in reg.descriptors() {
        let cat = setting_category(&desc.key);
        assert!(
            matches!(
                cat,
                "broadcast_output"
                    | "audio_video"
                    | "nle_color"
                    | "disc_tape_compute"
                    | "studio_json"
            ),
            "unexpected category {cat:?} for {}",
            desc.key
        );
    }

    // Switching to Professional Mode engages Hybrid MP4 default, studio mode,
    // 60 fps, 24-bit audio, and broadcast multi-pane layout.
    reg.set_mode(Mode::Professional);
    assert_eq!(reg.get_text(MODE_KEY).unwrap(), "professional");
    assert_eq!(reg.get_text("output.container").unwrap(), "hybrid_mp4");
    assert!(reg.get_bool("studio.studio_mode").unwrap());
    assert_eq!(reg.get_int("video.fps_num").unwrap(), 60);
    assert_eq!(reg.get_int("audio.bit_depth").unwrap(), 24);
    assert_eq!(reg.get_text("pro.layout").unwrap(), "broadcast");

    // Verify full broadcast / streaming / recording / audio / video / hotkeys keys.
    let broadcast_keys = [
        "stream.service",
        "stream.protocol",
        "stream.server",
        "output.container",
        "output.video_encoder",
        "output.rate_control",
        "output.keyframe_interval_sec",
        "output.bframes",
        "output.record_audio_tracks",
        "output.replay_buffer_enabled",
        "output.virtual_camera_enabled",
        "studio.studio_mode",
        "video.transition_kind",
        "video.transition_duration_ms",
        "audio.sample_rate_hz",
        "audio.channels",
        "audio.bit_depth",
        "audio.sync_offset_ms",
        "audio.monitoring_device",
        "video.canvas_width",
        "video.canvas_height",
        "video.output_width",
        "video.output_height",
        "video.fps_num",
        "video.color_format",
        "video.color_space",
        "video.color_range",
        "hotkeys.start_record",
        "hotkeys.save_replay",
        "hotkeys.studio_transition",
    ];
    for key in broadcast_keys {
        assert!(
            reg.descriptor(key).is_some(),
            "missing broadcast setting {key}"
        );
    }

    // Verify full NLE / editorial interchange / color / proxy / audio / delivery keys.
    let nle_keys = [
        "nle.frame_timing",
        "nle.timecode_start",
        "nle.timecode_drop_frame",
        "nle.field_order",
        "nle.pixel_aspect_ratio",
        "nle.color_primaries",
        "nle.transfer_function",
        "nle.matrix_coefficients",
        "nle.write_nclx_colr_atom",
        "nle.proxy_enabled",
        "nle.proxy_codec",
        "nle.proxy_timecode_overlay",
        "nle.gop_aligned_render",
        "nle.interchange_format",
        "nle.audio_track_layout",
        "nle.audio_codec",
        "nle.chapter_markers",
        "nle.delivery_preset",
    ];
    for key in nle_keys {
        assert!(reg.descriptor(key).is_some(), "missing NLE setting {key}");
    }

    // Verify full Disc Library native optical / VHS / TBC / restoration / compute keys.
    let disc_library_keys = [
        "disc.optical_read_retries",
        "disc.multi_language_audio",
        "disc.keep_subtitles",
        "disc.preferred_languages",
        "vhs.tbc_enabled",
        "vhs.tbc_line_lock",
        "vhs.deinterlace_mode",
        "vhs.chroma_shift_x",
        "vhs.restore_preset",
        "compute.parallel_encodes",
        "compute.memory_budget_mb",
        "pro.layout",
    ];
    for key in disc_library_keys {
        assert!(
            reg.descriptor(key).is_some(),
            "missing Disc Library native setting {key}"
        );
    }

    // User overrides across all three domains round-trip through JSON and clear cleanly.
    reg.set_user("output.container", SettingValue::Text("mov".into()))
        .unwrap();
    reg.set_user(
        "nle.interchange_format",
        SettingValue::Text("fcpxml".into()),
    )
    .unwrap();
    reg.set_user("vhs.chroma_shift_x", SettingValue::Int(-3))
        .unwrap();
    reg.set_user("disc.optical_read_retries", SettingValue::Int(12))
        .unwrap();
    assert_eq!(reg.override_count(), 4);
    assert_eq!(
        reg.get_with_origin("vhs.chroma_shift_x").unwrap(),
        (SettingValue::Int(-3), Origin::UserOverride)
    );

    let saved = reg.to_json();
    let mut loaded = SettingsRegistry::from_json(&saved.to_string()).unwrap();
    assert_eq!(loaded.mode(), Mode::Professional);
    assert_eq!(loaded.get_text("output.container").unwrap(), "mov");
    assert_eq!(loaded.get_text("nle.interchange_format").unwrap(), "fcpxml");
    assert_eq!(loaded.get_int("vhs.chroma_shift_x").unwrap(), -3);
    assert_eq!(loaded.get_int("disc.optical_read_retries").unwrap(), 12);

    loaded.clear_user_override("output.container");
    assert_eq!(loaded.get_text("output.container").unwrap(), "hybrid_mp4");
    loaded.reset_user_overrides();
    assert_eq!(loaded.override_count(), 0);
}

#[test]
fn cli_settings_round_trip_and_studio_status_workspace_parity() {
    let bin = bin_path();
    assert!(
        bin.is_file(),
        "disc-library binary not built at {}",
        bin.display()
    );
    let temp = TempDir::new("cli-parity");

    let run_cli = |args: &[&str]| -> Value {
        let out = Command::new(&bin)
            .args(args)
            .env("DISC_LIBRARY_DATA", &temp.path)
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
                "CLI {args:?} returned invalid JSON ({e}): {}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
    };

    // 1. Describe settings includes all broadcast, NLE, and Disc Library keys.
    let described = run_cli(&["--settings-describe"]);
    let items = described
        .as_array()
        .expect("settings-describe returns JSON array");
    let keys: Vec<&str> = items
        .iter()
        .filter_map(|item| item["key"].as_str())
        .collect();
    for expected in [
        "output.container",
        "studio.studio_mode",
        "nle.frame_timing",
        "nle.interchange_format",
        "vhs.tbc_line_lock",
        "disc.optical_read_retries",
        "pro.layout",
    ] {
        assert!(
            keys.contains(&expected),
            "--settings-describe missing {expected}"
        );
    }

    // 2. Switch to Professional Mode via CLI and edit broadcast + NLE + tape keys.
    let mode_arg = format!("{MODE_KEY}=professional");
    let _ = run_cli(&["--settings-set", &mode_arg]);
    let _ = run_cli(&["--settings-set", "nle.interchange_format=fcpxml"]);
    let _ = run_cli(&["--settings-set", "vhs.tbc_line_lock=aggressive"]);
    let _ = run_cli(&["--settings-set", "pro.layout=edit_color"]);

    // 3. Read back from fresh CLI process to verify atomic studio.json persistence.
    let container = run_cli(&["--settings-get", "output.container"]);
    assert_eq!(container["value"], "hybrid_mp4");
    let interchange = run_cli(&["--settings-get", "nle.interchange_format"]);
    assert_eq!(interchange["value"], "fcpxml");
    let tbc = run_cli(&["--settings-get", "vhs.tbc_line_lock"]);
    assert_eq!(tbc["value"], "aggressive");
    let layout = run_cli(&["--settings-get", "pro.layout"]);
    assert_eq!(layout["value"], "edit_color");

    // 4. Start headless --serve on the SAME studio.json and verify RPC parity on
    // studio_status["workspace"] and get_configuration.
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(temp.path.join("settings"), settings).expect("seed mcp settings");
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut child = Command::new(&bin)
        .args(["--serve", &port.to_string()])
        .env("DISC_LIBRARY_DATA", &temp.path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn --serve");

    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut line)
        .expect("server address line");
    assert!(
        line.trim().starts_with("http://127.0.0.1:"),
        "unexpected serve address: {line:?}"
    );
    let key = fs::read_to_string(temp.path.join("server.key"))
        .expect("bearer key")
        .trim()
        .to_string();

    let rpc = |method: &str, params: Value| -> Value {
        let body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect serve");
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        let req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(req.as_bytes()).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("http header separator");
        let parsed: Value = serde_json::from_slice(&raw[split + 4..]).unwrap();
        let text = parsed["result"]["content"][0]["text"]
            .as_str()
            .expect("tool content text");
        serde_json::from_str(text).expect("tool json payload")
    };

    let status = rpc(
        "tools/call",
        serde_json::json!({ "name": "studio_status", "arguments": {} }),
    );
    assert_eq!(status["workspace"]["mode"], "professional");
    assert_eq!(status["workspace"]["layout"], "edit_color");
    assert_eq!(status["workspace"]["container"], "hybrid_mp4");
    assert_eq!(status["workspace"]["studio_mode"], true);
    assert_eq!(status["workspace"]["nle_frame_timing"], "cfr");
    assert!(
        status["workspace"]["registered_settings"]
            .as_u64()
            .unwrap_or(0)
            >= 200
    );

    let cfg = rpc(
        "tools/call",
        serde_json::json!({ "name": "get_configuration", "arguments": {} }),
    );
    assert_eq!(cfg["capture_mode"], "professional");
    assert_eq!(cfg["workspace_layout"], "edit_color");

    let _ = child.kill();
    let _ = child.wait();
}
