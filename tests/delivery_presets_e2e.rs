//! End-to-end coverage for the delivery presets and compatibility
//! estimator: the command line, the runtime catalog extension, the override
//! tokens, the estimate and the compatibility report, the saved settings and
//! environment defaults, and the served RPC tools.
//!
//! Every test here drives the compiled `disc-library` binary in an isolated
//! temporary data directory, exactly as a user or an external agent would.
//! Nothing is mocked: the runtime catalog extension persists through
//! `studio.json`, the settings registry injects saved values as defaults
//! into requests that omit them, the environment is honoured ahead of saved
//! values, and the served daemon and the command line load one and the same
//! catalog.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("delivery-presets-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The format marker every delivery preset document carries.
const FORMAT: &str = "disc-delivery-presets";

/// The published catalog: seven presets across the six delivery categories
/// - Archival, Broadcast, Web, Mobile, Optical (one preset per disc format)
/// and Editing Intermediate - in catalog order.
const PUBLISHED_IDS: [&str; 7] = [
    "archival-master",
    "broadcast-mastering",
    "web-streaming",
    "mobile-playback",
    "optical-dvd",
    "optical-bluray",
    "editing-intermediate",
];

fn command(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    for name in [
        "DISC_LIBRARY_DELIVERY_PRESETS_CATALOG",
        "DISC_LIBRARY_DELIVERY_PRESETS_OVERRIDES",
    ] {
        command.env_remove(name);
    }
    for (name, value) in envs {
        command.env(name, value);
    }
    command
}

fn run_cli(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Output {
    command(data, args, envs)
        .output()
        .expect("the product binary runs")
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Value {
    let output = run_cli(data, args, envs);
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> String {
    let output = run_cli(data, args, envs);
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// Save one setting through the command line and answer the row it returned.
fn settings_set(data: &Path, pair: &str) -> Value {
    cli_ok(data, &["--settings-set", pair], &[])
}

/// The one published preset the catalog carries under `id`.
fn preset<'a>(catalog: &'a Value, id: &str) -> &'a Value {
    catalog["presets"]
        .as_array()
        .expect("the catalog carries presets")
        .iter()
        .find(|entry| entry["id"] == id)
        .unwrap_or_else(|| panic!("the catalog carries no preset {id:?}"))
}

/// The queue settings the server needs before it will serve: line ten is
/// the MCP switch, and the server refuses to start while it is off.
fn seed_settings(data: &Path) {
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let port = free_port();
        let mut child = command(data, &["--serve", &port.to_string()], &[])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("harness-v2.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("the request head is sent");
        stream.write_all(payload.as_bytes()).expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body = &raw[split + 4..];
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body).unwrap_or_else(|e| {
                panic!("the response parses: {e}: {}", String::from_utf8_lossy(body))
            })
        };
        (status, value)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .get("result")
            .unwrap_or_else(|| panic!("the {method} request returns a result: {value}"))
            .clone()
    }

    fn handshake(&self) -> Value {
        self.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "clientInfo": { "name": "delivery-presets-e2e", "version": "1.0" },
                "capabilities": {},
            }),
        );
        let (status, _) = self.post(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        }));
        assert_eq!(status, 202, "the initialized notification is accepted");
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        assert_eq!(
            result["isError"],
            json!(false),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        assert_eq!(result["isError"], json!(true), "the {name} call fails");
        result["content"][0]["text"].as_str().unwrap_or("").to_string()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Pin one published preset's whole shape: the identifier, the name, the
/// target, the container, and every picture and soundtrack field.
fn assert_preset(
    entry: &Value,
    id: &str,
    label: &str,
    target: &str,
    container: &str,
    width: u64,
    height: u64,
    frame_rate: &str,
    codec: &str,
    bitrate: u64,
    gop_seconds: f64,
    audio_codec: &str,
    channels: u64,
    sample_rate: u64,
    audio_bitrate: u64,
) {
    assert_eq!(entry["id"], json!(id));
    assert_eq!(entry["label"], json!(label));
    assert_eq!(entry["target"], json!(target));
    assert_eq!(entry["container"], json!(container));
    assert_eq!(entry["video"]["width"], json!(width));
    assert_eq!(entry["video"]["height"], json!(height));
    assert_eq!(entry["video"]["frame_rate"], json!(frame_rate));
    assert_eq!(entry["video"]["codec"], json!(codec));
    assert_eq!(entry["video"]["bitrate_bps"], json!(bitrate));
    assert_eq!(entry["video"]["gop_seconds"], json!(gop_seconds));
    assert_eq!(entry["audio"]["codec"], json!(audio_codec));
    assert_eq!(entry["audio"]["channels"], json!(channels));
    assert_eq!(entry["audio"]["sample_rate_hz"], json!(sample_rate));
    assert_eq!(entry["audio"]["bitrate_bps"], json!(audio_bitrate));
}

/// The published catalog lists all seven presets across the six delivery
/// categories, with every picture, soundtrack and target field the product
/// carries.
#[test]
fn cli_lists_the_seven_published_presets_across_the_six_delivery_categories() {
    let scratch = Scratch::new("list");
    let data = scratch.data();

    let out = cli_ok(&data, &["--delivery-presets", "list"], &[]);
    assert_eq!(out["format"], json!(FORMAT));
    assert_eq!(out["count"], json!(7));
    assert_eq!(out["ids"], json!(PUBLISHED_IDS));

    // The six delivery categories: Archival Master, Broadcast Mastering,
    // Web Streaming, Mobile Playback, Optical Disc (one preset per disc
    // format) and Editing Intermediate.
    let presets = out["presets"].as_array().expect("the presets");
    assert_eq!(presets.len(), 7);
    assert_preset(
        preset(&out, "archival-master"),
        "archival-master",
        "Archival Master",
        "file",
        "mov",
        3_840,
        2_160,
        "24/1",
        "hevc",
        160_000_000,
        10.0,
        "pcm",
        6,
        48_000,
        6_912_000,
    );
    assert_preset(
        preset(&out, "broadcast-mastering"),
        "broadcast-mastering",
        "Broadcast Mastering",
        "file",
        "mxf",
        1_920,
        1_080,
        "25/1",
        "mpeg2",
        50_000_000,
        1.0,
        "pcm",
        2,
        48_000,
        2_304_000,
    );
    assert_preset(
        preset(&out, "web-streaming"),
        "web-streaming",
        "Web Streaming",
        "file",
        "mp4",
        1_920,
        1_080,
        "30/1",
        "h264",
        8_000_000,
        2.0,
        "aac",
        2,
        48_000,
        192_000,
    );
    assert_preset(
        preset(&out, "mobile-playback"),
        "mobile-playback",
        "Mobile Playback",
        "file",
        "mp4",
        1_280,
        720,
        "30/1",
        "h264",
        2_500_000,
        1.0,
        "aac",
        2,
        48_000,
        128_000,
    );
    assert_preset(
        preset(&out, "optical-dvd"),
        "optical-dvd",
        "Optical Disc DVD",
        "dvd",
        "vob",
        720,
        480,
        "30000/1001",
        "mpeg2",
        6_000_000,
        0.5,
        "ac3",
        6,
        48_000,
        448_000,
    );
    assert_preset(
        preset(&out, "optical-bluray"),
        "optical-bluray",
        "Optical Disc Blu-ray",
        "bluray",
        "m2ts",
        1_920,
        1_080,
        "24000/1001",
        "h264",
        30_000_000,
        1.0,
        "pcm",
        6,
        48_000,
        5_760_000,
    );
    assert_preset(
        preset(&out, "editing-intermediate"),
        "editing-intermediate",
        "Editing Intermediate",
        "file",
        "mov",
        1_920,
        1_080,
        "25/1",
        "hevc",
        100_000_000,
        0.04,
        "pcm",
        2,
        48_000,
        2_304_000,
    );

    // The three targets the product publishes, and the two optical presets
    // are exactly the ones made for a disc.
    let mut targets: Vec<&str> = presets
        .iter()
        .map(|entry| entry["target"].as_str().expect("the target"))
        .collect();
    targets.sort_unstable();
    targets.dedup();
    assert_eq!(targets, vec!["bluray", "dvd", "file"]);
    let on_disc: Vec<&str> = presets
        .iter()
        .filter(|entry| entry["target"] != "file")
        .filter_map(|entry| entry["id"].as_str())
        .collect();
    assert_eq!(on_disc, vec!["optical-dvd", "optical-bluray"]);

    // The bare action forms and the single-JSON form answer the same
    // catalog.
    let bare = cli_ok(&data, &["--delivery-presets", "catalog"], &[]);
    assert_eq!(bare, out);
    let single = cli_ok(&data, &["--delivery-presets", r#"{"action":"list"}"#], &[]);
    assert_eq!(single, out);
}

/// An add and a replace extend and update the catalog at runtime, and the
/// extension persists through studio.json into every later process.
#[test]
fn cli_extends_the_catalog_at_runtime_and_persists_the_extension() {
    let scratch = Scratch::new("extend");
    let data = scratch.data();

    // An add carries no ceiling: 250 megabits, eight channels and 96
    // kilohertz enter the catalog exactly as asked.
    let indie = json!({
        "id": "indie-master",
        "label": "Indie Master",
        "target": "file",
        "container": "mkv",
        "video": {
            "width": 3_840,
            "height": 2_160,
            "frame_rate": "24/1",
            "codec": "prores",
            "bitrate_bps": 250_000_000,
            "gop_seconds": 5.0,
        },
        "audio": {
            "codec": "pcm",
            "channels": 8,
            "sample_rate_hz": 96_000,
            "bitrate_bps": 9_216_000,
        },
    });
    let added = cli_ok(
        &data,
        &["--delivery-presets", "add", &json!({"preset": indie}).to_string()],
        &[],
    );
    assert_eq!(added["format"], json!(FORMAT));
    assert_eq!(added["action"], json!("add"));
    assert_eq!(added["count"], json!(8));
    assert_eq!(added["preset"]["id"], json!("indie-master"));
    let catalog: Value =
        serde_json::from_str(added["catalog"].as_str().expect("the catalog"))
            .expect("the catalog parses");
    assert_eq!(catalog["format"], json!(FORMAT));
    assert_eq!(catalog["presets"].as_array().expect("the presets").len(), 8);
    assert_eq!(
        preset(&catalog, "indie-master")["video"]["bitrate_bps"],
        json!(250_000_000)
    );

    // The extension survives the request: studio.json carries the catalog
    // the add produced.
    let document: Value =
        serde_json::from_str(&fs::read_to_string(data.join("studio.json")).expect("studio.json"))
            .expect("the studio document");
    let saved = document["overrides"]["delivery_presets.catalog"]
        .as_str()
        .expect("the saved catalog");
    let reparsed: Value = serde_json::from_str(saved).expect("the saved catalog parses");
    assert_eq!(reparsed["presets"].as_array().expect("the presets").len(), 8);

    // Every later process loads the extended catalog.
    let out = cli_ok(&data, &["--delivery-presets", "list"], &[]);
    assert_eq!(out["count"], json!(8));
    assert!(
        out["ids"]
            .as_array()
            .expect("the ids")
            .iter()
            .any(|id| id == "indie-master"),
        "the extended catalog lists the added preset: {out}"
    );

    // An add refuses an identifier the catalog already carries...
    let again = cli_fails(
        &data,
        &["--delivery-presets", "add", &json!({"preset": indie}).to_string()],
        &[],
    );
    assert!(again.contains("already carries"), "{again}");

    // ...and a replace refuses one it does not.
    let missing = json!({
        "id": "no-such-preset",
        "label": "No Such Preset",
        "target": "file",
        "container": "mkv",
        "video": {
            "width": 1_920,
            "height": 1_080,
            "frame_rate": "25/1",
            "codec": "h264",
            "bitrate_bps": 8_000_000,
            "gop_seconds": 2.0,
        },
        "audio": {
            "codec": "aac",
            "channels": 2,
            "sample_rate_hz": 48_000,
            "bitrate_bps": 192_000,
        },
    });
    let refused = cli_fails(
        &data,
        &["--delivery-presets", "replace", &json!({"preset": missing}).to_string()],
        &[],
    );
    assert!(refused.contains("carries no preset"), "{refused}");

    // A replace updates the preset in place and persists the update.
    let replaced = json!({
        "id": "web-streaming",
        "label": "Web Streaming",
        "target": "file",
        "container": "mp4",
        "video": {
            "width": 1_920,
            "height": 1_080,
            "frame_rate": "30/1",
            "codec": "h264",
            "bitrate_bps": 12_000_000,
            "gop_seconds": 2.0,
        },
        "audio": {
            "codec": "aac",
            "channels": 2,
            "sample_rate_hz": 48_000,
            "bitrate_bps": 192_000,
        },
    });
    let updated = cli_ok(
        &data,
        &["--delivery-presets", "replace", &json!({"preset": replaced}).to_string()],
        &[],
    );
    assert_eq!(updated["action"], json!("replace"));
    assert_eq!(updated["count"], json!(8));
    let out = cli_ok(&data, &["--delivery-presets", "list"], &[]);
    assert_eq!(
        preset(&out, "web-streaming")["video"]["bitrate_bps"],
        json!(12_000_000)
    );

    // A request that carries no preset, and a request that carries an
    // unknown field, are both refused.
    let no_preset = cli_fails(&data, &["--delivery-presets", r#"{"action":"add"}"#], &[]);
    assert!(no_preset.contains("An add carries the preset"), "{no_preset}");
    let unknown = cli_fails(&data, &["--delivery-presets", r#"{"action":"list","bogus":1}"#], &[]);
    assert!(unknown.contains("Unknown delivery_presets field"), "{unknown}");
    let unknown_action = cli_fails(&data, &["--delivery-presets", r#"{"action":"deliver"}"#], &[]);
    assert!(
        unknown_action.contains("Unknown delivery preset action"),
        "{unknown_action}"
    );
}

/// Override tokens reshape every field they name, and no token is ever
/// clamped: a value above a disc's published limits enters the catalog
/// exactly as asked.
#[test]
fn cli_override_tokens_reshape_the_catalog_without_any_cap() {
    let scratch = Scratch::new("overrides");
    let data = scratch.data();

    // 99.8 megabits, an 8K picture, 120 frames and eight channels enter the
    // DVD preset exactly; the web and archival overrides ride along.
    let reshaped = cli_ok(
        &data,
        &[
            "--delivery-presets",
            r#"{"action":"list","overrides":[
                "optical-dvd.video.bitrate_bps=99800000",
                "optical-dvd.video.width=7680",
                "optical-dvd.video.height=4320",
                "optical-dvd.video.frame_rate=120/1",
                "optical-dvd.audio.channels=8",
                "web-streaming.video.bitrate_bps=500000000",
                "archival-master.video.gop_seconds=0.5"
            ]}"#,
        ],
        &[],
    );
    let dvd = preset(&reshaped, "optical-dvd");
    assert_eq!(dvd["video"]["bitrate_bps"], json!(99_800_000));
    assert_eq!(dvd["video"]["width"], json!(7_680));
    assert_eq!(dvd["video"]["height"], json!(4_320));
    assert_eq!(dvd["video"]["frame_rate"], json!("120/1"));
    assert_eq!(dvd["audio"]["channels"], json!(8));
    assert_eq!(
        preset(&reshaped, "web-streaming")["video"]["bitrate_bps"],
        json!(500_000_000)
    );
    assert_eq!(preset(&reshaped, "archival-master")["video"]["gop_seconds"], json!(0.5));
    // The presets the tokens do not name stay exactly as published.
    assert_eq!(
        preset(&reshaped, "mobile-playback")["video"]["bitrate_bps"],
        json!(2_500_000)
    );

    // Overrides reshape the working catalog only: the next request carries
    // the published values again.
    let plain = cli_ok(&data, &["--delivery-presets", "list"], &[]);
    assert_eq!(preset(&plain, "optical-dvd")["video"]["bitrate_bps"], json!(6_000_000));
    assert_eq!(preset(&plain, "web-streaming")["video"]["bitrate_bps"], json!(8_000_000));

    // The token list also rides as a JSON text.
    let textual = cli_ok(
        &data,
        &[
            "--delivery-presets",
            r#"{"action":"list","overrides":"[\"optical-dvd.video.bitrate_bps=44400000\"]"}"#,
        ],
        &[],
    );
    assert_eq!(
        preset(&textual, "optical-dvd")["video"]["bitrate_bps"],
        json!(44_400_000)
    );

    // A token the catalog cannot carry, a malformed token, a malformed rate
    // and an unknown field are all refused with their reason.
    let unknown_preset = cli_fails(
        &data,
        &[
            "--delivery-presets",
            r#"{"action":"list","overrides":["no-such-preset.video.width=100"]}"#,
        ],
        &[],
    );
    assert!(
        unknown_preset.contains("The override names the preset"),
        "{unknown_preset}"
    );
    let malformed = cli_fails(
        &data,
        &[
            "--delivery-presets",
            r#"{"action":"list","overrides":["optical-dvd.video.width"]}"#,
        ],
        &[],
    );
    assert!(malformed.contains("names no value"), "{malformed}");
    assert!(
        malformed.contains("<preset>.<field>=<value>"),
        "{malformed}"
    );
    let bad_rate = cli_fails(
        &data,
        &[
            "--delivery-presets",
            r#"{"action":"list","overrides":["optical-dvd.video.frame_rate=abc"]}"#,
        ],
        &[],
    );
    assert!(bad_rate.contains("is not a rate"), "{bad_rate}");
    let unknown_field = cli_fails(
        &data,
        &[
            "--delivery-presets",
            r#"{"action":"list","overrides":["optical-dvd.video.bogus=1"]}"#,
        ],
        &[],
    );
    assert!(
        unknown_field.contains("The override names the field"),
        "{unknown_field}"
    );
}

/// A plan predicts the exact bytes, the picture group and the soundtrack of
/// a delivery over a program length, and reports every compatibility check
/// against the target's published limits - including values above them.
#[test]
fn cli_plans_estimate_size_picture_group_soundtrack_and_compatibility() {
    let scratch = Scratch::new("plan");
    let data = scratch.data();

    // A two-hour Blu-ray: the estimate is exact arithmetic over the
    // published rates, and every published limit is carried.
    let plan = cli_ok(
        &data,
        &[
            "--delivery-presets",
            "plan",
            r#"{"preset":"optical-bluray","duration_seconds":7200}"#,
        ],
        &[],
    );
    assert_eq!(plan["format"], json!(FORMAT));
    assert_eq!(plan["action"], json!("plan"));
    assert_eq!(plan["preset"]["id"], json!("optical-bluray"));
    assert_eq!(plan["estimate"]["video_bytes"], json!(27_000_000_000u64));
    assert_eq!(plan["estimate"]["audio_bytes"], json!(5_184_000_000u64));
    assert_eq!(plan["estimate"]["total_bytes"], json!(32_184_000_000u64));
    assert_eq!(plan["estimate"]["gop_frames"], json!(24));
    assert_eq!(plan["estimate"]["duration_seconds"], json!(7200.0));
    // The soundtrack the plan estimates: six channels of 24-bit 48 kHz PCM.
    assert_eq!(plan["preset"]["audio"]["channels"], json!(6));
    assert_eq!(plan["preset"]["audio"]["sample_rate_hz"], json!(48_000));
    assert_eq!(plan["preset"]["audio"]["bitrate_bps"], json!(5_760_000));
    let report = &plan["compatibility"];
    assert_eq!(report["preset"], json!("optical-bluray"));
    assert_eq!(report["compatible"], json!(true));
    let checks = report["checks"].as_array().expect("the checks");
    assert_eq!(checks.len(), 9);
    for check in checks {
        assert_eq!(check["compatible"], json!(true), "{check}");
    }
    // The Blu-ray publishes no picture group limit, and the report says so
    // rather than omitting the field.
    assert!(
        checks.iter().any(|check| check["field"] == "picture group"
            && check["detail"]
                .as_str()
                .is_some_and(|text| text.contains("publishes no picture group limit"))),
        "the report carries the absent picture group limit: {checks:?}"
    );
    // The disc capacity check measures the estimate against the largest
    // stock the format publishes.
    assert!(
        checks.iter().any(|check| check["field"] == "disc capacity"
            && check["detail"]
                .as_str()
                .is_some_and(|text| text.contains("32184000000")
                    && text.contains("50000000000"))),
        "the capacity check carries the measured bytes and the stock: {checks:?}"
    );

    // A file target publishes no limit at all: every check reports the
    // absence, and the estimate is exact the same way.
    let mobile = cli_ok(
        &data,
        &[
            "--delivery-presets",
            "plan",
            r#"{"preset":"mobile-playback","duration_seconds":600}"#,
        ],
        &[],
    );
    assert_eq!(mobile["estimate"]["video_bytes"], json!(187_500_000u64));
    assert_eq!(mobile["estimate"]["audio_bytes"], json!(9_600_000u64));
    assert_eq!(mobile["estimate"]["total_bytes"], json!(197_100_000u64));
    assert_eq!(mobile["estimate"]["gop_frames"], json!(30));
    assert_eq!(mobile["compatibility"]["compatible"], json!(true));
    let file_checks = mobile["compatibility"]["checks"]
        .as_array()
        .expect("the checks");
    assert_eq!(file_checks.len(), 9);
    for check in file_checks {
        assert_eq!(check["compatible"], json!(true), "{check}");
        let field = check["field"].as_str().expect("the field");
        let detail = check["detail"].as_str().expect("the detail");
        if field == "disc capacity" {
            assert_eq!(
                detail,
                "a file target carries a program of any length",
                "{check}"
            );
        } else {
            assert!(
                detail.contains("publishes no"),
                "the file target report says the limit is absent: {check}"
            );
        }
    }

    // An uncapped delivery above the disc's published limits: the values
    // are carried in the catalog and reported by the estimator, never
    // clamped or blocked.
    let uncapped_request = json!({
        "preset": "optical-dvd",
        "duration_seconds": 5400,
        "overrides": [
            "optical-dvd.video.bitrate_bps=40000000",
            "optical-dvd.video.width=1920",
            "optical-dvd.video.height=1080",
            "optical-dvd.video.frame_rate=60/1"
        ]
    })
    .to_string();
    let uncapped = cli_ok(
        &data,
        &["--delivery-presets", "plan", &uncapped_request],
        &[],
    );
    assert_eq!(uncapped["preset"]["video"]["bitrate_bps"], json!(40_000_000));
    assert_eq!(uncapped["preset"]["video"]["width"], json!(1_920));
    assert_eq!(uncapped["preset"]["video"]["height"], json!(1_080));
    assert_eq!(uncapped["preset"]["video"]["frame_rate"], json!("60/1"));
    assert_eq!(uncapped["estimate"]["video_bytes"], json!(27_000_000_000u64));
    assert_eq!(uncapped["estimate"]["audio_bytes"], json!(302_400_000u64));
    assert_eq!(uncapped["estimate"]["total_bytes"], json!(27_302_400_000u64));
    assert_eq!(uncapped["estimate"]["gop_frames"], json!(30));
    let report = &uncapped["compatibility"];
    assert_eq!(report["compatible"], json!(false));
    let checks = report["checks"].as_array().expect("the checks");
    let failed: Vec<&str> = checks
        .iter()
        .filter(|check| check["compatible"] == json!(false))
        .filter_map(|check| check["field"].as_str())
        .collect();
    assert_eq!(
        failed,
        vec![
            "video bitrate",
            "combined bitrate",
            "picture width",
            "picture height",
            "frame rate",
            "picture group",
            "disc capacity",
        ]
    );
    let passed: Vec<&str> = checks
        .iter()
        .filter(|check| check["compatible"] == json!(true))
        .filter_map(|check| check["field"].as_str())
        .collect();
    assert_eq!(passed, vec!["audio channels", "audio bitrate"]);
    // The failed checks carry the measured value against the published one.
    assert!(
        checks.iter().any(|check| check["field"] == "video bitrate"
            && check["detail"].as_str().is_some_and(|text| {
                text.contains("40000000 bits per second exceeds the 9800000 bits per second")
            })),
        "the rate check carries both numbers: {checks:?}"
    );

    // A plan without a program length, without a preset, for a preset the
    // catalog does not carry, or over a zero length is refused.
    let no_length = cli_fails(
        &data,
        &["--delivery-presets", "plan", r#"{"preset":"web-streaming"}"#],
        &[],
    );
    assert!(no_length.contains("A plan names the program length"), "{no_length}");
    let no_preset = cli_fails(
        &data,
        &["--delivery-presets", "plan", r#"{"duration_seconds":60}"#],
        &[],
    );
    assert!(no_preset.contains("A plan names the preset"), "{no_preset}");
    let unknown = cli_fails(
        &data,
        &[
            "--delivery-presets",
            "plan",
            r#"{"preset":"no-such","duration_seconds":60}"#,
        ],
        &[],
    );
    assert!(unknown.contains("The catalog carries no preset"), "{unknown}");
    let zero = cli_fails(
        &data,
        &[
            "--delivery-presets",
            "plan",
            r#"{"preset":"web-streaming","duration_seconds":0}"#,
        ],
        &[],
    );
    assert!(zero.contains("Unsupported program length"), "{zero}");
}

/// The settings registry injects saved override tokens and a saved program
/// length as defaults into requests that omit them; an explicit request
/// value outranks the saved one, and the environment outranks the saved one
/// but not the request.
#[test]
fn settings_registry_injects_saved_defaults_into_omitted_fields() {
    let scratch = Scratch::new("settings");
    let data = scratch.data();

    // A saved override token applies to every request that omits it.
    let tokens = "[\"web-streaming.video.bitrate_bps=500000000\"]";
    let row = settings_set(&data, &format!("delivery_presets.overrides={tokens}"));
    assert_eq!(row["key"], json!("delivery_presets.overrides"));
    assert_eq!(row["type"], json!("text"));
    assert_eq!(row["unit"], json!("none"));
    assert_eq!(row["value"], json!(tokens));

    let out = cli_ok(&data, &["--delivery-presets", "list"], &[]);
    assert_eq!(
        preset(&out, "web-streaming")["video"]["bitrate_bps"],
        json!(500_000_000)
    );

    // An explicit request override wins over the saved default.
    let explicit = cli_ok(
        &data,
        &[
            "--delivery-presets",
            r#"{"action":"list","overrides":["web-streaming.video.bitrate_bps=1000000"]}"#,
        ],
        &[],
    );
    assert_eq!(
        preset(&explicit, "web-streaming")["video"]["bitrate_bps"],
        json!(1_000_000)
    );

    // The environment is consulted ahead of the saved value...
    let environ = cli_ok(
        &data,
        &["--delivery-presets", "list"],
        &[(
            "DISC_LIBRARY_DELIVERY_PRESETS_OVERRIDES",
            "[\"web-streaming.video.bitrate_bps=2000000\"]",
        )],
    );
    assert_eq!(
        preset(&environ, "web-streaming")["video"]["bitrate_bps"],
        json!(2_000_000)
    );

    // ...and the command line reads the saved default back.
    let row = cli_ok(&data, &["--settings-get", "delivery_presets.overrides"], &[]);
    assert_eq!(row["value"], json!(tokens));

    // A saved whole-operation default supplies the program length a plan
    // omits. The saved override token names another preset, so the mobile
    // estimate stays exact.
    settings_set(&data, "delivery_presets={\"duration_seconds\":1800}");
    let plan = cli_ok(
        &data,
        &["--delivery-presets", "plan", r#"{"preset":"mobile-playback"}"#],
        &[],
    );
    assert_eq!(plan["estimate"]["duration_seconds"], json!(1800.0));
    assert_eq!(plan["estimate"]["video_bytes"], json!(562_500_000u64));
    assert_eq!(plan["estimate"]["audio_bytes"], json!(28_800_000u64));
    assert_eq!(plan["estimate"]["total_bytes"], json!(591_300_000u64));
    assert_eq!(plan["estimate"]["gop_frames"], json!(30));

    // A saved default carrying a field a plan does not accept is refused at
    // save time.
    let refused = cli_fails(
        &data,
        &["--settings-set", "delivery_presets={\"duration_seconds\":1800,\"source\":\"x\"}"],
        &[],
    );
    assert!(refused.contains("Provide source"), "{refused}");
}

/// The served MCP surface carries the operation: its tool schema comes from
/// the operations widget declaration, its calls estimate and extend the
/// catalog, and the extension persists for the command line too.
#[test]
fn served_rpc_lists_plans_and_extends_the_catalog() {
    let scratch = Scratch::new("serve");
    let data = scratch.data();
    seed_settings(&data);
    let server = Server::start(&data);

    // The handshake answers, and the served tool schema carries the
    // operations widget declaration: the action list, the typed fields, and
    // no invented preset property.
    let listed = server.handshake();
    let tools = listed["tools"].as_array().expect("the tools");
    let delivery = tools
        .iter()
        .find(|tool| tool["name"] == "delivery_presets")
        .expect("the server carries the delivery presets tool");
    assert!(
        delivery["description"]
            .as_str()
            .is_some_and(|text| text.contains("Delivery presets")),
        "the tool carries its description: {delivery}"
    );
    let schema = &delivery["inputSchema"];
    assert_eq!(
        schema["properties"]["action"]["enum"],
        json!(["list", "plan", "add", "replace", "import", "export"])
    );
    assert_eq!(schema["properties"]["target"]["enum"], json!(["file", "dvd", "bluray"]));
    assert_eq!(schema["properties"]["duration_seconds"]["type"], json!("number"));
    assert_eq!(schema["properties"]["file"]["type"], json!("string"));
    assert_eq!(schema["properties"]["id"]["type"], json!("string"));
    assert_eq!(schema["properties"]["video.width"]["type"], json!("integer"));
    assert_eq!(schema["properties"]["video.width"]["minimum"], json!(0));
    assert_eq!(schema["properties"]["video.gop_seconds"]["type"], json!("number"));
    assert_eq!(schema["properties"]["audio.bitrate_bps"]["type"], json!("integer"));
    assert!(schema["properties"].get("preset").is_none());

    // The served catalog is the published catalog.
    let out = server.call("delivery_presets", json!({"action": "list"}));
    assert_eq!(out["format"], json!(FORMAT));
    assert_eq!(out["count"], json!(7));
    assert_eq!(out["ids"], json!(PUBLISHED_IDS));

    // The served plan is exact: a one-hour Blu-ray.
    let plan = server.call(
        "delivery_presets",
        json!({"action": "plan", "preset": "optical-bluray", "duration_seconds": 3600}),
    );
    assert_eq!(plan["estimate"]["video_bytes"], json!(13_500_000_000u64));
    assert_eq!(plan["estimate"]["audio_bytes"], json!(2_592_000_000u64));
    assert_eq!(plan["estimate"]["total_bytes"], json!(16_092_000_000u64));
    assert_eq!(plan["estimate"]["gop_frames"], json!(24));
    assert_eq!(plan["compatibility"]["compatible"], json!(true));

    // An add extends the daemon's catalog...
    let indie = json!({
        "id": "indie-master",
        "label": "Indie Master",
        "target": "file",
        "container": "mkv",
        "video": {
            "width": 3_840,
            "height": 2_160,
            "frame_rate": "24/1",
            "codec": "prores",
            "bitrate_bps": 250_000_000,
            "gop_seconds": 5.0,
        },
        "audio": {
            "codec": "pcm",
            "channels": 8,
            "sample_rate_hz": 96_000,
            "bitrate_bps": 9_216_000,
        },
    });
    let added = server.call("delivery_presets", json!({"action": "add", "preset": indie}));
    assert_eq!(added["action"], json!("add"));
    assert_eq!(added["count"], json!(8));

    // ...the next call in the same daemon sees it...
    let out = server.call("delivery_presets", json!({"action": "list"}));
    assert_eq!(out["count"], json!(8));
    assert_eq!(
        preset(&out, "indie-master")["video"]["bitrate_bps"],
        json!(250_000_000)
    );

    // ...and so does a fresh command line: the daemon persisted the catalog.
    let out = cli_ok(&data, &["--delivery-presets", "list"], &[]);
    assert_eq!(out["count"], json!(8));

    // The export carries the catalog in the shape the import reads.
    let exported = server.call("delivery_presets", json!({"action": "export"}));
    assert_eq!(exported["count"], json!(8));
    let catalog: Value =
        serde_json::from_str(exported["catalog"].as_str().expect("the catalog"))
            .expect("the catalog parses");
    assert_eq!(catalog["format"], json!(FORMAT));
    assert_eq!(catalog["presets"].as_array().expect("the presets").len(), 8);

    // The import reads a catalog file into the catalog and persists it.
    let field_master = json!({
        "id": "field-master",
        "label": "Field Master",
        "target": "file",
        "container": "mxf",
        "video": {
            "width": 1_920,
            "height": 1_080,
            "frame_rate": "60000/1001",
            "codec": "prores",
            "bitrate_bps": 220_000_000,
            "gop_seconds": 0.1,
        },
        "audio": {
            "codec": "pcm",
            "channels": 8,
            "sample_rate_hz": 48_000,
            "bitrate_bps": 9_216_000,
        },
    });
    let file = scratch.path().join("field-catalog.json");
    fs::write(
        &file,
        json!({"format": FORMAT, "presets": [field_master]}).to_string(),
    )
    .expect("the catalog file writes");
    let imported = server.call(
        "delivery_presets",
        json!({"action": "import", "file": file.to_str().expect("the path")}),
    );
    assert_eq!(imported["action"], json!("import"));
    assert_eq!(imported["count_before"], json!(8));
    assert_eq!(imported["count"], json!(9));
    let out = cli_ok(&data, &["--delivery-presets", "list"], &[]);
    assert_eq!(out["count"], json!(9));
    assert_eq!(
        preset(&out, "field-master")["video"]["bitrate_bps"],
        json!(220_000_000)
    );

    // Refusals surface as tool errors with their reason.
    let web_streaming = json!({
        "id": "web-streaming",
        "label": "Web Streaming",
        "target": "file",
        "container": "mp4",
        "video": {
            "width": 1_920,
            "height": 1_080,
            "frame_rate": "30/1",
            "codec": "h264",
            "bitrate_bps": 8_000_000,
            "gop_seconds": 2.0,
        },
        "audio": {
            "codec": "aac",
            "channels": 2,
            "sample_rate_hz": 48_000,
            "bitrate_bps": 192_000,
        },
    });
    let err = server.fails("delivery_presets", json!({"action": "add", "preset": web_streaming}));
    assert!(err.contains("already carries"), "{err}");
    let err = server.fails("delivery_presets", json!({"action": "list", "bogus": 1}));
    assert!(err.contains("Unknown delivery_presets field"), "{err}");
}
