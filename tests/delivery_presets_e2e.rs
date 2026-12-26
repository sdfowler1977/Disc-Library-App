//! End-to-end coverage for the delivery presets operation: the command line,
//! the runtime catalog extension and the persistence that carries it, the
//! override tokens with values past every published limit, the saved settings
//! defaults, the served RPC tools and the operations widget declaration.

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
        let path = std::env::temp_dir()
            .join("disc-library-delivery-presets-e2e")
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

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    command
}

fn run_cli(data: &Path, args: &[&str]) -> Output {
    command(data, args).output().expect("the product binary runs")
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str]) -> String {
    let output = run_cli(data, args);
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// The preset the tests add and replace, carried as the JSON object a caller
/// sends.
fn custom_preset() -> Value {
    json!({
        "id": "mezzanine",
        "label": "Mezzanine",
        "target": "file",
        "container": "mp4",
        "video": {
            "width": 1_920,
            "height": 1_080,
            "frame_rate": "30/1",
            "codec": "h264",
            "bitrate_bps": 400_000_000u64,
            "gop_seconds": 1.0,
        },
        "audio": {
            "codec": "aac",
            "channels": 2,
            "sample_rate_hz": 48_000,
            "bitrate_bps": 192_000u64,
        },
    })
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The settings file the served product needs: sixteen lines, `mcp` true at
/// index nine, which is the door `--serve` opens.
fn seed_settings(data: &Path) {
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        seed_settings(data);
        let port = free_port();
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("the server prints its address"));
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
        Server { port, key: key.trim().to_string(), child }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .expect("the server is reachable");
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

    fn tools(&self) -> Vec<Value> {
        let listed = self.rpc("tools/list", json!({}));
        listed["tools"].as_array().expect("the tool list is an array").clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc("tools/call", json!({ "name": name, "arguments": arguments }));
        assert_eq!(
            result["isError"],
            json!(false),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    fn fails(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc("tools/call", json!({ "name": name, "arguments": arguments }));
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

#[test]
fn the_command_line_lists_plans_and_carries_the_extension() {
    let scratch = Scratch::new("cli");
    let data = scratch.data();

    // The published catalog is listed by identifier, in catalog order.
    let listed = cli_ok(&data, &["--delivery-presets", r#"{"action":"list"}"#]);
    assert_eq!(listed["format"], json!("disc-delivery-presets"));
    let ids = listed["ids"].as_array().expect("the identifiers").clone();
    assert!(ids.contains(&json!("archival-master")));
    assert!(ids.contains(&json!("vod-upload-1080p")));
    assert!(ids.contains(&json!("live-broadcast-1080p60")));
    assert_eq!(ids.len(), listed["count"].as_u64().expect("the count") as usize);

    // The action form carries the same operation.
    let actioned = cli_ok(&data, &["--delivery-presets", "catalog"]);
    assert_eq!(actioned["count"], listed["count"]);

    // The estimate is exact: the published rates over one minute.
    let planned = cli_ok(
        &data,
        &["--delivery-presets", r#"{"action":"plan","preset":"web-streaming","duration_seconds":60}"#],
    );
    assert_eq!(planned["action"], json!("plan"));
    assert_eq!(planned["estimate"]["video_bytes"], json!(60_000_000u64));
    assert_eq!(planned["estimate"]["audio_bytes"], json!(1_440_000u64));
    assert_eq!(planned["estimate"]["total_bytes"], json!(61_440_000u64));
    assert_eq!(planned["estimate"]["gop_frames"], json!(60u64));
    assert_eq!(planned["compatibility"]["compatible"], json!(true));

    // The live broadcast preset is planned by its own neutral identifier.
    let live = cli_ok(
        &data,
        &["--delivery-presets", r#"{"action":"plan","preset":"live-broadcast-1080p60","duration_seconds":60}"#],
    );
    assert_eq!(live["preset"]["video"]["frame_rate"], json!("60/1"));
    assert_eq!(live["estimate"]["gop_frames"], json!(120u64));

    // Built-in removal persists across processes instead of resurrecting.
    let removed_builtin = cli_ok(
        &data,
        &["--delivery-presets", r#"{"action":"remove","preset":"live-broadcast-1080p60"}"#],
    );
    assert_eq!(
        removed_builtin["count"],
        listed["count"].as_u64().expect("the count") - 1
    );
    let after_builtin_remove = cli_ok(&data, &["--delivery-presets", r#"{"action":"list"}"#]);
    assert_eq!(after_builtin_remove["count"], removed_builtin["count"]);
    assert!(
        !after_builtin_remove["ids"]
            .as_array()
            .expect("ids")
            .contains(&json!("live-broadcast-1080p60")),
        "removed built-in preset must not resurrect on the next CLI call"
    );
    // Clearing delivery_presets.catalog restores the built-in catalog.
    cli_ok(&data, &["--settings-set", "delivery_presets.catalog="]);
    let restored = cli_ok(&data, &["--delivery-presets", r#"{"action":"list"}"#]);
    assert_eq!(restored["count"], listed["count"]);

    // An add extends the catalog and the extension is persisted, so the next
    // process lists it.
    let added = cli_ok(
        &data,
        &[
            "--delivery-presets",
            &format!(r#"{{"action":"add","preset":{}}}"#, custom_preset()),
        ],
    );
    assert_eq!(added["action"], json!("add"));
    assert_eq!(added["count"], listed["count"].as_u64().expect("the count") + 1);
    let persisted = fs::read_to_string(data.join("studio.json")).expect("the saved settings");
    assert!(persisted.contains("delivery_presets.catalog"), "{persisted}");

    let after = cli_ok(&data, &["--delivery-presets", r#"{"action":"list"}"#]);
    assert_eq!(after["count"], added["count"]);
    assert!(
        after["ids"]
            .as_array()
            .expect("the identifiers")
            .contains(&json!("mezzanine"))
    );

    // A second add of the same identifier is refused, and a remove takes the
    // preset back out.
    let again = cli_fails(
        &data,
        &[
            "--delivery-presets",
            &format!(r#"{{"action":"add","preset":{}}}"#, custom_preset()),
        ],
    );
    assert!(again.contains("already carries"), "{again}");
    let removed = cli_ok(
        &data,
        &["--delivery-presets", r#"{"action":"remove","preset":"mezzanine"}"#],
    );
    assert_eq!(removed["action"], json!("remove"));
    assert_eq!(removed["count"], listed["count"]);
    let final_ids = cli_ok(&data, &["--delivery-presets", r#"{"action":"list"}"#]);
    assert_eq!(final_ids["count"], listed["count"]);

    // A plan that names no preset, or no length, is refused.
    let refused = cli_fails(&data, &["--delivery-presets", r#"{"action":"plan"}"#]);
    assert!(refused.contains("names the preset"), "{refused}");
    let refused = cli_fails(
        &data,
        &["--delivery-presets", r#"{"action":"plan","preset":"web-streaming"}"#],
    );
    assert!(refused.contains("program length"), "{refused}");
    let refused = cli_fails(&data, &["--delivery-presets", r#"{"action":"erase"}"#]);
    assert!(refused.contains("erase"), "{refused}");

    // Strict per-action validation rejects action-mismatched fields, uppercase
    // action drift, and non-boolean overwrite.
    let refused = cli_fails(
        &data,
        &["--delivery-presets", r#"{"action":"list","output":"/tmp/nope.json"}"#],
    );
    assert!(refused.contains("output"), "{refused}");
    let refused = cli_fails(
        &data,
        &[
            "--delivery-presets",
            &format!(r#"{{"action":"add","preset":{},"duration_seconds":60}}"#, custom_preset()),
        ],
    );
    assert!(refused.contains("duration_seconds"), "{refused}");
    let refused = cli_fails(&data, &["--delivery-presets", r#"{"action":"LIST"}"#]);
    assert!(refused.contains("LIST"), "{refused}");
    let refused = cli_fails(
        &data,
        &["--delivery-presets", r#"{"action":"export","overwrite":"yes"}"#],
    );
    assert!(refused.contains("boolean"), "{refused}");

    // Overflowing byte counts fail cleanly instead of truncating u128 -> u64,
    // and sub-millisecond durations preserve exact precision.
    let refused = cli_fails(
        &data,
        &[
            "--delivery-presets",
            r#"{"action":"plan","preset":"web-streaming","duration_seconds":16,"overrides":["web-streaming.video.bitrate_bps=10000000000000000000"]}"#,
        ],
    );
    assert!(refused.contains("overflows"), "{refused}");
    let sub_ms = cli_ok(
        &data,
        &["--delivery-presets", r#"{"action":"plan","preset":"web-streaming","duration_seconds":0.0001}"#],
    );
    assert_eq!(sub_ms["estimate"]["video_bytes"], json!(100u64));
    assert_eq!(sub_ms["estimate"]["total_bytes"], json!(102u64));
}

#[test]
fn override_tokens_reshape_a_preset_past_every_published_limit() {
    let scratch = Scratch::new("overrides");
    let data = scratch.data();

    // A bitrate past the Blu-ray limit is carried in the catalog and reported
    // by the estimator rather than clamped.
    let reshaped = cli_ok(
        &data,
        &[
            "--delivery-presets",
            r#"{"action":"plan","preset":"optical-bluray","duration_seconds":60,"overrides":["optical-bluray.video.bitrate_bps=500000000","optical-bluray.video.gop_seconds=4"]}"#,
        ],
    );
    assert_eq!(
        reshaped["preset"]["video"]["bitrate_bps"],
        json!(500_000_000u64)
    );
    assert_eq!(reshaped["preset"]["video"]["gop_seconds"], json!(4.0));
    assert_eq!(reshaped["compatibility"]["compatible"], json!(false));
    let checks = reshaped["compatibility"]["checks"]
        .as_array()
        .expect("the checks");
    let bitrate = checks
        .iter()
        .find(|check| check["field"] == json!("video bitrate"))
        .expect("the video bitrate check");
    assert_eq!(bitrate["compatible"], json!(false));

    // The tokens also arrive as one JSON text, and the action form carries
    // them too.
    let text_tokens = cli_ok(
        &data,
        &[
            "--delivery-presets",
            r#"{"action":"plan","preset":"optical-dvd","duration_seconds":60,"overrides":"[\"optical-dvd.video.frame_rate=240/1\"]"}"#,
        ],
    );
    assert_eq!(text_tokens["preset"]["video"]["frame_rate"], json!("240/1"));

    let action_form = cli_ok(
        &data,
        &[
            "--delivery-presets",
            "plan",
            r#"{"preset":"optical-dvd","duration_seconds":60,"overrides":["optical-dvd.video.width=7680"]}"#,
        ],
    );
    assert_eq!(action_form["preset"]["video"]["width"], json!(7_680u64));

    // An override naming a preset the catalog does not carry is refused.
    let refused = cli_fails(
        &data,
        &[
            "--delivery-presets",
            r#"{"action":"plan","preset":"optical-dvd","duration_seconds":60,"overrides":["no-such-preset.video.width=1"]}"#,
        ],
    );
    assert!(refused.contains("no-such-preset"), "{refused}");
}

#[test]
fn the_saved_settings_carry_the_extension_and_the_tokens() {
    let scratch = Scratch::new("settings");
    let data = scratch.data();

    // A saved override token is a default: a request that omits the tokens
    // still carries them.
    cli_ok(
        &data,
        &["--settings-set", "delivery_presets.overrides=[\"web-streaming.video.bitrate_bps=25000000\"]"],
    );
    let planned = cli_ok(
        &data,
        &["--delivery-presets", r#"{"action":"plan","preset":"web-streaming","duration_seconds":60}"#],
    );
    assert_eq!(
        planned["preset"]["video"]["bitrate_bps"],
        json!(25_000_000u64)
    );

    // A request that carries its own tokens outranks the saved ones.
    let own = cli_ok(
        &data,
        &[
            "--delivery-presets",
            r#"{"action":"plan","preset":"web-streaming","duration_seconds":60,"overrides":["web-streaming.video.bitrate_bps=9000000"]}"#,
        ],
    );
    assert_eq!(own["preset"]["video"]["bitrate_bps"], json!(9_000_000u64));

    // The saved catalog carries a runtime extension into every request without
    // permanently baking saved overrides into unrelated presets.
    let added = cli_ok(
        &data,
        &[
            "--delivery-presets",
            &format!(r#"{{"action":"add","preset":{}}}"#, custom_preset()),
        ],
    );
    assert_eq!(added["count"], json!(10u64));
    let listed = cli_ok(&data, &["--delivery-presets", r#"{"action":"list"}"#]);
    assert_eq!(listed["count"], json!(10u64));

    // Clearing delivery_presets.overrides to empty string succeeds and restores
    // web-streaming to its built-in 8 Mbit/s rate (not permanently baked to 25 Mbit/s).
    cli_ok(&data, &["--settings-set", "delivery_presets.overrides="]);
    let after_clear = cli_ok(
        &data,
        &["--delivery-presets", r#"{"action":"plan","preset":"web-streaming","duration_seconds":60}"#],
    );
    assert_eq!(
        after_clear["preset"]["video"]["bitrate_bps"],
        json!(8_000_000u64),
        "saved overrides must not bake into delivery_presets.catalog on write actions"
    );

    // The operation is described with the settings, and its saved default is
    // empty so a read never rewrites what the user saved.
    let described = cli_ok(&data, &["--settings-describe"]);
    let rows = described.as_array().expect("the described rows");
    let row = rows
        .iter()
        .find(|row| row["key"] == json!("delivery_presets.catalog"))
        .expect("the catalog row is described");
    assert_eq!(row["type"], json!("text"));
    let operation_row = rows
        .iter()
        .find(|row| row["key"] == json!("delivery_presets"))
        .expect("the operation row is described");
    assert_eq!(operation_row["default"], json!("{}"));
}

#[test]
fn the_export_writes_one_file_and_never_overwrites_silently() {
    let scratch = Scratch::new("export");
    let data = scratch.data();
    let output = scratch.path().join("catalog.json");
    let path = output.to_str().expect("the path");

    let written = cli_ok(&data, &["--delivery-presets", &format!(r#"{{"action":"export","output":"{path}"}}"#)]);
    assert_eq!(written["action"], json!("export"));
    let text = fs::read_to_string(&output).expect("the written file");
    assert!(text.contains("disc-delivery-presets"));
    assert_eq!(written["bytes"], json!(text.len()));

    // A second export to the same path is refused until the request says so.
    let refused = cli_fails(&data, &["--delivery-presets", &format!(r#"{{"action":"export","output":"{path}"}}"#)]);
    assert!(refused.contains("already holds"), "{refused}");
    let again = cli_ok(
        &data,
        &[
            "--delivery-presets",
            &format!(r#"{{"action":"export","output":"{path}","overwrite":true}}"#),
        ],
    );
    assert_eq!(again["bytes"], json!(text.len()));

    // A parent segment is refused outright.
    let refused = cli_fails(
        &data,
        &["--delivery-presets", r#"{"action":"export","output":"../catalog.json"}"#],
    );
    assert!(refused.contains("parent segment"), "{refused}");

    // Inline export emits action=export and bytes alongside catalog.
    let inline = cli_ok(&data, &["--delivery-presets", r#"{"action":"export"}"#]);
    assert_eq!(inline["action"], json!("export"));
    assert!(inline["bytes"].as_u64().unwrap_or(0) > 0);
    assert!(inline["catalog"].as_str().unwrap_or("").contains("disc-delivery-presets"));

    // Export refuses symlinks even when overwrite=true, leaving the target untouched.
    #[cfg(unix)]
    {
        let victim = scratch.path().join("victim.txt");
        fs::write(&victim, "DO NOT OVERWRITE").expect("victim");
        let link = scratch.path().join("export-link.json");
        std::os::unix::fs::symlink(&victim, &link).expect("symlink");
        let link_str = link.to_str().expect("link path");
        let refused = cli_fails(
            &data,
            &[
                "--delivery-presets",
                &format!(r#"{{"action":"export","output":"{link_str}","overwrite":true}}"#),
            ],
        );
        assert!(refused.contains("symbolic link"), "{refused}");
        assert_eq!(fs::read_to_string(&victim).unwrap(), "DO NOT OVERWRITE");
    }

    // The exported catalog reads back through an import.
    let imported = cli_ok(
        &data,
        &[
            "--delivery-presets",
            &format!(r#"{{"action":"import","file":"{path}"}}"#),
        ],
    );
    assert_eq!(imported["action"], json!("import"));
    assert_eq!(imported["imported"], json!(9u64));
    assert_eq!(imported["count"], json!(9u64));
}

#[test]
fn the_served_rpc_carries_the_operation_with_a_strict_schema() {
    let scratch = Scratch::new("serve");
    let data = scratch.data();
    let server = Server::start(&data);

    let tools = server.tools();
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("delivery_presets"))
        .expect("the operation is served as a tool");
    assert_eq!(tool["inputSchema"]["additionalProperties"], json!(false));
    let actions = tool["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .expect("the action enum");
    for action in ["list", "catalog", "plan", "add", "replace", "remove", "import", "export"] {
        assert!(
            actions.contains(&json!(action)),
            "the served tool offers {action}: {actions:?}"
        );
    }
    for field in [
        "preset",
        "duration_seconds",
        "file",
        "output",
        "overwrite",
        "catalog",
        "overrides",
    ] {
        assert!(
            tool["inputSchema"]["properties"][field].is_object(),
            "the served tool describes {field}"
        );
    }

    // The listing, the estimate and the extension all run over RPC.
    let listed = server.call("delivery_presets", json!({"action": "list"}));
    assert_eq!(listed["count"], json!(9u64));
    // Direct catalog field is accepted on MCP (both empty string and pretty JSON).
    let with_empty_catalog =
        server.call("delivery_presets", json!({"action": "list", "catalog": ""}));
    assert_eq!(with_empty_catalog["count"], json!(9u64));
    let exported = server.call("delivery_presets", json!({"action": "export"}));
    assert_eq!(exported["action"], json!("export"));
    let with_pretty_catalog = server.call(
        "delivery_presets",
        json!({"action": "list", "catalog": exported["catalog"]}),
    );
    assert_eq!(with_pretty_catalog["count"], json!(9u64));

    let planned = server.call(
        "delivery_presets",
        json!({"action": "plan", "preset": "vod-upload-1080p", "duration_seconds": 60}),
    );
    assert_eq!(planned["preset"]["video"]["bitrate_bps"], json!(8_000_000u64));
    assert_eq!(planned["estimate"]["gop_frames"], json!(60u64));
    let added = server.call(
        "delivery_presets",
        json!({"action": "add", "preset": custom_preset()}),
    );
    assert_eq!(added["action"], json!("add"));
    assert_eq!(added["count"], json!(10u64));

    // Built-in removal over MCP persists on the next MCP list call.
    let removed = server.call(
        "delivery_presets",
        json!({"action": "remove", "preset": "optical-dvd"}),
    );
    assert_eq!(removed["count"], json!(9u64));
    let after_remove = server.call("delivery_presets", json!({"action": "list"}));
    assert_eq!(after_remove["count"], json!(9u64));
    assert!(
        !after_remove["ids"]
            .as_array()
            .expect("ids")
            .contains(&json!("optical-dvd")),
        "removed built-in must stay removed over MCP"
    );

    // Pretty-printed JSON strings (with newlines, CR/LF, and tabs) for preset,
    // overrides, and wrapped input are accepted over live MCP just like CLI.
    let mut pretty_preset = custom_preset();
    pretty_preset["id"] = json!("pretty-mcp");
    pretty_preset["label"] = json!("Pretty MCP");
    let pretty_preset_text = serde_json::to_string_pretty(&pretty_preset)
        .expect("pretty preset JSON")
        .replace("\n  ", "\r\n\t");
    let added_pretty = server.call(
        "delivery_presets",
        json!({"action": "add", "preset": pretty_preset_text}),
    );
    assert_eq!(added_pretty["action"], json!("add"));
    assert_eq!(added_pretty["preset"]["id"], json!("pretty-mcp"));
    assert_eq!(added_pretty["count"], json!(10u64));

    let pretty_overrides_text =
        "[\n\t\"web-streaming.video.bitrate_bps=25000000\"\r\n]";
    let planned_pretty_overrides = server.call(
        "delivery_presets",
        json!({
            "action": "plan",
            "preset": "web-streaming",
            "duration_seconds": 60,
            "overrides": pretty_overrides_text,
        }),
    );
    assert_eq!(
        planned_pretty_overrides["preset"]["video"]["bitrate_bps"],
        json!(25_000_000u64)
    );

    let pretty_wrapped_input = "{\n\t\"action\": \"plan\",\r\n\t\"preset\": \"pretty-mcp\",\n\t\"duration_seconds\": 10\n}";
    let planned_wrapped = server.call(
        "delivery_presets",
        json!({"input": pretty_wrapped_input}),
    );
    assert_eq!(planned_wrapped["action"], json!("plan"));
    assert_eq!(planned_wrapped["preset"]["id"], json!("pretty-mcp"));
    assert_eq!(planned_wrapped["estimate"]["duration_seconds"], json!(10.0));

    // Non-whitespace control characters and wrong types remain refused over MCP.
    for (field, bad_value) in [
        ("catalog", json!("{\"format\":\"disc-delivery-presets\"\u{0007}}")),
        ("preset", json!("{\n\"id\":\"bad\u{0000}\"}")),
        ("overrides", json!("[\n\"web-streaming.label=bad\u{0007}\"\n]")),
        ("input", json!("{\n\"action\":\"list\"\u{0007}}")),
        ("overrides", json!({"bad": 1})),
        ("preset", json!("")),
        ("input", json!("")),
    ] {
        let args = if field == "input" {
            json!({"input": bad_value})
        } else {
            json!({"action": "list", field: bad_value})
        };
        let err = server.fails("delivery_presets", args);
        assert!(
            err.contains(&format!("Invalid {field}")),
            "expected Invalid {field}, got: {err}"
        );
    }

    // Mixed `input` + direct arguments and `input: null` are refused.
    let mixed = server.fails(
        "delivery_presets",
        json!({"input": {"action": "list"}, "action": "remove", "preset": "optical-bluray"}),
    );
    assert!(
        mixed.contains("Use either input or direct operation arguments"),
        "{mixed}"
    );
    let null_input = server.fails("delivery_presets", json!({"input": null}));
    assert!(!null_input.is_empty());

    // The refusal travels back as a tool error, not as a false success.
    let refused = server.fails(
        "delivery_presets",
        json!({"action": "add", "preset": custom_preset()}),
    );
    assert!(refused.contains("already carries"), "{refused}");
    let refused = server.fails("delivery_presets", json!({"action": "erase"}));
    assert!(refused.contains("erase"), "{refused}");

    // Scoped-failure isolation: valid calls succeed cleanly after errors.
    let after_errors = server.call(
        "delivery_presets",
        json!({"action": "plan", "preset": "vod-upload-1080p", "duration_seconds": 60}),
    );
    assert_eq!(after_errors["estimate"]["total_bytes"], json!(62_880_000u64));

    // Direct JSON-RPC method dispatch (`method: "delivery_presets"`) matches
    // sibling closed-schema operations and enforces the same strict schema.
    let direct_list = server.rpc("delivery_presets", json!({"action": "list"}));
    assert_eq!(direct_list["format"], json!("disc-delivery-presets"));
    assert_eq!(direct_list["count"], json!(10u64));
    let direct_plan = server.rpc(
        "delivery_presets",
        json!({"action": "plan", "preset": "vod-upload-1080p", "duration_seconds": 60}),
    );
    assert_eq!(direct_plan["estimate"]["total_bytes"], json!(62_880_000u64));
    let (bad_status, bad_rpc) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 43,
        "method": "delivery_presets",
        "params": {"action": "list", "bogus": 1},
    }));
    assert_eq!(bad_status, 200);
    assert_eq!(
        bad_rpc["error"]["code"],
        json!(-32602),
        "direct JSON-RPC must dispatch delivery_presets and return -32602 for invalid params, not -32601: {bad_rpc}"
    );
    let after_direct_err = server.rpc("delivery_presets", json!({"action": "list"}));
    assert_eq!(after_direct_err["count"], json!(10u64));
}

#[test]
fn invalid_delivery_presets_settings_are_rejected_across_cli_and_mcp_without_poisoning_studio_json() {
    let scratch = Scratch::new("settings-validation");
    let data = scratch.data();

    // Seed valid saved settings first so we prove rejected writes preserve
    // prior valid studio.json state cleanly.
    let valid_catalog = cli_ok(&data, &["--delivery-presets", r#"{"action":"export"}"#])["catalog"]
        .as_str()
        .expect("exported catalog")
        .to_owned();
    cli_ok(
        &data,
        &[
            "--settings-set",
            r#"delivery_presets={"duration_seconds":90}"#,
        ],
    );
    cli_ok(
        &data,
        &[
            "--settings-set",
            r#"delivery_presets.overrides=["web-streaming.video.bitrate_bps=25000000"]"#,
        ],
    );
    let good_studio_bytes = fs::read(data.join("studio.json")).expect("studio.json readable");

    // Every invalid CLI --settings-set for delivery_presets,
    // delivery_presets.catalog, and delivery_presets.overrides must fail and
    // leave studio.json byte-for-byte unchanged.
    for bad_assignment in [
        r#"delivery_presets={"bogus":1}"#,
        r#"delivery_presets={"action":"list"}"#,
        r#"delivery_presets={"duration_seconds":0}"#,
        r#"delivery_presets={"duration_seconds":-5}"#,
        r#"delivery_presets={"duration_seconds":"60"}"#,
        r#"delivery_presets={"overrides":"not-json"}"#,
        r#"delivery_presets={"catalog":"not-json"}"#,
        r#"delivery_presets=not-json"#,
        r#"delivery_presets.overrides=not-json"#,
        r#"delivery_presets.overrides={}"#,
        r#"delivery_presets.overrides=[123]"#,
        r#"delivery_presets.overrides=["not-a-token"]"#,
        r#"delivery_presets.overrides=["web-streaming.bogus=1"]"#,
        r#"delivery_presets.overrides=["web-streaming.video.width=0"]"#,
        r#"delivery_presets.catalog=not-json"#,
        r#"delivery_presets.catalog={}"#,
        r#"delivery_presets.catalog={"format":"wrong","presets":[]}"#,
    ] {
        let err = cli_fails(&data, &["--settings-set", bad_assignment]);
        assert!(
            !err.is_empty(),
            "CLI --settings-set must refuse {bad_assignment}"
        );
        assert_eq!(
            fs::read(data.join("studio.json")).expect("studio.json readable"),
            good_studio_bytes,
            "refused CLI write {bad_assignment} must not mutate studio.json"
        );
    }

    // Subsequent delivery_presets CLI operations still work cleanly with the
    // untouched valid settings.
    let listed = cli_ok(&data, &["--delivery-presets", r#"{"action":"list"}"#]);
    assert_eq!(listed["count"], json!(9u64));
    let planned = cli_ok(
        &data,
        &[
            "--delivery-presets",
            r#"{"action":"plan","preset":"web-streaming"}"#,
        ],
    );
    assert_eq!(planned["estimate"]["duration_seconds"], json!(90.0));
    assert_eq!(
        planned["preset"]["video"]["bitrate_bps"],
        json!(25_000_000u64)
    );

    // Live MCP `settings.set` and `settings_set` also reject invalid values
    // before persisting while accepting valid values (including pretty catalog
    // JSON) and empty clears.
    let server = Server::start(&data);
    for (key, bad_value) in [
        ("delivery_presets", json!({"bogus": 1})),
        ("delivery_presets", json!(r#"{"bogus":1}"#)),
        ("delivery_presets", json!(r#"{"duration_seconds":0}"#)),
        ("delivery_presets.overrides", json!("not-json")),
        ("delivery_presets.overrides", json!(r#"["web-streaming.bogus=1"]"#)),
        ("delivery_presets.catalog", json!("not-json")),
        ("delivery_presets.catalog", json!("{}")),
    ] {
        let err = server.fails("settings_set", json!({"key": key, "value": bad_value}));
        assert!(
            !err.is_empty(),
            "MCP tools/call settings_set must refuse {key}={bad_value}"
        );
        let (status, rpc_resp) = server.post(&json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "settings.set",
            "params": {"key": key, "value": bad_value},
        }));
        assert_eq!(status, 200);
        assert!(
            rpc_resp.get("error").is_some(),
            "MCP direct settings.set must refuse {key}={bad_value}: {rpc_resp}"
        );
        assert_eq!(
            fs::read(data.join("studio.json")).expect("studio.json readable"),
            good_studio_bytes,
            "refused MCP write {key}={bad_value} must not mutate studio.json"
        );
    }

    // Valid MCP writes (including pretty-printed exported catalog JSON and
    // empty clears) succeed cleanly and leave delivery_presets operational.
    let set_catalog = server.call(
        "settings_set",
        json!({"key": "delivery_presets.catalog", "value": valid_catalog}),
    );
    assert_eq!(set_catalog["key"], json!("delivery_presets.catalog"));
    let clear_catalog = server.rpc(
        "settings.set",
        json!({"key": "delivery_presets.catalog", "value": ""}),
    );
    assert_eq!(clear_catalog["value"], json!(""));
    let clear_overrides = server.rpc(
        "settings.set",
        json!({"key": "delivery_presets.overrides", "value": ""}),
    );
    assert_eq!(clear_overrides["value"], json!(""));
    let clear_defaults = server.rpc(
        "settings.set",
        json!({"key": "delivery_presets", "value": "{}"}),
    );
    assert_eq!(clear_defaults["value"], json!("{}"));

    let after_mcp = server.rpc(
        "delivery_presets",
        json!({"action": "plan", "preset": "web-streaming", "duration_seconds": 60}),
    );
    assert_eq!(
        after_mcp["preset"]["video"]["bitrate_bps"],
        json!(8_000_000u64)
    );
}

#[test]
fn the_operations_widget_declares_the_operation() {
    let text = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "design/widgets/widget.disc-library.operations.dzv3",
    ))
    .expect("the operations declaration is readable");
    let declaration: Value = serde_json::from_str(&text).expect("the declaration is JSON");
    let control = &declaration["controls"]["delivery_presets"];
    assert_eq!(control["label"], json!("Delivery presets"));
    let actions = control["actions"].as_array().expect("the actions");
    for action in ["list", "catalog", "plan", "add", "replace", "remove", "import", "export"] {
        assert!(
            actions.contains(&json!(action)),
            "the declaration offers {action}: {actions:?}"
        );
    }
    let fields = control["fields"].as_array().expect("the fields");
    for wanted in ["preset", "duration_seconds", "file", "output", "overwrite"] {
        let prefix = format!("{wanted}:");
        assert!(
            fields.iter().any(|entry| entry
                .as_str()
                .is_some_and(|text| text.starts_with(&prefix))),
            "the declaration carries the {wanted} field: {fields:?}"
        );
    }

    // The declaration is signed: its digest is the canonical digest of the
    // whole document, and the product's own function recomputes it.
    let stored = declaration["content_digest"].as_str().expect("the digest");
    assert_eq!(
        stored,
        &disc_library::dazzle_capture_studio_widgets::canonical_digest(&text),
        "the declaration digest matches its body"
    );
}
