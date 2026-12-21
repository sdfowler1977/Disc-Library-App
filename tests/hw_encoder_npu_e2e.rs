//! End-to-end tests for the hardware encoder tuning, workload scheduler,
//! accelerator kernel and codec widget operations.
//!
//! Every test drives the real binary - the CLI flag path or the `--serve` RPC -
//! with an isolated data directory. Nothing is mocked or faked: the encoder
//! negotiation, the scheduling decision, the kernel dispatch and the encoder
//! measurement are the product's own, on the real host. The assertions are
//! structural wherever the host decides a value (which accelerator is
//! selected, which codec the machine codes with) and exact wherever the
//! product computes it (the rate profile, the tile plan, the widget rows).

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_disc-library");

static SCRATCH: AtomicUsize = AtomicUsize::new(0);

/// A unique scratch directory inside the project work tree, per the standing
/// rule that all scratch stays under `bloat/`.
fn scratch_dir(tag: &str) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bloat")
        .join("scratch")
        .join("hw-encoder-npu-e2e");
    std::fs::create_dir_all(&root).expect("the scratch root creates");
    let id = SCRATCH.fetch_add(1, Ordering::SeqCst);
    let dir = root.join(format!("{tag}-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the test scratch creates");
    dir
}

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The serve bridge only answers peers once MCP is enabled in the settings.
fn enable_mcp_settings(data_dir: &Path) {
    let mut rows = [""; 11];
    rows[9] = "true";
    std::fs::write(data_dir.join("settings"), rows.join("\n")).expect("the settings write");
}

fn run_cli_args(data_dir: &Path, args: &[&str]) -> std::process::Output {
    Command::new(BIN)
        .args(args)
        .env("DISC_LIBRARY_DATA", data_dir)
        .output()
        .expect("the binary starts")
}

/// Run one operation through the CLI flag path and return its JSON output.
fn run_cli(data_dir: &Path, flag: &str, input: Value) -> Value {
    let output = run_cli_args(data_dir, &[flag, &input.to_string()]);
    assert!(
        output.status.success(),
        "{flag} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("{flag} printed invalid JSON: {e}\n{stdout}"))
}

/// Run one operation through the CLI and return the refusal text.
fn run_cli_failure(data_dir: &Path, flag: &str, input: Value) -> String {
    let output = run_cli_args(data_dir, &[flag, &input.to_string()]);
    assert!(
        !output.status.success(),
        "{flag} should fail but printed {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).trim().to_owned()
}

/// Start `--serve` on a free port with an isolated data directory and return
/// the child guard, the port and the pairing key.
fn start_serve(data_dir: &Path) -> (ChildGuard, u16, String) {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("a free port is found")
        .local_addr()
        .expect("the port reads")
        .port();
    let mut child = ChildGuard(
        Command::new(BIN)
            .args(["--serve", &port.to_string()])
            .env("DISC_LIBRARY_DATA", data_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve"),
    );
    let mut line = String::new();
    BufReader::new(child.0.stdout.take().expect("stdout"))
        .read_line(&mut line)
        .expect("the serve output reads");
    assert!(
        line.contains("/mcp"),
        "--serve failed to advertise /mcp (got {line:?})"
    );
    let key = std::fs::read_to_string(data_dir.join("harness-v2.key"))
        .unwrap_or_else(|e| panic!("the pairing key writes: {e}"));
    (child, port, key.trim().to_owned())
}

fn rpc_call(port: u16, key: &str, method: &str, params: Value) -> Value {
    let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server connects");
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(60)))
        .expect("the read timeout sets");
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("the request writes");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("the reply reads");
    let reply: Value = serde_json::from_str(
        response
            .split_once("\r\n\r\n")
            .unwrap_or_else(|| panic!("bad RPC reply: {response}"))
            .1,
    )
    .unwrap_or_else(|e| panic!("bad RPC reply: {e}: {response}"));
    reply["result"].clone()
}

/// Call one operation over the RPC and return its structured content.
fn tool_call(port: u16, key: &str, name: &str, arguments: Value) -> Value {
    let result = rpc_call(
        port,
        key,
        "tools/call",
        json!({"name": name, "arguments": arguments}),
    );
    assert_eq!(
        result["isError"],
        json!(false),
        "the tool call for {name} failed: {result}"
    );
    result["structuredContent"].clone()
}

fn rows_of(widget: &Value) -> Vec<Value> {
    widget["rows"]
        .as_array()
        .unwrap_or_else(|| panic!("the widget carries rows: {widget}"))
        .clone()
}

fn row_value(rows: &[Value], field: &str) -> Value {
    rows.iter()
        .find(|row| row["field"] == field)
        .unwrap_or_else(|| panic!("the widget row for {field:?} is missing: {rows:?}"))
        .clone()
}

#[test]
fn hw_encoder_tuning_negotiates_a_real_plan_over_the_cli() {
    let data = scratch_dir("tuning-cli");
    let out = run_cli(
        &data,
        "--hw-encoder-tuning",
        json!({
            "action": "renegotiate",
            "codec": "hevc",
            "quality": "high",
            "hardware": true,
            "width": 1280,
            "height": 720,
            "frame_rate": 25,
            "bitrate_kbps": 9000
        }),
    );
    assert_eq!(out["operation"], "hw_encoder_tuning");
    assert_eq!(out["action"], "renegotiate");
    assert_eq!(out["codec_request"], "HEVC");
    assert_eq!(out["picture"]["width"], 1280);
    assert_eq!(out["picture"]["height"], 720);
    assert_eq!(out["picture"]["frames_per_second"], 25);
    assert_eq!(out["software_bitrate_kbps"], 9000);
    assert_eq!(out["hardware_preferred"], true);
    assert!(out["accepted"].is_boolean());
    assert!(out["platform"].as_str().is_some_and(|p| !p.is_empty()));

    // The negotiation is real: every attempt names an encoder kind and a rate.
    let attempts = out["attempts"].as_array().expect("the attempts array");
    assert!(!attempts.is_empty(), "the plan holds no encoder attempt");
    for attempt in attempts {
        assert!(attempt["hardware"].is_boolean());
        assert!(attempt["bitrate_kbps"].as_u64().unwrap_or(0) > 0);
    }

    // The negotiated codec is a real codec with a real picture format.
    let codec = &out["codec"];
    assert!(codec["codec"].as_str().is_some_and(|c| !c.is_empty()));
    assert!(codec["pixel_format"].as_str().is_some_and(|p| !p.is_empty()));
    let bit_depth = codec["bit_depth"].as_u64().expect("the bit depth");
    assert!(bit_depth == 8 || bit_depth == 10, "unexpected bit depth {bit_depth}");
    assert!(codec["rate_control"].as_str().is_some_and(|r| !r.is_empty()));
    assert!(codec["adjustments"].is_array());

    // The rate profile is the product's own: the ceiling is half again the
    // target and the buffer holds two seconds at the target rate.
    let rate = &out["rate"];
    let target = rate["target_bitrate_kbps"].as_u64().expect("the target rate");
    assert!(target > 0);
    assert_eq!(rate["max_bitrate_kbps"].as_u64().unwrap(), target + target / 2);
    assert_eq!(rate["buffer_size_kbits"].as_u64().unwrap(), target * 2);
    assert!(rate["min_quantizer"].as_u64().unwrap() <= rate["max_quantizer"].as_u64().unwrap());

    // The picture group is a real GOP plan.
    let gop = &out["picture_group"];
    assert!(gop["keyframe_interval_frames"].as_u64().unwrap_or(0) >= 1);
    assert!(gop["scene_cut_keyframes"].is_boolean());
    assert!(gop["reference_frames"].as_u64().unwrap_or(0) >= 1);
    assert!(out["adjustments"].is_array());
}

#[test]
fn the_saved_delivery_settings_persist_and_seed_a_fresh_process() {
    let data = scratch_dir("persistence");
    // One process saves the delivery settings.
    let height = run_cli_args(&data, &["--settings-set", "render.height=720"]);
    assert!(
        height.status.success(),
        "the settings save failed: {}",
        String::from_utf8_lossy(&height.stderr)
    );
    let bitrate = run_cli_args(&data, &["--settings-set", "render.bitrate_kbps=15000"]);
    assert!(
        bitrate.status.success(),
        "the settings save failed: {}",
        String::from_utf8_lossy(&bitrate.stderr)
    );

    // A second, fresh process with no request fields picks the saved delivery
    // up: the saved height at sixteen by nine and the saved bitrate.
    let out = run_cli(&data, "--hw-encoder-tuning", json!({}));
    assert_eq!(out["operation"], "hw_encoder_tuning");
    assert_eq!(out["picture"]["height"], 720);
    assert_eq!(out["picture"]["width"], 1280);
    assert_eq!(out["software_bitrate_kbps"], 15000);

    // An explicit request still outranks the saved delivery.
    let out = run_cli(
        &data,
        "--hw-encoder-tuning",
        json!({"height": 360, "bitrate_kbps": 4000}),
    );
    assert_eq!(out["picture"]["height"], 360);
    assert_eq!(out["software_bitrate_kbps"], 4000);
}

#[test]
fn workload_scheduler_schedules_and_reports_status_over_the_cli() {
    let data = scratch_dir("scheduler-cli");
    let out = run_cli(
        &data,
        "--workload-scheduler",
        json!({"action": "schedule", "width": 1920, "height": 1080, "channels": 3}),
    );
    assert_eq!(out["operation"], "workload_scheduler");
    assert_eq!(out["action"], "schedule");

    // The host decides which accelerator is selected; the selection is one of
    // the product's own engines.
    let selected = out["selected"].as_str().expect("the selected engine");
    assert!(
        ["NPU", "GPU", "CPU", "DSP"].contains(&selected),
        "unknown selected engine {selected:?}"
    );

    // The schedule is a real tile plan over the real device inventory.
    let schedule = &out["schedule"];
    assert_eq!(schedule["engine"].as_str().expect("the schedule engine"), selected);
    assert!(schedule["total_dispatches"].as_u64().unwrap_or(0) > 0);
    assert!(schedule["per_sample_bytes"].as_u64().unwrap_or(0) > 0);
    let tiles = &schedule["tiles"];
    let columns = tiles["columns"].as_u64().expect("the tile columns");
    let tile_rows = tiles["rows"].as_u64().expect("the tile rows");
    assert!(columns >= 1 && tile_rows >= 1);
    assert_eq!(
        schedule["total_dispatches"].as_u64().unwrap(),
        columns * tile_rows,
        "the dispatch count is the tile count of the plan"
    );
    assert!(schedule["describe"].as_str().is_some_and(|d| !d.is_empty()));
    assert!(schedule["skipped"].is_array());

    // One placement per channel, each carrying the engine that holds it.
    let placements = out["placements"].as_array().expect("the placements");
    assert_eq!(placements.len(), 3);
    for placement in placements {
        assert!(placement["placed"].is_boolean());
        assert!(placement["engine"].as_str().is_some_and(|e| !e.is_empty()));
        assert!(placement["total_dispatches"].as_u64().unwrap_or(0) > 0);
    }

    // The status action reports the real device inventory.
    let status = run_cli(&data, "--workload-scheduler", json!({"action": "status"}));
    assert_eq!(status["operation"], "workload_scheduler");
    assert_eq!(status["action"], "status");
    let devices = &status["devices"];
    assert!(devices["accelerators"].as_array().is_some());
    assert!(devices["compute"].is_object());
    assert!(devices["dsp"].is_object());
    assert!(status["budget"].is_object());
}

#[test]
fn accel_kernels_scan_bind_and_dispatch_over_the_cli() {
    let data = scratch_dir("kernels-cli");

    // The scan is the product's own capability scan over the real devices.
    let scan = run_cli(&data, "--accel-kernels", json!({"action": "scan"}));
    assert_eq!(scan["operation"], "accel_kernels");
    assert_eq!(scan["action"], "scan");
    let engines = scan["engines"].as_array().expect("the engines array");
    assert!(!engines.is_empty(), "the scan found no engine");
    for engine in engines {
        assert!(engine["engine"].as_str().is_some_and(|e| !e.is_empty()));
        assert!(engine["present"].is_boolean());
        assert!(engine["eligible"].is_boolean());
    }
    assert!(scan["platform"].as_str().is_some_and(|p| !p.is_empty()));

    // The binding support matrix names every engine.
    let bind = run_cli(&data, "--accel-kernels", json!({"action": "bind"}));
    assert_eq!(bind["action"], "bind");
    assert!(bind["bindings"].as_array().is_some());
    assert!(bind["graph"].is_object());

    // The dispatch is a real tile dispatch of the product's own kernel, and
    // its receipt proves the result is deterministic.
    let dispatch = run_cli(
        &data,
        "--accel-kernels",
        json!({"action": "dispatch", "width": 64, "height": 48, "kernel": "lanczos3"}),
    );
    assert_eq!(dispatch["action"], "dispatch");
    assert_eq!(dispatch["kernel"], "Lanczos3");
    assert_eq!(dispatch["source"]["width"], 64);
    assert_eq!(dispatch["source"]["height"], 48);
    assert_eq!(dispatch["target"]["width"], 128);
    assert_eq!(dispatch["target"]["height"], 96);
    let receipt = &dispatch["receipt"];
    assert_eq!(receipt["deterministic"], true);
    let dispatches = receipt["dispatches"].as_array().expect("the dispatches");
    assert!(!dispatches.is_empty());
    for entry in dispatches {
        assert!(entry["id"].is_u64());
        assert!(entry["kernel"].as_str().is_some_and(|k| !k.is_empty()));
        assert!(entry["region"].is_object());
        assert!(entry["resident_bytes"].as_u64().unwrap_or(0) > 0);
    }
    assert!(receipt["output"]["bytes"].as_u64().unwrap_or(0) > 0);
    assert!(receipt["output"]["planes"].as_u64().unwrap_or(0) >= 1);
}

#[test]
fn codec_widgets_draw_both_widgets_and_run_commands_over_the_cli() {
    let data = scratch_dir("codec-widgets-cli");
    let out = run_cli(
        &data,
        "--codec-widgets",
        json!({
            "commands": [
                {"widget": "widget.disc-library.encoder-telemetry", "command": "renegotiate_encoder"},
                {"widget": "widget.disc-library.hdr-color", "command": "copy_colour_report"}
            ]
        }),
    );
    assert_eq!(out["operation"], "codec_widgets");
    assert!(out["stream"].is_null(), "no bitstream was presented");

    // Both widgets are drawn from real data: the telemetry widget from a real
    // in-process measurement of the product's own encoder, the colour widget
    // from the bitstream it was handed (none here, so it reports honestly).
    let state = &out["state"];
    let telemetry = &state["widget.disc-library.encoder-telemetry"];
    assert_eq!(telemetry["state"], "measured");
    let rows = rows_of(telemetry);
    let encoder_row = row_value(&rows, "encoder");
    assert!(encoder_row["value"].as_str().is_some_and(|v| !v.is_empty()));
    let accepted_row = row_value(&rows, "accepted");
    assert!(accepted_row["value"].as_str().is_some_and(|v| !v.is_empty()));

    let colour = &state["widget.disc-library.hdr-color"];
    assert!(colour["state"].as_str().is_some());
    let colour_rows = rows_of(colour);
    assert!(colour_rows
        .iter()
        .any(|row| row["field"] == "bit_depth" && row["value"].is_string()));

    // The encoder block is the real measurement: bytes the product's own
    // encoder wrote over the measurement frames.
    let encoder = &out["encoder"];
    assert!(encoder["measured_bytes"].as_u64().unwrap_or(0) > 0);
    assert!(encoder["measured_bitrate_kbps"].as_u64().unwrap_or(0) > 0);
    let measurement = &encoder["measurement"];
    assert!(measurement["frames"].as_u64().unwrap_or(0) > 0);
    assert!(measurement["width"].as_u64().unwrap_or(0) > 0);
    assert!(measurement["height"].as_u64().unwrap_or(0) > 0);

    // Both commands ran and reported their outcomes.
    let outcomes = out["outcomes"].as_array().expect("the outcomes");
    assert_eq!(outcomes.len(), 2);
    assert_eq!(outcomes[0]["command"], "renegotiate_encoder");
    assert_eq!(outcomes[0]["outcome"], "encoder_renegotiated");
    assert_eq!(outcomes[1]["command"], "copy_colour_report");
    assert_eq!(outcomes[1]["outcome"], "colour_report_copied");
    assert!(outcomes[1]["rows"].as_array().is_some());
}

#[test]
fn the_colour_widget_reports_a_real_av1_bitstream() {
    let data = scratch_dir("colour-report");
    // ffmpeg must be installed to produce the real AV1 bitstreams, as the
    // capture studio E2E requires it to verify media output.
    let cases = [
        ("rav1e-main.obu", "librav1e", "obu", "yuv420p", 0u64, "main"),
        ("rav1e-main.ivf", "librav1e", "ivf", "yuv420p", 0u64, "main"),
        ("libaom-main.obu", "libaom-av1", "obu", "yuv420p", 0u64, "main"),
        ("libaom-main.ivf", "libaom-av1", "ivf", "yuv420p", 0u64, "main"),
    ];
    let mut first_stream = None;
    for (filename, encoder, format, pix_fmt, expected_profile, expected_profile_name) in cases {
        let stream = data.join(filename);
        let mut args = vec![
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=128x96:rate=25",
            "-frames:v",
            "4",
            "-pix_fmt",
            pix_fmt,
            "-c:v",
            encoder,
        ];
        if encoder == "libaom-av1" {
            args.extend(["-cpu-used", "8"]);
        }
        args.extend(["-f", format]);
        let produced = Command::new("ffmpeg")
            .args(&args)
            .arg(&stream)
            .output()
            .expect("ffmpeg must be installed to produce the AV1 bitstream");
        assert!(
            produced.status.success(),
            "ffmpeg ({encoder} {format}) failed: {}",
            String::from_utf8_lossy(&produced.stderr)
        );
        assert!(std::fs::metadata(&stream).expect("the stream metadata").len() > 0);

        let stream_str = stream.to_str().expect("the path");
        // The colour widget parses the real stream and reports what it carries.
        let out = run_cli(&data, "--codec-widgets", json!({"stream": stream_str}));
        assert_eq!(out["stream"]["path"], stream_str);
        assert_eq!(out["stream"]["codec"], "av1");
        assert!(out["stream"]["bytes"].as_u64().unwrap_or(0) > 0);
        let seq = &out["stream"]["sequence_header"];
        assert!(seq.is_object(), "{filename}: sequence_header must not be null: {out}");
        assert_eq!(seq["profile"], expected_profile, "{filename}");
        assert_eq!(seq["profile_name"], expected_profile_name, "{filename}");
        assert_eq!(seq["bit_depth"], 8, "{filename}");
        assert_eq!(seq["width"], 128, "{filename}");
        assert_eq!(seq["height"], 96, "{filename}");
        assert_eq!(seq["monochrome"], false, "{filename}");
        assert_eq!(seq["chroma_subsampling_x"], true, "{filename}");
        assert_eq!(seq["chroma_subsampling_y"], true, "{filename}");
        assert!(seq["colour"].is_object(), "{filename}: colour config missing");

        let colour = &out["state"]["widget.disc-library.hdr-color"];
        assert_eq!(colour["state"], "declared", "{filename}: {colour}");
        let rows = rows_of(colour);
        assert_eq!(row_value(&rows, "bit_depth")["value"], "8 bits", "{filename}");
        for field in ["primaries", "transfer", "matrix", "signal_range"] {
            assert!(row_value(&rows, field)["value"].is_string(), "{filename} field {field}");
        }

        // `--hevc-av1-inspect` reads the same real .obu / .ivf bitstream cleanly.
        let inspect_out = run_cli_args(&data, &["--hevc-av1-inspect", stream_str]);
        assert!(
            inspect_out.status.success(),
            "--hevc-av1-inspect failed on {filename}: {}",
            String::from_utf8_lossy(&inspect_out.stderr)
        );
        let inspect: Value =
            serde_json::from_slice(&inspect_out.stdout).expect("valid inspect JSON");
        assert_eq!(inspect["codec"], "av1", "{filename}");
        assert_eq!(inspect["sequence_header"]["width"], 128, "{filename}");
        assert_eq!(inspect["sequence_header"]["height"], 96, "{filename}");
        assert_eq!(inspect["sequence_header"]["bit_depth"], 8, "{filename}");

        if first_stream.is_none() {
            first_stream = Some(stream);
        }
    }

    // The copy command hands the report back over the same path.
    let stream = first_stream.expect("at least one stream was tested");
    let copied = run_cli(
        &data,
        "--codec-widgets",
        json!({
            "stream": stream.to_str().expect("the path"),
            "commands": [
                {"widget": "widget.disc-library.hdr-color", "command": "copy_colour_report"}
            ]
        }),
    );
    let outcomes = copied["outcomes"].as_array().expect("the outcomes");
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0]["outcome"], "colour_report_copied");
    assert!(outcomes[0]["rows"].as_array().is_some());
}

#[test]
fn the_serve_rpc_drives_all_four_operations() {
    let data = scratch_dir("serve-rpc");
    enable_mcp_settings(&data);
    let (_child, port, key) = start_serve(&data);

    // Every new operation answers over the RPC.
    let tuning = tool_call(
        port,
        &key,
        "hw_encoder_tuning",
        json!({"action": "plan", "codec": "av1", "width": 640, "height": 360, "frame_rate": 24, "bitrate_kbps": 4000}),
    );
    assert_eq!(tuning["operation"], "hw_encoder_tuning");
    assert_eq!(tuning["action"], "plan");
    assert_eq!(tuning["codec_request"], "AV1");
    assert_eq!(tuning["picture"]["height"], 360);

    let scheduler = tool_call(
        port,
        &key,
        "workload_scheduler",
        json!({"action": "status"}),
    );
    assert_eq!(scheduler["operation"], "workload_scheduler");
    assert_eq!(scheduler["action"], "status");
    assert!(scheduler["devices"]["accelerators"].as_array().is_some());

    let kernels = tool_call(port, &key, "accel_kernels", json!({"action": "scan"}));
    assert_eq!(kernels["operation"], "accel_kernels");
    assert!(kernels["engines"].as_array().is_some());

    let widgets = tool_call(port, &key, "codec_widgets", json!({}));
    assert_eq!(widgets["operation"], "codec_widgets");
    assert_eq!(
        widgets["state"]["widget.disc-library.encoder-telemetry"]["state"],
        "measured"
    );

    // The RPC output is the CLI output for the same input: both paths drive
    // the same operation over the same saved settings. The live available
    // memory is the one field a second process legitimately reads differently.
    let cli_scheduler = run_cli(&data, "--workload-scheduler", json!({"action": "status"}));
    assert_eq!(
        without_live_memory(&scheduler),
        without_live_memory(&cli_scheduler),
        "the RPC and the CLI disagree"
    );
    let cli_kernels = run_cli(&data, "--accel-kernels", json!({"action": "scan"}));
    assert_eq!(kernels, cli_kernels, "the RPC and the CLI disagree");
}

/// Drop the one field a second process reads differently from the host.
fn without_live_memory(value: &Value) -> Value {
    let mut value = value.clone();
    if let Some(budget) = value.get_mut("budget").and_then(Value::as_object_mut) {
        budget.remove("system_available_bytes");
    }
    value
}

#[test]
fn a_refused_action_fails_on_both_the_cli_and_the_rpc() {
    let data = scratch_dir("refusal");

    // The CLI refuses an unknown action and names it.
    let failure = run_cli_failure(&data, "--hw-encoder-tuning", json!({"action": "bogus"}));
    assert!(failure.contains("Unknown action"), "the CLI refusal: {failure}");

    // The serve bridge refuses it too.
    enable_mcp_settings(&data);
    let (_child, port, key) = start_serve(&data);
    let result = rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name": "hw_encoder_tuning", "arguments": {"action": "bogus"}}),
    );
    assert_eq!(result["isError"], json!(true));
    let text = result["content"][0]["text"].as_str().expect("the refusal text");
    assert!(text.contains("Unknown action"), "the RPC refusal: {text}");

    // An invalid codec fails the same way on the CLI.
    let failure = run_cli_failure(&data, "--hw-encoder-tuning", json!({"codec": "prores"}));
    assert!(failure.contains("Unknown codec"), "the CLI refusal: {failure}");
}