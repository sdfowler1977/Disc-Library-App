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
    let key = std::fs::read_to_string(data_dir.join("server.key"))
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
    stream
        .read_to_string(&mut response)
        .expect("the reply reads");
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
    assert!(codec["pixel_format"]
        .as_str()
        .is_some_and(|p| !p.is_empty()));
    let bit_depth = codec["bit_depth"].as_u64().expect("the bit depth");
    assert!(
        bit_depth == 8 || bit_depth == 10,
        "unexpected bit depth {bit_depth}"
    );
    assert!(codec["rate_control"]
        .as_str()
        .is_some_and(|r| !r.is_empty()));
    assert!(codec["adjustments"].is_array());

    // The rate profile is the product's own: the ceiling is half again the
    // target and the buffer holds two seconds at the target rate.
    let rate = &out["rate"];
    let target = rate["target_bitrate_kbps"]
        .as_u64()
        .expect("the target rate");
    assert!(target > 0);
    assert_eq!(
        rate["max_bitrate_kbps"].as_u64().unwrap(),
        target + target / 2
    );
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
        ["NPU", "GPU", "GPU compute", "Vulkan", "CPU"].contains(&selected),
        "unknown selected engine {selected:?}"
    );

    // The schedule is a real tile plan over the real device inventory,
    // accounting for all 3 requested channels as leading slices.
    let schedule = &out["schedule"];
    assert_eq!(
        schedule["engine"].as_str().expect("the schedule engine"),
        selected
    );
    assert!(schedule["total_dispatches"].as_u64().unwrap_or(0) > 0);
    let three_ch_bytes = schedule["per_sample_bytes"].as_u64().unwrap_or(0);
    assert!(three_ch_bytes > 0);
    let tiles = &schedule["tiles"];
    let slices = tiles["slices"].as_u64().expect("the tile slices");
    let columns = tiles["columns"].as_u64().expect("the tile columns");
    let tile_rows = tiles["rows"].as_u64().expect("the tile rows");
    assert_eq!(slices, 3);
    assert!(columns >= 1 && tile_rows >= 1);
    assert_eq!(
        schedule["total_dispatches"].as_u64().unwrap(),
        slices * columns * tile_rows,
        "the dispatch count is slices * columns * rows of the plan"
    );
    assert!(schedule["describe"].as_str().is_some_and(|d| !d.is_empty()));
    assert!(schedule["skipped"].is_array());

    // Changing channels changes the actual scheduled tensor footprint and dispatch count.
    let one_ch = run_cli(
        &data,
        "--workload-scheduler",
        json!({"action": "schedule", "width": 1920, "height": 1080, "channels": 1}),
    );
    assert_eq!(one_ch["schedule"]["tiles"]["slices"], 1);
    assert_eq!(
        three_ch_bytes,
        one_ch["schedule"]["per_sample_bytes"].as_u64().unwrap() * 3
    );
    assert_eq!(
        schedule["total_dispatches"].as_u64().unwrap(),
        one_ch["schedule"]["total_dispatches"].as_u64().unwrap() * 3
    );

    // One placement per candidate engine class (NPU, GPU, CPU).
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
fn accel_kernels_receipt_pages_cover_each_tile_once() {
    let data = scratch_dir("kernel-pages");
    for (offset, length, next) in [(0, 128, Some(128)), (128, 128, Some(256)), (256, 68, None)] {
        let result = run_cli(
            &data,
            "--accel-kernels",
            json!({
                "action": "dispatch", "width":9, "height":9, "tile_width":1, "tile_height":1,
                "kernel":"nearest", "receipt_offset":offset
            }),
        );
        let receipt = &result["receipt"];
        assert_eq!(receipt["total_dispatches"], 324);
        assert_eq!(receipt["receipt_offset"], offset);
        assert_eq!(receipt["next_offset"], json!(next));
        let entries = receipt["dispatches"].as_array().unwrap();
        assert_eq!(entries.len(), length);
        for (i, item) in entries.iter().enumerate() {
            assert_eq!(item["id"], offset + i);
            assert_eq!(item["region"]["x"], (offset + i) % 18);
            assert_eq!(item["region"]["y"], (offset + i) / 18);
        }
    }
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
    assert!(accepted_row["value"]
        .as_str()
        .is_some_and(|v| !v.is_empty()));

    let colour = &state["widget.disc-library.hdr-color"];
    assert!(colour["state"].as_str().is_some());
    let colour_rows = rows_of(colour);
    assert!(colour_rows
        .iter()
        .any(|row| row["field"] == "bit_depth" && row["value"].is_string()));

    // The encoder block is the real measurement: bytes the product's own
    // encoder wrote over the measurement frames, converted accurately to kbps
    // (1 kbps = 1,000 bps).
    let encoder = &out["encoder"];
    let measured_bytes = encoder["measured_bytes"].as_u64().unwrap_or(0);
    let measured_kbps = encoder["measured_bitrate_kbps"].as_u64().unwrap_or(0);
    assert!(measured_bytes > 0);
    assert!(measured_kbps > 0);
    let measurement = &encoder["measurement"];
    let frames = measurement["frames"].as_u64().unwrap_or(0);
    assert!(frames > 0);
    assert!(measurement["width"].as_u64().unwrap_or(0) > 0);
    assert!(measurement["height"].as_u64().unwrap_or(0) > 0);
    let expected_kbps = (u128::from(measured_bytes) * 8 * 25 + u128::from(frames) * 500)
        / (u128::from(frames) * 1000);
    assert_eq!(
        u128::from(measured_kbps),
        expected_kbps,
        "measured_bitrate_kbps ({measured_kbps}) must equal rounded SI kbps ({expected_kbps}) for {measured_bytes} bytes over {frames} frames @ 25 fps"
    );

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
        (
            "libaom-main.obu",
            "libaom-av1",
            "obu",
            "yuv420p",
            0u64,
            "main",
        ),
        (
            "libaom-main.ivf",
            "libaom-av1",
            "ivf",
            "yuv420p",
            0u64,
            "main",
        ),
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
        assert!(
            std::fs::metadata(&stream)
                .expect("the stream metadata")
                .len()
                > 0
        );

        let stream_str = stream.to_str().expect("the path");
        // The colour widget parses the real stream and reports what it carries.
        let out = run_cli(&data, "--codec-widgets", json!({"stream": stream_str}));
        assert_eq!(out["stream"]["path"], stream_str);
        assert_eq!(out["stream"]["codec"], "av1");
        assert!(out["stream"]["bytes"].as_u64().unwrap_or(0) > 0);
        let seq = &out["stream"]["sequence_header"];
        assert!(
            seq.is_object(),
            "{filename}: sequence_header must not be null: {out}"
        );
        assert_eq!(seq["profile"], expected_profile, "{filename}");
        assert_eq!(seq["profile_name"], expected_profile_name, "{filename}");
        assert_eq!(seq["bit_depth"], 8, "{filename}");
        assert_eq!(seq["width"], 128, "{filename}");
        assert_eq!(seq["height"], 96, "{filename}");
        assert_eq!(seq["monochrome"], false, "{filename}");
        assert_eq!(seq["chroma_subsampling_x"], true, "{filename}");
        assert_eq!(seq["chroma_subsampling_y"], true, "{filename}");
        assert!(
            seq["colour"].is_object(),
            "{filename}: colour config missing"
        );

        let colour = &out["state"]["widget.disc-library.hdr-color"];
        assert_eq!(colour["state"], "declared", "{filename}: {colour}");
        let rows = rows_of(colour);
        assert_eq!(
            row_value(&rows, "bit_depth")["value"],
            "8 bits",
            "{filename}"
        );
        for field in ["primaries", "transfer", "matrix", "signal_range"] {
            assert!(
                row_value(&rows, field)["value"].is_string(),
                "{filename} field {field}"
            );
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
    assert!(
        failure.contains("Unknown action"),
        "the CLI refusal: {failure}"
    );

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
    let text = result["content"][0]["text"]
        .as_str()
        .expect("the refusal text");
    // The wire schema rejects unknown enum values before engine dispatch.
    assert_eq!(text, r#"Invalid action: "bogus""#);

    // An invalid codec fails the same way on the CLI.
    let failure = run_cli_failure(&data, "--hw-encoder-tuning", json!({"codec": "prores"}));
    assert!(
        failure.contains("Unknown codec"),
        "the CLI refusal: {failure}"
    );
}

#[test]
fn strict_json_validation_and_cpu_preferred_honored_hold_across_cli_and_rpc() {
    let data = scratch_dir("strict-json");
    enable_mcp_settings(&data);
    let (_child, port, key) = start_serve(&data);

    let invalid_cases: &[(&str, &str, Value)] = &[
        (
            "--hw-encoder-tuning",
            "hw_encoder_tuning",
            json!({"action": 123}),
        ),
        (
            "--hw-encoder-tuning",
            "hw_encoder_tuning",
            json!({"codec": true}),
        ),
        (
            "--hw-encoder-tuning",
            "hw_encoder_tuning",
            json!({"hardware": "yes"}),
        ),
        (
            "--hw-encoder-tuning",
            "hw_encoder_tuning",
            json!({"width": "bad"}),
        ),
        (
            "--hw-encoder-tuning",
            "hw_encoder_tuning",
            json!({"width": 0, "height": 0}),
        ),
        (
            "--hw-encoder-tuning",
            "hw_encoder_tuning",
            json!({"bogus_field": 1}),
        ),
        (
            "--workload-scheduler",
            "workload_scheduler",
            json!({"action": 123}),
        ),
        (
            "--workload-scheduler",
            "workload_scheduler",
            json!({"width": "bad"}),
        ),
        (
            "--workload-scheduler",
            "workload_scheduler",
            json!({"width": 0, "height": 0}),
        ),
        (
            "--workload-scheduler",
            "workload_scheduler",
            json!({"bogus_field": 1}),
        ),
        (
            "--workload-scheduler",
            "workload_scheduler",
            json!({"preferred": "dsp"}),
        ),
        (
            "--workload-scheduler",
            "workload_scheduler",
            json!({"preferred": 123}),
        ),
        ("--accel-kernels", "accel_kernels", json!({"action": 123})),
        ("--accel-kernels", "accel_kernels", json!({"width": "bad"})),
        (
            "--accel-kernels",
            "accel_kernels",
            json!({"width": 0, "height": 0}),
        ),
        ("--accel-kernels", "accel_kernels", json!({"tile_width": 0})),
        (
            "--accel-kernels",
            "accel_kernels",
            json!({"bogus_field": 1}),
        ),
        ("--codec-widgets", "codec_widgets", json!({"stream": 123})),
        (
            "--codec-widgets",
            "codec_widgets",
            json!({"commands": "not-an-array"}),
        ),
        (
            "--codec-widgets",
            "codec_widgets",
            json!({"bogus_field": 1}),
        ),
        ("--codec-widgets", "codec_widgets", json!({"width": 0})),
    ];

    for (flag, tool, payload) in invalid_cases {
        let cli_err = run_cli_failure(&data, flag, payload.clone());
        assert!(!cli_err.is_empty(), "{flag} {payload} must print an error");

        let rpc = rpc_call(
            port,
            &key,
            "tools/call",
            json!({"name": tool, "arguments": payload}),
        );
        assert_eq!(
            rpc["isError"],
            json!(true),
            "RPC {tool} {payload} must set isError=true, got: {rpc}"
        );
    }

    // CPU preference is honored when selected.
    let cpu_sched = run_cli(&data, "--workload-scheduler", json!({"preferred": "cpu"}));
    assert_eq!(cpu_sched["selected"], "CPU");
    assert_eq!(cpu_sched["schedule"]["engine"], "CPU");
    assert_eq!(cpu_sched["schedule"]["preferred_honored"], true);
    let rpc_cpu = tool_call(
        port,
        &key,
        "workload_scheduler",
        json!({"preferred": "cpu"}),
    );
    assert_eq!(rpc_cpu["schedule"]["preferred_honored"], true);
}

#[test]
fn accel_kernels_uses_square_saved_tile_not_halo_and_allows_unbounded_dimensions() {
    let data = scratch_dir("accel-tile-unbounded");
    let set_tile = run_cli_args(&data, &["--settings-set", "accelerator_tile=300"]);
    assert!(set_tile.status.success());
    let set_halo = run_cli_args(&data, &["--settings-set", "accelerator_halo=24"]);
    assert!(set_halo.status.success());

    // Source 200x200 -> Target 400x400; saved tile 300 with halo 24 must yield 300x300, never 300x24.
    let dispatch = run_cli(
        &data,
        "--accel-kernels",
        json!({"action": "dispatch", "width": 200, "height": 200}),
    );
    assert_eq!(dispatch["tile"]["width"], 300);
    assert_eq!(dispatch["tile"]["height"], 300);

    // Dimensions above 8192 succeed cleanly per UpperBound::Unbounded.
    let large_bind = run_cli(
        &data,
        "--accel-kernels",
        json!({"action": "bind", "width": 9000, "height": 240}),
    );
    assert_eq!(large_bind["graph"]["stages"][0]["target_width"], 18000);
    assert_eq!(large_bind["graph"]["stages"][0]["target_height"], 480);
}

#[test]
fn av1_iso_bmff_mp4_parses_while_header_only_ivf_garbage_and_mkv_fail_cleanly() {
    let data = scratch_dir("mp4-and-rejections");

    // 1. Real ffmpeg-muxed AV1 ISO-BMFF .mp4 parses cleanly across --hevc-av1-inspect and --codec-widgets.
    let av1_mp4 = data.join("real-av1.mp4");
    let produced = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=128x96:rate=25",
            "-frames:v",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libaom-av1",
            "-cpu-used",
            "8",
        ])
        .arg(&av1_mp4)
        .output()
        .expect("ffmpeg produces AV1 MP4");
    assert!(
        produced.status.success(),
        "ffmpeg AV1 MP4 failed: {}",
        String::from_utf8_lossy(&produced.stderr)
    );
    let av1_mp4_str = av1_mp4.to_str().unwrap();
    let inspect_out = run_cli_args(&data, &["--hevc-av1-inspect", av1_mp4_str]);
    assert!(
        inspect_out.status.success(),
        "--hevc-av1-inspect failed on AV1 MP4: {}",
        String::from_utf8_lossy(&inspect_out.stderr)
    );
    let inspect: Value = serde_json::from_slice(&inspect_out.stdout).unwrap();
    assert_eq!(inspect["codec"], "av1");
    assert_eq!(inspect["sequence_header"]["width"], 128);
    assert_eq!(inspect["sequence_header"]["height"], 96);
    assert_eq!(inspect["sequence_header"]["bit_depth"], 8);

    let widget_mp4 = run_cli(&data, "--codec-widgets", json!({"stream": av1_mp4_str}));
    assert_eq!(widget_mp4["stream"]["codec"], "av1");
    assert_eq!(widget_mp4["stream"]["sequence_header"]["width"], 128);
    assert_eq!(widget_mp4["stream"]["sequence_header"]["height"], 96);

    // 2. Non-AV1/HEVC MP4 (H.264) fails cleanly with rc=1.
    let h264_mp4 = data.join("h264.mp4");
    let produced_h264 = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=128x96:rate=25",
            "-frames:v",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
        ])
        .arg(&h264_mp4)
        .output()
        .expect("ffmpeg produces H.264 MP4");
    if produced_h264.status.success() {
        let h264_str = h264_mp4.to_str().unwrap();
        assert!(!run_cli_args(&data, &["--hevc-av1-inspect", h264_str])
            .status
            .success());
        run_cli_failure(&data, "--codec-widgets", json!({"stream": h264_str}));
    }

    // 3. Header-only IVF (32-byte DKIF + AV01 header with 0 frames) fails cleanly with rc=1.
    let header_ivf = data.join("header-only.ivf");
    let mut ivf_bytes = Vec::new();
    ivf_bytes.extend_from_slice(b"DKIF");
    ivf_bytes.extend_from_slice(&0u16.to_le_bytes());
    ivf_bytes.extend_from_slice(&32u16.to_le_bytes());
    ivf_bytes.extend_from_slice(b"AV01");
    ivf_bytes.extend_from_slice(&128u16.to_le_bytes());
    ivf_bytes.extend_from_slice(&96u16.to_le_bytes());
    ivf_bytes.extend_from_slice(&25u32.to_le_bytes());
    ivf_bytes.extend_from_slice(&1u32.to_le_bytes());
    ivf_bytes.extend_from_slice(&0u32.to_le_bytes());
    ivf_bytes.extend_from_slice(&0u32.to_le_bytes());
    std::fs::write(&header_ivf, &ivf_bytes).unwrap();
    let header_ivf_str = header_ivf.to_str().unwrap();
    assert!(
        !run_cli_args(&data, &["--hevc-av1-inspect", header_ivf_str])
            .status
            .success()
    );
    run_cli_failure(&data, "--codec-widgets", json!({"stream": header_ivf_str}));

    // 4. 1 KB garbage and leading 0x00 fail cleanly with rc=1.
    let garbage_path = data.join("garbage.bin");
    let garbage: Vec<u8> = (0..1024u32)
        .map(|i| ((i.wrapping_mul(1664525).wrapping_add(1013904223)) >> 16) as u8)
        .collect();
    std::fs::write(&garbage_path, &garbage).unwrap();
    let garbage_str = garbage_path.to_str().unwrap();
    assert!(!run_cli_args(&data, &["--hevc-av1-inspect", garbage_str])
        .status
        .success());
    run_cli_failure(&data, "--codec-widgets", json!({"stream": garbage_str}));

    let zeros_path = data.join("zeros.bin");
    std::fs::write(&zeros_path, vec![0u8; 1024]).unwrap();
    let zeros_str = zeros_path.to_str().unwrap();
    assert!(!run_cli_args(&data, &["--hevc-av1-inspect", zeros_str])
        .status
        .success());
    run_cli_failure(&data, "--codec-widgets", json!({"stream": zeros_str}));

    // 5. MKV/WebM returns a clear container error rather than "forbidden bit".
    let mkv_path = data.join("clip.mkv");
    let produced_mkv = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=128x96:rate=25",
            "-frames:v",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libaom-av1",
            "-cpu-used",
            "8",
        ])
        .arg(&mkv_path)
        .output()
        .expect("ffmpeg produces MKV");
    assert!(produced_mkv.status.success());
    let mkv_str = mkv_path.to_str().unwrap();
    let mkv_inspect = run_cli_args(&data, &["--hevc-av1-inspect", mkv_str]);
    assert!(!mkv_inspect.status.success());
    let mkv_err = String::from_utf8_lossy(&mkv_inspect.stderr);
    assert!(
        mkv_err.contains("Matroska/WebM"),
        "expected clear MKV/WebM error, got: {mkv_err}"
    );
    assert!(
        !mkv_err.contains("forbidden bit"),
        "must not report forbidden bit on MKV: {mkv_err}"
    );
    let mkv_widget_err = run_cli_failure(&data, "--codec-widgets", json!({"stream": mkv_str}));
    assert!(mkv_widget_err.contains("Matroska/WebM"));
}

#[test]
fn relocated_binary_runs_without_on_disk_design_tree() {
    struct TempReloc(PathBuf);
    impl Drop for TempReloc {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let reloc = TempReloc(
        std::env::temp_dir().join(format!("dl-reloc-codec-widgets-{}", std::process::id())),
    );
    let _ = std::fs::remove_dir_all(&reloc.0);
    let data_dir = reloc.0.join("data");
    std::fs::create_dir_all(&data_dir).expect("create temp reloc dir");
    let copied_bin = reloc.0.join("disc-library");
    std::fs::copy(BIN, &copied_bin).expect("copy binary to temp dir");
    assert!(
        !reloc.0.join("design").exists(),
        "relocated directory must hold no design/ tree"
    );

    // Produce a real AV1 bitstream in the relocated directory for --hevc-av1-inspect.
    let av1_ivf = reloc.0.join("sample.ivf");
    let produced = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=128x96:rate=25",
            "-frames:v",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libaom-av1",
            "-cpu-used",
            "8",
        ])
        .arg(&av1_ivf)
        .output()
        .expect("ffmpeg produces sample.ivf");
    assert!(produced.status.success());

    // 1. CLI commands and all 4 operations run cleanly (exit 0) from cwd with no design/.
    for args in [
        vec!["--drives"],
        vec!["--settings-get", "render.bitrate_kbps"],
        vec!["--hevc-av1-inspect", av1_ivf.to_str().unwrap()],
        vec!["--hw-encoder-tuning", "{}"],
        vec!["--workload-scheduler", "{}"],
        vec!["--accel-kernels", "{}"],
        vec!["--codec-widgets", "{}"],
    ] {
        let out = Command::new(&copied_bin)
            .current_dir(&reloc.0)
            .env("DISC_LIBRARY_DATA", &data_dir)
            .args(&args)
            .output()
            .expect("relocated binary runs");
        assert!(
            out.status.success(),
            "relocated {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 2. Relocated --serve runs cleanly and answers RPC calls without design/.
    enable_mcp_settings(&data_dir);
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut child = ChildGuard(
        Command::new(&copied_bin)
            .current_dir(&reloc.0)
            .env("DISC_LIBRARY_DATA", &data_dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("relocated --serve spawns"),
    );
    let mut line = String::new();
    BufReader::new(child.0.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert!(line.contains("/mcp"), "relocated --serve output: {line:?}");
    let key = std::fs::read_to_string(data_dir.join("server.key"))
        .unwrap()
        .trim()
        .to_owned();
    let widgets = tool_call(port, &key, "codec_widgets", json!({}));
    assert_eq!(widgets["operation"], "codec_widgets");
}

#[test]
fn real_av1_and_hevc_hdr10_light_levels_parse_to_exact_nits() {
    let data = scratch_dir("hdr10-light-levels");

    // 1. Real libx265 HDR10 Annex-B stream with Mastering Display (1000 nits max, 0.005 nits min)
    // and Content Light Level (MaxCLL 1000 nits, MaxFALL 400 nits).
    let hevc_hdr = data.join("hdr10.hevc");
    let x265_out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=128x96:rate=25",
            "-frames:v",
            "2",
            "-pix_fmt",
            "yuv420p10le",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "smpte2084",
            "-colorspace",
            "bt2020nc",
            "-c:v",
            "libx265",
            "-x265-params",
            "log-level=error:hdr10=1:repeat-headers=1:master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,50):max-cll=1000,400",
        ])
        .arg(&hevc_hdr)
        .output()
        .expect("ffmpeg libx265 runs");
    assert!(
        x265_out.status.success(),
        "libx265 HDR10 failed: {}",
        String::from_utf8_lossy(&x265_out.stderr)
    );
    let hevc_str = hevc_hdr.to_str().unwrap();
    let hevc_widgets = run_cli(&data, "--codec-widgets", json!({"stream": hevc_str}));
    let hevc_colour = &hevc_widgets["state"]["widget.disc-library.hdr-color"];
    assert_eq!(hevc_colour["state"], "high_dynamic_range");
    let hevc_rows = rows_of(hevc_colour);
    assert_eq!(
        row_value(&hevc_rows, "max_content_light_level")["value"],
        "1000 nits"
    );
    assert_eq!(
        row_value(&hevc_rows, "max_frame_average_light_level")["value"],
        "400 nits"
    );
    assert_eq!(
        row_value(&hevc_rows, "mastering_display_max_luminance")["value"],
        "1000 nits"
    );
    assert_eq!(
        row_value(&hevc_rows, "mastering_display_min_luminance")["value"],
        "0 nits"
    );

    // 2. Real libsvtav1 HDR10 IVF stream (when libsvtav1 is compiled into ffmpeg).
    let encoders = Command::new("ffmpeg")
        .arg("-encoders")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    if encoders.contains("libsvtav1") {
        let av1_hdr = data.join("svt-hdr10.ivf");
        let svt_out = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=128x96:rate=25",
                "-frames:v",
                "2",
                "-pix_fmt",
                "yuv420p10le",
                "-color_primaries",
                "bt2020",
                "-color_trc",
                "smpte2084",
                "-colorspace",
                "bt2020nc",
                "-c:v",
                "libsvtav1",
                "-svtav1-params",
                "enable-hdr=1:mastering-display=G(0.265,0.690)B(0.150,0.060)R(0.680,0.320)WP(0.3127,0.3290)L(1000.0,0.005):content-light=1000,400",
            ])
            .arg(&av1_hdr)
            .output()
            .expect("ffmpeg libsvtav1 runs");
        assert!(
            svt_out.status.success(),
            "libsvtav1 HDR10 failed: {}",
            String::from_utf8_lossy(&svt_out.stderr)
        );
        let av1_str = av1_hdr.to_str().unwrap();
        let av1_widgets = run_cli(&data, "--codec-widgets", json!({"stream": av1_str}));
        let av1_colour = &av1_widgets["state"]["widget.disc-library.hdr-color"];
        assert_eq!(av1_colour["state"], "high_dynamic_range");
        let av1_rows = rows_of(av1_colour);
        assert_eq!(
            row_value(&av1_rows, "max_content_light_level")["value"],
            "1000 nits"
        );
        assert_eq!(
            row_value(&av1_rows, "max_frame_average_light_level")["value"],
            "400 nits"
        );
        assert_eq!(
            row_value(&av1_rows, "mastering_display_max_luminance")["value"],
            "1000 nits"
        );
        assert_eq!(
            row_value(&av1_rows, "mastering_display_min_luminance")["value"],
            "0 nits"
        );
    }
}
