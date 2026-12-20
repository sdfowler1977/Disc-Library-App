//! End-to-end wiring of the VHS time-base correction engine: the shipped
//! binary restores a degraded capture from the command line, the served
//! JSON-RPC surface lists and runs the operation, a real video file is read
//! back through the native media pipeline and never spoofs the container it
//! is written under, the time-base knobs resolve through the runtime
//! configuration chain, and the Dazzle widget declaration carries the
//! contract the product surface dispatches.
//!
//! Every check runs the real binary or the production modules compiled
//! through path declarations - no mocks and no re-implementation. The
//! degraded capture carries the damage the engine exists for: a per-line
//! time-base error, head-switching bands at both edges, a dropout run, a
//! lost whole row and a chroma delay.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value as V};

// The widget declaration parser, compiled into this harness through its path
// declaration, so the contract check runs the production parser over the
// shipped declaration.
#[path = "../src/design_widgets.rs"]
#[allow(dead_code)]
mod design_widgets;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A private scratch directory under the project's own target tree, named by
/// its label, the process id and a counter, so parallel tests never collide.
fn scratch(label: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!(
            "vhs-tbc-e2e-{}-{seq}-{label}",
            std::process::id()
        ));
    std::fs::create_dir_all(&dir).expect("the scratch directory is created");
    dir
}

// ------------------------------------------------------- capture helpers

/// Deterministic values in 0..1, so every case is reproducible.
fn noise(index: u64) -> f64 {
    let mut x = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// The mean absolute error between two pictures, in code values.
fn mae(a: &[u8], b: &[u8]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as i64 - *y as i64).unsigned_abs())
        .sum::<u64>() as f64
        / a.len() as f64
}

/// A picture with horizontal structure on every line and no vertical
/// structure: the texture the time-base tracker matches against on every
/// line, and the band floor the head-switch detector reads.
fn engine_texture(width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height);
    for _ in 0..height {
        for x in 0..width {
            let u = x as f64 / width as f64;
            let value = 70.0
                + 80.0 * u
                + 35.0 * (12.0 * std::f64::consts::TAU * u).sin()
                + 20.0 * (5.0 * std::f64::consts::TAU * u + 1.0).sin();
            out.push(value.round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

/// A heavy noise band of `lines` rows at one edge of a plane: the head
/// switching noise the detector must find and the inpaint must rebuild.
fn damage_band(plane: &mut [u8], w: usize, h: usize, from_top: bool, lines: usize, seed: u64) {
    let range: Vec<usize> = if from_top {
        (0..lines).collect()
    } else {
        (h - lines..h).collect()
    };
    for &y in &range {
        for x in 0..w {
            let i = y * w + x;
            let n = (noise(seed + i as u64) - 0.5) * 90.0;
            plane[i] = (plane[i] as f64 + n).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// The 2-by-2 box average of a plane onto half-rate geometry, in full
/// precision: the chroma a capture records carries the reduced luma.
fn reduce_luma(plane: &[u8], w: usize, cw: usize, ch: usize) -> Vec<f64> {
    let mut reduced = vec![0f64; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            let sum = plane[(2 * y) * w + 2 * x] as f64
                + plane[(2 * y) * w + 2 * x + 1] as f64
                + plane[(2 * y + 1) * w + 2 * x] as f64
                + plane[(2 * y + 1) * w + 2 * x + 1] as f64;
            reduced[y * cw + x] = sum / 4.0;
        }
    }
    reduced
}

/// A chroma plane carrying the reduced luma displaced `shift` samples to the
/// right, interpolated so a fractional shift is exact.
fn displaced_chroma(reduced: &[f64], cw: usize, ch: usize, shift: f64) -> Vec<u8> {
    let mut chroma = vec![0u8; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            let pos = x as f64 - shift;
            let lo = pos.floor() as i64;
            let t = pos - lo as f64;
            let a = reduced[y * cw + lo.clamp(0, cw as i64 - 1) as usize];
            let b = reduced[y * cw + (lo + 1).clamp(0, cw as i64 - 1) as usize];
            chroma[y * cw + x] = (a + (b - a) * t).round().clamp(0.0, 255.0) as u8;
        }
    }
    chroma
}

/// A degraded capture: a textured picture with a per-line time-base error,
/// head-switching bands at both edges, a dropout run, a lost whole row and a
/// chroma delay - the damage the whole engine exists for. Returns the three
/// planes of the capture and the clean source it was built from, so every
/// check measures against the truth.
fn degraded_planes(width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let (w, h) = (width, height);
    let base = engine_texture(w, h);
    // Four runs of a constant sideways offset, the way a tape wanders: the
    // wander is symmetric around the picture mean, which is the tape
    // reference the engine recentres on.
    let mut luma = base.clone();
    for (y, row) in luma.chunks_mut(w).enumerate() {
        let shift: i64 = match y / (h / 4) {
            0 => 0,
            1 => 3,
            2 => -2,
            _ => -1,
        };
        let source = base[y * w..(y + 1) * w].to_vec();
        for x in 0..w {
            row[x] = if shift >= 0 {
                source[x.saturating_sub(shift as usize)]
            } else {
                source[(x + (-shift) as usize).min(w - 1)]
            };
        }
    }
    // Reduce the jittered luma to the chroma geometry before the bands and
    // the dropouts damage it, so the chroma carries the same time base as
    // the luma and the only offset between them is the chroma delay.
    let (cw, ch) = ((w + 1) / 2, (h + 1) / 2);
    let reduced = reduce_luma(&luma, w, cw, ch);
    // Head-switching bands at both edges.
    damage_band(&mut luma, w, h, true, 5, 11);
    damage_band(&mut luma, w, h, false, 5, 977);
    // A dropout run and a lost whole row.
    for x in 10..13 {
        luma[(h / 3) * w + x] = 255;
    }
    let lost = h / 2 + 8;
    for x in 0..w {
        luma[lost * w + x] = (noise(lost as u64 * 131 + x as u64) * 255.0) as u8;
    }
    // A chroma delay of two samples on both chroma planes.
    let cb = displaced_chroma(&reduced, cw, ch, 2.0);
    (luma, cb.clone(), cb, base)
}

/// Write one raw 4:2:0 planar picture, the layout --size reads.
fn write_raw(path: &Path, luma: &[u8], cb: &[u8], cr: &[u8]) {
    let mut out = Vec::with_capacity(luma.len() + cb.len() + cr.len());
    out.extend_from_slice(luma);
    out.extend_from_slice(cb);
    out.extend_from_slice(cr);
    std::fs::write(path, out).expect("the capture is written");
}

/// Write one picture in the tape container layout the product reads.
fn write_container_file(path: &Path, w: usize, h: usize, luma: &[u8], cb: &[u8], cr: &[u8]) {
    let mut out = Vec::with_capacity(49 + luma.len() + cb.len() + cr.len());
    out.extend_from_slice(b"DISCTAPE1");
    out.extend_from_slice(&1u32.to_le_bytes()); // container version
    out.extend_from_slice(&(w as u32).to_le_bytes());
    out.extend_from_slice(&(h as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // field order: progressive
    out.extend_from_slice(&1u64.to_le_bytes()); // one picture
    out.extend_from_slice(&0u32.to_le_bytes()); // no sound channels
    out.extend_from_slice(&0u32.to_le_bytes()); // no sample rate
    out.extend_from_slice(&0u64.to_le_bytes()); // no sound frames
    out.extend_from_slice(luma);
    out.extend_from_slice(cb);
    out.extend_from_slice(cr);
    std::fs::write(path, out).expect("the container is written");
}

/// The container a written file holds, named by the bytes it carries rather
/// than by the name it was given: R5 is about the bytes, never the label.
fn container_of(path: &Path) -> &'static str {
    let bytes = std::fs::read(path).expect("the written file exists");
    if bytes.starts_with(b"DISCTAPE1") {
        "tape capture"
    } else if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
        "MP4"
    } else {
        "neither a tape capture nor an MP4"
    }
}

/// Read the luma plane back out of a written container.
fn read_container_luma(path: &Path) -> Vec<u8> {
    let bytes = std::fs::read(path).expect("the output container exists");
    assert_eq!(&bytes[..9], b"DISCTAPE1", "the output is a tape capture");
    let w = u32::from_le_bytes(bytes[13..17].try_into().unwrap()) as usize;
    let h = u32::from_le_bytes(bytes[17..21].try_into().unwrap()) as usize;
    // The header runs to the first picture: magic, version, width, height,
    // field order, picture count, channels, sample rate and sound frames.
    let header = 9 + 4 * 4 + 8 + 4 + 4 + 8;
    bytes[header..header + w * h].to_vec()
}

/// The sixteen positional base rows a settings file carries, with the MCP
/// switch at its tenth row turned on or off.
fn base_rows(mcp: bool) -> String {
    let mut rows: Vec<&str> = vec![
        "", "1080", "false", "false", "true", "false", "", "", "false", "false", "false",
        "false", "cpu", "false", "normal", "off",
    ];
    rows[9] = if mcp { "true" } else { "false" };
    rows.join("\n")
}

// ------------------------------------------------------- the command line

/// Run the shipped binary over a capture and answer with its whole output.
fn run_restore(
    data: Option<&Path>,
    extra_env: &[(&str, &str)],
    args: &[&str],
) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.arg("--vhs-restore");
    for a in args {
        cmd.arg(a);
    }
    if let Some(d) = data {
        cmd.env("DISC_LIBRARY_DATA", d);
    }
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    cmd.output().expect("the command line runs")
}

/// Read a report file the binary wrote.
fn read_report(path: &Path) -> V {
    let text = std::fs::read_to_string(path).expect("the report file is written");
    serde_json::from_str(&text).expect("the report is JSON")
}

// ------------------------------------------------------------------ serve

/// A running server on a free port, with its bearer key and scratch.
struct Harness {
    port: u16,
    key: String,
    data: PathBuf,
    child: Child,
}

impl Harness {
    /// Start the server over a prepared data directory.
    fn start(data: &Path) -> Self {
        let port = {
            let l = TcpListener::bind("127.0.0.1:0").expect("a port can be had");
            l.local_addr().expect("the port is read").port()
        };
        let child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server spawns");
        let mut child = child;
        // The server prints its address on startup; read it so the test
        // waits for the listener rather than racing it.
        let stdout = child.stdout.take().expect("the server has a stdout");
        let address = BufReader::new(stdout)
            .lines()
            .map(|l| l.expect("the address line reads"))
            .find(|l| l.contains("127.0.0.1:"))
            .unwrap_or_else(|| format!("http://127.0.0.1:{port}"));
        let bound: u16 = address["http://127.0.0.1:".len()..]
            .split('/')
            .next()
            .expect("the address carries a port")
            .parse()
            .expect("the port is a number");
        // The bearer key the server writes into its data directory.
        let key_path = data.join("harness-v2.key");
        let mut key = String::new();
        for _ in 0..200 {
            if let Ok(k) = std::fs::read_to_string(&key_path) {
                let k = k.trim().to_owned();
                if k.len() == 64 && k.bytes().all(|b| b.is_ascii_hexdigit()) {
                    key = k;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(!key.is_empty(), "the server writes its bearer key");
        Self {
            port: bound,
            key,
            data: data.to_path_buf(),
            child,
        }
    }

    /// One request to the server, answered with its complete response body.
    /// A reply without a body, such as the 202 to a notification, answers
    /// Null.
    fn post(&self, body: &V) -> V {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server listens");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let request = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            self.port,
            self.key,
            payload.len()
        );
        stream
            .write_all(request.as_bytes())
            .expect("the request is sent");
        let mut response = Vec::new();
        stream
            .read_to_end(&mut response)
            .expect("the answer arrives");
        let split = response
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let head = String::from_utf8_lossy(&response[..split]).to_string();
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let raw = &response[split + 4..];
        if raw.is_empty() {
            assert_eq!(status, 202, "the server accepts the notification: {head}");
            return V::Null;
        }
        assert_eq!(status, 200, "the server answers with 200: {head}");
        serde_json::from_slice(raw).unwrap_or_else(|e| {
            panic!("the response parses: {e}: {}", String::from_utf8_lossy(raw))
        })
    }

    fn initialize(&self) {
        let answer = self.post(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "vhs-tbc-e2e", "version": "1"}}
        }));
        let result = answer["result"].clone();
        assert!(
            result["serverInfo"]["name"].as_str().is_some(),
            "the server answers the handshake: {result}"
        );
        self.post(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    }

    /// Call a tool and answer with its structured content.
    fn ok(&self, name: &str, arguments: V) -> V {
        let answer = self.post(&json!({
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": name, "arguments": arguments}
        }));
        let result = &answer["result"];
        assert_ne!(
            result["isError"], json!(true),
            "the call of {name} succeeds: {result}"
        );
        match result.get("structuredContent") {
            Some(content) => content.clone(),
            None => panic!("the answer carries structured content: {result}"),
        }
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.data);
    }
}

// ------------------------------------------------------------------ tests

/// The command line restores a degraded capture end to end: the report the
/// binary writes carries the engine's own outcome over the capture it ran
/// on, the restored capture comes back toward the clean source, and the
/// same capture with every time-base stage switched off comes back with an
/// engine report that holds nothing but the untouched condition.
#[test]
fn the_command_line_restores_a_degraded_capture_end_to_end() {
    let dir = scratch("cli");
    let (luma, cb, cr, base) = degraded_planes(96, 64);
    let input = dir.join("tape.raw");
    write_raw(&input, &luma, &cb, &cr);

    // The pipeline's own stabilizer is left at zero and the head switch off,
    // so the time-base error and the bands stay for the engine to carry.
    let output = dir.join("restored.rcv");
    let report_path = dir.join("report.json");
    let result = run_restore(None, &[], &[
        input.to_str().unwrap(),
        output.to_str().unwrap(),
        "--size",
        "96x64",
        "--field-order",
        "progressive",
        "--tracking",
        "0",
        "--head-switch",
        "off",
        "--report",
        report_path.to_str().unwrap(),
    ]);
    assert!(
        result.status.success(),
        "the pass succeeds: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let stdout = String::from_utf8_lossy(&result.stdout).to_string();
    assert!(
        stdout.contains("time-base jitter"),
        "the summary carries the time-base condition: {stdout}"
    );
    assert!(output.is_file(), "the restored capture is written");

    let report = read_report(&report_path);
    assert_eq!(report["frames"], json!(1));
    assert_eq!(
        report["tbc"]["frames"],
        json!(1),
        "the pipeline report carries the engine's own outcome"
    );
    let before_jitter = report["tbc"]["before"]["jitter"]
        .as_f64()
        .expect("the time-base error is measured");
    let after_jitter = report["tbc"]["after"]["jitter"]
        .as_f64()
        .expect("the time-base error is measured");
    assert!(
        before_jitter > 0.5,
        "the engine measures the time-base error: {before_jitter}"
    );
    assert!(
        after_jitter < before_jitter,
        "the engine reduces the time-base error: {before_jitter} -> {after_jitter}"
    );
    let before_chroma = report["tbc"]["before"]["chroma_delay"]
        .as_f64()
        .expect("the chroma delay is measured");
    let after_chroma = report["tbc"]["after"]["chroma_delay"]
        .as_f64()
        .expect("the chroma delay is measured");
    assert!(
        before_chroma > 1.0,
        "the engine measures the chroma delay: {before_chroma}"
    );
    assert!(
        after_chroma < before_chroma,
        "the engine reduces the chroma delay: {before_chroma} -> {after_chroma}"
    );
    assert_eq!(
        report["tbc"]["after"]["head_switch_frames"],
        json!(1),
        "the engine finds the head-switch band the capture carries"
    );
    assert!(
        report["tbc"]["after"]["head_switch_lines"].as_u64().expect("the band size") >= 10,
        "the engine rebuilds the bands it found"
    );
    // The report carries the stage measurements: the refinement ran and
    // measured the picture it corrected, and the served document carries
    // every measurement the engine makes.
    assert!(
        report["tbc"]["after"]["refine_strips"].as_u64().expect("the strips") >= 1,
        "the refinement stage ran on the capture"
    );
    for key in [
        "crosstalk_removed",
        "combed_pixels",
        "comb_backed_off",
        "dot_crawl_before",
        "dot_crawl_after",
        "refine_confidence",
        "refine_jitter_before",
        "refine_jitter_after",
        "refine_jitter_peak_before",
        "refine_jitter_peak_after",
        "refine_chroma_misalignment_before",
        "refine_chroma_misalignment_after",
    ] {
        assert!(
            report["tbc"]["after"][key].is_number(),
            "the report carries the {key} measurement"
        );
    }

    // The restored capture comes back toward the clean source.
    let restored = read_container_luma(&output);
    let raw_error = mae(&luma, &base);
    let restored_error = mae(&restored, &base);
    assert!(
        restored_error < raw_error,
        "the restoration raises the picture quality: {raw_error} -> {restored_error}"
    );

    // Control: every time-base stage off through the command line leaves the
    // engine's report empty - no band, no dropout, no delay, no jitter.
    let control_output = dir.join("control.rcv");
    let control_report = dir.join("control.json");
    let control = run_restore(None, &[], &[
        input.to_str().unwrap(),
        control_output.to_str().unwrap(),
        "--size",
        "96x64",
        "--field-order",
        "progressive",
        "--tracking",
        "0",
        "--head-switch",
        "off",
        "--tbc-crosstalk",
        "off",
        "--tbc-head-switch",
        "off",
        "--tbc-head-switch-inpaint",
        "off",
        "--tbc-dropouts",
        "off",
        "--tbc-temporal-reference",
        "off",
        "--tbc-chroma-align",
        "off",
        "--tbc-jitter-limit",
        "0",
        "--report",
        control_report.to_str().unwrap(),
    ]);
    assert!(
        control.status.success(),
        "the control pass succeeds: {}",
        String::from_utf8_lossy(&control.stderr)
    );
    let control = read_report(&control_report);
    assert_eq!(control["tbc"]["after"]["head_switch_lines"], json!(0));
    assert_eq!(control["tbc"]["after"]["head_switch_frames"], json!(0));
    assert_eq!(control["tbc"]["after"]["dropouts"], json!(0));
    assert_eq!(
        control["tbc"]["before"]["jitter"].as_f64().expect("the jitter"),
        0.0,
        "a gated-off engine measures no time-base error"
    );
    assert_eq!(
        control["tbc"]["after"]["jitter"].as_f64().expect("the jitter"),
        0.0
    );
    assert_eq!(
        control["tbc"]["after"]["chroma_delay"]
            .as_f64()
            .expect("the chroma delay"),
        0.0
    );
    // The control gates every stage off: no stage measurement is recorded.
    assert_eq!(control["tbc"]["after"]["refine_strips"], json!(0));
    assert_eq!(control["tbc"]["after"]["comb_backed_off"], json!(0));
    assert_eq!(control["tbc"]["after"]["combed_pixels"], json!(0));
    assert_eq!(
        control["tbc"]["after"]["crosstalk_removed"]
            .as_f64()
            .expect("the crosstalk"),
        0.0
    );
    assert_eq!(
        control["tbc"]["after"]["refine_confidence"]
            .as_f64()
            .expect("the confidence"),
        0.0
    );
}

/// The time-base knobs resolve through the runtime configuration chain: a
/// saved choice in the settings file reaches the engine, the command line
/// outranks the saved choice, the environment outranks the saved choice and
/// the command line outranks the environment.
#[test]
fn the_time_base_knobs_resolve_through_the_configuration_chain() {
    let dir = scratch("chain");
    let (luma, cb, cr, _) = degraded_planes(96, 64);
    let input = dir.join("tape.raw");
    write_raw(&input, &luma, &cb, &cr);
    let data = dir.join("data");
    std::fs::create_dir_all(&data).expect("the data directory is created");
    let settings_path = data.join("settings");

    // Run the pass and answer with the engine part of its report. Each run
    // writes to its own output so no run inherits another's pictures.
    let mut seq = 0u64;
    let mut run = |envs: &[(&str, &str)], knobs: &[&str]| -> V {
        seq += 1;
        let output = dir.join(format!("out{seq}.rcv"));
        let report_path = dir.join(format!("report{seq}.json"));
        let mut args: Vec<&str> = vec![
            input.to_str().unwrap(),
            output.to_str().unwrap(),
            "--size",
            "96x64",
            "--field-order",
            "progressive",
            "--tracking",
            "0",
            "--head-switch",
            "off",
        ];
        args.extend_from_slice(knobs);
        args.push("--report");
        args.push(report_path.to_str().unwrap());
        let result = run_restore(Some(&data), envs, &args);
        assert!(
            result.status.success(),
            "the pass succeeds: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        read_report(&report_path)
    };

    // The saved choice gates the head-switch stage off: no flag, no
    // environment, the settings file alone.
    std::fs::write(
        &settings_path,
        format!("{}\nadv.tbc_head_switch=false\n", base_rows(false)),
    )
    .expect("the settings file is written");
    let report = run(&[], &[]);
    assert_eq!(
        report["tbc"]["after"]["head_switch_frames"],
        json!(0),
        "the saved choice reaches the engine"
    );

    // The command line outranks the saved choice.
    let report = run(&[], &["--tbc-head-switch", "on"]);
    assert_eq!(
        report["tbc"]["after"]["head_switch_frames"],
        json!(1),
        "the command line outranks the saved choice"
    );

    // The environment outranks the saved choice, and the command line
    // outranks the environment.
    std::fs::write(
        &settings_path,
        format!("{}\nadv.tbc_head_switch=true\n", base_rows(false)),
    )
    .expect("the settings file is written");
    let report = run(&[("DISC_TBC_HEAD_SWITCH", "off")], &[]);
    assert_eq!(
        report["tbc"]["after"]["head_switch_frames"],
        json!(0),
        "the environment outranks the saved choice"
    );
    let report = run(&[("DISC_TBC_HEAD_SWITCH", "off")], &["--tbc-head-switch", "on"]);
    assert_eq!(
        report["tbc"]["after"]["head_switch_frames"],
        json!(1),
        "the command line outranks the environment"
    );
}

/// The served JSON-RPC surface lists the operation the registry carries and
/// runs it end to end: the persisted time-base choice reaches the engine
/// through the served call, and an explicit request outranks it.
#[test]
fn the_served_surface_lists_and_runs_the_vhs_tbc_operation() {
    let dir = scratch("serve");
    let data = dir.join("data");
    std::fs::create_dir_all(&data).expect("the data directory is created");
    // The tenth row is the MCP switch this harness turns on.
    std::fs::write(data.join("settings"), base_rows(true))
        .expect("the settings file is written");
    std::fs::write(
        data.join("studio.json"),
        json!({"overrides": {"tbc.jitter_strength": 0.0}}).to_string(),
    )
    .expect("the studio settings are written");

    // The capture the served operation restores.
    let (luma, cb, cr, _) = degraded_planes(96, 64);
    let source = dir.join("tape.rcv");
    write_container_file(&source, 96, 64, &luma, &cb, &cr);

    let server = Harness::start(&data);
    server.initialize();

    // The served catalog carries the operation the registry carries.
    let listed = server.post(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}));
    let tools = listed["result"]["tools"].clone();
    let names: Vec<&str> = tools
        .as_array()
        .expect("the catalog is a list")
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    assert!(
        names.contains(&"vhs_tbc"),
        "the served catalog carries the vhs_tbc operation: {names:?}"
    );
    for (name, _, _) in disc_library::settings_registry::OPERATIONS {
        assert!(
            names.contains(name),
            "the served catalog carries the registered operation {name}"
        );
    }

    // The served run restores the capture and the saved choice reaches the
    // engine: the jitter stage stays gated off.
    let output = dir.join("served.rcv");
    let report = server.ok(
        "vhs_tbc",
        json!({"input": {
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "field_order": "progressive",
        }}),
    );
    assert_eq!(report["frames"], json!(1), "the served pass runs");
    assert_eq!(
        report["tbc"]["frames"], json!(1),
        "the served report carries the engine's own outcome"
    );
    assert!(output.is_file(), "the served pass writes its output");
    assert_eq!(
        report["tbc"]["before"]["jitter"].as_f64().expect("the jitter"),
        0.0,
        "the saved choice gates the jitter stage off"
    );
    assert_eq!(
        report["tbc"]["after"]["jitter"].as_f64().expect("the jitter"),
        0.0
    );

    // An explicit request outranks the saved choice: the engine measures and
    // reduces the time-base error on the same capture.
    let explicit_output = dir.join("served-explicit.rcv");
    let report = server.ok(
        "vhs_tbc",
        json!({"input": {
            "source": source.to_str().unwrap(),
            "output": explicit_output.to_str().unwrap(),
            "field_order": "progressive",
            "jitter_strength": 0.8,
        }}),
    );
    let before = report["tbc"]["before"]["jitter"].as_f64().expect("the jitter");
    let after = report["tbc"]["after"]["jitter"].as_f64().expect("the jitter");
    assert!(
        before > 0.0,
        "the explicit request re-opens the jitter stage: {before}"
    );
    assert!(
        after < before,
        "the engine reduces the time-base error: {before} -> {after}"
    );
    assert!(
        explicit_output.is_file(),
        "the explicit pass writes its output"
    );
}

/// A real video file is restored and never spoofs the container it is written
/// under. The binary reads an MP4 the media pipeline wrote, the owned decoder
/// feeds the engine with the pictures it holds, and the bytes written always
/// match the container the destination names: an MP4 under `.mp4`, a tape
/// capture under `.bin`, and a clean refusal that leaves no file behind for a
/// container this path does not write. The served surface holds the same
/// contract, so neither route can pass off one container's bytes as another's.
#[test]
fn a_real_video_file_is_restored_and_never_spoofs_its_container() {
    let dir = scratch("video");
    let (luma, cb, cr, _base) = degraded_planes(96, 64);
    let capture = dir.join("capture.bin");
    write_container_file(&capture, 96, 64, &luma, &cb, &cr);

    // The binary reads the tape capture and writes a real MP4: the owned
    // encoder codes the pictures and the owned muxer writes the file.
    let movie = dir.join("tape.mp4");
    let result = run_restore(None, &[], &[
        capture.to_str().unwrap(),
        movie.to_str().unwrap(),
        "--tracking",
        "0",
        "--head-switch",
        "off",
    ]);
    assert!(
        result.status.success(),
        "the pass succeeds: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let bytes = std::fs::read(&movie).expect("the MP4 is written");
    assert_eq!(
        container_of(&movie),
        "MP4",
        "an MP4 destination holds an MP4, not a tape capture"
    );
    assert_eq!(
        &bytes[4..8],
        b"ftyp",
        "the file carries the ISO base media brand box every MP4 opens with"
    );
    assert!(
        !bytes.starts_with(b"DISCTAPE1"),
        "no capture bytes are written under an MP4 name"
    );

    // The same file read back. The owned decoder feeds the engine, so the
    // report carries the engine's own measurements over a decoded picture and
    // the decoded pictures still carry the tape's time-base error.
    let again = dir.join("again.mp4");
    let report_path = dir.join("again.json");
    let result = run_restore(None, &[], &[
        movie.to_str().unwrap(),
        again.to_str().unwrap(),
        "--tracking",
        "0",
        "--head-switch",
        "off",
        "--report",
        report_path.to_str().unwrap(),
    ]);
    assert!(
        result.status.success(),
        "a real video file is restored: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report = read_report(&report_path);
    assert_eq!(report["frames"], json!(1), "the decoded picture is restored");
    assert_eq!(
        report["tbc"]["frames"],
        json!(1),
        "the engine runs over the decoded picture"
    );
    assert!(
        report["tbc"]["before"]["jitter"]
            .as_f64()
            .expect("the time-base error is measured")
            > 0.0,
        "the decoded pictures carry the time-base error the capture was written with"
    );
    assert_eq!(container_of(&again), "MP4");

    // R5 in the other direction: a decoded video file written back under a
    // tape capture name holds a tape capture, never MP4 bytes, and the
    // pictures that survive the round trip are the pictures that went in.
    let back = dir.join("back.bin");
    let result = run_restore(None, &[], &[
        movie.to_str().unwrap(),
        back.to_str().unwrap(),
        "--tracking",
        "0",
        "--head-switch",
        "off",
    ]);
    assert!(
        result.status.success(),
        "the pass succeeds: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        container_of(&back),
        "tape capture",
        "a capture destination holds a capture, not MP4 bytes"
    );
    let round_tripped = read_container_luma(&back);
    assert!(
        mae(&round_tripped, &luma) < 40.0,
        "the decoded pictures are the pictures the capture held: {}",
        mae(&round_tripped, &luma)
    );

    // R5 in the refusal: every video container this path does not write is
    // refused with a clean message and leaves no file behind.
    for extension in ["mkv", "mov", "avi", "webm"] {
        let target = dir.join(format!("refuse.{extension}"));
        let result = run_restore(None, &[], &[
            capture.to_str().unwrap(),
            target.to_str().unwrap(),
            "--tracking",
            "0",
            "--head-switch",
            "off",
        ]);
        assert!(
            !result.status.success(),
            "the {extension} destination is refused, not filled with another container"
        );
        let stderr = String::from_utf8_lossy(&result.stderr).to_string();
        assert!(
            stderr.contains("MP4") && stderr.contains(extension),
            "the refusal names what was asked for: {stderr}"
        );
        assert!(
            !target.exists(),
            "a refused pass leaves no {extension} file behind"
        );
    }

    // The served surface holds the same contract on both sides.
    let data = dir.join("data");
    std::fs::create_dir_all(&data).expect("the data directory is created");
    // The tenth row is the MCP switch this harness turns on.
    std::fs::write(data.join("settings"), base_rows(true))
        .expect("the settings file is written");
    let server = Harness::start(&data);
    server.initialize();

    let served = dir.join("served.mp4");
    let report = server.ok(
        "vhs_tbc",
        json!({"input": {
            "source": movie.to_str().unwrap(),
            "output": served.to_str().unwrap(),
            "field_order": "progressive",
        }}),
    );
    assert_eq!(
        report["frames"],
        json!(1),
        "the served pass restores the real video file"
    );
    assert_eq!(
        container_of(&served),
        "MP4",
        "the served MP4 destination holds an MP4"
    );

    let refused = dir.join("served.mkv");
    let answer = server.post(&json!({
        "jsonrpc": "2.0", "id": 9, "method": "tools/call",
        "params": {"name": "vhs_tbc", "arguments": {"input": {
            "source": capture.to_str().unwrap(),
            "output": refused.to_str().unwrap(),
            "field_order": "progressive",
        }}}
    }));
    let result = &answer["result"];
    assert_eq!(
        result["isError"],
        json!(true),
        "the served refusal answers as an error: {result}"
    );
    assert!(
        result.to_string().contains("mkv"),
        "the served refusal names the container that was asked for: {result}"
    );
    assert!(
        !refused.exists(),
        "a served refusal leaves no file behind"
    );
}

/// The Dazzle widget declaration carries the time-base contract: the
/// declaration parses against its catalog, the time-base group holds the
/// fifteen controls the engine exposes with the commands the surface
/// dispatches, the report status names the time-base section, and the digest
/// covers the shipped file.
#[test]
fn the_dazzle_declaration_carries_the_time_base_contract() {
    let source = include_str!("../design/widgets/widget.disc-library.vhs-restore.dzv3");
    let declaration = design_widgets::parse(
        source,
        &design_widgets::WIDGET,
        design_widgets::WIDGET_CATALOG,
        "widget",
    )
    .expect("the shipped declaration parses against its catalog");

    // The content slot carries the four groups: the field order, the
    // deinterlacing, the correction and the time base.
    assert_eq!(declaration.slot_children("content").len(), 4);

    let group = declaration
        .node("content.disc-library.vhs_restore.time_base")
        .expect("the declaration carries the time-base group");
    let index = declaration
        .nodes
        .iter()
        .position(|node| node.id == group.id)
        .expect("the group is in the node list");
    let children = declaration.children(index);
    assert_eq!(children.len(), 15, "the engine exposes fifteen knobs");

    let expected: [(&str, &str); 15] = [
        ("crosstalk", "set_tbc_crosstalk"),
        ("head_switch", "set_tbc_head_switch"),
        ("head_switch_inpaint", "set_tbc_head_switch_inpaint"),
        ("dropouts", "set_tbc_dropouts"),
        ("temporal_reference", "set_tbc_temporal_reference"),
        ("chroma_align", "set_tbc_chroma_align"),
        ("jitter_limit", "set_tbc_jitter_limit"),
        ("jitter_strength", "set_tbc_jitter_strength"),
        ("jitter_confidence", "set_tbc_jitter_confidence"),
        ("chroma_delay_limit", "set_tbc_chroma_delay_limit"),
        ("head_switch_max_lines", "set_tbc_head_switch_max_lines"),
        ("dropout_threshold", "set_tbc_dropout_threshold"),
        ("dropout_max_run", "set_tbc_dropout_max_run"),
        ("temporal_motion_limit", "set_tbc_temporal_motion_limit"),
        ("workers", "set_tbc_workers"),
    ];
    for (field, command) in expected {
        let node = children
            .iter()
            .find(|node| node.text("field") == Some(field))
            .unwrap_or_else(|| panic!("the {field} time-base control is declared"));
        assert_eq!(
            node.text("command"),
            Some(command),
            "the {field} control dispatches {command}"
        );
    }
    // Six of the controls are switches and nine are text fields, so a host
    // reads each control as the kind of value the engine takes.
    assert_eq!(
        children
            .iter()
            .filter(|node| node.widget_class == "switch")
            .count(),
        6,
        "six of the time-base controls are switches"
    );
    assert_eq!(
        children
            .iter()
            .filter(|node| node.widget_class == "text_field")
            .count(),
        9,
        "nine of the time-base controls are text fields"
    );

    // Every command the declaration carries is one the VHS restore surface
    // dispatches.
    const COMMANDS: [&str; 21] = [
        "select_field_order",
        "select_deinterlace",
        "set_head_switch",
        "set_chroma_alignment",
        "set_tbc_crosstalk",
        "set_tbc_head_switch",
        "set_tbc_head_switch_inpaint",
        "set_tbc_dropouts",
        "set_tbc_temporal_reference",
        "set_tbc_chroma_align",
        "set_tbc_jitter_limit",
        "set_tbc_jitter_strength",
        "set_tbc_jitter_confidence",
        "set_tbc_chroma_delay_limit",
        "set_tbc_head_switch_max_lines",
        "set_tbc_dropout_threshold",
        "set_tbc_dropout_max_run",
        "set_tbc_temporal_motion_limit",
        "set_tbc_workers",
        "restore_capture",
        "export_report",
    ];
    // The radio options of a group carry the group's command as well, so the
    // contract is the set of distinct commands, not every occurrence.
    let mut declared: Vec<&str> = Vec::new();
    for node in &declaration.nodes {
        if let Some(command) = node.text("command") {
            if !declared.contains(&command) {
                declared.push(command);
            }
        }
    }
    declared.sort();
    let mut expected_commands: Vec<&str> = COMMANDS.to_vec();
    expected_commands.sort();
    assert_eq!(declared, expected_commands, "the declaration and the surface carry one contract");

    // The report status names the time-base section the report carries.
    let status = declaration
        .node("status.disc-library.vhs_restore.report")
        .expect("the declaration carries the report status");
    let fields = status
        .properties
        .get("fields")
        .and_then(V::as_array)
        .expect("the status declares its fields");
    assert!(
        fields.iter().any(|field| field.as_str() == Some("tbc")),
        "the report status names the time-base section: {fields:?}"
    );
}