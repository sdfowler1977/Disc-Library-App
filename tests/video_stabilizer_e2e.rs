//! End-to-end verification of `video_stabilizer` across real DIB AVI footage
//! with known per-frame translations, across every border mode, with and
//! without rolling-shutter scanline compensation, and across the strict
//! request schema — on the `--video-stabilizer` command line and over the
//! served MCP `tools/list` / `tools/call` surface.
//!
//! Every assertion reads the result document the shipped binary prints, the
//! program it writes, or the served schema — never the module's internals.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const STABILIZER: &str = "video_stabilizer";
const STABILIZER_DESCRIPTION: &str =
    "Two-pass video stabilisation over MP4/MOV/MKV/AVI footage";

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "disc-library-video-stabilizer-e2e-{tag}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl std::ops::Deref for ScratchDir {
    type Target = Path;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin_cmd(data_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", data_dir);
    cmd
}

fn cli_ok(data_dir: &Path, request: &Value) -> Value {
    let out = bin_cmd(data_dir)
        .args(["--video-stabilizer", &request.to_string()])
        .output()
        .expect("run disc-library --video-stabilizer");
    assert!(
        out.status.success(),
        "CLI video_stabilizer failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--video-stabilizer", &request.to_string()])
        .output()
        .expect("run disc-library --video-stabilizer");
    assert_eq!(
        out.status.code(),
        Some(1),
        "expected exit code 1 (no panic) for {request}, got {:?}: stdout={} stderr={}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn request(source: &Path, output: &Path) -> Value {
    json!({
        "source": source.to_str().expect("a UTF-8 path"),
        "output": output.to_str().expect("a UTF-8 path"),
    })
}

/// A 25 fps DIB AVI whose pictures translate one high-contrast texture by
/// the given per-frame offsets. The offsets sample on a torus, so every
/// picture is a true translation of the same texture and both estimators
/// recover it exactly.
fn build_jitter_avi(path: &Path, width: usize, height: usize, shifts: &[(i64, i64)]) {
    let texture = |x: usize, y: usize| -> u8 {
        ((x * 37 + y * 91 + x * y * 13) % 197) as u8
    };
    fn avi_chunk(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len() + 1);
        out.extend_from_slice(tag);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        if body.len() % 2 != 0 {
            out.push(0);
        }
        out
    }
    fn avi_list(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut content = kind.to_vec();
        content.extend_from_slice(body);
        avi_chunk(b"LIST", &content)
    }

    let mut strh = vec![0u8; 56];
    strh[0..4].copy_from_slice(b"vids");
    strh[4..8].copy_from_slice(b"DIB ");
    strh[20..24].copy_from_slice(&1u32.to_le_bytes());
    strh[24..28].copy_from_slice(&25u32.to_le_bytes());
    let mut strf = vec![0u8; 40];
    strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    strf[4..8].copy_from_slice(&(width as u32).to_le_bytes());
    strf[8..12].copy_from_slice(&(height as u32).to_le_bytes());
    strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    strf[14..16].copy_from_slice(&24u16.to_le_bytes());

    let hdrl = avi_list(
        b"hdrl",
        &avi_list(
            b"strl",
            &[avi_chunk(b"strh", &strh), avi_chunk(b"strf", &strf)].concat(),
        ),
    );
    let stride = (width * 3 + 3) & !3;
    let mut movi_frames = Vec::new();
    for &(dx, dy) in shifts {
        let mut dib = vec![0u8; stride * height];
        for y in 0..height {
            for x in 0..width {
                let sx = (x as i64 - dx).rem_euclid(width as i64) as usize;
                let sy = (y as i64 - dy).rem_euclid(height as i64) as usize;
                let level = texture(sx, sy);
                let off = y * stride + x * 3;
                dib[off] = level;
                dib[off + 1] = level;
                dib[off + 2] = level;
            }
        }
        movi_frames.extend(avi_chunk(b"00db", &dib));
    }
    let movi = avi_list(b"movi", &movi_frames);
    let mut avi = b"RIFF".to_vec();
    let riff_body_len = (4 + hdrl.len() + movi.len()) as u32;
    avi.extend_from_slice(&riff_body_len.to_le_bytes());
    avi.extend_from_slice(b"AVI ");
    avi.extend_from_slice(&hdrl);
    avi.extend_from_slice(&movi);
    fs::write(path, avi).expect("write the jitter AVI fixture");
}

/// Alternating `(0, 0)` / `(dx, dy)` offsets: every picture pair carries the
/// same handheld jitter in opposite directions.
fn alternating_jitter(count: usize, dx: i64, dy: i64) -> Vec<(i64, i64)> {
    (0..count)
        .map(|index| {
            if index % 2 == 0 {
                (0, 0)
            } else {
                (dx, dy)
            }
        })
        .collect()
}

struct ServeHarness {
    child: Child,
    port: u16,
    key: String,
}

impl ServeHarness {
    fn start(data_dir: &Path) -> Self {
        fs::create_dir_all(data_dir).unwrap();
        fs::write(
            data_dir.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut child = bin_cmd(data_dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn disc-library --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert!(
            line.starts_with("http://127.0.0.1:"),
            "unexpected --serve startup banner: {line:?}"
        );
        let key = fs::read_to_string(data_dir.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn raw_rpc(&self, payload: Value) -> Value {
        let body = payload.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).unwrap();
        let sep = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        serde_json::from_slice(&resp[sep + 4..]).expect("JSON-RPC response body")
    }

    fn call_tool(&self, name: &str, arguments: Value) -> Value {
        let reply = self.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }));
        assert!(
            reply.get("error").is_none(),
            "unexpected RPC protocol error: {reply}"
        );
        reply["result"].clone()
    }

    fn call_ok(&self, arguments: Value) -> Value {
        let res = self.call_tool(STABILIZER, arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC video_stabilizer success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool(STABILIZER, arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC video_stabilizer error for {arguments}, got {res}"
        );
        res["content"][0]["text"].as_str().expect("an error text").to_owned()
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The stabiliser reports its full contract — the operation name, the echoed
/// request and every resolved default — and the written program measures far
/// quieter than the source did when the operation runs on it a second time.
#[test]
fn the_stabiliser_reports_its_contract_and_quiesces_the_jitter() {
    let dir = ScratchDir::new("contract");
    let source = dir.0.join("handheld.avi");
    build_jitter_avi(&source, 128, 96, &alternating_jitter(16, 6, 2));

    let output = dir.0.join("stabilised.mp4");
    let mut fields = request(&source, &output);
    fields["smoothing_window"] = json!(5);
    let result = cli_ok(&dir.0, &fields);

    // The result document names the operation and echoes the request.
    assert_eq!(result["operation"], json!(STABILIZER));
    assert_eq!(result["source"], json!(source.to_str().unwrap()));
    assert_eq!(result["output"], json!(output.to_str().unwrap()));
    assert_eq!(result["frames"], json!(16));
    assert_eq!(result["width"], json!(128));
    assert_eq!(result["height"], json!(96));
    assert_eq!(result["fps_num"], json!(25));
    assert_eq!(result["fps_den"], json!(1));

    // The overridden window is echoed; every other default comes back as the
    // registry documents it.
    assert_eq!(result["smoothing_window"], json!(5));
    assert_eq!(result["strength"], json!(1.0));
    assert_eq!(result["max_shift"], json!(24.0));
    assert_eq!(result["border"], json!("crop"));
    assert_eq!(result["rolling_shutter"], json!(false));
    assert_eq!(result["readout_ms"], json!(16.0));
    assert_eq!(result["estimator"], json!("both"));
    assert_eq!(result["block_size"], json!(32));
    assert_eq!(result["search_range"], json!(16));
    assert_eq!(result["estimator_scale"], json!(1));
    assert_eq!(result["bitrate_kbps"], json!(4000));
    assert_eq!(result["audio_bitrate_kbps"], json!(0));
    assert!(result["workers"].as_u64().unwrap_or(0) >= 1);
    assert!(result["yolo"].is_boolean());
    assert!(result["elapsed_ms"].is_number());

    // The measured motion is the handheld jitter, and both estimators saw it.
    assert_eq!(result["motion"]["pairs_measured"], json!(15));
    let mean = result["motion"]["mean_shift_px"].as_f64().unwrap_or(0.0);
    let max = result["motion"]["max_shift_px"].as_f64().unwrap_or(0.0);
    assert!(mean > 4.0 && mean < 8.0, "mean {mean}");
    assert!(max > 5.0 && max < 8.0, "max {max}");
    // Every measured pair is attributed to the stronger estimator; on a clean
    // torus translation the phase correlation always wins.
    assert_eq!(
        result["estimator_mix"]["phase"].as_u64().unwrap_or(0)
            + result["estimator_mix"]["block"].as_u64().unwrap_or(0),
        15
    );
    assert!(result["estimator_mix"]["phase"].as_u64().unwrap_or(0) > 0);
    assert!(result["correction"]["applied"].as_u64().unwrap_or(0) > 0);
    assert!(result["correction"]["max_px"].as_f64().unwrap_or(0.0) > 0.5);

    // A video-only source carries a silent track into the written program.
    assert_eq!(result["audio_tracks"], json!(0));
    assert_eq!(result["silent_audio"], json!(true));
    let receipt = fs::metadata(&output).expect("the stabilised program exists");
    assert!(receipt.len() > 4096);

    // The written program measures far quieter than the source did.
    let second = dir.0.join("second-pass.mp4");
    let rerun = cli_ok(&dir.0, &request(&output, &second));
    assert_eq!(rerun["operation"], json!(STABILIZER));
    assert_eq!(rerun["source"], json!(output.to_str().unwrap()));
    assert_eq!(rerun["frames"], json!(16));
    assert_eq!(rerun["audio_tracks"], json!(1));
    assert_eq!(rerun["silent_audio"], json!(false));
    let residual = rerun["motion"]["mean_shift_px"].as_f64().unwrap_or(f64::MAX);
    assert!(
        residual < mean * 0.5,
        "residual {residual} against source {mean}"
    );
}

/// Crop and zoom both resolve the exposed edges by filling the frame with the
/// cropped rectangle, so they write the same program; mirror folds instead and
/// stands apart from both.
#[test]
fn every_border_mode_writes_its_program_and_mirror_stands_apart() {
    let dir = ScratchDir::new("borders");
    let source = dir.0.join("handheld.avi");
    build_jitter_avi(&source, 128, 96, &alternating_jitter(16, 6, 2));

    let mut programs = Vec::new();
    for border in ["crop", "zoom", "mirror"] {
        let output = dir.0.join(format!("stabilised-{border}.mp4"));
        let mut fields = request(&source, &output);
        fields["border"] = json!(border);
        fields["smoothing_window"] = json!(5);
        let result = cli_ok(&dir.0, &fields);
        assert_eq!(result["border"], json!(border));
        assert_eq!(result["frames"], json!(16));
        assert_eq!(result["width"], json!(128));
        assert_eq!(result["height"], json!(96));
        assert!(fs::metadata(&output).expect("the program exists").len() > 4096);
        programs.push(fs::read(&output).expect("the program reads"));
    }
    assert_eq!(
        programs[0], programs[1],
        "crop and zoom share the scale-to-fill mapping"
    );
    assert_ne!(programs[0], programs[2], "mirror differs from the scaled borders");
    assert_ne!(programs[1], programs[2], "mirror differs from the scaled borders");
}

/// A steady drift gives every picture pair real leading motion, which the
/// rolling shutter shears into the picture row by row. The encoder is
/// deterministic, so the sheared program differs from an unsheared one while
/// two unsheared runs stay byte-identical.
#[test]
fn rolling_shutter_shear_changes_the_written_program() {
    let dir = ScratchDir::new("shutter");
    let source = dir.0.join("drift.avi");
    let shifts: Vec<(i64, i64)> = (0..12).map(|index| (index as i64 * 2, 0)).collect();
    build_jitter_avi(&source, 128, 96, &shifts);

    let plain = dir.0.join("plain.mp4");
    let mut fields = request(&source, &plain);
    fields["smoothing_window"] = json!(5);
    let first = cli_ok(&dir.0, &fields);
    assert_eq!(first["rolling_shutter"], json!(false));

    let again = dir.0.join("plain-again.mp4");
    let mut control = fields.clone();
    control["output"] = json!(again.to_str().unwrap());
    let second = cli_ok(&dir.0, &control);
    assert_eq!(second["rolling_shutter"], json!(false));

    let sheared = dir.0.join("sheared.mp4");
    let mut shutter = fields.clone();
    shutter["output"] = json!(sheared.to_str().unwrap());
    shutter["rolling_shutter"] = json!(true);
    let third = cli_ok(&dir.0, &shutter);
    assert_eq!(third["rolling_shutter"], json!(true));

    let plain_bytes = fs::read(&plain).expect("the plain program reads");
    let control_bytes = fs::read(&again).expect("the control program reads");
    let sheared_bytes = fs::read(&sheared).expect("the sheared program reads");
    assert_eq!(plain_bytes, control_bytes, "the encoder is deterministic");
    assert_ne!(
        plain_bytes, sheared_bytes,
        "the rolling shutter changed the program"
    );
}

/// With strength zero no correction and no shear is applied, so the jitter
/// travels through the written program untouched and measures the same there.
#[test]
fn strength_zero_passes_the_pictures_through() {
    let dir = ScratchDir::new("passthrough");
    let source = dir.0.join("handheld.avi");
    build_jitter_avi(&source, 128, 96, &alternating_jitter(16, 6, 2));

    let output = dir.0.join("passthrough.mp4");
    let mut fields = request(&source, &output);
    fields["strength"] = json!(0.0);
    fields["rolling_shutter"] = json!(true);
    let result = cli_ok(&dir.0, &fields);

    assert_eq!(result["strength"], json!(0.0));
    assert_eq!(result["rolling_shutter"], json!(true));
    assert_eq!(result["correction"]["applied"], json!(0));
    assert_eq!(result["correction"]["mean_px"], json!(0.0));
    assert_eq!(result["correction"]["max_px"], json!(0.0));
    let mean = result["motion"]["mean_shift_px"].as_f64().unwrap_or(0.0);
    assert!(mean > 4.0, "the jitter was measured at all: {mean}");

    let second = dir.0.join("measure.mp4");
    let rerun = cli_ok(&dir.0, &request(&output, &second));
    let carried = rerun["motion"]["mean_shift_px"].as_f64().unwrap_or(0.0);
    assert!(
        carried > mean * 0.6,
        "jitter carried {carried} against {mean}"
    );
}

/// A large jitter against a small max_shift clamps every correction to the
/// cap while the motion still measures its full size; without the clamp the
/// same request reaches past it.
#[test]
fn max_shift_clamps_the_correction_and_leaves_the_motion_measured() {
    let dir = ScratchDir::new("clamp");
    let source = dir.0.join("big-jitter.avi");
    build_jitter_avi(&source, 128, 96, &alternating_jitter(16, 10, 0));

    let clamped = dir.0.join("clamped.mp4");
    let mut fields = request(&source, &clamped);
    fields["smoothing_window"] = json!(3);
    fields["max_shift"] = json!(4.0);
    let first = cli_ok(&dir.0, &fields);
    let measured = first["motion"]["max_shift_px"].as_f64().unwrap_or(0.0);
    assert!(measured > 9.0, "the raw jitter measures: {measured}");
    let held = first["correction"]["max_px"].as_f64().unwrap_or(f64::MAX);
    assert!(held <= 4.0 + 1e-9, "the clamp held at {held}");
    assert!(held > 3.9, "the clamp actually bit at {held}");

    let unclamped = dir.0.join("unclamped.mp4");
    let mut loose = request(&source, &unclamped);
    loose["smoothing_window"] = json!(3);
    let second = cli_ok(&dir.0, &loose);
    let reached = second["correction"]["max_px"].as_f64().unwrap_or(0.0);
    assert!(reached > 4.5, "without the clamp the correction reaches {reached}");
    assert_eq!(
        second["motion"]["max_shift_px"], first["motion"]["max_shift_px"],
        "the clamp changes the correction, not the measurement"
    );
}

/// The strict schema: every documented field, and nothing else. Unknown keys,
/// a stray `action`, missing paths, traversal and every malformed value are
/// refused with the operation's own message before a single frame is read.
#[test]
fn validation_refuses_unknown_fields_and_bad_values() {
    let dir = ScratchDir::new("validation");
    let source = dir.0.join("handheld.avi");
    build_jitter_avi(&source, 128, 96, &alternating_jitter(4, 6, 2));
    let output = dir.0.join("out.mp4");

    let refuses = |fields: Value, needle: &str| {
        let error = cli_err(&dir.0, &fields);
        assert!(
            error.contains(needle),
            "the refusal for {fields} says {error:?}, expected {needle:?}"
        );
    };

    let mut unknown = request(&source, &output);
    unknown["shaky"] = json!(true);
    refuses(unknown, "shaky");

    let mut action = request(&source, &output);
    action["action"] = json!("stabilize");
    refuses(action, "action");

    let mut no_source = request(&source, &output);
    no_source.as_object_mut().unwrap().remove("source");
    refuses(no_source, "carries no source");

    let mut no_output = request(&source, &output);
    no_output.as_object_mut().unwrap().remove("output");
    refuses(no_output, "carries no output");

    refuses(
        request(&Path::new("../outside.mp4"), &output),
        "parent-directory traversal",
    );
    refuses(
        request(&source, &Path::new("../outside.mp4")),
        "parent-directory traversal",
    );

    let mut numeric_source = request(&source, &output);
    numeric_source["source"] = json!(7);
    refuses(numeric_source, "not text");

    let mut even_window = request(&source, &output);
    even_window["smoothing_window"] = json!(4);
    refuses(even_window, "not an odd frame count");

    let mut zero_window = request(&source, &output);
    zero_window["smoothing_window"] = json!(0);
    refuses(zero_window, "at least one frame");

    let mut strong = request(&source, &output);
    strong["strength"] = json!(1.5);
    refuses(strong, "not between 0 and 1");

    let mut negative_strength = request(&source, &output);
    negative_strength["strength"] = json!(-0.5);
    refuses(negative_strength, "not between 0 and 1");

    let mut negative_max_shift = request(&source, &output);
    negative_max_shift["max_shift"] = json!(-1.0);
    refuses(negative_max_shift, "cannot be negative");

    let mut wrong_border = request(&source, &output);
    wrong_border["border"] = json!("warp");
    refuses(wrong_border, "not one of crop, zoom, mirror");

    let mut wrong_estimator = request(&source, &output);
    wrong_estimator["estimator"] = json!("optical");
    refuses(wrong_estimator, "not one of phase, block, both");

    let mut text_switch = request(&source, &output);
    text_switch["rolling_shutter"] = json!("yes");
    refuses(text_switch, "not a switch");

    let mut flat_readout = request(&source, &output);
    flat_readout["readout_ms"] = json!(0.0);
    refuses(flat_readout, "must be positive");

    let mut small_block = request(&source, &output);
    small_block["block_size"] = json!(4);
    refuses(small_block, "below the 8 pixel minimum");

    let mut zero_search = request(&source, &output);
    zero_search["search_range"] = json!(0);
    refuses(zero_search, "at least one pixel");

    let mut zero_scale = request(&source, &output);
    zero_scale["estimator_scale"] = json!(0);
    refuses(zero_scale, "needs at least one");

    let mut many_workers = request(&source, &output);
    many_workers["workers"] = json!(64);
    refuses(many_workers, "maximum of 8 workers");

    let mut zero_bitrate = request(&source, &output);
    zero_bitrate["bitrate_kbps"] = json!(0);
    refuses(zero_bitrate, "at least one kilobit");

    let mut fractional_bitrate = request(&source, &output);
    fractional_bitrate["audio_bitrate_kbps"] = json!(128.5);
    refuses(fractional_bitrate, "not a whole count");

    refuses(
        request(&dir.0.join("missing.mp4"), &output),
        "not a readable file",
    );
    refuses(
        request(&source, &dir.0.join("out.avi")),
        "not one of mp4, mov, mkv",
    );
    let same = dir.0.join("same.mp4");
    fs::write(&same, b"picture").unwrap();
    refuses(request(&same, &same), "same path");
    let existing = dir.0.join("existing.mp4");
    fs::write(&existing, b"picture").unwrap();
    refuses(request(&source, &existing), "already exists");
}

/// The served surface lists the operation with a closed schema — no action,
/// every documented field, `additionalProperties: false` — runs it over both
/// the `input` envelope and direct arguments, and refuses an unknown field.
#[test]
fn the_served_surface_lists_and_runs_the_stabiliser() {
    let dir = ScratchDir::new("serve");
    let source = dir.0.join("handheld.avi");
    build_jitter_avi(&source, 128, 96, &alternating_jitter(16, 6, 2));

    let server = ServeHarness::start(&dir.0);
    let listed = server.raw_rpc(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }));
    let tools = listed["result"]["tools"]
        .as_array()
        .expect("the tool list")
        .clone();
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!(STABILIZER))
        .expect("the served tool list carries video_stabilizer")
        .clone();
    assert!(
        tool["description"]
            .as_str()
            .unwrap_or_default()
            .contains(STABILIZER_DESCRIPTION),
        "the tool description names the operation: {tool}"
    );
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    assert_eq!(schema["required"], json!([]));
    assert_eq!(schema["properties"]["input"]["type"], json!(["object", "string"]));
    assert_eq!(
        schema["properties"]["source"]["type"],
        json!("string"),
        "the widget field schema reaches the served tool"
    );
    assert_eq!(
        schema["properties"]["smoothing_window"],
        json!({"type": "integer", "minimum": 0})
    );
    assert_eq!(
        schema["properties"]["border"]["enum"],
        json!(["crop", "zoom", "mirror"])
    );
    assert_eq!(
        schema["properties"]["estimator"]["enum"],
        json!(["phase", "block", "both"])
    );
    assert_eq!(schema["properties"]["rolling_shutter"]["type"], json!("boolean"));
    assert!(schema["properties"].get("action").is_none());

    let output = dir.0.join("served.mp4");
    let mut fields = request(&source, &output);
    fields["smoothing_window"] = json!(5);
    let result = server.call_ok(json!({"input": fields}));
    assert_eq!(result["operation"], json!(STABILIZER));
    assert_eq!(result["frames"], json!(16));
    assert!(fs::metadata(&output).expect("the served run wrote the program").len() > 4096);

    let direct = dir.0.join("served-direct.mp4");
    let mut direct_fields = request(&source, &direct);
    direct_fields["smoothing_window"] = json!(5);
    let direct_result = server.call_ok(direct_fields);
    assert_eq!(direct_result["operation"], json!(STABILIZER));
    assert!(fs::metadata(&direct).expect("the direct run wrote the program").len() > 4096);

    let mut refused = request(&source, &dir.0.join("refused.mp4"));
    refused["shaky"] = json!(true);
    let error = server.call_err(json!({"input": refused}));
    assert!(error.contains("shaky"), "the RPC refusal names the field: {error}");
}
