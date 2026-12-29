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
const STABILIZER_DESCRIPTION: &str = "Two-pass video stabilisation over MP4/MOV/MKV/AVI footage";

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

/// A DIB AVI at rational `(fps_num, fps_den)` whose pictures translate one
/// high-contrast texture by the given per-frame offsets.
fn build_jitter_avi_fps(
    path: &Path,
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    shifts: &[(i64, i64)],
) {
    build_avi_with_audio(path, width, height, fps_num, fps_den, shifts, &[]);
}

fn build_avi_with_audio(
    path: &Path,
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
    shifts: &[(i64, i64)],
    mono: &[i16],
) {
    let texture = |x: usize, y: usize| -> u8 { ((x * 37 + y * 91 + x * y * 13) % 197) as u8 };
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
    strh[20..24].copy_from_slice(&fps_den.to_le_bytes());
    strh[24..28].copy_from_slice(&fps_num.to_le_bytes());
    let mut strf = vec![0u8; 40];
    strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    strf[4..8].copy_from_slice(&(width as u32).to_le_bytes());
    strf[8..12].copy_from_slice(&(height as u32).to_le_bytes());
    strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    strf[14..16].copy_from_slice(&24u16.to_le_bytes());

    let mut streams = avi_list(
        b"strl",
        &[avi_chunk(b"strh", &strh), avi_chunk(b"strf", &strf)].concat(),
    );
    if !mono.is_empty() {
        let mut audio = [0u8; 56];
        audio[..4].copy_from_slice(b"auds");
        audio[20..24].copy_from_slice(&1u32.to_le_bytes());
        audio[24..28].copy_from_slice(&48_000u32.to_le_bytes());
        audio[32..36].copy_from_slice(&(mono.len() as u32).to_le_bytes());
        audio[44..48].copy_from_slice(&2u32.to_le_bytes());
        let mut wave = Vec::new();
        wave.extend_from_slice(&1u16.to_le_bytes());
        wave.extend_from_slice(&1u16.to_le_bytes());
        wave.extend_from_slice(&48_000u32.to_le_bytes());
        wave.extend_from_slice(&96_000u32.to_le_bytes());
        wave.extend_from_slice(&2u16.to_le_bytes());
        wave.extend_from_slice(&16u16.to_le_bytes());
        streams.extend(avi_list(
            b"strl",
            &[avi_chunk(b"strh", &audio), avi_chunk(b"strf", &wave)].concat(),
        ));
    }
    let hdrl = avi_list(b"hdrl", &streams);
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
    if !mono.is_empty() {
        let pcm: Vec<_> = mono.iter().flat_map(|s| s.to_le_bytes()).collect();
        movi_frames.extend(avi_chunk(b"01wb", &pcm));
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

/// A 25 fps DIB AVI whose pictures translate one high-contrast texture by
/// the given per-frame offsets.
fn build_jitter_avi(path: &Path, width: usize, height: usize, shifts: &[(i64, i64)]) {
    build_jitter_avi_fps(path, width, height, 25, 1, shifts);
}

/// Alternating `(0, 0)` / `(dx, dy)` offsets: every picture pair carries the
/// same handheld jitter in opposite directions.
fn alternating_jitter(count: usize, dx: i64, dy: i64) -> Vec<(i64, i64)> {
    (0..count)
        .map(|index| if index % 2 == 0 { (0, 0) } else { (dx, dy) })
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
        res["content"][0]["text"]
            .as_str()
            .expect("an error text")
            .to_owned()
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
    let residual = rerun["motion"]["mean_shift_px"]
        .as_f64()
        .unwrap_or(f64::MAX);
    assert!(
        residual < mean * 0.5,
        "residual {residual} against source {mean}"
    );
}

/// Anisotropic jitter needs different insets per axis. Zoom preserves the
/// aspect ratio while crop uses each inset independently and mirror reflects.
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
    assert_ne!(programs[0], programs[1], "zoom must preserve aspect ratio");
    assert_ne!(
        programs[0], programs[2],
        "mirror differs from the scaled borders"
    );
    assert_ne!(
        programs[1], programs[2],
        "mirror differs from the scaled borders"
    );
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
    assert!(
        reached > 4.5,
        "without the clamp the correction reaches {reached}"
    );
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

    let mut negative_workers = request(&source, &output);
    negative_workers["workers"] = json!(-2);
    refuses(negative_workers, "not a whole count");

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
    assert_eq!(
        schema["properties"]["input"]["type"],
        json!(["object", "string"])
    );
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
    assert_eq!(
        schema["properties"]["rolling_shutter"]["type"],
        json!("boolean")
    );
    assert!(schema["properties"].get("action").is_none());

    let output = dir.0.join("served.mp4");
    let mut fields = request(&source, &output);
    fields["smoothing_window"] = json!(5);
    let result = server.call_ok(json!({"input": fields}));
    assert_eq!(result["operation"], json!(STABILIZER));
    assert_eq!(result["frames"], json!(16));
    assert!(
        fs::metadata(&output)
            .expect("the served run wrote the program")
            .len()
            > 4096
    );

    let direct = dir.0.join("served-direct.mp4");
    let mut direct_fields = request(&source, &direct);
    direct_fields["smoothing_window"] = json!(5);
    let direct_result = server.call_ok(direct_fields);
    assert_eq!(direct_result["operation"], json!(STABILIZER));
    assert!(
        fs::metadata(&direct)
            .expect("the direct run wrote the program")
            .len()
            > 4096
    );

    let mut refused = request(&source, &dir.0.join("refused.mp4"));
    refused["shaky"] = json!(true);
    let error = server.call_err(json!({"input": refused}));
    assert!(
        error.contains("shaky"),
        "the RPC refusal names the field: {error}"
    );
    let missing = request(&dir.join("missing.mkv"), &dir.join("missing.mp4"));
    assert!(server.call_err(missing).contains("readable file"));
    assert!(!dir.join("missing.mp4").exists());
    let settings = server.call_tool("settings_get", json!({"key": "audio.bitrate_kbps"}));
    assert_eq!(settings["isError"], false, "{settings}");
    assert!(
        settings["structuredContent"]["value"].is_number(),
        "{settings}"
    );
    let after = dir.join("after-error.mp4");
    assert_eq!(server.call_ok(request(&source, &after))["frames"], 16);
    let ready =
        server.raw_rpc(json!({"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": {}}));
    assert_eq!(
        ready["result"]["tools"].as_array().unwrap().len(),
        tools.len()
    );
}

// ---------------------------------------------------------------------------
// Minimal MP4 box + H.264 SPS VUI inspection helpers for regression tests
// ---------------------------------------------------------------------------

fn find_box<'a>(data: &'a [u8], fourcc: &[u8; 4]) -> Option<&'a [u8]> {
    let mut off = 0usize;
    while off + 8 <= data.len() {
        let size = u32::from_be_bytes(data[off..off + 4].try_into().ok()?) as usize;
        let tag = &data[off + 4..off + 8];
        let (hdr, end) = if size == 1 && off + 16 <= data.len() {
            let ext = u64::from_be_bytes(data[off + 8..off + 16].try_into().ok()?) as usize;
            (16, off.checked_add(ext)?)
        } else if size == 0 {
            (8, data.len())
        } else {
            (8, off.checked_add(size)?)
        };
        if end > data.len() || end < off + hdr {
            break;
        }
        if tag == fourcc {
            return Some(&data[off + hdr..end]);
        }
        off = end;
    }
    None
}

fn find_all_boxes<'a>(data: &'a [u8], fourcc: &[u8; 4]) -> Vec<&'a [u8]> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 8 <= data.len() {
        let size = u32::from_be_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        let tag = &data[off + 4..off + 8];
        let (hdr, end) = if size == 1 && off + 16 <= data.len() {
            let ext = u64::from_be_bytes(data[off + 8..off + 16].try_into().unwrap()) as usize;
            (16, off.saturating_add(ext))
        } else if size == 0 {
            (8, data.len())
        } else {
            (8, off.saturating_add(size))
        };
        if end > data.len() || end < off + hdr {
            break;
        }
        if tag == fourcc {
            out.push(&data[off + hdr..end]);
        }
        off = end;
    }
    out
}

fn parse_mdhd(mdhd: &[u8]) -> (u32, u64) {
    let version = mdhd[0];
    if version == 1 {
        let timescale = u32::from_be_bytes(mdhd[20..24].try_into().unwrap());
        let duration = u64::from_be_bytes(mdhd[24..32].try_into().unwrap());
        (timescale, duration)
    } else {
        let timescale = u32::from_be_bytes(mdhd[12..16].try_into().unwrap());
        let duration = u64::from(u32::from_be_bytes(mdhd[16..20].try_into().unwrap()));
        (timescale, duration)
    }
}

fn parse_stts(stts: &[u8]) -> Vec<(u32, u32)> {
    let count = u32::from_be_bytes(stts[4..8].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = 8 + i * 8;
        let samples = u32::from_be_bytes(stts[base..base + 4].try_into().unwrap());
        let delta = u32::from_be_bytes(stts[base + 4..base + 8].try_into().unwrap());
        out.push((samples, delta));
    }
    out
}

fn parse_sps_vui_timing(avcc: &[u8]) -> Option<(u32, u32)> {
    let sps_len = u16::from_be_bytes([avcc[6], avcc[7]]) as usize;
    let nal = avcc.get(8..8 + sps_len)?;
    // Strip emulation-prevention bytes from SPS RBSP (skip 1-byte NAL header).
    let mut rbsp = Vec::with_capacity(nal.len());
    let mut zeros = 0usize;
    for &b in &nal[1..] {
        if zeros == 2 && b == 0x03 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        rbsp.push(b);
    }
    struct Bits<'a> {
        data: &'a [u8],
        pos: usize,
    }
    impl<'a> Bits<'a> {
        fn bit(&mut self) -> Option<u32> {
            let byte = *self.data.get(self.pos / 8)?;
            let shift = 7 - (self.pos % 8);
            self.pos += 1;
            Some(u32::from((byte >> shift) & 1))
        }
        fn bits(&mut self, n: usize) -> Option<u32> {
            let mut v = 0u32;
            for _ in 0..n {
                v = (v << 1) | self.bit()?;
            }
            Some(v)
        }
        fn ue(&mut self) -> Option<u32> {
            let mut lz = 0usize;
            while self.bit()? == 0 {
                lz += 1;
            }
            let suffix = if lz == 0 { 0 } else { self.bits(lz)? };
            Some((1u32 << lz) - 1 + suffix)
        }
    }
    let mut b = Bits {
        data: &rbsp,
        pos: 0,
    };
    let profile_idc = b.bits(8)?;
    let _constraints = b.bits(8)?;
    let _level = b.bits(8)?;
    let _sps_id = b.ue()?;
    if matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128
    ) {
        let chroma = b.ue()?;
        if chroma == 3 {
            let _ = b.bit()?;
        }
        let _ = b.ue()?;
        let _ = b.ue()?;
        let _ = b.bit()?;
        if b.bit()? == 1 {
            return None;
        }
    }
    let _ = b.ue()?; // log2_max_frame_num_minus4
    let poc_type = b.ue()?;
    if poc_type == 0 {
        let _ = b.ue()?;
    }
    let _ = b.ue()?; // max_num_ref_frames
    let _ = b.bit()?; // gaps_in_frame_num
    let _ = b.ue()?; // width_mbs
    let _ = b.ue()?; // height_mbs
    if b.bit()? == 0 {
        let _ = b.bit()?;
    }
    let _ = b.bit()?; // direct_8x8
    if b.bit()? == 1 {
        let _ = b.ue()?;
        let _ = b.ue()?;
        let _ = b.ue()?;
        let _ = b.ue()?;
    }
    if b.bit()? == 0 {
        return None;
    }
    if b.bit()? == 1 {
        if b.bits(8)? == 255 {
            let _ = b.bits(32)?;
        }
    }
    if b.bit()? == 1 {
        let _ = b.bit()?;
    }
    if b.bit()? == 1 {
        let _ = b.bits(4)?;
        if b.bit()? == 1 {
            let _ = b.bits(24)?;
        }
    }
    if b.bit()? == 1 {
        let _ = b.ue()?;
        let _ = b.ue()?;
    }
    if b.bit()? == 1 {
        let num_units_in_tick = b.bits(32)?;
        let time_scale = b.bits(32)?;
        return Some((num_units_in_tick, time_scale));
    }
    None
}

/// Regression for Finding 1 (HIGH): a rational 30000/1001 source must keep
/// exact 30000/1001 timing end-to-end across MP4/MOV/MKV containers, MP4
/// media-clock boxes, H.264 SPS VUI timing_info, silent audio duration, and
/// second-pass re-ingest — never rounding to 30/1.
#[test]
fn rational_frame_timing_30000_1001_is_preserved_end_to_end() {
    let dir = ScratchDir::new("rational-fps");
    let source = dir.0.join("ntsc-2997.avi");
    build_jitter_avi_fps(
        &source,
        128,
        96,
        30_000,
        1001,
        &alternating_jitter(60, 4, 2),
    );

    let mp4_out = dir.0.join("out.mp4");
    let mut fields = request(&source, &mp4_out);
    fields["smoothing_window"] = json!(5);
    let r1 = cli_ok(&dir.0, &fields);
    assert_eq!(r1["frames"], json!(60));
    assert_eq!(r1["fps_num"], json!(30_000));
    assert_eq!(r1["fps_den"], json!(1001));

    // Verify MP4 container clock, sample durations, silent audio duration,
    // H.264 SPS VUI timing_info, and absence of encoder/provenance atoms.
    let mp4_bytes = fs::read(&mp4_out).expect("read written mp4");
    let moov = find_box(&mp4_bytes, b"moov").expect("moov box");
    assert!(find_box(moov, b"udta").is_none(), "no udta provenance box");
    let traks = find_all_boxes(moov, b"trak");
    assert_eq!(traks.len(), 2, "video + silent audio track");

    let mut saw_video = false;
    let mut saw_audio = false;
    for trak in traks {
        let mdia = find_box(trak, b"mdia").expect("mdia");
        let hdlr = find_box(mdia, b"hdlr").expect("hdlr");
        let handler = &hdlr[8..12];
        let mdhd = find_box(mdia, b"mdhd").expect("mdhd");
        let (timescale, duration) = parse_mdhd(mdhd);
        let minf = find_box(mdia, b"minf").expect("minf");
        let stbl = find_box(minf, b"stbl").expect("stbl");
        if handler == b"vide" {
            saw_video = true;
            assert_eq!(timescale, 30_000, "video timescale preserves 30000");
            assert_eq!(
                duration,
                60 * 1001,
                "60 frames at 30000/1001 = 60060 ticks (2.002s)"
            );
            let stts = parse_stts(find_box(stbl, b"stts").expect("video stts"));
            assert_eq!(stts, vec![(60, 1001)], "every frame delta is 1001 ticks");
            let stsd = find_box(stbl, b"stsd").expect("stsd");
            let avc1 = find_box(&stsd[8..], b"avc1").expect("avc1 sample entry");
            let avcc = find_box(&avc1[78..], b"avcC").expect("avcC config");
            let (units, scale) = parse_sps_vui_timing(avcc).expect("SPS VUI timing_info");
            assert_eq!(units, 1001, "SPS num_units_in_tick");
            assert_eq!(scale, 60_000, "SPS time_scale (2 * 30000)");
        } else if handler == b"soun" {
            saw_audio = true;
            assert_eq!(timescale, 48_000);
            // 2.002000 seconds * 48000 Hz = 96096 samples exact (must not overshoot video).
            assert_eq!(
                duration, 96_096,
                "silent audio track matches 2.002s video duration without overshoot"
            );
        }
    }
    assert!(saw_video && saw_audio);

    // Re-ingest the written MP4 through the CLI and verify 30000/1001 survives round-trip.
    let mp4_second = dir.0.join("out-second.mp4");
    let r2 = cli_ok(&dir.0, &request(&mp4_out, &mp4_second));
    assert_eq!(r2["frames"], json!(60));
    assert_eq!(r2["fps_num"], json!(30_000));
    assert_eq!(r2["fps_den"], json!(1001));

    // Verify MOV and MKV outputs also preserve 30000/1001 on round-trip.
    let mov_out = dir.0.join("out.mov");
    let mut mov_req = request(&source, &mov_out);
    mov_req["smoothing_window"] = json!(5);
    let r_mov = cli_ok(&dir.0, &mov_req);
    assert_eq!(r_mov["fps_num"], json!(30_000));
    assert_eq!(r_mov["fps_den"], json!(1001));
    let mov_second = dir.0.join("mov-second.mp4");
    let r_mov2 = cli_ok(&dir.0, &request(&mov_out, &mov_second));
    assert_eq!(r_mov2["fps_num"], json!(30_000));
    assert_eq!(r_mov2["fps_den"], json!(1001));

    let mkv_out = dir.0.join("out.mkv");
    let mut mkv_req = request(&source, &mkv_out);
    mkv_req["smoothing_window"] = json!(5);
    let r_mkv = cli_ok(&dir.0, &mkv_req);
    assert_eq!(r_mkv["fps_num"], json!(30_000));
    assert_eq!(r_mkv["fps_den"], json!(1001));
    let mkv_second = dir.0.join("mkv-second.mp4");
    let r_mkv2 = cli_ok(&dir.0, &request(&mkv_out, &mkv_second));
    assert_eq!(r_mkv2["fps_num"], json!(30_000));
    assert_eq!(r_mkv2["fps_den"], json!(1001));
}

/// Regression for Finding 3 (MEDIUM): Standard mode has no arbitrary
/// `MAX_WORKERS = 8` rejection or clamping; higher explicit worker counts
/// succeed outside YOLO and auto (`workers: 0`) uses measured host parallelism.
#[test]
fn higher_worker_counts_and_auto_topology_are_not_capped_at_eight() {
    let dir = ScratchDir::new("workers-uncapped");
    let source = dir.0.join("handheld.avi");
    build_jitter_avi(&source, 128, 96, &alternating_jitter(16, 4, 2));

    let out_auto = dir.0.join("auto.mp4");
    let auto_res = cli_ok(&dir.0, &request(&source, &out_auto));
    let expected_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1);
    assert_eq!(auto_res["yolo"], json!(false));
    assert_eq!(
        auto_res["workers"],
        json!(expected_cores),
        "auto workers must match host CPU topology without clamping to 8"
    );

    for configured in [12u64, 16u64] {
        let out = dir.0.join(format!("w-{configured}.mp4"));
        let mut req = request(&source, &out);
        req["workers"] = json!(configured);
        let res = cli_ok(&dir.0, &req);
        assert_eq!(res["yolo"], json!(false));
        assert_eq!(res["workers"], json!(configured));
        assert_eq!(res["frames"], json!(16));
    }
}

/// Regression for Finding 2 (HIGH): two-pass streaming accounts for all live
/// working memory and succeeds on a multi-frame clip under a tight memory
/// ceiling that would reject full-clip buffering, while refusing an impossibly
/// tiny ceiling that cannot hold even one streaming pair.
#[test]
fn streaming_execution_honors_tight_memory_budget_without_clip_cap() {
    let dir = ScratchDir::new("budget-stream");
    let source = dir.0.join("clip.avi");
    // 60 frames at 320x240: unstreamed input RGB + output RGB + luma + f64
    // planes would exceed ~72 MiB live; streaming with a 24 MiB ceiling must
    // still succeed cleanly by adapting batch size and streaming per pass.
    build_jitter_avi(&source, 320, 240, &alternating_jitter(60, 4, 2));

    let tight_data = dir.0.join("data-tight");
    fs::create_dir_all(&tight_data).unwrap();
    fs::write(
        tight_data.join("studio.json"),
        r#"{"overrides":{"memory_budget.mode":"standard","memory_budget.ceiling_bytes":25165824}}"#,
    )
    .unwrap();
    let out_ok = dir.0.join("streamed.mp4");
    let mut req = request(&source, &out_ok);
    req["smoothing_window"] = json!(5);
    req["workers"] = json!(2);
    let res = cli_ok(&tight_data, &req);
    assert_eq!(res["frames"], json!(60));
    assert_eq!(res["width"], json!(320));
    assert_eq!(res["height"], json!(240));
    assert!(fs::metadata(&out_ok).unwrap().len() > 4096);

    // An impossibly tiny ceiling (256 KiB) cannot hold even one pair of
    // working planes + FFT buffers and must fail honestly through the ledger.
    let tiny_data = dir.0.join("data-tiny");
    fs::create_dir_all(&tiny_data).unwrap();
    fs::write(
        tiny_data.join("studio.json"),
        r#"{"overrides":{"memory_budget.mode":"standard","memory_budget.ceiling_bytes":262144}}"#,
    )
    .unwrap();
    let out_fail = dir.0.join("should-not-exist.mp4");
    let err = cli_err(&tiny_data, &request(&source, &out_fail));
    assert!(
        err.to_ascii_lowercase().contains("memory budget"),
        "expected honest memory budget error, got: {err}"
    );
    assert!(
        !out_fail.exists(),
        "failed budget check must not leave partial output"
    );
}

fn set_ceiling(dir: &Path, bytes: u64) {
    fs::write(
        dir.join("studio.json"),
        json!({"overrides": {
            "memory_budget.mode": "standard",
            "memory_budget.ceiling_bytes": bytes
        }})
        .to_string(),
    )
    .unwrap();
}

#[test]
fn pcm_audio_preserves_partial_packets_in_mov_and_mp4() {
    use disc_library::{audio_codecs::alac::AlacStreamDecoder, media_pipeline::mp4};
    let dir = ScratchDir::new("pcm");
    let source = dir.join("sound.avi");
    let pcm: Vec<i16> = (0..5760)
        .map(|i| ((i * 31) % 20000 - 10000) as i16)
        .collect();
    build_avi_with_audio(&source, 64, 48, 25, 1, &alternating_jitter(3, 2, 1), &pcm);
    for (extension, codec) in [("mov", "alac"), ("mp4", "mp4a")] {
        let output = dir.join(format!("sound.{extension}"));
        let mut req = request(&source, &output);
        req["workers"] = json!(12);
        let result = cli_ok(&dir, &req);
        assert_eq!(result["audio_tracks"], 1);
        assert_eq!(result["silent_audio"], false);
        let tracks = mp4::read_tracks(&output).unwrap();
        let sound = tracks.iter().find(|t| &t.handler == b"soun").unwrap();
        assert_eq!(sound.codec, codec);
        assert_eq!(sound.sample_durations.iter().sum::<u32>(), pcm.len() as u32);
        if codec == "alac" {
            assert_eq!(sound.sample_durations, [4096, 1664]);
            let decoder = AlacStreamDecoder::new(&sound.alac_cookie).unwrap();
            let mut file = fs::File::open(&output).unwrap();
            let mut decoded = Vec::new();
            for i in 0..sound.sizes.len() {
                let packet = mp4::read_sample(&mut file, sound, i).unwrap();
                decoder.decode_packet(&packet, &mut decoded).unwrap();
            }
            assert_eq!(decoded.len(), pcm.len());
            for (actual, original) in decoded.iter().zip(&pcm) {
                assert!((*actual - f32::from(*original) / 32768.0).abs() < 1e-6);
            }
        } else {
            assert_eq!(sound.sample_durations.last(), Some(&640));
        }
    }
}

#[test]
fn long_matroska_streams_video_and_audio_below_the_compressed_file_size() {
    use disc_library::media_pipeline::{
        aac::{AacEncoder, AacPcmStream},
        compute::ComputeTopology,
        h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
        mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter},
        mp4,
        profile::Colour,
        types::MemoryPolicy,
    };
    let dir = ScratchDir::new("matroska");
    let source = dir.join("jitter.mkv");
    let (w, h) = (64, 48);
    let mut config = H264EncoderConfig::new(w, h, 25, 4000);
    config.rate_control = RateControlMode::Lossless;
    let mut enc = RealH264Encoder::with_config(config);
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let chroma = vec![128; w * h / 4];
    let mut pictures = Vec::new();
    for shift in [0usize, 2] {
        let y = (0..w * h)
            .map(|i| {
                let x = (i % w + shift) % w;
                ((x * 13 + (i / w) * 19 + x * (i / w)) % 215 + 16) as u8
            })
            .collect::<Vec<_>>();
        let (frame, _) = enc
            .try_encode_yuv420p(&topo, &y, &chroma, &chroma, 0, true)
            .unwrap();
        assert!(frame.keyframe);
        pictures.push(frame.avcc_sample);
    }
    let aac = AacEncoder::new(48000, 2, 192);
    let tracks = [
        MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".into(),
            codec_private: enc.avcc_record(),
            language: *b"und",
            name: String::new(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: w as u32,
                height: h as u32,
                default_duration_ns: 40_000_000,
                colour: Colour::default(),
                bits_per_channel: 8,
            },
        },
        MkvTrackSpec {
            track_number: 2,
            codec_id: "A_AAC".into(),
            codec_private: aac.audio_specific_config().to_vec(),
            language: *b"eng",
            name: "Location".into(),
            default_track: true,
            kind: MkvTrackKind::Audio {
                sample_rate: 48000,
                channels: 2,
            },
        },
    ];
    let mut writer = MkvWriter::create(&source, "", &tracks).unwrap();
    let samples: Vec<i16> = (0..2048)
        .map(|i| ((i / 2 % 64) * 100 - 3200) as i16)
        .collect();
    let audio = AacPcmStream::new(aac).push(&samples).pop().unwrap().data;
    let mut audio_idx = 0;
    for index in 0..160 {
        let ms = index * 40;
        writer
            .write_block(1, ms, true, &pictures[(index % 2) as usize])
            .unwrap();
        while audio_idx * 1024 / 48 < ms + 40 {
            writer
                .write_block(2, audio_idx * 1024 / 48, true, &audio)
                .unwrap();
            audio_idx += 1;
        }
    }
    writer.finish(Some(6400)).unwrap();
    let ceiling = 512 * 1024;
    assert!(fs::metadata(&source).unwrap().len() > ceiling);
    set_ceiling(&dir, ceiling);
    let output = dir.join("result.mp4");
    let mut req = request(&source, &output);
    req["workers"] = json!(2);
    req["estimator"] = json!("block");
    req["block_size"] = json!(8);
    req["search_range"] = json!(3);
    let result = cli_ok(&dir, &req);
    assert_eq!(result["frames"], 160);
    assert_eq!(result["audio_tracks"], 1);
    assert_eq!(result["motion"]["pairs_measured"], 159);
    let tracks = mp4::read_tracks(&output).unwrap();
    assert_eq!(
        tracks.iter().find(|t| t.is_video()).unwrap().sizes.len(),
        160
    );
    let sound = tracks.iter().find(|t| &t.handler == b"soun").unwrap();
    assert_eq!(sound.sizes.len(), audio_idx as usize);
    let mut file = fs::File::open(&output).unwrap();
    assert_eq!(
        mp4::read_sample(&mut file, sound, audio_idx as usize - 1).unwrap(),
        audio
    );
}

#[test]
fn multi_slice_output_reserves_the_selected_topology_before_publication() {
    use disc_library::media_pipeline::{
        compute::ComputeTopology,
        h264::{BaselineH264Decoder, H264EncoderConfig, RealH264Encoder},
        mp4,
        types::MemoryPolicy,
    };
    let dir = ScratchDir::new("multi-slice");
    let source = dir.join("portrait.avi");
    let (w, h) = (64, 512);
    build_jitter_avi(&source, w, h, &alternating_jitter(3, 2, 2));
    let mut topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    topo.default_workers = 4;
    let expected = topo.active_workers(4);
    let config = H264EncoderConfig::new(w, h, 25, 4000);
    let budget = RealH264Encoder::streaming_working_bytes(&config, &topo).unwrap();
    let output = dir.join("portrait.mov");
    let mut req = request(&source, &output);
    req["workers"] = json!(4);
    req["estimator"] = json!("block");
    req["search_range"] = json!(2);
    set_ceiling(&dir, budget - 1);
    let error = cli_err(&dir, &req);
    assert!(
        error.contains("h264_encoder") && error.contains("memory budget"),
        "{error}"
    );
    assert!(!output.exists());
    // Fail after opening the container, with no room left for one warp batch.
    set_ceiling(&dir, budget + 32 * 1024);
    req["output"] = json!(dir.join("partial.mkv"));
    let error = cli_err(&dir, &req);
    assert!(error.contains("memory budget"), "{error}");
    assert!(!dir.join("partial.mkv").exists());
    assert!(fs::read_dir(&*dir).unwrap().all(|e| !e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .contains(".tmp-")));
    set_ceiling(&dir, budget + 2 * 1024 * 1024);
    req["output"] = json!(&output);
    assert_eq!(cli_ok(&dir, &req)["frames"], 3);
    let tracks = mp4::read_tracks(&output).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let sample = mp4::read_sample(&mut fs::File::open(&output).unwrap(), video, 0).unwrap();
    let mut rest = sample.as_slice();
    let mut slices = 0;
    while !rest.is_empty() {
        let len = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
        if rest[4] & 31 == 5 {
            slices += 1;
        }
        rest = &rest[len + 4..];
    }
    assert_eq!(slices, expected);
    let picture = BaselineH264Decoder::from_avcc(&video.avcc_record)
        .unwrap()
        .decode_avcc_sample(&sample)
        .unwrap();
    assert_eq!((picture.width, picture.height), (w, h));

    // Reuse the geometry that failed above, including the full slice count.
    // A saved Standard ceiling must not constrain a subsequent YOLO job.
    fs::write(
        dir.join("studio.json"),
        json!({"overrides": {
            "memory_budget.mode": "yolo",
            "memory_budget.ceiling_bytes": 262144
        }})
        .to_string(),
    )
    .unwrap();
    req["output"] = json!(dir.join("unrestricted.mp4"));
    let unrestricted = cli_ok(&dir, &req);
    assert_eq!(unrestricted["yolo"], true);
    assert_eq!(unrestricted["frames"], 3);
    assert_eq!(unrestricted["workers"], 4);
}
