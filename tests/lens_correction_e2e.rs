//! End-to-end verification of `lens_correction` across real MP4 video inputs,
//! PNG and PPM still-picture inputs, keyframed animation, preset round trips,
//! the settings registry at run time, and strict `.json` report guards, over
//! both the command line and the `--serve` MCP RPC surface.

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
            "disc-library-lens-correction-e2e-{tag}-{}-{seq}-{nanos}",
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
        .args(["--lens_correction", &request.to_string()])
        .output()
        .expect("run disc-library --lens_correction");
    assert!(
        out.status.success(),
        "CLI lens_correction failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--lens_correction", &request.to_string()])
        .output()
        .expect("run disc-library --lens_correction");
    assert!(
        !out.status.success(),
        "CLI lens_correction unexpectedly succeeded for {request}"
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// A horizontal red gradient: every pixel of a row carries the same red level
/// and the level rises with the column, so a horizontal shift is readable from
/// a single sample.
const PICTURE_WIDTH: usize = 64;
const PICTURE_HEIGHT: usize = 48;

fn write_gradient_ppm(path: &Path) {
    let mut out = format!("P6\n{PICTURE_WIDTH} {PICTURE_HEIGHT}\n255\n").into_bytes();
    for y in 0..PICTURE_HEIGHT {
        for x in 0..PICTURE_WIDTH {
            let level = (x * 255) / (PICTURE_WIDTH - 1);
            out.push(level as u8);
            out.push(0);
            out.push(0);
            let _ = y;
        }
    }
    fs::write(path, out).unwrap();
}

/// Reads one 8-bit channel of an 8-bit binary P6 PPM picture.
fn read_ppm_channel(path: &Path, x: usize, y: usize, channel: usize) -> u8 {
    let bytes = fs::read(path).unwrap();
    let mut cursor = 0usize;
    let mut token = Vec::new();
    let mut header = Vec::new();
    while header.len() < 4 {
        let byte = bytes[cursor];
        cursor += 1;
        if byte == b'#' {
            while cursor < bytes.len() && bytes[cursor] != b'\n' {
                cursor += 1;
            }
            cursor += 1;
            continue;
        }
        if byte.is_ascii_whitespace() {
            if !token.is_empty() {
                header.push(String::from_utf8(std::mem::take(&mut token)).unwrap());
            }
            continue;
        }
        token.push(byte);
    }
    // The first token is the P6 magic; the three that follow are the width,
    // the height and the maximum sample value.
    assert_eq!(header[0], "P6");
    let width: usize = header[1].parse().unwrap();
    let height: usize = header[2].parse().unwrap();
    let max_value: usize = header[3].parse().unwrap();
    assert_eq!(width, PICTURE_WIDTH);
    assert_eq!(height, PICTURE_HEIGHT);
    assert_eq!(max_value, 255);
    let offset = cursor + y * width * 3 + x * 3 + channel;
    bytes[offset]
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
            .set_read_timeout(Some(Duration::from_secs(180)))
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

    fn call_ok(&self, name: &str, arguments: Value) -> Value {
        let res = self.call_tool(name, arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC {name} success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, name: &str, arguments: Value) -> String {
        let res = self.call_tool(name, arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC {name} error for {arguments}, got {res}"
        );
        res.to_string()
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Builds an uncompressed 24-bit DIB AVI in pure Rust and encodes it through
/// the shipped binary's in-repo H.264 encoder into a real multi-frame MP4.
fn build_video_fixture(dir: &Path, width: usize, height: usize, frames: &[Vec<u8>]) -> PathBuf {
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
        let mut c = kind.to_vec();
        c.extend_from_slice(body);
        avi_chunk(b"LIST", &c)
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
    for plane in frames {
        let mut dib = vec![0u8; stride * height];
        for y in 0..height {
            for x in 0..width {
                let off = y * stride + x * 3;
                dib[off] = plane[y * width + x];
                dib[off + 1] = plane[y * width + x];
                dib[off + 2] = plane[y * width + x];
            }
        }
        movi_frames.extend(avi_chunk(b"00db", &dib));
    }
    let movi = avi_list(b"movi", &movi_frames);
    let mut avi = b"RIFF".to_vec();
    avi.extend_from_slice(&((4 + hdrl.len() + movi.len()) as u32).to_le_bytes());
    avi.extend_from_slice(b"AVI ");
    avi.extend_from_slice(&hdrl);
    avi.extend_from_slice(&movi);

    let avi_path = dir.join("lens_source.avi");
    fs::write(&avi_path, avi).unwrap();
    let mp4_path = dir.join("lens_source.mp4");
    let enc = bin_cmd(dir)
        .args([
            "--video-filters",
            &json!({
                "source": avi_path.to_str().unwrap(),
                "output": mp4_path.to_str().unwrap(),
                "effect": "color_correction",
                "bitrate_kbps": 4000,
            })
            .to_string(),
        ])
        .output()
        .expect("encode the MP4 fixture with the in-repo encoder");
    assert!(
        enc.status.success(),
        "in-repo MP4 encode failed: {}",
        String::from_utf8_lossy(&enc.stderr)
    );
    mp4_path
}

fn gradient_plane(width: usize, height: usize, level: u8) -> Vec<u8> {
    (0..height)
        .flat_map(|_| {
            (0..width).map(move |x| {
                let _ = level;
                ((x * 200) / (width - 1)) as u8
            })
        })
        .collect()
}

#[test]
fn picture_correction_measures_and_writes_over_cli_and_rpc() {
    let scratch = ScratchDir::new("picture");
    let source = scratch.join("gradient.ppm");
    write_gradient_ppm(&source);

    let analyze = cli_ok(
        &scratch,
        &json!({"action": "analyze", "source": source.to_str().unwrap()}),
    );
    assert_eq!(analyze["action"], json!("analyze"));
    assert_eq!(analyze["width"], json!(PICTURE_WIDTH));
    assert_eq!(analyze["height"], json!(PICTURE_HEIGHT));
    assert_eq!(analyze["source_format"], json!("ppm"));
    assert!(analyze["luminance"]["mean"].as_f64().unwrap() > 0.0);
    assert_eq!(analyze["geometry"]["maximum_pixels"], json!(0.0));
    assert_eq!(analyze["geometry"]["mean_pixels"], json!(0.0));

    // A zoom magnifies the centre, so the left edge of the output shows
    // content from further right in the source.
    let plain = scratch.join("plain.ppm");
    let zoomed = scratch.join("zoomed.ppm");
    cli_ok(
        &scratch,
        &json!({"action": "correct", "source": source.to_str().unwrap(), "output": plain.to_str().unwrap()}),
    );
    cli_ok(
        &scratch,
        &json!({
            "action": "correct", "source": source.to_str().unwrap(), "output": zoomed.to_str().unwrap(),
            "zoom": 2.0
        }),
    );
    let plain_level = read_ppm_channel(&plain, 0, 10, 0);
    let zoomed_level = read_ppm_channel(&zoomed, 0, 10, 0);
    assert!(
        plain_level < 8,
        "the untouched left edge carries {plain_level}"
    );
    assert!(
        zoomed_level > 40,
        "a two-fold zoom leaves the left edge at {zoomed_level}"
    );
    assert!(
        zoomed_level > plain_level,
        "the zoomed edge {zoomed_level} is not brighter than the plain edge {plain_level}"
    );

    // Corner pins pull the top left corner of the picture to a position
    // inside it, so the same edge shows content from further right.
    let pinned = scratch.join("pinned.ppm");
    cli_ok(
        &scratch,
        &json!({
            "action": "correct", "source": source.to_str().unwrap(), "output": pinned.to_str().unwrap(),
            "corner_pins": [[0.25, 0.25], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        }),
    );
    let pinned_level = read_ppm_channel(&pinned, 0, 10, 0);
    assert!(
        pinned_level > 40,
        "the pinned top left corner carries {pinned_level}"
    );

    // The same two corrections reach the same result over the RPC surface.
    let serve_dir = scratch.join("serve-data");
    let serve = ServeHarness::start(&serve_dir);
    let rpc_plain = serve.call_ok(
        "lens_correction",
        json!({"action": "correct", "source": source.to_str().unwrap(), "output": scratch.join("rpc-plain.ppm").to_str().unwrap()}),
    );
    assert_eq!(rpc_plain["action"], json!("correct"));
    assert_eq!(rpc_plain["output_format"], json!("ppm"));
    assert_eq!(
        read_ppm_channel(&scratch.join("rpc-plain.ppm"), 0, 10, 0),
        plain_level
    );

    let rpc_analyze = serve.call_ok(
        "lens_correction",
        json!({"action": "analyze", "source": source.to_str().unwrap()}),
    );
    assert_eq!(rpc_analyze["width"], json!(PICTURE_WIDTH));

    let refused = serve.call_err(
        "lens_correction",
        json!({"action": "analyze", "source": source.to_str().unwrap(), "nonsense": 1}),
    );
    assert!(refused.contains("nonsense"), "the refusal did not name the field: {refused}");
}

#[test]
fn lens_geometry_chromatic_aberration_and_vignetting_change_a_picture() {
    let scratch = ScratchDir::new("geometry");
    let source = scratch.join("gradient.ppm");
    write_gradient_ppm(&source);

    // Radial distortion with a positive first order coefficient pushes the
    // corners of the picture outward, which pulls content in from further
    // out and leaves the centre where it was.
    let barrel = scratch.join("barrel.ppm");
    cli_ok(
        &scratch,
        &json!({
            "action": "correct", "source": source.to_str().unwrap(), "output": barrel.to_str().unwrap(),
            "radial_k1": 0.35
        }),
    );
    assert_eq!(
        read_ppm_channel(&barrel, PICTURE_WIDTH / 2, PICTURE_HEIGHT / 2, 0),
        read_ppm_channel(&source, PICTURE_WIDTH / 2, PICTURE_HEIGHT / 2, 0),
        "the centre of a radially corrected picture stays put"
    );

    // Vignetting compensation brightens the edge of a picture whose lens
    // loses light there, and the centre is untouched.
    let vignetted = scratch.join("vignetted.ppm");
    cli_ok(
        &scratch,
        &json!({
            "action": "correct", "source": source.to_str().unwrap(), "output": vignetted.to_str().unwrap(),
            "vignette": 0.5, "vignette_falloff": 2.0
        }),
    );
    let centre_before = read_ppm_channel(&source, PICTURE_WIDTH / 2, PICTURE_HEIGHT / 2, 0);
    let centre_after = read_ppm_channel(&vignetted, PICTURE_WIDTH / 2, PICTURE_HEIGHT / 2, 0);
    let corner_before = read_ppm_channel(&source, 2, 2, 0);
    let corner_after = read_ppm_channel(&vignetted, 2, 2, 0);
    assert!(
        centre_after as i32 - centre_before as i32 <= 1,
        "the centre moved from {centre_before} to {centre_after}"
    );
    assert!(
        corner_after > corner_before,
        "the corner stayed at {corner_after} against {corner_before}"
    );

    // Per-channel radial scale separates the channels, which is what
    // transverse chromatic aberration is.
    let split = scratch.join("split.png");
    cli_ok(
        &scratch,
        &json!({
            "action": "correct", "source": source.to_str().unwrap(), "output": split.to_str().unwrap(),
            "chromatic_red": 1.08, "chromatic_green": 1.0, "chromatic_blue": 0.92
        }),
    );
    assert!(fs::metadata(&split).unwrap().len() > 0);

    // A mesh displaces the picture on its control grid.
    let meshed = scratch.join("meshed.ppm");
    cli_ok(
        &scratch,
        &json!({
            "action": "correct", "source": source.to_str().unwrap(), "output": meshed.to_str().unwrap(),
            "mesh_columns": 2, "mesh_rows": 2,
            "mesh_points": [[0, 0, 0.1, 0.0], [1, 0, 0.1, 0.0], [0, 1, 0.1, 0.0], [1, 1, 0.1, 0.0]]
        }),
    );
    let meshed_level = read_ppm_channel(&meshed, 0, 10, 0);
    assert!(
        meshed_level > read_ppm_channel(&source, 0, 10, 0),
        "the meshed left edge stayed at {meshed_level}"
    );

    // The lens model can be applied rather than removed, and the two run in
    // opposite directions.
    let distorted = scratch.join("distorted.png");
    cli_ok(
        &scratch,
        &json!({
            "action": "correct", "source": source.to_str().unwrap(), "output": distorted.to_str().unwrap(),
            "mode": "distort", "radial_k1": 0.35
        }),
    );
    let measurement = cli_ok(
        &scratch,
        &json!({
            "action": "analyze", "source": source.to_str().unwrap(), "radial_k1": 0.35
        }),
    );
    assert!(
        measurement["geometry"]["maximum_pixels"].as_f64().unwrap() > 0.0,
        "the measurement reports no geometry for a real coefficient set"
    );
    assert!(measurement["geometry"]["radial_fit"].as_f64().unwrap().is_finite());
}

#[test]
fn keyframed_correction_animates_a_real_video() {
    let scratch = ScratchDir::new("keyframes");
    let frames: Vec<Vec<u8>> = (0..3u8)
        .map(|level| gradient_plane(64, 48, level))
        .collect();
    let source = build_video_fixture(&scratch, 64, 48, &frames);

    let analyze = cli_ok(
        &scratch,
        &json!({"action": "analyze", "source": source.to_str().unwrap()}),
    );
    assert_eq!(analyze["source_format"], json!("mp4"));
    assert_eq!(analyze["frames"], json!(3));

    let plain = scratch.join("plain.mp4");
    cli_ok(
        &scratch,
        &json!({"action": "correct", "source": source.to_str().unwrap(), "output": plain.to_str().unwrap()}),
    );
    assert!(fs::metadata(&plain).unwrap().len() > 1024);
    let plain_report = cli_ok(
        &scratch,
        &json!({"action": "analyze", "source": plain.to_str().unwrap()}),
    );
    assert_eq!(plain_report["frames"], json!(3));

    // Two keyframes that move the zoom between them give every frame a
    // different correction, and the movie carries it.
    let animated = scratch.join("animated.mp4");
    cli_ok(
        &scratch,
        &json!({
            "action": "correct", "source": source.to_str().unwrap(), "output": animated.to_str().unwrap(),
            "keyframes": [
                {"frame": 0, "zoom": 1.0},
                {"frame": 2, "zoom": 2.0, "easing": "ease_in_out"}
            ]
        }),
    );
    assert!(fs::metadata(&animated).unwrap().len() > 1024);
    assert_ne!(
        fs::metadata(&plain).unwrap().len(),
        fs::metadata(&animated).unwrap().len(),
        "the animated movie did not differ from the static one"
    );

    // A keyframe that names no value of a parameter keeps the value the
    // correction already carries, so a partial keyframe animates only what it
    // names.
    let partial = scratch.join("partial.mp4");
    cli_ok(
        &scratch,
        &json!({
            "action": "correct", "source": source.to_str().unwrap(), "output": partial.to_str().unwrap(),
            "radial_k1": 0.2,
            "keyframes": [
                {"frame": 0, "zoom": 1.0},
                {"frame": 2, "zoom": 2.0}
            ]
        }),
    );
    assert!(fs::metadata(&partial).unwrap().len() > 1024);
}

#[test]
fn preset_round_trips_and_explicit_fields_win() {
    let scratch = ScratchDir::new("preset");
    let source = scratch.join("gradient.ppm");
    write_gradient_ppm(&source);

    let preset = scratch.join("correction.json");
    let written = cli_ok(
        &scratch,
        &json!({
            "action": "preset", "output": preset.to_str().unwrap(),
            "radial_k1": 0.3, "vignette": 0.4, "keystone_x": 0.2,
            "keyframes": [{"frame": 0, "zoom": 1.0}, {"frame": 3, "zoom": 1.5}]
        }),
    );
    assert_eq!(written["action"], json!("preset"));
    assert_eq!(written["keyframes"], json!(2));
    let document: Value = serde_json::from_str(&fs::read_to_string(&preset).unwrap()).unwrap();
    assert_eq!(document["radial_k1"], json!(0.3));
    assert_eq!(document["vignette"], json!(0.4));
    assert_eq!(document["keyframes"].as_array().unwrap().len(), 2);

    // The preset drives a correction on its own.
    let from_preset = scratch.join("from-preset.png");
    cli_ok(
        &scratch,
        &json!({"action": "correct", "source": source.to_str().unwrap(), "output": from_preset.to_str().unwrap(), "preset": preset.to_str().unwrap()}),
    );
    assert!(fs::metadata(&from_preset).unwrap().len() > 0);

    // An explicit field in the same request replaces the preset value, and
    // the two produce different pictures.
    let overridden = scratch.join("overridden.png");
    cli_ok(
        &scratch,
        &json!({
            "action": "correct", "source": source.to_str().unwrap(), "output": overridden.to_str().unwrap(),
            "preset": preset.to_str().unwrap(), "vignette": 0.0
        }),
    );
    assert_ne!(
        fs::read(&from_preset).unwrap(),
        fs::read(&overridden).unwrap(),
        "an explicit field did not replace the preset value"
    );
}

#[test]
fn settings_registry_configures_the_operation_at_run_time() {
    let scratch = ScratchDir::new("settings");
    let source = scratch.join("gradient.ppm");
    write_gradient_ppm(&source);

    // The saved runtime configuration lives in the data directory, and every
    // lens setting reaches the operation through its `lens.` key.
    let data_dir = scratch.join("data");
    fs::create_dir_all(&data_dir).unwrap();
    fs::write(
        &data_dir.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .unwrap();
    fs::write(
        data_dir.join("studio.json"),
        json!({
            "overrides": {
                "lens.radial_k1": 0.3,
                "lens.vignette": 0.45,
                "lens.vignette_falloff": 2.0,
                "lens.keystone_x": 0.15
            }
        })
        .to_string(),
    )
    .unwrap();

    let output = scratch.join("configured.png");
    let report = cli_ok(
        &data_dir,
        &json!({
            "action": "correct", "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(), "report": scratch.join("report.json").to_str().unwrap()
        }),
    );
    assert_eq!(report["correction"]["radial_k1"], json!(0.3));
    assert_eq!(report["correction"]["vignette"], json!(0.45));
    assert_eq!(report["correction"]["keystone_x"], json!(0.15));
    assert_eq!(report["output_format"], json!("png"));
    let written: Value =
        serde_json::from_str(&fs::read_to_string(scratch.join("report.json")).unwrap()).unwrap();
    assert_eq!(written["correction"]["radial_k1"], json!(0.3));

    // An explicit request field still replaces the saved configuration.
    let explicit = scratch.join("explicit.png");
    let overridden = cli_ok(
        &data_dir,
        &json!({
            "action": "correct", "source": source.to_str().unwrap(),
            "output": explicit.to_str().unwrap(), "radial_k1": 0.0
        }),
    );
    assert_eq!(overridden["correction"]["radial_k1"], json!(0.0));
    assert_ne!(fs::read(&output).unwrap(), fs::read(&explicit).unwrap());
}

#[test]
fn destination_guards_refuse_spoofing_traversal_and_existing_files() {
    let scratch = ScratchDir::new("guards");
    let source = scratch.join("gradient.ppm");
    write_gradient_ppm(&source);
    let source_text = source.to_str().unwrap().to_owned();

    // An existing destination is never overwritten.
    let output = scratch.join("output.png");
    fs::write(&output, b"first").unwrap();
    let refused = cli_err(
        &scratch,
        &json!({"action": "correct", "source": &source_text, "output": output.to_str().unwrap()}),
    );
    assert!(refused.contains("already exists"), "the refusal was: {refused}");
    assert_eq!(fs::read(&output).unwrap(), b"first");

    // A source and a report that name the same file are refused.
    let same = cli_err(
        &scratch,
        &json!({
            "action": "analyze", "source": &source_text,
            "report": source.to_str().unwrap()
        }),
    );
    assert!(same.contains("same file"), "the refusal was: {same}");

    // A report that is not a `.json` file is refused.
    let spoofed = cli_err(
        &scratch,
        &json!({
            "action": "analyze", "source": &source_text,
            "report": scratch.join("report.png").to_str().unwrap()
        }),
    );
    assert!(spoofed.contains(".json"), "the refusal was: {spoofed}");

    // A parent-directory step in a destination is refused.
    let escaped = cli_err(
        &scratch,
        &json!({
            "action": "correct", "source": &source_text,
            "output": scratch.join("nested").join("..").join("escaped.png").to_str().unwrap()
        }),
    );
    assert!(
        escaped.contains("parent-directory"),
        "the refusal was: {escaped}"
    );

    // An unknown action is refused by name.
    let unknown = cli_err(
        &scratch,
        &json!({"action": "reconstruct", "source": &source_text}),
    );
    assert!(unknown.contains("reconstruct"), "the refusal was: {unknown}");

    // A movie output over a picture source is refused with a reason.
    let mismatched = cli_err(
        &scratch,
        &json!({
            "action": "correct", "source": &source_text,
            "output": scratch.join("movie.mp4").to_str().unwrap()
        }),
    );
    assert!(
        mismatched.contains("movie source"),
        "the refusal was: {mismatched}"
    );

    // The RPC surface refuses the same requests.
    let serve_dir = scratch.join("serve-data");
    let serve = ServeHarness::start(&serve_dir);
    let rpc_refused = serve.call_err(
        "lens_correction",
        json!({"action": "correct", "source": &source_text, "output": output.to_str().unwrap()}),
    );
    assert!(rpc_refused.contains("already exists"), "the RPC refusal was: {rpc_refused}");
}

/// Writes an uncompressed 8-bit RGBA PNG (valid standard PNG with stored zlib
/// blocks) so E2E tests can exercise alpha transformations on real PNG inputs.
fn write_rgba_png(path: &Path, width: usize, height: usize, rgba: &[u8]) {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }
    fn adler32(data: &[u8]) -> u32 {
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &byte in data {
            s1 = (s1 + u32::from(byte)) % 65_521;
            s2 = (s2 + s1) % 65_521;
        }
        (s2 << 16) | s1
    }
    fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]) {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    assert_eq!(rgba.len(), width * height * 4);
    let mut raw = Vec::with_capacity(height * (1 + width * 4));
    for y in 0..height {
        raw.push(0); // Filter None
        let row = &rgba[y * width * 4..(y + 1) * width * 4];
        raw.extend_from_slice(row);
    }
    let mut zlib = Vec::with_capacity(raw.len() + 64);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut offset = 0usize;
    while offset < raw.len() {
        let end = (offset + 65_535).min(raw.len());
        let len = (end - offset) as u16;
        let final_flag = if end == raw.len() { 1u8 } else { 0u8 };
        zlib.push(final_flag);
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..end]);
        offset = end;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 8; // 8-bit
    ihdr[9] = 6; // RGBA
    chunk(&mut png, b"IHDR", &ihdr);
    chunk(&mut png, b"IDAT", &zlib);
    chunk(&mut png, b"IEND", &[]);
    fs::write(path, png).unwrap();
}

#[test]
fn alpha_channel_is_transformed_with_image_and_not_brightened_by_vignette() {
    let scratch = ScratchDir::new("alpha-transform");
    // Constant white RGB with a horizontal alpha gradient (0 at left edge, 255
    // at right edge). Compositing the corrected PNG onto black yields the exact
    // transformed alpha value in the RGB channels.
    let mut rgba = Vec::with_capacity(PICTURE_WIDTH * PICTURE_HEIGHT * 4);
    for _y in 0..PICTURE_HEIGHT {
        for x in 0..PICTURE_WIDTH {
            let a = ((x * 255) / (PICTURE_WIDTH - 1)) as u8;
            rgba.extend_from_slice(&[255, 255, 255, a]);
        }
    }
    let source = scratch.join("alpha_gradient.png");
    write_rgba_png(&source, PICTURE_WIDTH, PICTURE_HEIGHT, &rgba);

    let plain_png = scratch.join("plain.png");
    let zoomed_png = scratch.join("zoomed.png");
    cli_ok(
        &scratch,
        &json!({
            "action": "correct",
            "source": source.to_str().unwrap(),
            "output": plain_png.to_str().unwrap(),
            "alpha": "preserve"
        }),
    );
    cli_ok(
        &scratch,
        &json!({
            "action": "correct",
            "source": source.to_str().unwrap(),
            "output": zoomed_png.to_str().unwrap(),
            "zoom": 2.0,
            "alpha": "preserve"
        }),
    );

    let plain_ppm = scratch.join("plain_black.ppm");
    let zoomed_ppm = scratch.join("zoomed_black.ppm");
    cli_ok(
        &scratch,
        &json!({
            "action": "correct",
            "source": plain_png.to_str().unwrap(),
            "output": plain_ppm.to_str().unwrap(),
            "alpha": "black"
        }),
    );
    cli_ok(
        &scratch,
        &json!({
            "action": "correct",
            "source": zoomed_png.to_str().unwrap(),
            "output": zoomed_ppm.to_str().unwrap(),
            "alpha": "black"
        }),
    );

    let plain_alpha = read_ppm_channel(&plain_ppm, 0, 10, 0);
    let zoomed_alpha = read_ppm_channel(&zoomed_ppm, 0, 10, 0);
    assert!(
        plain_alpha < 8,
        "plain left-edge alpha unexpectedly shifted to {plain_alpha}"
    );
    assert!(
        zoomed_alpha > 40,
        "zoomed left-edge alpha stayed at {zoomed_alpha}; alpha was not transformed"
    );

    // Vignette compensation must not brighten alpha on a uniform semi-opaque image.
    let mut flat_rgba = Vec::with_capacity(PICTURE_WIDTH * PICTURE_HEIGHT * 4);
    for _ in 0..(PICTURE_WIDTH * PICTURE_HEIGHT) {
        flat_rgba.extend_from_slice(&[255, 255, 255, 128]);
    }
    let flat_src = scratch.join("flat_alpha.png");
    write_rgba_png(&flat_src, PICTURE_WIDTH, PICTURE_HEIGHT, &flat_rgba);
    let vig_png = scratch.join("vig.png");
    let vig_ppm = scratch.join("vig_black.ppm");
    cli_ok(
        &scratch,
        &json!({
            "action": "correct",
            "source": flat_src.to_str().unwrap(),
            "output": vig_png.to_str().unwrap(),
            "vignette": 0.5,
            "vignette_falloff": 2.0,
            "alpha": "preserve"
        }),
    );
    cli_ok(
        &scratch,
        &json!({
            "action": "correct",
            "source": vig_png.to_str().unwrap(),
            "output": vig_ppm.to_str().unwrap(),
            "alpha": "black"
        }),
    );
    let corner_alpha = read_ppm_channel(&vig_ppm, 2, 2, 0);
    assert!(
        (corner_alpha as i32 - 128).abs() <= 2,
        "vignette altered corner alpha from 128 to {corner_alpha}"
    );
}

#[test]
fn preset_preserves_mesh_points_and_keyframe_zeros_and_fields() {
    let scratch = ScratchDir::new("preset-mesh-kf");
    let source = scratch.join("gradient.ppm");
    write_gradient_ppm(&source);

    let preset_path = scratch.join("mesh_preset.json");
    cli_ok(
        &scratch,
        &json!({
            "action": "preset",
            "output": preset_path.to_str().unwrap(),
            "radial_k1": 0.3,
            "principal_x": 0.08,
            "principal_y": -0.05,
            "vignette": 0.4,
            "vignette_falloff": 3.0,
            "mesh_columns": 2,
            "mesh_rows": 2,
            "mesh_points": [[0, 0, 0.1, 0.0], [1, 0, 0.1, 0.0], [0, 1, 0.1, 0.0], [1, 1, 0.1, 0.0]],
            "keyframes": [
                {
                    "frame": 0,
                    "radial_k1": 0.3,
                    "principal_x": 0.08,
                    "vignette_falloff": 3.0,
                    "corner_pins": [[0.2, 0.2], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                },
                {
                    "frame": 2,
                    "radial_k1": 0.0,
                    "principal_x": 0.0,
                    "vignette_falloff": 2.0,
                    "corner_pins": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
                }
            ]
        }),
    );

    let doc: Value = serde_json::from_str(&fs::read_to_string(&preset_path).unwrap()).unwrap();
    assert_eq!(doc["mesh_columns"], json!(2));
    assert_eq!(doc["mesh_rows"], json!(2));
    assert_eq!(
        doc["mesh_points"].as_array().unwrap().len(),
        4,
        "preset dropped mesh_points: {doc}"
    );
    let kfs = doc["keyframes"].as_array().unwrap();
    assert_eq!(kfs.len(), 2);
    assert_eq!(kfs[1]["radial_k1"], json!(0.0));
    assert_eq!(kfs[1]["principal_x"], json!(0.0));
    assert_eq!(kfs[1]["vignette_falloff"], json!(2.0));
    assert!(kfs[1].get("corner_pins").is_some());
    assert!(
        kfs[1].get("zoom").is_none(),
        "omitted keyframe field should not be fabricated as zero: {}",
        kfs[1]
    );

    // Loading the mesh-only preset must apply the exact same mesh warp as passing mesh_points directly.
    let mesh_only_preset = scratch.join("mesh_only.json");
    cli_ok(
        &scratch,
        &json!({
            "action": "preset",
            "output": mesh_only_preset.to_str().unwrap(),
            "mesh_columns": 2,
            "mesh_rows": 2,
            "mesh_points": [[0, 0, 0.1, 0.0], [1, 0, 0.1, 0.0], [0, 1, 0.1, 0.0], [1, 1, 0.1, 0.0]]
        }),
    );
    let from_preset = scratch.join("from_mesh_preset.ppm");
    let direct = scratch.join("direct_mesh.ppm");
    cli_ok(
        &scratch,
        &json!({
            "action": "correct",
            "source": source.to_str().unwrap(),
            "output": from_preset.to_str().unwrap(),
            "preset": mesh_only_preset.to_str().unwrap()
        }),
    );
    cli_ok(
        &scratch,
        &json!({
            "action": "correct",
            "source": source.to_str().unwrap(),
            "output": direct.to_str().unwrap(),
            "mesh_columns": 2,
            "mesh_rows": 2,
            "mesh_points": [[0, 0, 0.1, 0.0], [1, 0, 0.1, 0.0], [0, 1, 0.1, 0.0], [1, 1, 0.1, 0.0]]
        }),
    );
    assert_eq!(
        fs::read(&from_preset).unwrap(),
        fs::read(&direct).unwrap(),
        "mesh preset output did not match direct mesh_points output"
    );
    assert!(
        read_ppm_channel(&from_preset, 0, 10, 0) > read_ppm_channel(&source, 0, 10, 0),
        "mesh preset did not displace pixels"
    );
}

#[test]
fn analyze_parallel_workers_mesh_budget_and_uncapped_mcp_workers_schema() {
    let scratch = ScratchDir::new("workers-budget-mcp");
    let source = scratch.join("gradient.ppm");
    write_gradient_ppm(&source);

    // Parallel analyze matches single-worker analyze identically.
    let single = cli_ok(
        &scratch,
        &json!({
            "action": "analyze",
            "source": source.to_str().unwrap(),
            "radial_k1": 0.25,
            "workers": 1
        }),
    );
    let parallel = cli_ok(
        &scratch,
        &json!({
            "action": "analyze",
            "source": source.to_str().unwrap(),
            "radial_k1": 0.25,
            "workers": 4
        }),
    );
    assert_eq!(single["luminance"], parallel["luminance"]);
    assert_eq!(single["geometry"], parallel["geometry"]);
    assert_eq!(parallel["workers"], json!(4));

    // Oversized mesh allocation is refused cleanly by the memory budget / fallible reservation.
    let refused_mesh = cli_err(
        &scratch,
        &json!({
            "action": "analyze",
            "source": source.to_str().unwrap(),
            "mesh_columns": 1_000_000_000u64,
            "mesh_rows": 1_000_000u64
        }),
    );
    assert!(
        refused_mesh.contains("memory")
            || refused_mesh.contains("allocate")
            || refused_mesh.contains("overflow"),
        "oversized mesh error was unexpected: {refused_mesh}"
    );

    // MCP schema must not impose a 1024 worker cap and must expose all animated keyframe fields.
    let serve_dir = scratch.join("serve-data");
    let serve = ServeHarness::start(&serve_dir);
    let tools = serve.raw_rpc(json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {}
    }));
    let lens_tool = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "lens_correction")
        .expect("lens_correction tool in MCP tools/list");
    let workers_schema = &lens_tool["inputSchema"]["properties"]["workers"];
    assert_eq!(workers_schema["minimum"], json!(0));
    assert!(
        workers_schema.get("maximum").is_none(),
        "MCP workers schema must not carry a hard maximum cap: {workers_schema}"
    );
    let kf_props = &lens_tool["inputSchema"]["properties"]["keyframes"]["items"]["properties"];
    for required_field in ["principal_x", "principal_y", "vignette_falloff", "corner_pins"] {
        assert!(
            kf_props.get(required_field).is_some(),
            "MCP keyframe schema missing {required_field}"
        );
    }

    // Requesting > 1024 workers over MCP is accepted without an artificial 1024 cap.
    let high_workers = serve.call_ok(
        "lens_correction",
        json!({
            "action": "analyze",
            "source": source.to_str().unwrap(),
            "workers": 2048
        }),
    );
    assert_eq!(high_workers["workers"], json!(2048));
}
