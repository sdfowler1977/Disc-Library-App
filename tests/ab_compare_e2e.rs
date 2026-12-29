//! End-to-end ownership of the A/B comparison view: the
//! shipped binary compares real PNG, BMP and decoded video inputs, writes
//! real stills and real containers, reports real metrics, refuses bad
//! requests before any I/O, serves the same operation over MCP, and lets
//! saved settings drive it.

#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// A directory inside the project tree, removed when the test ends.
struct TempDir(PathBuf);

impl TempDir {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scratch_dir(name: &str) -> TempDir {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "ab-compare-e2e-{name}-{}-{stamp}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    TempDir(dir)
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

fn run(data: &Path, args: &[&str]) -> std::process::Output {
    Command::new(binary())
        .args(args)
        .env("DISC_LIBRARY_DATA", data)
        .output()
        .expect("the product runs")
}

/// Run the product and require a successful JSON answer.
fn run_json(data: &Path, args: &[&str]) -> Value {
    let output = run(data, args);
    assert!(
        output.status.success(),
        "command {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("the answer is JSON")
}

/// Run the product and require a refusal; the refusal text comes back.
fn run_refused(data: &Path, args: &[&str]) -> String {
    let output = run(data, args);
    assert!(
        !output.status.success(),
        "command {args:?} must fail, but it answered: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

// ---------------------------------------------------------------------------
// Still-image fixtures built byte by byte
// ---------------------------------------------------------------------------

fn crc32(bytes: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (index, slot) in table.iter_mut().enumerate() {
        let mut value = index as u32;
        for _ in 0..8 {
            value = if value & 1 != 0 {
                0xEDB8_8320 ^ (value >> 1)
            } else {
                value >> 1
            };
        }
        *slot = value;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc = table[((crc ^ byte as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc ^ 0xFFFF_FFFF
}

fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in bytes {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// A zlib stream holding the payload in stored (uncompressed) blocks, which
/// the product's own inflate reads back.
fn zlib_stored(payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = if payload.is_empty() {
        vec![]
    } else {
        payload.chunks(0xFFFF).collect()
    };
    let count = blocks.len().max(1);
    for (index, block) in blocks.iter().enumerate() {
        let last = index + 1 == count;
        out.push(if last { 1 } else { 0 });
        out.extend_from_slice(&(block.len() as u16).to_le_bytes());
        out.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
        out.extend_from_slice(block);
    }
    if blocks.is_empty() {
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0xFFFFu16.to_le_bytes());
    }
    out.extend_from_slice(&adler32(payload).to_be_bytes());
    out
}

fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let mut covered = Vec::with_capacity(kind.len() + data.len());
    covered.extend_from_slice(kind);
    covered.extend_from_slice(data);
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(&covered).to_be_bytes());
}

/// A real 8-bit truecolour PNG of the given RGB pixels.
fn make_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    assert_eq!(rgb.len(), width as usize * height as usize * 3);
    let mut raw = Vec::with_capacity((width as usize * 3 + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0);
        raw.extend_from_slice(&rgb[y * width as usize * 3..(y + 1) * width as usize * 3]);
    }
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut png = Vec::new();
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &zlib_stored(&raw));
    push_chunk(&mut png, b"IEND", &[]);
    png
}

/// A real 24-bit bottom-up BMP of the given RGB pixels.
fn make_bmp(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    assert_eq!(rgb.len(), width as usize * height as usize * 3);
    let stride = (width as usize * 3 + 3) / 4 * 4;
    let data_offset = 14usize + 40usize;
    let mut out = Vec::new();
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&((data_offset + stride * height as usize) as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(data_offset as u32).to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&((stride * height as usize) as u32).to_le_bytes());
    out.extend_from_slice(&2835u32.to_le_bytes());
    out.extend_from_slice(&2835u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for y in (0..height as usize).rev() {
        let mut row = vec![0u8; stride];
        for x in 0..width as usize {
            let base = (y * width as usize + x) * 3;
            row[x * 3] = rgb[base + 2];
            row[x * 3 + 1] = rgb[base + 1];
            row[x * 3 + 2] = rgb[base];
        }
        out.extend_from_slice(&row);
    }
    out
}

/// The top-level box types an MP4 file declares, in order.
fn mp4_boxes(bytes: &[u8]) -> Vec<(String, usize)> {
    let mut boxes = Vec::new();
    let mut pos = 0;
    while pos + 8 <= bytes.len() {
        let size = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = String::from_utf8_lossy(&bytes[pos + 4..pos + 8]).to_string();
        assert!(size >= 8, "the {kind} box is too small");
        boxes.push((kind, size));
        pos += size;
    }
    boxes
}

/// The width and height a PNG header declares, read from the written file.
fn png_dimensions(path: &Path) -> (u32, u32) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(
        &bytes[0..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
    );
    assert_eq!(&bytes[12..16], b"IHDR");
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    (width, height)
}

/// The first `count` bytes of a written file.
fn head(path: &Path, count: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; count];
    fs::File::open(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .read_exact(&mut bytes)
        .unwrap();
    bytes
}

// ---------------------------------------------------------------------------
// Picture fixtures with exactly known differences
// ---------------------------------------------------------------------------

const WIDTH: u32 = 32;
const HEIGHT: u32 = 32;

/// A gradient whose channels stay inside 0..128 so a +32 red bump never wraps.
fn gradient_rgb() -> Vec<u8> {
    let mut rgb = vec![0u8; WIDTH as usize * HEIGHT as usize * 3];
    for y in 0..HEIGHT as usize {
        for x in 0..WIDTH as usize {
            let base = (y * WIDTH as usize + x) * 3;
            rgb[base] = (x * 4 % 128) as u8;
            rgb[base + 1] = (y * 4 % 128) as u8;
            rgb[base + 2] = ((x + y) * 2 % 128) as u8;
        }
    }
    rgb
}

/// The gradient with every red channel lifted by exactly 32.
fn red_bumped_rgb() -> Vec<u8> {
    let mut rgb = gradient_rgb();
    for pixel in rgb.chunks_exact_mut(3) {
        pixel[0] += 32;
    }
    rgb
}

fn clip_spec(luma: u8) -> Mpeg2ClipSpec {
    Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 3,
        telecined: false,
        letterboxed: false,
        luma_level: luma,
    }
}

fn write_video_fixture(dir: &Path, name: &str, luma: u8) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, generate_mpeg2_clip(&clip_spec(luma))).unwrap();
    path
}

fn comparison(source: &Path, second: &Path, output: &Path, extra: Value) -> Value {
    let mut request = json!({
        "source": source.to_string_lossy(),
        "second": second.to_string_lossy(),
        "output": output.to_string_lossy(),
    });
    for (key, value) in extra.as_object().unwrap() {
        request
            .as_object_mut()
            .unwrap()
            .insert(key.clone(), value.clone());
    }
    run_json(
        source.parent().unwrap(),
        &["--ab-compare", &serde_json::to_string(&request).unwrap()],
    )
}

fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("a number, got {value}"))
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual}"
    );
}

// ---------------------------------------------------------------------------
// The served product
// ---------------------------------------------------------------------------

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).expect("the data directory is created");
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n\nadv.serve_acp=true\nadv.serve_a2a=true\n",
        )
        .expect("the settings enable MCP");
        let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is bound");
        let port = listener.local_addr().expect("the port is known").port();
        drop(listener);
        let mut child = Command::new(binary())
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the RPC server starts");
        let mut address = String::new();
        BufReader::new(
            child
                .stdout
                .as_mut()
                .expect("the server prints its address"),
        )
        .read_line(&mut address)
        .expect("the address line is read");
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server printed {address:?}"
        );
        let key_path = data.join("server.key");
        let deadline = Instant::now() + Duration::from_secs(30);
        let key = loop {
            if let Ok(text) = fs::read_to_string(&key_path) {
                let text = text.trim().to_string();
                if !text.is_empty() {
                    break text;
                }
            }
            assert!(Instant::now() < deadline, "no bearer key appeared");
            thread::sleep(Duration::from_millis(50));
        };
        Serve { child, port, key }
    }

    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn rpc_raw(&self, body: &Value) -> Value {
        self.endpoint("mcp", body)
    }

    fn endpoint(&self, endpoint: &str, body: &Value) -> Value {
        let payload = serde_json::to_vec(body).unwrap();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        write!(
            stream,
            "POST /{endpoint} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        )
        .expect("the request is written");
        stream.write_all(&payload).expect("the request is sent");
        stream.flush().expect("the request is flushed");
        let mut response = Vec::new();
        stream
            .read_to_end(&mut response)
            .expect("the reply is read");
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the reply has headers");
        serde_json::from_slice(&response[split + 4..]).expect("JSON-RPC reply")
    }

    fn rpc(&self, body: &Value) -> Value {
        let reply = self.rpc_raw(body);
        assert!(reply.get("error").is_none(), "RPC failed: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": arguments}
        }))
    }

    fn tools(&self) -> Value {
        self.rpc(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}
        }))["tools"]
            .clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

#[test]
fn side_by_side_png_comparison_reports_exact_metrics() {
    let scratch = scratch_dir("side-by-side");
    let dir = scratch.path();
    let first = dir.join("first.png");
    let second = dir.join("second.png");
    let output = dir.join("cmp.png");
    fs::write(&first, make_png(WIDTH, HEIGHT, &gradient_rgb())).unwrap();
    fs::write(&second, make_png(WIDTH, HEIGHT, &red_bumped_rgb())).unwrap();

    let result = comparison(
        &first,
        &second,
        &output,
        json!({"mode": "side_by_side", "metrics": true}),
    );

    assert_eq!(result["format"], "png");
    assert_eq!(result["width"], 64);
    assert_eq!(result["height"], 32);
    assert_eq!(result["frames"], 1);
    assert_eq!(result["mode"], "side_by_side");
    assert_eq!(number(&result["split_ratio"]), 0.5);
    assert_eq!(number(&result["difference_gain"]), 1.0);
    assert_eq!(result["first"]["path"], first.to_string_lossy().as_ref());
    assert_eq!(result["first"]["width"], 32);
    assert_eq!(result["second"]["width"], 32);
    assert_eq!(result["second"]["frames"], 1);
    assert_eq!(
        result["output"],
        std::path::absolute(&output)
            .unwrap()
            .to_string_lossy()
            .as_ref()
    );

    // The written still is a real PNG of the doubled side-by-side geometry.
    assert_eq!(&head(&output, 2), b"\x89P");
    assert_eq!(png_dimensions(&output), (64, 32));

    // The red channel moved by exactly 32 everywhere; green and blue did not.
    let sidecar_path = dir.join("cmp.metrics.json");
    let sidecar: Value = serde_json::from_slice(&fs::read(&sidecar_path).unwrap()).unwrap();
    assert_eq!(sidecar["operation"], "ab_compare");
    assert_eq!(sidecar["mode"], "side_by_side");
    assert_eq!(sidecar["frames_compared"], 1);
    let frame = &sidecar["frames"][0];
    assert_eq!(frame["index"], 0);
    assert_eq!(frame["identical"], false);
    assert_eq!(frame["max_delta"], 32);
    let expected_mse = 1024.0 / 3.0;
    assert_close(number(&frame["mse"]), expected_mse, 1e-6, "mse");
    assert_close(number(&frame["rmse"]), expected_mse.sqrt(), 1e-6, "rmse");
    assert_close(number(&frame["mae"]), 32.0 / 3.0, 1e-6, "mae");
    let expected_psnr = 10.0 * (65025.0 / expected_mse).log10();
    assert_close(number(&frame["psnr_db"]), expected_psnr, 1e-4, "psnr_db");
    let ssim = number(&frame["ssim"]);
    assert!(
        ssim > 0.0 && ssim < 1.0,
        "ssim of a changed frame, got {ssim}"
    );
    assert_close(
        number(&frame["channels"]["red"]["mean_delta"]),
        32.0,
        1e-9,
        "red mean delta",
    );
    assert_close(
        number(&frame["channels"]["red"]["rmse"]),
        32.0,
        1e-9,
        "red rmse",
    );
    assert_close(
        number(&frame["channels"]["green"]["mean_delta"]),
        0.0,
        1e-9,
        "green mean delta",
    );
    assert_close(
        number(&frame["channels"]["blue"]["mean_delta"]),
        0.0,
        1e-9,
        "blue mean delta",
    );

    // The aggregate travels in the answer too.
    let aggregate = &result["metrics"];
    assert_eq!(aggregate["frames_compared"], 1);
    assert_eq!(aggregate["identical_frames"], 0);
    assert_eq!(aggregate["max_delta"], 32);
    assert_close(
        number(&aggregate["mean_psnr_db"]),
        expected_psnr,
        1e-4,
        "mean psnr",
    );
    assert_eq!(
        sidecar["aggregate"]["mean_psnr_db"],
        result["metrics"]["mean_psnr_db"]
    );
}

#[test]
fn identical_inputs_report_identical_frames_and_null_psnr() {
    let scratch = scratch_dir("identical");
    let dir = scratch.path();
    let first = dir.join("first.png");
    let output = dir.join("same.png");
    let rgb = gradient_rgb();
    fs::write(&first, make_png(WIDTH, HEIGHT, &rgb)).unwrap();
    fs::write(
        &first.with_file_name("copy.png"),
        make_png(WIDTH, HEIGHT, &rgb),
    )
    .unwrap();
    let second = dir.join("copy.png");

    let result = comparison(
        &first,
        &second,
        &output,
        json!({"mode": "difference", "metrics": true}),
    );

    assert_eq!(result["format"], "png");
    assert_eq!(result["width"], 32);
    assert_eq!(result["height"], 32);
    assert_eq!(result["metrics"]["frames_compared"], 1);
    assert_eq!(result["metrics"]["identical_frames"], 1);
    assert_eq!(result["metrics"]["max_delta"], 0);
    assert!(
        result["metrics"]["mean_psnr_db"].is_null(),
        "an identical pair has no finite PSNR"
    );

    let sidecar: Value =
        serde_json::from_slice(&fs::read(dir.join("same.metrics.json")).unwrap()).unwrap();
    let frame = &sidecar["frames"][0];
    assert_eq!(frame["identical"], true);
    assert_eq!(number(&frame["mse"]), 0.0);
    assert_eq!(number(&frame["rmse"]), 0.0);
    assert_eq!(number(&frame["mae"]), 0.0);
    assert_eq!(frame["max_delta"], 0);
    assert!(
        frame["psnr_db"].is_null(),
        "an identical frame has no finite PSNR"
    );
    assert_close(
        number(&frame["ssim"]),
        1.0,
        1e-12,
        "ssim of an identical pair",
    );

    assert_eq!(&head(&output, 2), b"\x89P");
    assert_eq!(png_dimensions(&output), (32, 32));
}

#[test]
fn bmp_inputs_compare_through_split_modes_without_metrics_sidecar() {
    let scratch = scratch_dir("bmp");
    let dir = scratch.path();
    let first = dir.join("first.bmp");
    let second = dir.join("second.bmp");
    fs::write(&first, make_bmp(WIDTH, HEIGHT, &gradient_rgb())).unwrap();
    fs::write(&second, make_bmp(WIDTH, HEIGHT, &red_bumped_rgb())).unwrap();

    let vertical = dir.join("split_v.bmp");
    let result = comparison(
        &first,
        &second,
        &vertical,
        json!({"mode": "split_vertical", "split_ratio": 0.25}),
    );
    assert_eq!(result["format"], "bmp");
    assert_eq!(result["width"], 32);
    assert_eq!(result["height"], 32);
    assert_eq!(number(&result["split_ratio"]), 0.25);
    // The answer always carries the aggregate; the switch writes the sidecar.
    assert_eq!(result["metrics"]["frames_compared"], 1);
    assert_eq!(result["metrics"]["identical_frames"], 0);
    assert_eq!(&head(&vertical, 2), b"BM");
    assert!(
        !dir.join("split_v.metrics.json").exists(),
        "no sidecar without the switch"
    );

    let horizontal = dir.join("split_h.bmp");
    let result = comparison(
        &first,
        &second,
        &horizontal,
        json!({"mode": "split_horizontal", "split_ratio": 0.75, "metrics": true}),
    );
    assert_eq!(result["format"], "bmp");
    assert_eq!(&head(&horizontal, 2), b"BM");
    assert!(dir.join("split_h.metrics.json").exists());

    let difference = dir.join("diff.bmp");
    let result = comparison(
        &first,
        &second,
        &difference,
        json!({"mode": "difference", "difference_gain": 2.0, "metrics": true}),
    );
    assert_eq!(result["format"], "bmp");
    assert_eq!(number(&result["difference_gain"]), 2.0);
    assert_eq!(&head(&difference, 2), b"BM");
    let sidecar: Value =
        serde_json::from_slice(&fs::read(dir.join("diff.metrics.json")).unwrap()).unwrap();
    let max_delta = sidecar["frames"][0]["max_delta"].as_u64().unwrap();
    assert!(max_delta >= 32, "the bump shows up, got {max_delta}");
}

#[test]
fn video_inputs_compare_into_real_mp4_and_mkv_containers() {
    let scratch = scratch_dir("video");
    let dir = scratch.path();
    // luma_level keeps three bits in the encoder, so the two clips differ
    // in their DC luma by a real, visible amount.
    let first = write_video_fixture(dir, "first.m2v", 16);
    let second = write_video_fixture(dir, "second.m2v", 20);

    let mp4 = dir.join("cmp.mp4");
    let result = comparison(
        &first,
        &second,
        &mp4,
        json!({"mode": "side_by_side", "metrics": true}),
    );
    assert_eq!(result["format"], "mp4");
    assert_eq!(result["width"], 128);
    assert_eq!(result["height"], 48);
    assert_eq!(result["frames"], 3);
    let bytes = fs::read(&mp4).unwrap();
    assert_eq!(
        &bytes[4..8],
        b"ftyp",
        "the file is an MP4, not a renamed still"
    );
    let boxes = mp4_boxes(&bytes);
    let kinds: Vec<&str> = boxes.iter().map(|(kind, _)| kind.as_str()).collect();
    assert!(
        kinds.contains(&"moov"),
        "the file carries a movie box: {kinds:?}"
    );
    assert!(
        kinds.contains(&"mdat"),
        "the file carries media data: {kinds:?}"
    );
    let media = boxes.iter().find(|(kind, _)| kind == "mdat").unwrap().1;
    assert!(
        media > 8,
        "the media box holds encoded frames, got {media} bytes"
    );

    let mkv = dir.join("cmp.mkv");
    let result = comparison(&first, &second, &mkv, json!({"mode": "difference"}));
    assert_eq!(result["format"], "mkv");
    assert_eq!(result["width"], 64);
    assert_eq!(result["height"], 48);
    assert_eq!(result["frames"], 3);
    let bytes = fs::read(&mkv).unwrap();
    assert_eq!(
        &bytes[0..4],
        &[0x1A, 0x45, 0xDF, 0xA3],
        "the file is an EBML/MKV stream"
    );
    assert!(
        bytes
            .windows(4)
            .any(|window| window == &[0x18, 0x53, 0x80, 0x67]),
        "the file carries an EBML segment"
    );

    let sidecar: Value =
        serde_json::from_slice(&fs::read(dir.join("cmp.metrics.json")).unwrap()).unwrap();
    let frames = sidecar["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 3);
    for frame in frames {
        assert_eq!(frame["identical"], false);
        assert!(number(&frame["psnr_db"]).is_finite());
    }
    assert_eq!(sidecar["aggregate"]["frames_compared"], 3);
    assert_eq!(sidecar["aggregate"]["identical_frames"], 0);
}

#[test]
fn unsupported_output_extensions_are_refused_before_writing() {
    let scratch = scratch_dir("refusals");
    let dir = scratch.path();
    let first = dir.join("first.png");
    let second = dir.join("second.png");
    fs::write(&first, make_png(WIDTH, HEIGHT, &gradient_rgb())).unwrap();
    fs::write(&second, make_png(WIDTH, HEIGHT, &red_bumped_rgb())).unwrap();

    let exotic = dir.join("cmp.xyz");
    let error = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": first.to_string_lossy(),
                "second": second.to_string_lossy(),
                "output": exotic.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        error.contains("Unsupported comparison output extension"),
        "the refusal names the extension: {error}"
    );
    assert!(
        error.contains("png, bmp, mp4, mkv, mov, ts, flv, fmp4 or hybrid_mp4"),
        "the refusal lists what is supported: {error}"
    );
    assert!(
        !exotic.exists(),
        "nothing was written for a refused extension"
    );

    let bare = dir.join("cmp");
    let error = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": first.to_string_lossy(),
                "second": second.to_string_lossy(),
                "output": bare.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(error.contains("carries no extension"), "{error}");
    assert!(
        !bare.exists(),
        "nothing was written for an extensionless output"
    );
}

#[test]
fn strict_field_validation_refuses_bad_requests_before_io() {
    let scratch = scratch_dir("strict");
    let dir = scratch.path();
    let first = dir.join("first.png");
    let second = dir.join("second.png");
    fs::write(&first, make_png(WIDTH, HEIGHT, &gradient_rgb())).unwrap();
    fs::write(&second, make_png(WIDTH, HEIGHT, &red_bumped_rgb())).unwrap();

    let request = |overrides: Value| {
        let mut request = json!({
            "source": first.to_string_lossy(),
            "second": second.to_string_lossy(),
            "output": dir.join("never.png").to_string_lossy(),
        });
        for (key, value) in overrides.as_object().unwrap() {
            request
                .as_object_mut()
                .unwrap()
                .insert(key.clone(), value.clone());
        }
        request
    };

    let cases: Vec<(Value, &str)> = vec![
        (
            request(json!({"colour": "red"})),
            "ab_compare: unknown field \"colour\"",
        ),
        (
            request(json!({"mode": "checkerboard"})),
            "The ab_compare mode must be side_by_side, split_horizontal, split_vertical, difference or heatmap",
        ),
        (
            request(json!({"split_ratio": 1.5})),
            "The ab_compare split_ratio must sit between 0 and 1",
        ),
        (
            request(json!({"split_ratio": -0.25})),
            "The ab_compare split_ratio must sit between 0 and 1",
        ),
        (
            request(json!({"split_ratio": "0.5"})),
            "The ab_compare split_ratio must be a finite number",
        ),
        (
            request(json!({"difference_gain": 0.0})),
            "The ab_compare difference_gain must be larger than zero",
        ),
        (
            request(json!({"difference_gain": -2.0})),
            "The ab_compare difference_gain must be larger than zero",
        ),
        (
            request(json!({"metrics": "yes"})),
            "The ab_compare metrics flag must be a switch",
        ),
        (
            json!({
                "source": first.to_string_lossy(),
                "output": dir.join("never.png").to_string_lossy(),
            }),
            "The A/B comparison needs second",
        ),
        (
            json!({
                "source": "",
                "second": second.to_string_lossy(),
                "output": dir.join("never.png").to_string_lossy(),
            }),
            "The ab_compare source must name a file",
        ),
        (
            json!({
                "source": 7,
                "second": second.to_string_lossy(),
                "output": dir.join("never.png").to_string_lossy(),
            }),
            "The ab_compare source must name a file",
        ),
    ];

    for (request, expected) in cases {
        let error = run_refused(dir, &["--ab-compare", &request.to_string()]);
        assert!(
            error.contains(expected),
            "expected {expected:?} in the refusal, got {error:?}"
        );
        assert!(
            !dir.join("never.png").exists(),
            "no I/O happened before the refusal for {request}"
        );
    }
}

#[test]
fn split_ratio_edges_zero_and_one_are_accepted() {
    let scratch = scratch_dir("edges");
    let dir = scratch.path();
    let first = dir.join("first.png");
    let second = dir.join("second.png");
    fs::write(&first, make_png(WIDTH, HEIGHT, &gradient_rgb())).unwrap();
    fs::write(&second, make_png(WIDTH, HEIGHT, &red_bumped_rgb())).unwrap();

    for ratio in [0.0f64, 1.0] {
        let output = dir.join(format!("edge_{ratio}.png"));
        let result = comparison(
            &first,
            &second,
            &output,
            json!({"mode": "split_vertical", "split_ratio": ratio}),
        );
        assert_eq!(result["format"], "png");
        assert_eq!(number(&result["split_ratio"]), ratio);
        assert_eq!(png_dimensions(&output), (32, 32));
    }
}

#[test]
fn served_mcp_offers_a_strict_schema_and_runs_the_comparison() {
    let scratch = scratch_dir("serve");
    let dir = scratch.path();
    let server_dir = dir.join("server");
    let first = dir.join("first.png");
    let second = dir.join("second.png");
    fs::write(&first, make_png(WIDTH, HEIGHT, &gradient_rgb())).unwrap();
    fs::write(&second, make_png(WIDTH, HEIGHT, &red_bumped_rgb())).unwrap();
    let server = Serve::start(&server_dir);

    // The served schema is strict and carries the real mode list.
    let tools = server.tools();
    let tool = tools
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "ab_compare")
        .expect("the operation is served");
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    let properties = &schema["properties"];
    assert_eq!(properties["input"]["type"], json!(["object", "string"]));
    for key in ["source", "second", "output"] {
        assert_eq!(properties[key]["type"], "string", "{key} is a string");
        assert_eq!(
            properties[key]["minLength"], 1,
            "{key} must advertise minLength: 1 in closed MCP inputSchema"
        );
    }
    assert_eq!(
        properties["mode"]["enum"],
        json!([
            "side_by_side",
            "split_horizontal",
            "split_vertical",
            "difference",
            "heatmap"
        ])
    );
    assert_eq!(properties["split_ratio"]["type"], "number");
    assert_eq!(properties["split_ratio"]["minimum"], json!(0.0));
    assert_eq!(properties["split_ratio"]["maximum"], json!(1.0));
    assert_eq!(properties["difference_gain"]["type"], "number");
    assert_eq!(
        properties["difference_gain"]["exclusiveMinimum"],
        json!(0.0)
    );
    assert_eq!(properties["metrics"]["type"], "boolean");
    assert_eq!(properties["reference"]["enum"], json!(["first", "second"]));
    assert_eq!(properties["alignment"]["enum"], json!(["frame", "time"]));
    assert_eq!(
        properties["video_codec"]["enum"],
        json!([
            "auto",
            "h264",
            "h264_intra",
            "hevc",
            "prores",
            "prores_hq",
            "prores_lt",
            "prores_proxy"
        ])
    );
    assert_eq!(
        properties["rate_control"]["enum"],
        json!(["vbr", "cbr", "crf", "cqp", "lossless", "abr"])
    );
    assert_eq!(
        properties["multipass"]["enum"],
        json!(["single", "quarter_res", "full_res"])
    );
    assert_eq!(properties["video_bitrate_kbps"]["minimum"], json!(1));
    assert_eq!(properties["max_bitrate_kbps"]["minimum"], json!(0));
    assert_eq!(properties["qp_crf"]["maximum"], json!(51));
    assert_eq!(properties["cfr"]["type"], "boolean");
    let fps_one_of = properties["output_fps"]["oneOf"]
        .as_array()
        .expect("output_fps must declare strict oneOf schema");
    assert_eq!(
        fps_one_of.len(),
        3,
        "output_fps supports rational/number string, positive number, or [num, den] array"
    );
    assert_eq!(fps_one_of[0]["type"], "string");
    assert!(fps_one_of[0]["pattern"]
        .as_str()
        .is_some_and(|p| p.contains("[1-9]")));
    assert_eq!(fps_one_of[1]["type"], "number");
    assert_eq!(fps_one_of[1]["exclusiveMinimum"], json!(0.0));
    assert_eq!(fps_one_of[2]["type"], "array");
    assert_eq!(fps_one_of[2]["minItems"], json!(2));
    assert_eq!(fps_one_of[2]["maxItems"], json!(2));
    assert_eq!(properties["keyframe_interval"]["minimum"], json!(0));
    assert_eq!(
        schema["oneOf"][0]["required"],
        json!(["source", "second", "output"])
    );
    assert_eq!(schema["oneOf"][1]["maxProperties"], 1);
    let wrapped = &schema["oneOf"][1]["properties"]["input"]["anyOf"][0];
    assert_eq!(wrapped["additionalProperties"], false);
    assert_eq!(wrapped["properties"]["alignment"], properties["alignment"]);

    // All core ab_compare settings keys must report category "nle_color" via settings_get.
    for key in [
        "ab_compare",
        "ab_compare.mode",
        "ab_compare.reference",
        "ab_compare.alignment",
        "ab_compare.split_ratio",
        "ab_compare.difference_gain",
        "ab_compare.metrics",
        "ab_compare.output_fps",
    ] {
        let got = server.call("settings_get", json!({"key": key}));
        assert_eq!(got["isError"], false, "settings_get {key} failed: {got}");
        assert_eq!(
            got["structuredContent"]["category"], "nle_color",
            "{key} must report category nle_color over RPC"
        );
    }

    // A wrapped input runs the comparison and writes a real file.
    let heat = dir.join("heat.png");
    let result = server.call(
        "ab_compare",
        json!({"input": {
            "source": first.to_string_lossy(),
            "second": second.to_string_lossy(),
            "output": heat.to_string_lossy(),
            "mode": "heatmap",
            "metrics": true,
        }}),
    );
    assert_eq!(result["isError"], false, "the call was refused: {result}");
    let answer = &result["structuredContent"];
    assert_eq!(answer["format"], "png");
    assert_eq!(answer["mode"], "heatmap");
    assert_eq!(png_dimensions(&heat), (32, 32));
    assert!(dir.join("heat.metrics.json").exists());

    // Direct operation arguments work the same way.
    let diff = dir.join("diff.png");
    let result = server.call(
        "ab_compare",
        json!({
            "source": first.to_string_lossy(),
            "second": second.to_string_lossy(),
            "output": diff.to_string_lossy(),
            "mode": "difference",
        }),
    );
    assert_eq!(
        result["isError"], false,
        "the direct call was refused: {result}"
    );
    assert_eq!(result["structuredContent"]["format"], "png");
    assert_eq!(png_dimensions(&diff), (32, 32));

    // Wrapped and direct arguments together are refused.
    let result = server.call(
        "ab_compare",
        json!({
            "input": {"source": first.to_string_lossy()},
            "mode": "heatmap",
        }),
    );
    assert_eq!(result["isError"], true);
    let text = result["content"][0]["text"].as_str().unwrap();
    assert!(
        text.contains("Use either input or direct operation arguments"),
        "{text}"
    );

    // A mode outside the enum is refused by the served schema.
    let result = server.call(
        "ab_compare",
        json!({"input": {
            "source": first.to_string_lossy(),
            "second": second.to_string_lossy(),
            "output": dir.join("bad.png").to_string_lossy(),
            "mode": "checkerboard",
        }}),
    );
    assert_eq!(result["isError"], true);
    assert!(!dir.join("bad.png").exists());

    // Out-of-bounds numeric values and empty paths are rejected directly at the
    // MCP schema validation layer (-32602 on direct RPC, isError: true on tools/call).
    let bad_out = dir.join("schema_refused.png");
    for bad_args in [
        json!({
            "source": first.to_string_lossy(),
            "second": second.to_string_lossy(),
            "output": bad_out.to_string_lossy(),
            "split_ratio": 1.5,
        }),
        json!({
            "source": first.to_string_lossy(),
            "second": second.to_string_lossy(),
            "output": bad_out.to_string_lossy(),
            "split_ratio": -0.01,
        }),
        json!({
            "source": first.to_string_lossy(),
            "second": second.to_string_lossy(),
            "output": bad_out.to_string_lossy(),
            "difference_gain": 0.0,
        }),
        json!({
            "source": first.to_string_lossy(),
            "second": second.to_string_lossy(),
            "output": bad_out.to_string_lossy(),
            "difference_gain": -2.0,
        }),
        json!({
            "source": "",
            "second": second.to_string_lossy(),
            "output": bad_out.to_string_lossy(),
        }),
        json!({
            "source": first.to_string_lossy(),
            "second": "",
            "output": bad_out.to_string_lossy(),
        }),
        json!({
            "source": first.to_string_lossy(),
            "second": second.to_string_lossy(),
            "output": "",
        }),
    ] {
        let tool_res = server.call("ab_compare", bad_args.clone());
        assert_eq!(
            tool_res["isError"], true,
            "tools/call must refuse schema violation {bad_args}: {tool_res}"
        );
        let direct_reply = server.rpc_raw(&json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "ab_compare",
            "params": bad_args,
        }));
        assert_eq!(
            direct_reply["error"]["code"], -32602,
            "direct JSON-RPC must return -32602 for schema violation: {direct_reply}"
        );
        assert!(!bad_out.exists());
    }
}

#[test]
fn saved_settings_drive_the_operation_and_describe() {
    let scratch = scratch_dir("saved");
    let dir = scratch.path();
    let first = dir.join("first.png");
    let second = dir.join("second.png");
    fs::write(&first, make_png(WIDTH, HEIGHT, &gradient_rgb())).unwrap();
    fs::write(&second, make_png(WIDTH, HEIGHT, &red_bumped_rgb())).unwrap();

    // Every ab_compare key is described with its readers.
    let described = run_json(dir, &["--settings-describe"]);
    let rows = described.as_array().unwrap();
    for (key, readers) in [
        ("ab_compare.mode", 2u64),
        ("ab_compare.reference", 2),
        ("ab_compare.alignment", 2),
        ("ab_compare.split_ratio", 2),
        ("ab_compare.difference_gain", 2),
        ("ab_compare.metrics", 2),
        ("ab_compare", 1),
    ] {
        let row = rows
            .iter()
            .find(|row| row["key"] == key)
            .unwrap_or_else(|| panic!("{key} is described"));
        assert_eq!(row["readers"], readers, "{key} carries its reader count");
        assert!(row["modes"]
            .as_array()
            .is_some_and(|modes| !modes.is_empty()));
    }

    // A saved child key becomes the operation default.
    run_json(dir, &["--settings-set", "ab_compare.mode=heatmap"]);
    let got = run_json(dir, &["--settings-get", "ab_compare.mode"]);
    assert_eq!(got["value"], "heatmap");
    assert_eq!(got["origin"], "user override");

    let heat = dir.join("saved_heat.png");
    let result = comparison(&first, &second, &heat, json!({}));
    assert_eq!(
        result["mode"], "heatmap",
        "the saved mode drives the operation"
    );
    assert_eq!(png_dimensions(&heat), (32, 32));

    // A saved metrics switch writes the sidecar without asking.
    run_json(dir, &["--settings-set", "ab_compare.metrics=true"]);
    let sidecar_run = dir.join("saved_sidecar.png");
    let result = comparison(&first, &second, &sidecar_run, json!({}));
    assert_eq!(result["mode"], "heatmap");
    assert!(
        dir.join("saved_sidecar.metrics.json").exists(),
        "the saved metrics switch writes the summary"
    );

    // Saved reference and alignment child keys drive real comparison geometry and pairing.
    let ref_scratch = scratch_dir("saved-ref-align");
    let rdir = ref_scratch.path();
    let small = rdir.join("small.png");
    let large = rdir.join("large.png");
    let small_rgb = vec![40u8; 16 * 12 * 3];
    let large_rgb = vec![180u8; 24 * 18 * 3];
    fs::write(&small, make_png(16, 12, &small_rgb)).unwrap();
    fs::write(&large, make_png(24, 18, &large_rgb)).unwrap();

    run_json(rdir, &["--settings-set", "ab_compare.reference=second"]);
    run_json(rdir, &["--settings-set", "ab_compare.alignment=time"]);
    assert_eq!(
        run_json(rdir, &["--settings-get", "ab_compare.reference"])["value"],
        "second"
    );
    assert_eq!(
        run_json(rdir, &["--settings-get", "ab_compare.alignment"])["value"],
        "time"
    );
    let child_out = rdir.join("saved_ref.png");
    let child_res = comparison(&small, &large, &child_out, json!({"mode": "difference"}));
    assert_eq!(child_res["reference"], "second");
    assert_eq!(child_res["alignment"], "time");
    assert_eq!(
        child_res["dimension_alignment"]["reference_dimensions"],
        json!([24, 18])
    );
    assert_eq!(child_res["dimension_alignment"]["resampled_input"], "first");
    assert_eq!(png_dimensions(&child_out), (24, 18));

    // Invalid child reference/alignment values are rejected without corrupting saved state.
    assert!(!run_refused(rdir, &["--settings-set", "ab_compare.reference=third"]).is_empty());
    assert!(!run_refused(rdir, &["--settings-set", "ab_compare.alignment=seconds"]).is_empty());

    // A saved composite default replaces the built-in defaults wholesale.
    let composite = scratch_dir("saved-composite");
    let cdir = composite.path();
    let cfirst = cdir.join("first.png");
    let csecond = cdir.join("second.png");
    fs::write(&cfirst, make_png(WIDTH, HEIGHT, &gradient_rgb())).unwrap();
    fs::write(&csecond, make_png(WIDTH, HEIGHT, &red_bumped_rgb())).unwrap();
    run_json(
        cdir,
        &[
            "--settings-set",
            "ab_compare={\"mode\":\"difference\",\"reference\":\"second\",\"alignment\":\"time\",\"difference_gain\":3.0}",
        ],
    );
    let out = cdir.join("composite.png");
    let result = comparison(&cfirst, &csecond, &out, json!({}));
    assert_eq!(result["mode"], "difference");
    assert_eq!(result["reference"], "second");
    assert_eq!(result["alignment"], "time");
    assert_eq!(number(&result["difference_gain"]), 3.0);
    assert_eq!(
        number(&result["split_ratio"]),
        0.5,
        "untouched keys keep their defaults"
    );
    assert_eq!(result["metrics"]["identical_frames"], 0);
}

#[test]
fn operations_widget_declares_the_ab_compare_control() {
    let document: Value = serde_json::from_slice(
        &fs::read(root().join("design/widgets/widget.disc-library.operations.dzv3")).unwrap(),
    )
    .unwrap();
    let control = &document["controls"]["ab_compare"];
    assert_eq!(control["label"], "A/B comparison");
    assert_eq!(
        control["fields"],
        json!([
            "source:path",
            "second:path",
            "output:path",
            "mode:choice:side_by_side|split_horizontal|split_vertical|difference|heatmap",
            "alignment:choice:frame|time",
            "reference:choice:first|second",
            "split_ratio:float",
            "difference_gain:float",
            "metrics:bool",
            "video_codec:choice:auto|h264|h264_intra|hevc|prores|prores_hq|prores_lt|prores_proxy",
            "rate_control:choice:vbr|cbr|crf|cqp|lossless|abr",
            "multipass:choice:single|quarter_res|full_res",
            "video_bitrate_kbps:uint",
            "max_bitrate_kbps:uint",
            "qp_crf:uint",
            "cfr:bool",
            "keyframe_interval:uint",
            "preset:choice:ultrafast|fast|balanced|quality|max_quality|low_latency",
            "profile:choice:baseline|main|high",
            "output_fps:text",
        ])
    );

    // The declared digest still covers the document it ships in.
    let stored = document["content_digest"].as_str().unwrap().to_owned();
    let body = serde_json::Map::from_iter(
        document
            .as_object()
            .unwrap()
            .iter()
            .filter(|(key, _)| key.as_str() != "content_digest")
            .map(|(key, value)| (key.clone(), value.clone())),
    );
    let digest = format!(
        "sha256:{:x}",
        Sha256::digest(serde_json::to_string(&body).unwrap().as_bytes())
    );
    assert_eq!(stored, digest, "the operations widget digest drifted");
}

#[test]
fn split_vertical_wipe_seam_matches_identical_inputs_and_aligns_right_half() {
    let scratch = scratch_dir("split-vertical-seam");
    let dir = scratch.path();
    let first = dir.join("first.png");
    let copy = dir.join("copy.png");
    let rgb = gradient_rgb();
    fs::write(&first, make_png(WIDTH, HEIGHT, &rgb)).unwrap();
    fs::write(&copy, make_png(WIDTH, HEIGHT, &rgb)).unwrap();

    // Identical inputs wiped vertically at any split ratio must produce an exact
    // pixel-for-pixel match with the source (PSNR = inf / null, SSIM = 1.0, max_delta = 0).
    for (tag, ratio) in [("025", 0.25f64), ("050", 0.5), ("075", 0.75)] {
        let wiped = dir.join(format!("wipe_{tag}.png"));
        let result = comparison(
            &first,
            &copy,
            &wiped,
            json!({"mode": "split_vertical", "split_ratio": ratio}),
        );
        assert_eq!(result["mode"], "split_vertical");
        let verify_out = dir.join(format!("verify_{tag}.png"));
        let check = comparison(&first, &wiped, &verify_out, json!({"mode": "difference"}));
        assert_eq!(
            check["metrics"]["identical_frames"], 1,
            "identical split_vertical at ratio {ratio} must match source pixel-for-pixel: {check}"
        );
        assert_eq!(check["metrics"]["max_delta"], 0);
        assert_close(number(&check["metrics"]["mean_mse"]), 0.0, 1e-12, "mse");
        assert_close(number(&check["metrics"]["mean_ssim"]), 1.0, 1e-12, "ssim");
        assert!(check["metrics"]["mean_psnr_db"].is_null());
    }

    // Distinct left/right halves prove the right side comes from second[cut..width],
    // not second[0..width-cut].
    let mut img_a = vec![0u8; WIDTH as usize * HEIGHT as usize * 3];
    let mut img_b = vec![0u8; WIDTH as usize * HEIGHT as usize * 3];
    let mut expected = vec![0u8; WIDTH as usize * HEIGHT as usize * 3];
    for y in 0..HEIGHT as usize {
        for x in 0..WIDTH as usize {
            let base = (y * WIDTH as usize + x) * 3;
            let pa = if x < 16 { [10, 20, 30] } else { [40, 50, 60] };
            let pb = if x < 16 {
                [100, 110, 120]
            } else {
                [200, 210, 220]
            };
            let pe = if x < 16 { pa } else { pb };
            img_a[base..base + 3].copy_from_slice(&pa);
            img_b[base..base + 3].copy_from_slice(&pb);
            expected[base..base + 3].copy_from_slice(&pe);
        }
    }
    let a_path = dir.join("halves_a.png");
    let b_path = dir.join("halves_b.png");
    let exp_path = dir.join("halves_expected.png");
    let out_path = dir.join("halves_wipe.png");
    fs::write(&a_path, make_png(WIDTH, HEIGHT, &img_a)).unwrap();
    fs::write(&b_path, make_png(WIDTH, HEIGHT, &img_b)).unwrap();
    fs::write(&exp_path, make_png(WIDTH, HEIGHT, &expected)).unwrap();

    comparison(
        &a_path,
        &b_path,
        &out_path,
        json!({"mode": "split_vertical", "split_ratio": 0.5}),
    );
    let verify = comparison(
        &exp_path,
        &out_path,
        &dir.join("halves_verify.png"),
        json!({"mode": "difference"}),
    );
    assert_eq!(
        verify["metrics"]["identical_frames"], 1,
        "split_vertical right half must align with second[cut..width]: {verify}"
    );
    assert_eq!(verify["metrics"]["max_delta"], 0);
}

#[test]
fn output_safety_refuses_overwrite_sidecar_clobber_source_clobber_symlinks_and_parent_traversal() {
    let scratch = scratch_dir("output-safety");
    let dir = scratch.path();
    let first = dir.join("first.png");
    let second = dir.join("second.png");
    let first_bytes = make_png(WIDTH, HEIGHT, &gradient_rgb());
    let second_bytes = make_png(WIDTH, HEIGHT, &red_bumped_rgb());
    fs::write(&first, &first_bytes).unwrap();
    fs::write(&second, &second_bytes).unwrap();

    let sentinel = b"DO_NOT_CLOBBER_SENTINEL";

    // 1. Existing output still must not be overwritten.
    let existing_png = dir.join("existing.png");
    fs::write(&existing_png, sentinel).unwrap();
    let err = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": first.to_string_lossy(),
                "second": second.to_string_lossy(),
                "output": existing_png.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(!err.is_empty());
    assert_eq!(
        fs::read(&existing_png).unwrap(),
        sentinel,
        "existing still was clobbered"
    );

    // 2. Existing output video must not be overwritten.
    let existing_mp4 = dir.join("existing.mp4");
    fs::write(&existing_mp4, sentinel).unwrap();
    let _ = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": first.to_string_lossy(),
                "second": second.to_string_lossy(),
                "output": existing_mp4.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert_eq!(
        fs::read(&existing_mp4).unwrap(),
        sentinel,
        "existing video was clobbered"
    );

    // 3. Existing metrics sidecar must not be overwritten, and main output must not be left behind.
    let fresh_out = dir.join("fresh.png");
    let existing_sidecar = dir.join("fresh.metrics.json");
    fs::write(&existing_sidecar, sentinel).unwrap();
    let _ = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": first.to_string_lossy(),
                "second": second.to_string_lossy(),
                "output": fresh_out.to_string_lossy(),
                "metrics": true,
            })
            .to_string(),
        ],
    );
    assert_eq!(
        fs::read(&existing_sidecar).unwrap(),
        sentinel,
        "existing sidecar was clobbered"
    );
    assert!(
        !fresh_out.exists(),
        "main output must not be written when metrics sidecar already exists"
    );

    // 4. output == source and output == second must be refused without harming inputs.
    let _ = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": first.to_string_lossy(),
                "second": second.to_string_lossy(),
                "output": first.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert_eq!(
        fs::read(&first).unwrap(),
        first_bytes,
        "source was clobbered"
    );

    let _ = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": first.to_string_lossy(),
                "second": second.to_string_lossy(),
                "output": second.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert_eq!(
        fs::read(&second).unwrap(),
        second_bytes,
        "second was clobbered"
    );

    // 5. Dangling symlinks at output or sidecar, and aliased source paths (symlinked dir / hardlink).
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let dangling_target = dir.join("dangling_target.png");
        let dangling_link = dir.join("dangling_out.png");
        symlink(&dangling_target, &dangling_link).unwrap();
        let _ = run_refused(
            dir,
            &[
                "--ab-compare",
                &json!({
                    "source": first.to_string_lossy(),
                    "second": second.to_string_lossy(),
                    "output": dangling_link.to_string_lossy(),
                })
                .to_string(),
            ],
        );
        assert!(
            !dangling_target.exists(),
            "dangling symlink target must never be created"
        );

        let sidecar_target = dir.join("dangling_sidecar_target.json");
        let sidecar_link = dir.join("dangling_sc.metrics.json");
        let sidecar_out = dir.join("dangling_sc.png");
        symlink(&sidecar_target, &sidecar_link).unwrap();
        let _ = run_refused(
            dir,
            &[
                "--ab-compare",
                &json!({
                    "source": first.to_string_lossy(),
                    "second": second.to_string_lossy(),
                    "output": sidecar_out.to_string_lossy(),
                    "metrics": true,
                })
                .to_string(),
            ],
        );
        assert!(
            !sidecar_target.exists(),
            "dangling sidecar target must not be created"
        );
        assert!(
            !sidecar_out.exists(),
            "main output must not be left when sidecar is a dangling symlink"
        );

        let link_dir = dir.join("alias_dir");
        symlink(dir, &link_dir).unwrap();
        let _ = run_refused(
            dir,
            &[
                "--ab-compare",
                &json!({
                    "source": first.to_string_lossy(),
                    "second": second.to_string_lossy(),
                    "output": link_dir.join("first.png").to_string_lossy(),
                })
                .to_string(),
            ],
        );
        assert_eq!(fs::read(&first).unwrap(), first_bytes);

        let hardlink = dir.join("hardlink_first.png");
        fs::hard_link(&first, &hardlink).unwrap();
        let _ = run_refused(
            dir,
            &[
                "--ab-compare",
                &json!({
                    "source": first.to_string_lossy(),
                    "second": second.to_string_lossy(),
                    "output": hardlink.to_string_lossy(),
                })
                .to_string(),
            ],
        );
        assert_eq!(fs::read(&first).unwrap(), first_bytes);
    }

    // 6. Parent directory traversal (..) refused on output, source, and second.
    let sub = dir.join("sub");
    fs::create_dir_all(&sub).unwrap();
    let trav_out = sub.join("..").join("trav.png");
    let _ = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": first.to_string_lossy(),
                "second": second.to_string_lossy(),
                "output": trav_out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        !dir.join("trav.png").exists(),
        ".. traversal in output must be refused"
    );

    let trav_src = sub.join("..").join("first.png");
    let never_a = dir.join("never_a.png");
    let _ = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": trav_src.to_string_lossy(),
                "second": second.to_string_lossy(),
                "output": never_a.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(!never_a.exists(), ".. traversal in source must be refused");

    let trav_sec = sub.join("..").join("second.png");
    let never_b = dir.join("never_b.png");
    let _ = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": first.to_string_lossy(),
                "second": trav_sec.to_string_lossy(),
                "output": never_b.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(!never_b.exists(), ".. traversal in second must be refused");

    // No temp files left behind.
    for entry in fs::read_dir(dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().to_string();
        assert!(
            !name.starts_with(".ab_compare."),
            "leftover temporary file found: {name}"
        );
    }
}

#[test]
fn heatmap_mode_applies_difference_gain() {
    let scratch = scratch_dir("heatmap-gain");
    let dir = scratch.path();
    let first = dir.join("first.png");
    let second = dir.join("second.png");
    fs::write(&first, make_png(WIDTH, HEIGHT, &gradient_rgb())).unwrap();
    fs::write(&second, make_png(WIDTH, HEIGHT, &red_bumped_rgb())).unwrap();

    let gain1 = dir.join("heat_g1.png");
    let gain8 = dir.join("heat_g8.png");
    comparison(
        &first,
        &second,
        &gain1,
        json!({"mode": "heatmap", "difference_gain": 1.0}),
    );
    comparison(
        &first,
        &second,
        &gain8,
        json!({"mode": "heatmap", "difference_gain": 8.0}),
    );

    let h1 = Sha256::digest(fs::read(&gain1).unwrap());
    let h8 = Sha256::digest(fs::read(&gain8).unwrap());
    assert_ne!(
        h1, h8,
        "heatmap output must change when difference_gain increases from 1.0 to 8.0"
    );

    let delta = comparison(
        &gain1,
        &gain8,
        &dir.join("heat_delta.png"),
        json!({"mode": "difference"}),
    );
    assert_eq!(delta["metrics"]["identical_frames"], 0);
    assert!(
        delta["metrics"]["max_delta"].as_u64().unwrap() > 100,
        "amplifying delta=32 by 8x must push heatmap pixels toward red: {delta}"
    );
}

#[test]
fn composite_ab_compare_defaults_reject_invalid_values_before_saving() {
    let scratch = scratch_dir("composite-defaults");
    let dir = scratch.path();

    let invalid_cases = [
        r#"ab_compare={"mode":"bogus","split_ratio":99,"difference_gain":-5,"unknown":1}"#,
        r#"ab_compare={"mode":"bogus"}"#,
        r#"ab_compare={"mode":null}"#,
        r#"ab_compare={"reference":"third"}"#,
        r#"ab_compare={"reference":null}"#,
        r#"ab_compare={"alignment":"seconds"}"#,
        r#"ab_compare={"alignment":null}"#,
        r#"ab_compare={"split_ratio":1.5}"#,
        r#"ab_compare={"split_ratio":-0.1}"#,
        r#"ab_compare={"split_ratio":"0.5"}"#,
        r#"ab_compare={"difference_gain":0}"#,
        r#"ab_compare={"difference_gain":-5}"#,
        r#"ab_compare={"metrics":"yes"}"#,
        r#"ab_compare={"unknown":1}"#,
        r#"ab_compare={"source":"a.png"}"#,
    ];

    for pair in invalid_cases {
        let err = run_refused(dir, &["--settings-set", pair]);
        assert!(!err.is_empty(), "expected refusal for {pair}");
        assert!(
            !dir.join("studio.json").exists(),
            "invalid composite default {pair} must not persist studio.json"
        );
    }

    let got = run_json(dir, &["--settings-get", "ab_compare"]);
    assert_eq!(got["origin"], "built-in default");
}

#[test]
fn input_extension_spoofing_is_refused() {
    let scratch = scratch_dir("ext-spoof");
    let dir = scratch.path();
    let valid_png = dir.join("valid.png");
    let png_bytes = make_png(WIDTH, HEIGHT, &gradient_rgb());
    let bmp_bytes = make_bmp(WIDTH, HEIGHT, &red_bumped_rgb());
    let m2v_bytes = generate_mpeg2_clip(&clip_spec(16));
    fs::write(&valid_png, &png_bytes).unwrap();

    let spoofed: [(&str, &[u8]); 10] = [
        ("png_as_mp4.mp4", &png_bytes),
        ("png_as_txt.txt", &png_bytes),
        ("png_as_bmp.bmp", &png_bytes),
        ("png_no_ext", &png_bytes),
        ("bmp_as_mp4.mp4", &bmp_bytes),
        ("bmp_as_txt.txt", &bmp_bytes),
        ("bmp_as_png.png", &bmp_bytes),
        ("video_as_png.png", &m2v_bytes),
        ("video_as_bmp.bmp", &m2v_bytes),
        ("video_as_txt.txt", &m2v_bytes),
    ];

    for (index, (name, bytes)) in spoofed.iter().enumerate() {
        let bad = dir.join(name);
        fs::write(&bad, bytes).unwrap();
        let out_a = dir.join(format!("out_src_{index}.png"));
        let _ = run_refused(
            dir,
            &[
                "--ab-compare",
                &json!({
                    "source": bad.to_string_lossy(),
                    "second": valid_png.to_string_lossy(),
                    "output": out_a.to_string_lossy(),
                })
                .to_string(),
            ],
        );
        assert!(
            !out_a.exists(),
            "spoofed source {name} must fail before writing output"
        );

        let out_b = dir.join(format!("out_sec_{index}.png"));
        let _ = run_refused(
            dir,
            &[
                "--ab-compare",
                &json!({
                    "source": valid_png.to_string_lossy(),
                    "second": bad.to_string_lossy(),
                    "output": out_b.to_string_lossy(),
                })
                .to_string(),
            ],
        );
        assert!(
            !out_b.exists(),
            "spoofed second {name} must fail before writing output"
        );
    }
}

#[test]
fn multi_block_stored_png_decodes_and_round_trips_ab_compare_output() {
    let scratch = scratch_dir("multi-block-png");
    let dir = scratch.path();

    // 256x256 RGB PNG has 256 * (256 * 3 + 1) = 196,864 raw scanline bytes,
    // spanning 4 uncompressed stored deflate blocks (65,535 bytes each).
    let w = 256u32;
    let h = 256u32;
    let mut rgb_a = Vec::with_capacity((w * h * 3) as usize);
    let mut rgb_b = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 3 + y) % 220) as u8;
            let g = ((y * 2 + x) % 240) as u8;
            let b = ((x ^ y) & 0xFF) as u8;
            rgb_a.extend_from_slice(&[r, g, b]);
            rgb_b.extend_from_slice(&[r + 16, g, b]);
        }
    }

    let first = dir.join("a_256.png");
    let second = dir.join("b_256.png");
    fs::write(&first, make_png(w, h, &rgb_a)).unwrap();
    fs::write(&second, make_png(w, h, &rgb_b)).unwrap();

    // 1. Decode two 256x256 multi-block stored PNGs and write a 512x256
    // side-by-side PNG (> 393 KB stored deflate output written by ab_compare).
    let sbs = dir.join("sbs_512x256.png");
    let first_run = comparison(&first, &second, &sbs, json!({"mode": "side_by_side"}));
    assert_eq!(first_run["format"], "png");
    assert_eq!(first_run["width"], 512);
    assert_eq!(first_run["height"], 256);
    assert_eq!(first_run["metrics"]["frames_compared"], 1);
    assert_eq!(first_run["metrics"]["identical_frames"], 0);
    assert_eq!(first_run["metrics"]["max_delta"], 16);
    let expected_mse = (16.0 * 16.0) / 3.0;
    assert_close(
        number(&first_run["metrics"]["mean_mse"]),
        expected_mse,
        1e-9,
        "256x256 multi-block stored PNG MSE",
    );
    assert!(
        fs::metadata(&sbs).unwrap().len() > 65_535,
        "side-by-side output must exceed one 65,535-byte stored deflate block"
    );

    // 2. Round-trip ab_compare's own >65 KB stored PNG output back into ab_compare.
    let sbs_copy = dir.join("sbs_512x256_copy.png");
    fs::copy(&sbs, &sbs_copy).unwrap();
    let roundtrip = dir.join("roundtrip.png");
    let rt_run = comparison(&sbs, &sbs_copy, &roundtrip, json!({"mode": "difference"}));
    assert_eq!(rt_run["format"], "png");
    assert_eq!(rt_run["width"], 512);
    assert_eq!(rt_run["height"], 256);
    assert_eq!(rt_run["metrics"]["frames_compared"], 1);
    assert_eq!(rt_run["metrics"]["identical_frames"], 1);
    assert_eq!(rt_run["metrics"]["max_delta"], 0);
    assert_eq!(number(&rt_run["metrics"]["mean_mse"]), 0.0);
    assert!(rt_run["metrics"]["mean_psnr_db"].is_null());
}

#[test]
fn video_cross_container_extension_spoofing_is_refused() {
    let scratch = scratch_dir("video-ext-spoof");
    let dir = scratch.path();

    // Generate real MP4, MKV, FLV, and TS containers using the product itself.
    let raw_a = write_video_fixture(dir, "clip_a.m2v", 16);
    let raw_b = write_video_fixture(dir, "clip_b.m2v", 20);
    let real_mp4 = dir.join("real.mp4");
    let real_mkv = dir.join("real.mkv");
    let real_flv = dir.join("real.flv");
    let real_ts = dir.join("real.ts");
    comparison(&raw_a, &raw_b, &real_mp4, json!({"mode": "difference"}));
    comparison(&raw_a, &raw_b, &real_mkv, json!({"mode": "difference"}));
    comparison(&raw_a, &raw_b, &real_flv, json!({"mode": "difference"}));
    comparison(&raw_a, &raw_b, &real_ts, json!({"mode": "difference"}));

    let m2v_bytes = fs::read(&raw_a).unwrap();
    let mp4_bytes = fs::read(&real_mp4).unwrap();
    let mkv_bytes = fs::read(&real_mkv).unwrap();
    let flv_bytes = fs::read(&real_flv).unwrap();
    let ts_bytes = fs::read(&real_ts).unwrap();
    assert_eq!(&mp4_bytes[4..8], b"ftyp");
    assert_eq!(&mkv_bytes[0..4], &[0x1A, 0x45, 0xDF, 0xA3]);
    assert_eq!(&flv_bytes[0..4], b"FLV\x01");
    assert_eq!(ts_bytes[0], 0x47);

    // Minimal RIFF AVI header to verify positive allowlist for AVI as well.
    let avi_bytes = b"RIFF\x24\x00\x00\x00AVI LIST\x18\x00\x00\x00hdrlavih\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00".to_vec();

    // Legitimate containers with matching extensions still compare cleanly.
    let valid_out = dir.join("valid_mp4_vs_mkv.png");
    let ok = comparison(
        &real_mp4,
        &real_mkv,
        &valid_out,
        json!({"mode": "difference"}),
    );
    assert_eq!(ok["metrics"]["identical_frames"], 3);

    let valid_mov = dir.join("valid_alias.mov");
    fs::write(&valid_mov, &mp4_bytes).unwrap();
    let valid_mov_out = dir.join("valid_mov.png");
    let ok_mov = comparison(
        &valid_mov,
        &real_mp4,
        &valid_mov_out,
        json!({"mode": "difference"}),
    );
    assert_eq!(ok_mov["metrics"]["identical_frames"], 3);

    let valid_flv_out = dir.join("valid_flv.png");
    let ok_flv = comparison(
        &real_flv,
        &real_flv,
        &valid_flv_out,
        json!({"mode": "difference"}),
    );
    assert_eq!(ok_flv["metrics"]["frames_compared"], 3);

    let valid_ts_out = dir.join("valid_ts.png");
    let ok_ts = comparison(
        &real_ts,
        &real_ts,
        &valid_ts_out,
        json!({"mode": "difference"}),
    );
    assert_eq!(ok_ts["metrics"]["frames_compared"], 3);

    // Cross-container spoofing pairs must ALL be refused as both source and second.
    let spoofed: Vec<(&str, &[u8])> = vec![
        ("mp4_as_ts.ts", &mp4_bytes),
        ("mkv_as_ts.ts", &mkv_bytes),
        ("mp4_as_flv.flv", &mp4_bytes),
        ("mkv_as_flv.flv", &mkv_bytes),
        ("flv_as_mp4.mp4", &flv_bytes),
        ("flv_as_mkv.mkv", &flv_bytes),
        ("mp4_as_m2ts.m2ts", &mp4_bytes),
        ("mkv_as_m2ts.m2ts", &mkv_bytes),
        ("mp4_as_mpg.mpg", &mp4_bytes),
        ("mkv_as_mpeg.mpeg", &mkv_bytes),
        ("mp4_as_m2v.m2v", &mp4_bytes),
        ("flv_as_ts.ts", &flv_bytes),
        ("flv_as_mov.mov", &flv_bytes),
        ("flv_as_avi.avi", &flv_bytes),
        ("flv_as_m2v.m2v", &flv_bytes),
        ("mp4_as_mkv.mkv", &mp4_bytes),
        ("mkv_as_mp4.mp4", &mkv_bytes),
        ("mp4_as_avi.avi", &mp4_bytes),
        ("mkv_as_avi.avi", &mkv_bytes),
        ("avi_as_ts.ts", &avi_bytes),
        ("avi_as_flv.flv", &avi_bytes),
        ("avi_as_mp4.mp4", &avi_bytes),
        ("avi_as_mkv.mkv", &avi_bytes),
        ("mp4_no_ext", &mp4_bytes),
        ("mkv_no_ext", &mkv_bytes),
        ("flv_no_ext", &flv_bytes),
        ("ts_as_mp4.mp4", &ts_bytes),
        ("ts_as_mkv.mkv", &ts_bytes),
        ("ts_as_flv.flv", &ts_bytes),
        ("ts_as_avi.avi", &ts_bytes),
        ("ts_as_m2v.m2v", &ts_bytes),
        ("m2v_as_ts.ts", &m2v_bytes),
        ("m2v_as_mp4.mp4", &m2v_bytes),
        ("m2v_as_mkv.mkv", &m2v_bytes),
        ("m2v_as_flv.flv", &m2v_bytes),
    ];

    for (index, (name, bytes)) in spoofed.iter().enumerate() {
        let bad = dir.join(name);
        fs::write(&bad, bytes).unwrap();

        let out_a = dir.join(format!("spoof_src_{index}.png"));
        let err_a = run_refused(
            dir,
            &[
                "--ab-compare",
                &json!({
                    "source": bad.to_string_lossy(),
                    "second": real_mp4.to_string_lossy(),
                    "output": out_a.to_string_lossy(),
                })
                .to_string(),
            ],
        );
        assert!(
            !out_a.exists(),
            "spoofed video source {name} must fail before writing output (err={err_a})"
        );

        let out_b = dir.join(format!("spoof_sec_{index}.png"));
        let err_b = run_refused(
            dir,
            &[
                "--ab-compare",
                &json!({
                    "source": real_mp4.to_string_lossy(),
                    "second": bad.to_string_lossy(),
                    "output": out_b.to_string_lossy(),
                })
                .to_string(),
            ],
        );
        assert!(
            !out_b.exists(),
            "spoofed video second {name} must fail before writing output (err={err_b})"
        );
    }
}

#[test]
fn settings_describe_ab_compare_uses_neutral_domain_wording() {
    let scratch = scratch_dir("neutral-wording");
    let dir = scratch.path();
    let described = run_json(dir, &["--settings-describe"]);
    let entries = described["settings"]
        .as_array()
        .or_else(|| described["entries"].as_array())
        .or_else(|| described.as_array())
        .expect("settings-describe returns an array of setting descriptors");

    let ab_entry = entries
        .iter()
        .find(|entry| entry["key"].as_str() == Some("ab_compare"))
        .expect("settings-describe must list ab_compare");
    assert_eq!(
        ab_entry["label"].as_str(),
        Some(
            "A/B Comparison (side-by-side, split, difference and heatmap picture comparison with quality metrics)"
        ),
        "ab_compare label must use concise neutral domain wording: {ab_entry}"
    );
    for entry in entries {
        if let Some(key) = entry["key"].as_str() {
            if key == "ab_compare" || key.starts_with("ab_compare.") {
                let label = entry["label"]
                    .as_str()
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                assert!(
                    !label.contains("-style"),
                    "ab_compare setting label must not carry branded style qualifiers: {entry}"
                );
            }
        }
    }
}

#[test]
fn odd_dimensions_preserve_exact_metrics_still_geometry_and_video_boundary_padding() {
    let scratch = scratch_dir("odd-dims");
    let dir = scratch.path();
    let (w, h) = (17u32, 13u32);
    let mut red = Vec::with_capacity((w * h * 3) as usize);
    let mut green = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..(w * h) {
        red.extend_from_slice(&[255, 0, 0]);
        green.extend_from_slice(&[0, 255, 0]);
    }
    let first = dir.join("red_17x13.png");
    let second = dir.join("green_17x13.png");
    fs::write(&first, make_png(w, h, &red)).unwrap();
    fs::write(&second, make_png(w, h, &green)).unwrap();

    // Still difference output preserves exact 17x13 dimensions and exact MSE = 43350.0.
    let diff_out = dir.join("diff_17x13.png");
    let diff_res = comparison(
        &first,
        &second,
        &diff_out,
        json!({"mode": "difference", "metrics": true}),
    );
    assert_eq!(diff_res["width"], 17);
    assert_eq!(diff_res["height"], 13);
    assert_eq!(diff_res["first"]["width"], 17);
    assert_eq!(diff_res["first"]["height"], 13);
    assert_eq!(diff_res["second"]["width"], 17);
    assert_eq!(diff_res["second"]["height"], 13);
    assert_eq!(png_dimensions(&diff_out), (17, 13));
    assert_close(
        number(&diff_res["metrics"]["mean_mse"]),
        43350.0,
        1e-6,
        "17x13 exact unpadded MSE",
    );

    // Side-by-side still output preserves exact 34x13 dimensions.
    let sbs_out = dir.join("sbs_34x13.png");
    let sbs_res = comparison(&first, &second, &sbs_out, json!({"mode": "side_by_side"}));
    assert_eq!(sbs_res["width"], 34);
    assert_eq!(sbs_res["height"], 13);
    assert_eq!(png_dimensions(&sbs_out), (34, 13));
    assert_close(
        number(&sbs_res["metrics"]["mean_mse"]),
        43350.0,
        1e-6,
        "sbs exact MSE",
    );

    // Odd 17x17 PNGs muxed to MP4 pad ONLY at the video encoding boundary (18x18),
    // while reporting exact 17x17 inputs and exact unpadded MSE = 43350.0.
    let mut red17 = Vec::with_capacity(17 * 17 * 3);
    let mut green17 = Vec::with_capacity(17 * 17 * 3);
    for _ in 0..(17 * 17) {
        red17.extend_from_slice(&[255, 0, 0]);
        green17.extend_from_slice(&[0, 255, 0]);
    }
    let a17 = dir.join("red_17x17.png");
    let b17 = dir.join("green_17x17.png");
    let mp4_out = dir.join("odd_17x17.mp4");
    fs::write(&a17, make_png(17, 17, &red17)).unwrap();
    fs::write(&b17, make_png(17, 17, &green17)).unwrap();
    let vid_res = comparison(&a17, &b17, &mp4_out, json!({"mode": "difference"}));
    assert_eq!(vid_res["format"], "mp4");
    assert_eq!(vid_res["width"], 18);
    assert_eq!(vid_res["height"], 18);
    assert_eq!(vid_res["first"]["width"], 17);
    assert_eq!(vid_res["first"]["height"], 17);
    assert_close(
        number(&vid_res["metrics"]["mean_mse"]),
        43350.0,
        1e-6,
        "video exact unpadded MSE",
    );
    let mp4_bytes = fs::read(&mp4_out).unwrap();
    assert_eq!(&mp4_bytes[4..8], b"ftyp");
}

#[test]
fn cross_resolution_full_range_rgb_resampling_preserves_exact_flat_color() {
    let scratch = scratch_dir("cross-res-rgb");
    let dir = scratch.path();
    let mut rgb_a = Vec::with_capacity(23 * 19 * 3);
    for _ in 0..(23 * 19) {
        rgb_a.extend_from_slice(&[255, 0, 128]);
    }
    let mut rgb_b = Vec::with_capacity(37 * 29 * 3);
    for _ in 0..(37 * 29) {
        rgb_b.extend_from_slice(&[255, 0, 128]);
    }
    let first = dir.join("a_23x19.png");
    let second = dir.join("b_37x29.png");
    let out = dir.join("cmp.png");
    fs::write(&first, make_png(23, 19, &rgb_a)).unwrap();
    fs::write(&second, make_png(37, 29, &rgb_b)).unwrap();

    let res = comparison(&first, &second, &out, json!({"mode": "difference"}));
    assert_eq!(res["width"], 23);
    assert_eq!(res["height"], 19);
    assert_eq!(
        res["metrics"]["identical_frames"], 1,
        "full-range RGB Lanczos-3 resampling must not introduce YUV420p/BT.601 color drift: {res}"
    );
    assert_eq!(res["metrics"]["max_delta"], 0);
}

#[test]
fn png_16bit_palette_and_bmp_bitfields_decode_and_corrupt_streams_are_refused() {
    let scratch = scratch_dir("formats-safety");
    let dir = scratch.path();

    // Build a 16-bit RGB PNG (16x16 solid [255, 128, 0]).
    let mut raw16 = Vec::new();
    for _ in 0..16 {
        raw16.push(0);
        for _ in 0..16 {
            raw16.extend_from_slice(&0xFFFFu16.to_be_bytes());
            raw16.extend_from_slice(&0x8080u16.to_be_bytes());
            raw16.extend_from_slice(&0x0000u16.to_be_bytes());
        }
    }
    let mut ihdr16 = Vec::new();
    ihdr16.extend_from_slice(&16u32.to_be_bytes());
    ihdr16.extend_from_slice(&16u32.to_be_bytes());
    ihdr16.extend_from_slice(&[16, 2, 0, 0, 0]);
    let mut png16_bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    push_chunk(&mut png16_bytes, b"IHDR", &ihdr16);
    push_chunk(&mut png16_bytes, b"IDAT", &zlib_stored(&raw16));
    push_chunk(&mut png16_bytes, b"IEND", &[]);
    let png16 = dir.join("solid_16bit.png");
    fs::write(&png16, &png16_bytes).unwrap();

    // Build a 32-bit BITMAPV4HEADER BI_BITFIELDS BMP (16x16 solid [255, 128, 0]).
    let mut bmp_bf = vec![0u8; 14 + 108 + 16 * 16 * 4];
    let bmp_bf_len = bmp_bf.len() as u32;
    bmp_bf[0..2].copy_from_slice(b"BM");
    bmp_bf[2..6].copy_from_slice(&bmp_bf_len.to_le_bytes());
    bmp_bf[10..14].copy_from_slice(&((14 + 108) as u32).to_le_bytes());
    bmp_bf[14..18].copy_from_slice(&108u32.to_le_bytes());
    bmp_bf[18..22].copy_from_slice(&16i32.to_le_bytes());
    bmp_bf[22..26].copy_from_slice(&(-16i32).to_le_bytes());
    bmp_bf[26..28].copy_from_slice(&1u16.to_le_bytes());
    bmp_bf[28..30].copy_from_slice(&32u16.to_le_bytes());
    bmp_bf[30..34].copy_from_slice(&3u32.to_le_bytes()); // BI_BITFIELDS
    bmp_bf[54..58].copy_from_slice(&0x0000_00FFu32.to_le_bytes()); // R
    bmp_bf[58..62].copy_from_slice(&0x0000_FF00u32.to_le_bytes()); // G
    bmp_bf[62..66].copy_from_slice(&0x00FF_0000u32.to_le_bytes()); // B
    let px = 255u32 | (128u32 << 8) | (0u32 << 16) | (255u32 << 24);
    for i in 0..(16 * 16) {
        let off = 122 + i * 4;
        bmp_bf[off..off + 4].copy_from_slice(&px.to_le_bytes());
    }
    let bmp_bf_path = dir.join("solid_bitfields.bmp");
    fs::write(&bmp_bf_path, &bmp_bf).unwrap();

    let out = dir.join("png16_vs_bmpbf.png");
    let res = comparison(&png16, &bmp_bf_path, &out, json!({"mode": "difference"}));
    assert_eq!(res["metrics"]["identical_frames"], 1);
    assert_eq!(res["metrics"]["max_delta"], 0);

    // Corrupt Adler-32 PNG must be refused without writing output.
    let mut bad_z = zlib_stored(&raw16);
    let last = bad_z.len() - 1;
    bad_z[last] ^= 0xAA;
    let mut bad_adler_png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    push_chunk(&mut bad_adler_png, b"IHDR", &ihdr16);
    push_chunk(&mut bad_adler_png, b"IDAT", &bad_z);
    push_chunk(&mut bad_adler_png, b"IEND", &[]);
    let bad_adler_path = dir.join("bad_adler.png");
    fs::write(&bad_adler_path, &bad_adler_png).unwrap();
    let bad_out = dir.join("never_adler.png");
    let err = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": bad_adler_path.to_string_lossy(),
                "second": png16.to_string_lossy(),
                "output": bad_out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(err.contains("Adler-32"), "{err}");
    assert!(!bad_out.exists());

    // Truncated dynamic Huffman PNG must fail fast (no infinite zero-fill loop).
    let trunc_z = vec![0x78, 0x01, 0x05, 0x00, 0x00, 0x00, 0x00, 0x01];
    let mut trunc_png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    push_chunk(&mut trunc_png, b"IHDR", &ihdr16);
    push_chunk(&mut trunc_png, b"IDAT", &trunc_z);
    push_chunk(&mut trunc_png, b"IEND", &[]);
    let trunc_path = dir.join("trunc_huff.png");
    fs::write(&trunc_path, &trunc_png).unwrap();
    let trunc_out = dir.join("never_trunc.png");
    let err = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": trunc_path.to_string_lossy(),
                "second": png16.to_string_lossy(),
                "output": trunc_out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(!err.is_empty());
    assert!(!trunc_out.exists());
}

#[test]
fn r16_memory_budget_ceiling_refuses_in_standard_mode_and_yolo_lifts_cap() {
    let scratch = scratch_dir("r16-budget");
    let dir = scratch.path();
    let (w, h) = (128u32, 128u32);
    let mut rgb_a = vec![10u8; (w * h * 3) as usize];
    let mut rgb_b = vec![20u8; (w * h * 3) as usize];
    rgb_a[0] = 40;
    rgb_b[0] = 80;
    let first = dir.join("a_128.png");
    let second = dir.join("b_128.png");
    fs::write(&first, make_png(w, h, &rgb_a)).unwrap();
    fs::write(&second, make_png(w, h, &rgb_b)).unwrap();

    // Configure a tight Standard mode ceiling (16 KiB) that 128x128 decode exceeds.
    run_json(dir, &["--settings-set", "memory_budget.mode=standard"]);
    run_json(
        dir,
        &["--settings-set", "memory_budget.ceiling_bytes=16384"],
    );

    let refused_out = dir.join("refused_standard.png");
    let req = json!({
        "source": first.to_string_lossy(),
        "second": second.to_string_lossy(),
        "output": refused_out.to_string_lossy(),
        "mode": "difference",
    })
    .to_string();
    let err = run_refused(dir, &["--ab-compare", &req]);
    assert!(
        err.contains("memory budget ceiling") && err.contains("16384"),
        "Standard mode must truthfully enforce R16 ceiling: {err}"
    );
    assert!(!refused_out.exists());

    // Passing --yolo lifts all software memory caps and completes the exact same comparison.
    let yolo_out = dir.join("ok_yolo.png");
    let yolo_req = json!({
        "source": first.to_string_lossy(),
        "second": second.to_string_lossy(),
        "output": yolo_out.to_string_lossy(),
        "mode": "difference",
    })
    .to_string();
    let ok = run_json(dir, &["--yolo", "--ab-compare", &yolo_req]);
    assert_eq!(ok["width"], 128);
    assert_eq!(ok["height"], 128);
    assert!(yolo_out.exists());
}

#[test]
fn r16_standard_ceiling_enforces_exact_ssim_and_scale_working_set() {
    let scratch = scratch_dir("r16-ssim-scale");
    let dir = scratch.path();

    // 1. Two 128x128 PNGs: resident inputs (98,304 B) + 6-plane SSIM (786,432 B) = 884,736 B.
    //    An 800,000 B ceiling allows decoding both inputs individually (~246 KB), yet must
    //    refuse before SSIM allocates beyond the Standard ceiling.
    let first_128 = dir.join("a_128.png");
    let second_128 = dir.join("b_128.png");
    fs::write(&first_128, make_png(128, 128, &vec![30u8; 128 * 128 * 3])).unwrap();
    fs::write(&second_128, make_png(128, 128, &vec![60u8; 128 * 128 * 3])).unwrap();

    run_json(dir, &["--settings-set", "memory_budget.mode=standard"]);
    run_json(
        dir,
        &["--settings-set", "memory_budget.ceiling_bytes=800000"],
    );

    let refused_ssim = dir.join("refused_ssim.png");
    let err = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": first_128.to_string_lossy(),
                "second": second_128.to_string_lossy(),
                "output": refused_ssim.to_string_lossy(),
                "mode": "difference",
            })
            .to_string(),
        ],
    );
    assert!(
        err.contains("memory budget ceiling") && err.contains("800000"),
        "Standard ceiling must refuse when inputs + 6-plane SSIM exceed 800 KB: {err}"
    );
    assert!(!refused_ssim.exists());

    // At 1,000,000 B, true peak (884,736 B) now stays strictly under ceiling and succeeds.
    run_json(
        dir,
        &["--settings-set", "memory_budget.ceiling_bytes=1000000"],
    );
    let ok_1m = dir.join("ok_1m.png");
    let res = run_json(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": first_128.to_string_lossy(),
                "second": second_128.to_string_lossy(),
                "output": ok_1m.to_string_lossy(),
                "mode": "difference",
            })
            .to_string(),
        ],
    );
    assert_eq!(res["width"], 128);
    assert_eq!(res["height"], 128);
    assert!(ok_1m.exists());

    // 2. Resampling scratch: 64x64 first vs 256x256 second.
    //    resident_inputs = 12,288 + 196,608 = 208,896 B;
    //    scale_horiz f64 = 256 * 64 * 3 * 8 = 393,216 B; aligned_b = 12,288 B;
    //    total peak = 614,400 B (> 550,000 B ceiling).
    let first_64 = dir.join("a_64.png");
    let second_256 = dir.join("b_256.png");
    fs::write(&first_64, make_png(64, 64, &vec![40u8; 64 * 64 * 3])).unwrap();
    fs::write(&second_256, make_png(256, 256, &vec![80u8; 256 * 256 * 3])).unwrap();

    run_json(
        dir,
        &["--settings-set", "memory_budget.ceiling_bytes=550000"],
    );
    let refused_scale = dir.join("refused_scale.png");
    let scale_req = json!({
        "source": first_64.to_string_lossy(),
        "second": second_256.to_string_lossy(),
        "output": refused_scale.to_string_lossy(),
        "mode": "difference",
    })
    .to_string();
    let err = run_refused(dir, &["--ab-compare", &scale_req]);
    assert!(
        err.contains("memory budget ceiling") && err.contains("550000"),
        "Standard ceiling must account for Lanczos-3 horizontal f64 scratch: {err}"
    );
    assert!(!refused_scale.exists());

    // Passing --yolo lifts the cap and completes the scaled comparison cleanly.
    let ok_scale = dir.join("ok_scale_yolo.png");
    let res = run_json(
        dir,
        &[
            "--yolo",
            "--ab-compare",
            &json!({
                "source": first_64.to_string_lossy(),
                "second": second_256.to_string_lossy(),
                "output": ok_scale.to_string_lossy(),
                "mode": "difference",
            })
            .to_string(),
        ],
    );
    assert_eq!(res["width"], 64);
    assert_eq!(res["height"], 64);
    assert!(ok_scale.exists());
}

#[test]
fn png_zlib_fdict_preset_dictionary_is_rejected_end_to_end() {
    let scratch = scratch_dir("fdict-reject");
    let dir = scratch.path();

    // Build a valid-CRC 4x4 PNG whose zlib header sets FDICT=1 (CMF=0x78, FLG=0xBB).
    let valid_ref = dir.join("valid.png");
    fs::write(&valid_ref, make_png(4, 4, &vec![50u8; 4 * 4 * 3])).unwrap();

    let mut raw = Vec::new();
    for _ in 0..4 {
        raw.push(0u8);
        raw.extend_from_slice(&[50u8; 12]);
    }
    let mut fdict_zlib = vec![0x78, 0xBB, 0xDE, 0xAD, 0xBE, 0xEF];
    fdict_zlib.push(1);
    let len = raw.len() as u16;
    fdict_zlib.extend_from_slice(&len.to_le_bytes());
    fdict_zlib.extend_from_slice(&(!len).to_le_bytes());
    fdict_zlib.extend_from_slice(&raw);
    fdict_zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut bad_png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&4u32.to_be_bytes());
    ihdr.extend_from_slice(&4u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    push_chunk(&mut bad_png, b"IHDR", &ihdr);
    push_chunk(&mut bad_png, b"IDAT", &fdict_zlib);
    push_chunk(&mut bad_png, b"IEND", &[]);

    let fdict_path = dir.join("fdict.png");
    fs::write(&fdict_path, &bad_png).unwrap();
    let out = dir.join("should_not_exist.png");
    let err = run_refused(
        dir,
        &[
            "--ab-compare",
            &json!({
                "source": fdict_path.to_string_lossy(),
                "second": valid_ref.to_string_lossy(),
                "output": out.to_string_lossy(),
            })
            .to_string(),
        ],
    );
    assert!(
        err.contains("FDICT") || err.contains("preset dictionary"),
        "PNG with FDICT=1 must be rejected per ISO/IEC 15948: {err}"
    );
    assert!(!out.exists());
}

#[test]
fn lanczos_filter_tables_and_empty_idat_chunks_obey_exact_live_limits() {
    let temp = scratch_dir("admission");
    let dir = temp.path();
    let a = dir.join("single.png");
    let b = dir.join("wide.png");
    let out = dir.join("resampled.png");
    let png = make_png(1, 1, &[20, 40, 60]);
    fs::write(&a, &png).unwrap();
    fs::write(&b, make_png(8192, 1, &[20, 40, 60].repeat(8192))).unwrap();
    let request = json!({"source":a,"second":b,"output":out,"mode":"difference"}).to_string();
    // Two inputs, horizontal f64 workspace, aligned output, 49152 X and
    // five Y taps, plus the two ranges for each target axis.
    let word = std::mem::size_of::<usize>();
    let peak = 3 + 8192 * 3 + 24 + 3 + (49152 + 5) * (word + 8) + 4 * word;
    let ceiling = |n: usize| {
        run_json(
            dir,
            &[
                "--settings-set",
                &format!("memory_budget.ceiling_bytes={n}"),
            ],
        );
    };
    for policy in ["standard", "performance"] {
        run_json(
            dir,
            &["--settings-set", &format!("memory_budget.mode={policy}")],
        );
        for cap in [100000, peak - 1] {
            ceiling(cap);
            let err = run_refused(dir, &["--ab-compare", &request]);
            assert!(
                err.contains(&format!(
                    "Lanczos resampling with filter tables requires {peak} bytes"
                )),
                "{err}"
            );
            assert!(!out.exists());
        }
    }
    ceiling(peak);
    assert_eq!(
        run_json(dir, &["--ab-compare", &request])["metrics"]["identical_frames"],
        1
    );
    let mut many = png[..33].to_vec();
    for _ in 0..10000 {
        push_chunk(&mut many, b"IDAT", &[]);
    }
    many.extend_from_slice(&png[33..]);
    fs::write(&a, &many).unwrap();
    fs::write(&b, &png).unwrap();
    let output = dir.join("many.png");
    let request = json!({"source":a,"second":b,"output":output,"mode":"difference"}).to_string();
    // Compressed payload, inflated scanline, unfiltered pass and RGB.
    let peak = many.len() + 15 + 4 + 3 + 3;
    ceiling(peak - 1);
    let err = run_refused(dir, &["--ab-compare", &request]);
    assert!(
        err.contains(&format!("PNG decode requires {peak} bytes")),
        "{err}"
    );
    ceiling(peak);
    assert_eq!(
        run_json(dir, &["--ab-compare", &request])["metrics"]["identical_frames"],
        1
    );
}

#[test]
fn precise_source_metrics_ancillary_rules_and_private_sidecar() {
    let temp = scratch_dir("private-input-directory");
    let dir = temp.path();
    let a = dir.join("private-source.png");
    let b = dir.join("private-second.png");
    let sample = |color, depth, pixel: &[u8], kind: &[u8; 4]| {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        push_chunk(
            &mut bytes,
            b"IHDR",
            &[0, 0, 0, 1, 0, 0, 0, 1, depth, color, 0, 0, 0],
        );
        push_chunk(&mut bytes, kind, &[]);
        let mut raw = vec![0];
        raw.extend_from_slice(pixel);
        push_chunk(&mut bytes, b"IDAT", &zlib_stored(&raw));
        push_chunk(&mut bytes, b"IEND", &[]);
        bytes
    };
    fs::write(&a, sample(2, 16, &[128, 0, 0, 0, 0, 0], b"aBCD")).unwrap();
    fs::write(&b, sample(2, 16, &[128, 1, 0, 0, 0, 0], b"ABCD")).unwrap();
    let out = dir.join("depth.png");
    let req =
        json!({"source":a,"second":b,"output":out,"mode":"difference","metrics":true}).to_string();
    assert!(run_refused(dir, &["--ab-compare", &req]).contains("critical PNG"));
    assert!(!out.exists());
    fs::write(&b, sample(2, 16, &[128, 1, 0, 0, 0, 0], b"aBCD")).unwrap();
    let result = run_json(dir, &["--ab-compare", &req]);
    assert_eq!(result["metrics"]["identical_frames"], 0);
    assert_eq!(result["metrics"]["max_delta_u16"], 1);
    assert_close(
        number(&result["metrics"]["mean_mse"]),
        1.0 / (3. * 257. * 257.),
        1e-14,
        "low-bit MSE",
    );
    let sidecar = fs::read_to_string(result["metrics_path"].as_str().unwrap()).unwrap();
    assert!(!sidecar.contains("private-"));
    let doc: Value = serde_json::from_str(&sidecar).unwrap();
    assert_eq!(doc["first"]["role"], "first");
    assert_eq!(doc["second"]["role"], "second");
    assert!(doc["first"].get("path").is_none() && doc["second"].get("path").is_none());
    fs::write(&a, sample(6, 8, &[255, 0, 0, 255], b"aBCD")).unwrap();
    fs::write(&b, sample(6, 8, &[255, 0, 0, 0], b"aBCD")).unwrap();
    let result = comparison(
        &a,
        &b,
        &dir.join("opacity.png"),
        json!({"mode":"difference"}),
    );
    assert_eq!(result["metrics"]["identical_frames"], 0);
    assert_eq!(result["metrics"]["max_delta_u16"], 65535);
    assert_eq!(result["metrics"]["alpha_included"], true);
    assert_eq!(result["metrics"]["mean_mse"], 16256.25);
}

#[test]
fn streaming_metrics_preserve_order_and_exported_containers_read_back() {
    let temp = scratch_dir("stream");
    let dir = temp.path();
    let long = dir.join("long.m2v");
    let mut spec = clip_spec(50);
    spec.frame_count = 64;
    fs::write(&long, generate_mpeg2_clip(&spec)).unwrap();
    run_json(dir, &["--settings-set", "memory_budget.mode=standard"]);
    run_json(
        dir,
        &["--settings-set", "memory_budget.ceiling_bytes=400000"],
    );
    let res = comparison(
        &long,
        &long,
        &dir.join("first.png"),
        json!({"mode":"difference","metrics":true}),
    );
    let doc: Value =
        serde_json::from_slice(&fs::read(res["metrics_path"].as_str().unwrap()).unwrap()).unwrap();
    assert_eq!(doc["frames"].as_array().unwrap().len(), 64);
    for (i, frame) in doc["frames"].as_array().unwrap().iter().enumerate() {
        assert_eq!(frame["index"], i);
        assert_eq!(frame["paired_index"], i);
        assert_eq!(frame["identical"], true);
    }
    assert!(
        res["execution"]["cpu_workers"].as_u64().unwrap() > 1 || res["execution"]["cpu_cores"] == 1
    );
    if std::env::var("CUDA_VISIBLE_DEVICES").as_deref() == Ok("") {
        assert_eq!(res["execution"]["view"]["backend"], "cpu");
        assert_eq!(res["execution"]["view"]["accelerator_executed"], false);
        assert!(res["execution"]["view"]["fallback_reason"].is_string());
    }
    let too_small = dir.join("refuse.mp4");
    let req =
        json!({"source":long,"second":long,"output":too_small,"mode":"difference"}).to_string();
    assert!(run_refused(dir, &["--ab-compare", &req]).contains("video encoder and container"));
    assert!(!too_small.exists());
    run_json(
        dir,
        &["--settings-set", "memory_budget.ceiling_bytes=32000000"],
    );
    let short = write_video_fixture(dir, "short.m2v", 80);
    for ext in ["mp4", "mkv", "mov", "ts", "flv", "fmp4", "hybrid_mp4"] {
        let output = dir.join(format!("movie.{ext}"));
        let written = comparison(
            &long,
            &short,
            &output,
            json!({"mode":"split_vertical","alignment":"time","reference":"second"}),
        );
        assert_eq!(written["frames"], 3, "{ext}");
        assert_eq!(written["mismatch"], true);
        assert_eq!(written["reference"], "second");
        let decoded = comparison(
            &output,
            &output,
            &dir.join(format!("readback-{ext}.png")),
            json!({"mode":"difference","metrics":true}),
        );
        assert_eq!(decoded["metrics"]["identical_frames"], 3, "{ext}");
        let doc: Value =
            serde_json::from_slice(&fs::read(decoded["metrics_path"].as_str().unwrap()).unwrap())
                .unwrap();
        assert!(
            doc["frames"]
                .as_array()
                .unwrap()
                .windows(2)
                .all(|w| w[0]["reference_time_ns"].as_u64() < w[1]["reference_time_ns"].as_u64()),
            "{ext} {doc}"
        );
    }
    assert!(!fs::read_dir(dir).unwrap().any(|e| e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".comparison-")));
}

#[test]
fn duplicate_comparison_paths_are_refused_before_publication() {
    let temp = scratch_dir("duplicate");
    let dir = temp.path();
    let first = dir.join("first.png");
    fs::write(&first, make_png(1, 1, &[1, 2, 3])).unwrap();
    let a = dir.join("output-one.png");
    let b = dir.join("output-two.png");
    let req = format!(
        r#"{{"source":{0},"second":{0},"output":{1},"output":{2}}}"#,
        json!(first),
        json!(a),
        json!(b)
    );
    let err = run_refused(dir, &["--ab-compare", &req]);
    assert!(err.to_lowercase().contains("duplicate"), "{err}");
    assert!(!a.exists() && !b.exists());
}

#[test]
fn cancelling_a_live_comparison_discards_the_stage_and_keeps_the_server_usable() {
    let temp = scratch_dir("cancellation");
    let dir = temp.path();
    let server = Serve::start(&dir.join("server"));
    let send = |ep: &str, method: &str, params: Value| {
        let reply = server.endpoint(
            ep,
            &json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}),
        );
        assert!(reply.get("error").is_none(), "{ep} {method}: {reply}");
        reply["result"].clone()
    };
    let session = send("acp", "session/new", json!({}))["sessionId"].clone();
    let source = dir.join("video.m2v");
    let mut spec = clip_spec(42);
    spec.frame_count = 256;
    fs::write(&source, generate_mpeg2_clip(&spec)).unwrap();
    let command = |src: &Path, output: &str| {
        json!({"operation":"ab_compare","arguments":{
            "source":src,"second":src,"output":dir.join(output),"metrics":true,"mode":"difference"
        }})
        .to_string()
    };
    let prompt = |text: String| {
        send(
            "acp",
            "session/prompt",
            json!({"sessionId":session,"prompt":[{"type":"text","text":text}]}),
        )
    };
    let staged = || {
        fs::read_dir(dir).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".comparison-")
        })
    };
    thread::scope(|scope| {
        let work = scope.spawn(|| prompt(command(&source, "cancelled.mp4")));
        let deadline = Instant::now() + Duration::from_secs(60);
        while !staged() && !work.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert!(staged(), "no staging operation observed");
        let status = send("acp", "session/cancel", json!({"sessionId":session}));
        assert_eq!(status["stopReason"], "cancelled");
        assert_eq!(work.join().unwrap()["stopReason"], "cancelled");
    });
    assert!(!staged());
    assert!(!dir.join("cancelled.mp4").exists());
    assert!(!dir.join("cancelled.metrics.json").exists());
    let image = dir.join("fresh.png");
    fs::write(&image, make_png(1, 1, &[17, 56, 30])).unwrap();
    assert_eq!(
        prompt(command(&image, "after.png"))["stopReason"],
        "end_turn"
    );
    assert_eq!(png_dimensions(&dir.join("after.png")), (1, 1));
    let task = send(
        "a2a",
        "message/send",
        json!({"message":{"kind":"message","role":"user","messageId":"next-comparison",
        "parts":[{"kind":"text","text":command(&image,"another.png")}]}}),
    );
    assert_eq!(task["status"]["state"], "completed");
    assert_eq!(png_dimensions(&dir.join("another.png")), (1, 1));
}

#[test]
fn tunable_video_export_supports_two_pass_crf_cqp_prores_mezzanine_and_strict_refusals() {
    let temp = scratch_dir("tunable-video-export");
    let dir = temp.path();
    let clip_a = write_video_fixture(dir, "a.m2v", 60);
    let clip_b = write_video_fixture(dir, "b.m2v", 95);

    // 1. Real two-pass VBR (quarter_res and full_res) with target + max bitrate + CFR.
    for mp in ["quarter_res", "full_res"] {
        let out = dir.join(format!("cmp_{mp}.mp4"));
        let res = comparison(
            &clip_a,
            &clip_b,
            &out,
            json!({
                "mode": "side_by_side",
                "video_codec": "h264",
                "rate_control": "vbr",
                "multipass": mp,
                "video_bitrate_kbps": 1800,
                "max_bitrate_kbps": 2600,
                "cfr": true,
            }),
        );
        assert_eq!(res["encode"]["video_codec"], "h264");
        assert_eq!(res["encode"]["rate_control"], "vbr");
        assert_eq!(res["encode"]["multipass"], mp);
        assert_eq!(res["encode"]["passes_executed"], 2);
        assert_eq!(res["encode"]["pass1_frames"], res["frames"]);
        assert_eq!(res["encode"]["pass2_frames"], res["frames"]);
        assert_eq!(res["encode"]["target_bitrate_kbps"], 1800);
        assert_eq!(res["encode"]["max_bitrate_kbps"], 2600);
        assert_eq!(res["encode"]["cfr"], true);
        assert!(res["execution"]["simd_isa"].is_string());
        assert!(
            res["execution"]["compute_topology"]["cpu_cores"]
                .as_u64()
                .unwrap()
                >= 1
        );
        // Exported two-pass MP4 reads back cleanly through ab_compare.
        let rb = comparison(
            &out,
            &out,
            &dir.join(format!("rb_{mp}.png")),
            json!({"mode": "difference"}),
        );
        assert_eq!(rb["metrics"]["identical_frames"], res["frames"]);
    }

    // 2. Independent CRF mode + H.264 All-Intra edit-ready mezzanine into MP4.
    let intra_out = dir.join("cmp_intra_crf.mp4");
    let intra_res = comparison(
        &clip_a,
        &clip_b,
        &intra_out,
        json!({
            "mode": "split_vertical",
            "video_codec": "h264_intra",
            "rate_control": "crf",
            "qp_crf": 16,
            "cfr": true,
        }),
    );
    assert_eq!(intra_res["encode"]["video_codec"], "h264_intra");
    assert_eq!(intra_res["encode"]["rate_control"], "crf");
    assert_eq!(intra_res["encode"]["qp_crf"], 16);
    assert_eq!(intra_res["encode"]["keyframe_interval_frames"], 1);
    assert_eq!(intra_res["encode"]["passes_executed"], 1);

    // 3. SMPTE RDD 36 ProRes 422 HQ mezzanine into QuickTime .mov + full pixel readback!
    let prores_mov = dir.join("cmp_prores_hq.mov");
    let prores_res = comparison(
        &clip_a,
        &clip_b,
        &prores_mov,
        json!({
            "mode": "side_by_side",
            "video_codec": "prores_hq",
            "cfr": true,
        }),
    );
    assert_eq!(prores_res["encode"]["video_codec"], "prores_hq");
    assert_eq!(prores_res["encode"]["keyframe_interval_frames"], 1);
    let prores_bytes = fs::read(&prores_mov).unwrap();
    assert!(prores_bytes.windows(4).any(|w| w == b"apch"));
    assert!(prores_bytes.windows(4).any(|w| w == b"icpf"));
    let prores_rb = comparison(
        &prores_mov,
        &prores_mov,
        &dir.join("prores_rb.png"),
        json!({"mode": "difference"}),
    );
    assert_eq!(
        prores_rb["metrics"]["identical_frames"],
        prores_res["frames"]
    );

    // 4. ProRes 422 Standard into Matroska .mkv + readback!
    let prores_mkv = dir.join("cmp_prores.mkv");
    let mkv_res = comparison(
        &clip_a,
        &clip_b,
        &prores_mkv,
        json!({"mode": "heatmap", "video_codec": "prores"}),
    );
    assert_eq!(mkv_res["encode"]["video_codec"], "prores");
    let mkv_rb = comparison(
        &prores_mkv,
        &prores_mkv,
        &dir.join("prores_mkv_rb.png"),
        json!({"mode": "difference"}),
    );
    assert_eq!(mkv_rb["metrics"]["identical_frames"], mkv_res["frames"]);

    // 5. Strict validation refusals BEFORE writing any output file.
    for (name, bad_extra, expected_substr) in [
        (
            "bad_max_br.mp4",
            json!({"video_bitrate_kbps": 4000, "max_bitrate_kbps": 2000}),
            "max_bitrate_kbps",
        ),
        ("bad_qp.mp4", json!({"qp_crf": 77}), "qp_crf"),
        (
            "bad_br.mp4",
            json!({"video_bitrate_kbps": 0}),
            "video_bitrate_kbps",
        ),
        (
            "prores_in_mp4.mp4",
            json!({"video_codec": "prores"}),
            "QuickTime",
        ),
        (
            "prores_2pass.mov",
            json!({"video_codec": "prores", "multipass": "full_res"}),
            "Two-pass",
        ),
    ] {
        let bad_out = dir.join(name);
        let mut req = json!({
            "source": clip_a,
            "second": clip_b,
            "output": bad_out,
        });
        for (k, v) in bad_extra.as_object().unwrap() {
            req[k] = v.clone();
        }
        let err = run_refused(dir, &["--ab-compare", &req.to_string()]);
        assert!(
            err.contains(expected_substr),
            "{name}: expected {expected_substr:?} in error, got: {err}"
        );
        assert!(
            !bad_out.exists(),
            "{name}: refused export must not create file"
        );
    }
}

#[test]
fn ab_compare_truthful_profiles_lossless_abr_presets_and_10bit_high_depth_export() {
    let temp = scratch_dir("ab-truthful-controls-10bit");
    let dir = temp.path();
    let clip_a = write_video_fixture(dir, "a.m2v", 60);
    let clip_b = write_video_fixture(dir, "b.m2v", 95);

    // 1. All 3 advertised H.264 profiles emit matching SPS profile_idc (66 / 77 / 100).
    for (profile, expected_idc) in [("baseline", 66u64), ("main", 77u64), ("high", 100u64)] {
        let out = dir.join(format!("prof_{profile}.mp4"));
        let res = comparison(
            &clip_a,
            &clip_b,
            &out,
            json!({
                "mode": "side_by_side",
                "video_codec": "h264",
                "rate_control": "abr",
                "profile": profile,
                "video_bitrate_kbps": 1600,
            }),
        );
        assert_eq!(res["encode"]["profile"], profile);
        assert_eq!(res["encode"]["profile_idc"], expected_idc);
        assert_eq!(res["encode"]["rate_control"], "abr");
        // Confirm the written MP4 file's avcC box actually carries that profile_idc.
        let mp4_bytes = fs::read(&out).unwrap();
        let avcc_pos = mp4_bytes
            .windows(4)
            .position(|w| w == b"avcC")
            .expect("MP4 contains avcC box");
        assert_eq!(
            mp4_bytes[avcc_pos + 5],
            expected_idc as u8,
            "MP4 avcC profile_idc must match {profile}"
        );
    }

    // 2. True H.264 lossless emits profile_idc=244 (High 4:4:4 Predictive transform bypass) and reads back cleanly.
    let ll_out = dir.join("lossless.mp4");
    let ll_res = comparison(
        &clip_a,
        &clip_b,
        &ll_out,
        json!({
            "mode": "side_by_side",
            "video_codec": "h264",
            "rate_control": "lossless",
        }),
    );
    assert_eq!(ll_res["encode"]["rate_control"], "lossless");
    assert_eq!(ll_res["encode"]["profile_idc"], 244);
    let ll_bytes = fs::read(&ll_out).unwrap();
    let ll_avcc = ll_bytes
        .windows(4)
        .position(|w| w == b"avcC")
        .expect("lossless MP4 contains avcC box");
    assert_eq!(ll_bytes[ll_avcc + 5], 244);
    let ll_rb = comparison(
        &ll_out,
        &ll_out,
        &dir.join("ll_rb.png"),
        json!({"mode": "difference"}),
    );
    assert_eq!(ll_rb["metrics"]["identical_frames"], ll_res["frames"]);

    // 3. All 6 advertised presets run cleanly and report truthful preset metadata.
    for preset in [
        "ultrafast",
        "fast",
        "balanced",
        "quality",
        "max_quality",
        "low_latency",
    ] {
        let out = dir.join(format!("preset_{preset}.mp4"));
        let res = comparison(
            &clip_a,
            &clip_b,
            &out,
            json!({
                "mode": "split_vertical",
                "video_codec": "h264",
                "preset": preset,
                "video_bitrate_kbps": 1500,
            }),
        );
        assert_eq!(res["encode"]["preset"], preset);
        assert!(out.exists());
    }

    // 4. Unimplemented H.264 profiles and lossless+baseline/main are strictly refused.
    for (name, extra) in [
        ("bad_main10.mp4", json!({"profile": "main10"})),
        ("bad_high422.mp4", json!({"profile": "high422"})),
        ("bad_high444.mp4", json!({"profile": "high444"})),
        (
            "bad_ll_baseline.mp4",
            json!({"rate_control": "lossless", "profile": "baseline"}),
        ),
        (
            "bad_ll_main.mp4",
            json!({"rate_control": "lossless", "profile": "main"}),
        ),
    ] {
        let bad_out = dir.join(name);
        let mut req = json!({
            "source": clip_a,
            "second": clip_b,
            "output": bad_out,
            "video_codec": "h264",
        });
        for (k, v) in extra.as_object().unwrap() {
            req[k] = v.clone();
        }
        let err = run_refused(dir, &["--ab-compare", &req.to_string()]);
        assert!(!err.is_empty(), "{name} should be refused");
        assert!(!bad_out.exists(), "{name} must not create output file");
    }

    // 5. High-depth (>8-bit) 16-bit PNGs exported to 10-bit ProRes 422 HQ .mov
    // preserve sub-8-bit precision (32770 vs 33020 both quantize to 8-bit 128!).
    let w = 32usize;
    let h = 32usize;
    let make_16bit_png = |val: u16| -> Vec<u8> {
        let mut raw = Vec::with_capacity(h * (1 + w * 6));
        for _ in 0..h {
            raw.push(0); // filter = None
            for _ in 0..w {
                let be = val.to_be_bytes();
                raw.extend_from_slice(&be);
                raw.extend_from_slice(&be);
                raw.extend_from_slice(&be);
            }
        }
        // Uncompressed stored zlib stream around `raw`.
        let mut zlib = vec![0x78u8, 0x01];
        let mut rem = raw.as_slice();
        while !rem.is_empty() {
            let take = rem.len().min(65535);
            let final_blk = take == rem.len();
            zlib.push(u8::from(final_blk));
            let len = take as u16;
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(&rem[..take]);
            rem = &rem[take..];
        }
        // Adler-32
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in &raw {
            s1 = (s1 + u32::from(b)) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
        let crc32 = |data: &[u8]| -> u32 {
            let mut c = 0xFFFF_FFFFu32;
            for &b in data {
                c ^= u32::from(b);
                for _ in 0..8 {
                    c = if (c & 1) != 0 {
                        (c >> 1) ^ 0xEDB8_8320
                    } else {
                        c >> 1
                    };
                }
            }
            !c
        };
        let chunk = |kind: &[u8; 4], payload: &[u8]| -> Vec<u8> {
            let mut out = Vec::with_capacity(12 + payload.len());
            out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            out.extend_from_slice(kind);
            out.extend_from_slice(payload);
            let c = crc32(&out[4..]);
            out.extend_from_slice(&c.to_be_bytes());
            out
        };
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&(w as u32).to_be_bytes());
        ihdr.extend_from_slice(&(h as u32).to_be_bytes());
        ihdr.extend_from_slice(&[16, 2, 0, 0, 0]); // 16-bit RGB
        let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        png.extend_from_slice(&chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&chunk(b"IDAT", &zlib));
        png.extend_from_slice(&chunk(b"IEND", &[]));
        png
    };
    let png_lo = dir.join("hi16_lo.png");
    let png_hi = dir.join("hi16_hi.png");
    fs::write(&png_lo, make_16bit_png(32770)).unwrap();
    fs::write(&png_hi, make_16bit_png(33020)).unwrap();

    let mov_lo = dir.join("hi16_lo_prores.mov");
    let mov_hi = dir.join("hi16_hi_prores.mov");
    let res_lo = comparison(
        &png_lo,
        &png_lo,
        &mov_lo,
        json!({"mode": "split_vertical", "video_codec": "prores_hq", "cfr": true}),
    );
    let res_hi = comparison(
        &png_hi,
        &png_hi,
        &mov_hi,
        json!({"mode": "split_vertical", "video_codec": "prores_hq", "cfr": true}),
    );
    assert_eq!(res_lo["encode"]["sample_bit_depth"], 10);
    assert_eq!(res_lo["encode"]["high_depth_preserved"], true);
    assert_eq!(res_hi["encode"]["sample_bit_depth"], 10);
    assert_eq!(res_hi["encode"]["high_depth_preserved"], true);

    // Compare the two exported 10-bit ProRes MOVs back through ab_compare:
    // if either encode or decode quantized through 8-bit RGB, max_delta would be 0!
    let cmp_back = comparison(
        &mov_lo,
        &mov_hi,
        &dir.join("hi16_prores_diff.png"),
        json!({"mode": "difference"}),
    );
    assert_eq!(
        cmp_back["metrics"]["identical_frames"], 0,
        "10-bit ProRes A/B export must preserve sub-8-bit difference (32770 vs 33020): {cmp_back}"
    );
    assert!(
        cmp_back["metrics"]["max_delta"].as_u64().unwrap_or(0) > 0,
        "decoded 10-bit ProRes MOVs must retain non-zero high-depth delta: {cmp_back}"
    );
    // Output PNG of a >8-bit comparison must also be 16-bit PNG (no 8-bit cap!).
    assert_eq!(cmp_back["output_bit_depth"], 16);
    let diff_png_bytes = fs::read(dir.join("hi16_prores_diff.png")).unwrap();
    assert_eq!(
        diff_png_bytes[24], 16,
        "10-bit ProRes diff PNG must be 16-bit"
    );
}

#[test]
fn p1_fixes_dimension_mismatch_yuv_matrix_high_depth_av1_and_prores_budget_e2e() {
    let temp = scratch_dir("p1-five-defects-e2e");
    let dir = temp.path();

    // 1. Dimension mismatch explicitly surfaced in CLI JSON and .metrics.json sidecar.
    let img_a = dir.join("dim_a_24x16.png");
    let img_b = dir.join("dim_b_36x24.png");
    fs::write(&img_a, make_png(24, 16, &vec![90u8; 24 * 16 * 3])).unwrap();
    fs::write(&img_b, make_png(36, 24, &vec![90u8; 36 * 24 * 3])).unwrap();
    let dim_out = dir.join("dim_diff.png");
    let dim_res = comparison(
        &img_a,
        &img_b,
        &dim_out,
        json!({"mode": "difference", "metrics": true}),
    );
    assert_eq!(dim_res["mismatch"], true);
    assert_eq!(dim_res["dimension_mismatch"], true);
    assert_eq!(dim_res["timing_mismatch"], false);
    assert_eq!(dim_res["dimension_alignment"]["matched"], false);
    assert_eq!(
        dim_res["dimension_alignment"]["reference_dimensions"],
        json!([24, 16])
    );
    assert_eq!(
        dim_res["dimension_alignment"]["second_dimensions"],
        json!([36, 24])
    );
    assert_eq!(dim_res["dimension_alignment"]["resampled_input"], "second");
    assert_eq!(dim_res["dimension_alignment"]["resampler"], "lanczos3");
    let sidecar: Value =
        serde_json::from_slice(&fs::read(dir.join("dim_diff.metrics.json")).unwrap()).unwrap();
    assert_eq!(sidecar["dimension_mismatch"], true);
    assert_eq!(sidecar["dimension_alignment"]["matched"], false);

    // 2 + 3 + 4. AV1 decode/compare (10-bit BT.709 vs BT.2020 + 12-bit sub-8-bit precision) via IVF & raw OBU!
    let (w, h) = (16usize, 16usize);
    let y10 = vec![580u16; w * h];
    let u10 = vec![216u16; (w / 2) * (h / 2)];
    let v10 = vec![136u16; (w / 2) * (h / 2)];
    let cfg_709 = disc_library::media_pipeline::av1_comparison_codec::Av1EncodeConfig {
        width: w,
        height: h,
        bit_depth: 10,
        subsampling_x: true,
        subsampling_y: true,
        monochrome: false,
        color_primaries: 1,
        transfer_characteristics: 1,
        matrix_coefficients: 1,
        full_range: false,
        base_q_idx: 0,
        frame_rate: Some((25, 1)),
    };
    let mut cfg_2020 = cfg_709.clone();
    cfg_2020.color_primaries = 9;
    cfg_2020.transfer_characteristics = 14;
    cfg_2020.matrix_coefficients = 9;

    let (_av1c_709, s_709) = disc_library::media_pipeline::av1_comparison_codec::encode_av1_stream(
        &cfg_709,
        &[(y10.clone(), u10.clone(), v10.clone())],
    )
    .unwrap();
    let (_av1c_2020, s_2020) =
        disc_library::media_pipeline::av1_comparison_codec::encode_av1_stream(
            &cfg_2020,
            &[(y10, u10, v10)],
        )
        .unwrap();

    let ivf_709 = dir.join("av1_709.ivf");
    let obu_709 = dir.join("av1_709.av1");
    let ivf_2020 = dir.join("av1_2020.ivf");
    fs::write(
        &ivf_709,
        disc_library::media_pipeline::av1_comparison_codec::write_ivf(w, h, 25, 1, &s_709).unwrap(),
    )
    .unwrap();
    fs::write(&obu_709, &s_709[0]).unwrap();
    fs::write(
        &ivf_2020,
        disc_library::media_pipeline::av1_comparison_codec::write_ivf(w, h, 25, 1, &s_2020)
            .unwrap(),
    )
    .unwrap();

    // Same 10-bit BT.709 AV1 via IVF vs raw .av1 OBU must match bit-exact at 10-bit depth!
    let av1_same = comparison(
        &ivf_709,
        &obu_709,
        &dir.join("av1_same.png"),
        json!({"mode": "difference"}),
    );
    assert_eq!(av1_same["first"]["bit_depth"], 10);
    assert_eq!(av1_same["first"]["color_matrix"], "bt709");
    assert_eq!(av1_same["output_bit_depth"], 16);
    assert_eq!(av1_same["metrics"]["identical_frames"], 1);
    assert_eq!(av1_same["metrics"]["max_delta_u16"], 0);

    // Same coded YUV under BT.709 vs BT.2020 MUST differ (proving YUV matrix is NOT hardcoded)!
    let av1_mat_diff = comparison(
        &ivf_709,
        &ivf_2020,
        &dir.join("av1_mat_diff.png"),
        json!({"mode": "difference"}),
    );
    assert_eq!(av1_mat_diff["first"]["color_matrix"], "bt709");
    assert_eq!(av1_mat_diff["second"]["color_matrix"], "bt2020_ncl");
    assert_eq!(
        av1_mat_diff["metrics"]["identical_frames"], 0,
        "BT.709 vs BT.2020 with identical YUV must produce distinct RGB: {av1_mat_diff}"
    );
    assert!(
        av1_mat_diff["metrics"]["max_delta"].as_u64().unwrap() >= 3,
        "BT.709 vs BT.2020 matrix delta should be clearly non-zero: {av1_mat_diff}"
    );
    let mat_diff_png = fs::read(dir.join("av1_mat_diff.png")).unwrap();
    assert_eq!(
        mat_diff_png[24], 16,
        "10-bit AV1 comparison PNG output must be 16-bit"
    );

    // 5. ProRes MOV staging respects Standard memory/disk budget when tightly capped and succeeds in YOLO.
    let prores_src = dir.join("prores_budget_src.png");
    fs::write(&prores_src, make_png(64, 64, &vec![128u8; 64 * 64 * 3])).unwrap();
    let prores_mov = dir.join("prores_budget.mov");
    let _ = comparison(
        &prores_src,
        &prores_src,
        &prores_mov,
        json!({"mode": "split_vertical", "video_codec": "prores_hq", "cfr": true}),
    );
    // Configure a 64 KiB Standard ceiling: well above the tiny ~2 KB ProRes MOV header/sample
    // bytes, yet below the ~70 KiB ProRes 64x64 decode working set (y10/cb10/cr10 + rgb24 + rgba16).
    run_json(dir, &["--settings-set", "memory_budget.mode=standard"]);
    run_json(
        dir,
        &["--settings-set", "memory_budget.ceiling_bytes=65536"],
    );
    let tight_out = dir.join("prores_tight.png");
    let tight_req = json!({
        "source": prores_mov,
        "second": prores_mov,
        "output": tight_out,
        "mode": "difference",
    })
    .to_string();
    let err = run_refused(dir, &["--ab-compare", &tight_req]);
    assert!(
        err.contains("ProRes frame decode") || err.contains("budget ceiling"),
        "expected ProRes budget ceiling refusal, got: {err}"
    );
    assert!(!tight_out.exists());

    // Passing --yolo lifts the ProRes budget cap and completes cleanly.
    let yolo_out = dir.join("prores_yolo.png");
    let yolo_req = json!({
        "source": prores_mov,
        "second": prores_mov,
        "output": yolo_out,
        "mode": "difference",
    })
    .to_string();
    let yolo_res = run_json(dir, &["--yolo", "--ab-compare", &yolo_req]);
    assert_eq!(yolo_res["metrics"]["identical_frames"], 1);
    assert_eq!(yolo_res["output_bit_depth"], 16);
}

#[test]
fn ab_compare_output_fps_rational_cli_settings_and_mcp_e2e() {
    let temp = scratch_dir("ab-output-fps-e2e");
    let dir = temp.path();

    // Real 32x32 PNG stills.
    let still_a = dir.join("still_a.png");
    let still_b = dir.join("still_b.png");
    let mut rgb_a = vec![0u8; 32 * 32 * 3];
    let mut rgb_b = vec![0u8; 32 * 32 * 3];
    for i in 0..(32 * 32) {
        rgb_a[i * 3] = ((i * 7) & 0xFF) as u8;
        rgb_a[i * 3 + 1] = 64;
        rgb_a[i * 3 + 2] = 192;
        rgb_b[i * 3] = rgb_a[i * 3].saturating_add(16);
        rgb_b[i * 3 + 1] = 64;
        rgb_b[i * 3 + 2] = 192;
    }
    fs::write(&still_a, make_png(32, 32, &rgb_a)).unwrap();
    fs::write(&still_b, make_png(32, 32, &rgb_b)).unwrap();

    // 1. Default still -> MP4 keeps 25/1 fps.
    let still_def = dir.join("still_default.mp4");
    let res_def = comparison(
        &still_a,
        &still_b,
        &still_def,
        json!({"mode": "split_vertical"}),
    );
    assert_eq!(res_def["encode"]["fps"], json!([25, 1]));
    let rb_def = comparison(
        &still_def,
        &still_def,
        &dir.join("rb_def.png"),
        json!({"mode": "difference"}),
    );
    assert_eq!(rb_def["first"]["fps"], json!([25, 1]));

    // 2. CLI explicit rational output_fps ("30000/1001") on stills writes exact rational MP4 and MKV!
    let still_ntsc = dir.join("still_ntsc.mp4");
    let res_ntsc = comparison(
        &still_a,
        &still_b,
        &still_ntsc,
        json!({"mode": "split_vertical", "output_fps": "30000/1001"}),
    );
    assert_eq!(res_ntsc["encode"]["fps"], json!([30_000, 1001]));
    let rb_ntsc = comparison(
        &still_ntsc,
        &still_ntsc,
        &dir.join("rb_ntsc.png"),
        json!({"mode": "difference"}),
    );
    assert_eq!(rb_ntsc["first"]["fps"], json!([30_000, 1001]));

    let still_mkv = dir.join("still_60.mkv");
    let res_mkv = comparison(
        &still_a,
        &still_b,
        &still_mkv,
        json!({"mode": "split_vertical", "output_fps": "60/1"}),
    );
    assert_eq!(res_mkv["encode"]["fps"], json!([60, 1]));
    let rb_mkv = comparison(
        &still_mkv,
        &still_mkv,
        &dir.join("rb_mkv.png"),
        json!({"mode": "difference"}),
    );
    let mkv_fps_num = rb_mkv["first"]["fps"][0].as_f64().unwrap();
    let mkv_fps_den = rb_mkv["first"]["fps"][1].as_f64().unwrap();
    assert!(
        ((mkv_fps_num / mkv_fps_den) - 60.0).abs() < 0.001,
        "MKV DefaultDuration readback should match 60 fps, got {:?}",
        rb_mkv["first"]["fps"]
    );

    // 3. Real 24fps video inputs preserve 24/1 source cadence by default and allow rational override.
    let vid24_a = dir.join("vid24_a.mp4");
    let vid24_b = dir.join("vid24_b.mp4");
    let _ = comparison(
        &still_a,
        &still_a,
        &vid24_a,
        json!({"mode": "split_vertical", "output_fps": "24/1"}),
    );
    let _ = comparison(
        &still_b,
        &still_b,
        &vid24_b,
        json!({"mode": "split_vertical", "output_fps": "24/1"}),
    );

    let vid_def = dir.join("vid_default.mp4");
    let res_vdef = comparison(
        &vid24_a,
        &vid24_b,
        &vid_def,
        json!({"mode": "side_by_side"}),
    );
    assert_eq!(res_vdef["encode"]["fps"], json!([24, 1]));
    let rb_vdef = comparison(
        &vid_def,
        &vid_def,
        &dir.join("rb_vdef.png"),
        json!({"mode": "difference"}),
    );
    assert_eq!(rb_vdef["first"]["fps"], json!([24, 1]));

    let vid_override = dir.join("vid_override.mp4");
    let res_vov = comparison(
        &vid24_a,
        &vid24_b,
        &vid_override,
        json!({"mode": "side_by_side", "output_fps": [60_000, 1001]}),
    );
    assert_eq!(res_vov["encode"]["fps"], json!([60_000, 1001]));
    let rb_vov = comparison(
        &vid_override,
        &vid_override,
        &dir.join("rb_vov.png"),
        json!({"mode": "difference"}),
    );
    assert_eq!(rb_vov["first"]["fps"], json!([60_000, 1001]));

    // 4. Saved settings precedence: composite ab_compare < child ab_compare.output_fps < explicit CLI ("auto" restores default).
    let cfg_dir = temp.path().join("settings-precedence");
    fs::create_dir_all(&cfg_dir).unwrap();
    run_json(
        &cfg_dir,
        &["--settings-set", r#"ab_compare={"output_fps":"48/1"}"#],
    );
    let out_comp = cfg_dir.join("from_composite.mp4");
    let res_comp = run_json(
        &cfg_dir,
        &[
            "--ab-compare",
            &json!({"source": still_a, "second": still_b, "output": out_comp, "mode": "split_vertical"}).to_string(),
        ],
    );
    assert_eq!(res_comp["encode"]["fps"], json!([48, 1]));

    run_json(
        &cfg_dir,
        &["--settings-set", "ab_compare.output_fps=24000/1001"],
    );
    let out_child = cfg_dir.join("from_child.mp4");
    let res_child = run_json(
        &cfg_dir,
        &[
            "--ab-compare",
            &json!({"source": still_a, "second": still_b, "output": out_child, "mode": "split_vertical"}).to_string(),
        ],
    );
    assert_eq!(res_child["encode"]["fps"], json!([24_000, 1001]));

    // Explicit "auto" overrides saved settings back to 25/1 on stills and 24/1 on 24fps video!
    let out_auto_still = cfg_dir.join("auto_still.mp4");
    let res_auto_still = run_json(
        &cfg_dir,
        &[
            "--ab-compare",
            &json!({"source": still_a, "second": still_b, "output": out_auto_still, "mode": "split_vertical", "output_fps": "auto"}).to_string(),
        ],
    );
    assert_eq!(res_auto_still["encode"]["fps"], json!([25, 1]));

    let out_auto_vid = cfg_dir.join("auto_vid.mp4");
    let res_auto_vid = run_json(
        &cfg_dir,
        &[
            "--ab-compare",
            &json!({"source": vid24_a, "second": vid24_b, "output": out_auto_vid, "mode": "split_vertical", "output_fps": "source"}).to_string(),
        ],
    );
    assert_eq!(res_auto_vid["encode"]["fps"], json!([24, 1]));

    // Invalid saved settings are strictly refused at set time.
    for bad in [
        "ab_compare.output_fps=0/1",
        "ab_compare.output_fps=30/0",
        "ab_compare.output_fps=bogus",
    ] {
        let err = run_refused(&cfg_dir, &["--settings-set", bad]);
        assert!(!err.is_empty(), "{bad} must be refused");
    }

    // 5. MCP server accepts rational string/array/number and rejects invalid output_fps locally without poisoning server health.
    let mcp_dir = temp.path().join("mcp-fps");
    fs::create_dir_all(&mcp_dir).unwrap();
    let server = Serve::start(&mcp_dir);

    let mcp_bad = server.call(
        "ab_compare",
        json!({
            "source": still_a.to_string_lossy(),
            "second": still_b.to_string_lossy(),
            "output": mcp_dir.join("bad_fps.mp4").to_string_lossy(),
            "output_fps": "30/0",
        }),
    );
    assert_eq!(
        mcp_bad["isError"], true,
        "invalid output_fps must be refused: {mcp_bad}"
    );
    assert!(!mcp_dir.join("bad_fps.mp4").exists());

    let mcp_ok_path = mcp_dir.join("mcp_ntsc.mp4");
    let mcp_ok = server.call(
        "ab_compare",
        json!({
            "source": still_a.to_string_lossy(),
            "second": still_b.to_string_lossy(),
            "output": mcp_ok_path.to_string_lossy(),
            "mode": "split_vertical",
            "output_fps": "30000/1001",
        }),
    );
    assert_eq!(
        mcp_ok["isError"], false,
        "valid MCP output_fps must succeed after scoped error: {mcp_ok}"
    );
    assert_eq!(
        mcp_ok["structuredContent"]["encode"]["fps"],
        json!([30_000, 1001])
    );
    let rb_mcp = comparison(
        &mcp_ok_path,
        &mcp_ok_path,
        &mcp_dir.join("rb_mcp.png"),
        json!({"mode": "difference"}),
    );
    assert_eq!(rb_mcp["first"]["fps"], json!([30_000, 1001]));

    let mcp_arr_path = mcp_dir.join("mcp_arr.mp4");
    let mcp_arr = server.call(
        "ab_compare",
        json!({
            "source": still_a.to_string_lossy(),
            "second": still_b.to_string_lossy(),
            "output": mcp_arr_path.to_string_lossy(),
            "mode": "split_vertical",
            "output_fps": [24_000, 1001],
        }),
    );
    assert_eq!(
        mcp_arr["isError"], false,
        "rational array MCP output_fps must succeed: {mcp_arr}"
    );
    assert_eq!(
        mcp_arr["structuredContent"]["encode"]["fps"],
        json!([24_000, 1001])
    );
}
