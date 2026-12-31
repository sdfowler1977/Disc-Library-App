//! End-to-end verification of the pencil sketch engine on real picture
//! material: a real P6 PPM still, a real PNG still, a real H.264 MP4 clip and
//! a real raw 16-bit QuickTime clip, driven over the command line and the
//! served MCP surface. Every output byte of the stills and of the raw clip is
//! held against a number computed here from the published geometry of the
//! pencil rather than read back from the engine.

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
            "disc-library-pencil-sketch-e2e-{tag}-{}-{seq}-{nanos}",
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
        .args(["--pencil-sketch", &request.to_string()])
        .output()
        .expect("run disc-library --pencil-sketch");
    assert!(
        out.status.success(),
        "CLI pencil_sketch failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--pencil-sketch", &request.to_string()])
        .output()
        .expect("run disc-library --pencil-sketch");
    assert!(
        !out.status.success(),
        "CLI pencil_sketch was expected to refuse {request}"
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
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

    fn call_ok(&self, arguments: Value) -> Value {
        let res = self.call_tool("pencil_sketch", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC pencil_sketch success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("pencil_sketch", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC pencil_sketch error for {arguments}, got {res}"
        );
        res.to_string()
    }

    fn tool_names(&self) -> Vec<String> {
        let reply = self.raw_rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
        reply["result"]["tools"]
            .as_array()
            .expect("the tool list")
            .iter()
            .filter_map(|tool| tool["name"].as_str().map(str::to_owned))
            .collect()
    }

    fn tool(&self, name: &str) -> Value {
        let reply = self.raw_rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
        reply["result"]["tools"]
            .as_array()
            .expect("the tool list")
            .iter()
            .find(|tool| tool["name"].as_str() == Some(name))
            .cloned()
            .unwrap_or_else(|| panic!("the catalog does not carry {name}"))
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The published pencil, computed here and never read back from the engine
// ---------------------------------------------------------------------------

/// The deterministic grain of the pencil at a pixel of the picture, as a
/// value from -1 to 1. It depends on the pixel position and the seed alone,
/// never on the frame number. This is the published grain, copied from the
/// engine's own description of itself.
fn pencil_grain(x: usize, y: usize, salt: u64, seed: u64) -> f64 {
    let mut mixed = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ seed.wrapping_mul(0x1656_67B1_9E37_79F9)
        ^ salt.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    mixed ^= mixed >> 33;
    mixed = mixed.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    mixed ^= mixed >> 33;
    mixed = mixed.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    mixed ^= mixed >> 29;
    ((mixed >> 11) as f64 / 9_007_199_254_740_991.0) * 2.0 - 1.0
}

/// The paper colour, stroke half width, darkness gain and retention share of
/// one pencil style.
fn style_geometry(style: &str) -> ([f64; 3], f64, f64, f64) {
    match style {
        "graphite" => (
            [244.0 / 255.0, 241.0 / 255.0, 232.0 / 255.0],
            0.65,
            0.92,
            0.125,
        ),
        "colored_pencil" => (
            [247.0 / 255.0, 244.0 / 255.0, 236.0 / 255.0],
            0.55,
            0.85,
            0.5,
        ),
        "charcoal" => (
            [237.0 / 255.0, 234.0 / 255.0, 226.0 / 255.0],
            1.05,
            1.0,
            0.05,
        ),
        other => panic!("this check has no reference for the {other} style"),
    }
}

/// The colour a stroke of the style lays down at a pixel of the source.
fn style_stroke(style: &str, rgb: [f64; 3]) -> [f64; 3] {
    match style {
        "colored_pencil" => [rgb[0] * 0.5, rgb[1] * 0.5, rgb[2] * 0.5],
        "graphite" => [34.0 / 255.0, 34.0 / 255.0, 38.0 / 255.0],
        _ => [18.0 / 255.0, 18.0 / 255.0, 20.0 / 255.0],
    }
}

/// The whole picture a pencil lays down over a source picture, one colour per
/// pixel, computed from the published geometry: the smoothed tone, its edge
/// outlines, its darkness-driven hatching, the paper grain, the stroke colour
/// and the colour retention. `read_rgb` returns the source colour of each
/// pixel as shares of one.
fn reference_sketch(
    read_rgb: &dyn Fn(usize) -> [f64; 3],
    width: usize,
    height: usize,
    style: &str,
    line_strength: f64,
    hatch_density: f64,
    hatch_angle: f64,
    detail: f64,
    paper_texture: f64,
    color_retention: f64,
    blend: f64,
    seed: u64,
) -> Vec<[f64; 3]> {
    // Up to detail 2 the tone is smoothed. Higher detail brings out
    // fine contours in the original, unblurred picture.
    let mut luma = vec![0.0f64; width * height];
    for index in 0..width * height {
        let rgb = read_rgb(index);
        luma[index] = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    }
    let radius = if detail < 2.0 {
        (2.0 - detail).round() as usize
    } else {
        0
    };
    if radius > 0 {
        let mut scratch = vec![0.0f64; width * height];
        for y in 0..height {
            for x in 0..width {
                let mut sum = 0.0;
                let mut count = 0.0;
                for dx in -(radius as i64)..=(radius as i64) {
                    let xx = (x as i64 + dx).clamp(0, width as i64 - 1) as usize;
                    sum += luma[y * width + xx];
                    count += 1.0;
                }
                scratch[y * width + x] = sum / count;
            }
        }
        for x in 0..width {
            for y in 0..height {
                let mut sum = 0.0;
                let mut count = 0.0;
                for dy in -(radius as i64)..=(radius as i64) {
                    let yy = (y as i64 + dy).clamp(0, height as i64 - 1) as usize;
                    sum += scratch[yy * width + x];
                    count += 1.0;
                }
                luma[y * width + x] = sum / count;
            }
        }
    }

    let (paper, half_width, darkness_gain, retention_share) = style_geometry(style);
    let softening = (blend / 4.0).clamp(0.0, 1.0);
    let edge_falloff = 0.6 - 0.45 * softening;
    let spacing = if hatch_density > 0.0 {
        24.0 / hatch_density
    } else {
        f64::INFINITY
    };
    let texture = paper_texture;
    let retention = (color_retention * retention_share).clamp(0.0, 1.0);
    let layer_trigonometry: [(f64, f64); 4] = {
        let mut table = [(0.0, 1.0); 4];
        for (slot, offset) in [0.0, 45.0, 90.0, 135.0].iter().enumerate() {
            table[slot] = (hatch_angle + offset).to_radians().sin_cos();
        }
        table
    };
    let layer_thresholds = [0.12, 0.34, 0.56, 0.78];

    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let rgb = read_rgb(index);
            let sample = |dx: i64, dy: i64| {
                let xx = (x as i64 + dx).clamp(0, width as i64 - 1) as usize;
                let yy = (y as i64 + dy).clamp(0, height as i64 - 1) as usize;
                luma[yy * width + xx]
            };
            let gx = (sample(-1, -1) + 2.0 * sample(-1, 0) + sample(-1, 1))
                - (sample(1, -1) + 2.0 * sample(1, 0) + sample(1, 1));
            let gy = (sample(-1, -1) + 2.0 * sample(0, -1) + sample(1, -1))
                - (sample(-1, 1) + 2.0 * sample(0, 1) + sample(1, 1));
            let gradient = (gx * gx + gy * gy).sqrt() * 0.25;
            let fine = if detail > 2.0 {
                (detail - 2.0) / 2.0
            } else {
                0.0
            };
            let surround = (sample(-1, 0) + sample(1, 0) + sample(0, -1) + sample(0, 1)) / 4.0;
            let contrast = gradient + fine * (luma[index] - surround).abs();
            let edge_threshold = if fine >= 1.0 {
                0.0
            } else {
                0.05 * (1.0 - fine)
            };
            let edge = ((contrast - edge_threshold) * line_strength * 2.5).clamp(0.0, 1.0);
            let darkness = (1.0 - luma[index]).clamp(0.0, 1.0);
            let mut remaining = 1.0f64;
            if spacing.is_finite() && darkness > 0.0 {
                for k in 0..4usize {
                    if darkness <= layer_thresholds[k] {
                        break;
                    }
                    let (sine, cosine) = layer_trigonometry[k];
                    let px = x as f64;
                    let py = y as f64;
                    let across = -px * sine + py * cosine;
                    let jitter =
                        pencil_grain(x, y, k as u64 * 7919 + 11, seed) * spacing * 0.30 * texture;
                    let shifted = across + jitter;
                    let phase = shifted / spacing - (shifted / spacing).floor();
                    let distance = (phase - 0.5).abs() * spacing;
                    let width_grain = pencil_grain(x, y, 991 + k as u64, seed);
                    let half = half_width * (0.8 + 0.2 * (width_grain + 1.0));
                    if distance < half {
                        let value_grain = pencil_grain(x, y, 5779 + k as u64, seed);
                        let softness = 1.0 - edge_falloff * (distance / half) * (distance / half);
                        let value = ((0.82 + 0.22 * value_grain).clamp(0.0, 1.0) * darkness_gain)
                            * softness;
                        remaining *= 1.0 - value;
                    }
                }
            }
            let deposit = 1.0 - remaining;
            let ink = (edge + deposit * (1.0 - 0.5 * edge)).clamp(0.0, 1.0);
            let paper_grain = (1.0 - 0.05 * texture * (pencil_grain(x, y, 3, seed) + 1.0)).max(0.0);
            let stroke = style_stroke(style, rgb);
            let mut pixel = [0.0f64; 3];
            for channel in 0..3 {
                pixel[channel] = paper[channel] * paper_grain * (1.0 - ink) + stroke[channel] * ink;
            }
            if retention > 0.0 {
                for channel in 0..3 {
                    let coloured = pixel[channel] * (0.25 + 0.75 * rgb[channel]);
                    pixel[channel] = pixel[channel] * (1.0 - retention) + coloured * retention;
                }
            }
            out.push(pixel);
        }
    }
    out
}

/// The eight bit picture the reference lays down.
fn reference_sketch_8(
    rows: &[Vec<[u8; 3]>],
    style: &str,
    line_strength: f64,
    hatch_density: f64,
    hatch_angle: f64,
    detail: f64,
    paper_texture: f64,
    color_retention: f64,
    blend: f64,
    seed: u64,
) -> Vec<[u8; 3]> {
    let width = rows[0].len();
    let height = rows.len();
    let picture = reference_sketch(
        &|index| {
            let pixel = rows[index / width][index % width];
            [
                f64::from(pixel[0]) / 255.0,
                f64::from(pixel[1]) / 255.0,
                f64::from(pixel[2]) / 255.0,
            ]
        },
        width,
        height,
        style,
        line_strength,
        hatch_density,
        hatch_angle,
        detail,
        paper_texture,
        color_retention,
        blend,
        seed,
    );
    picture
        .iter()
        .map(|pixel| {
            let mut out = [0u8; 3];
            for channel in 0..3 {
                out[channel] = (pixel[channel] * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            out
        })
        .collect()
}

/// The sixteen bit picture the reference lays down, one pixel per source
/// pixel with the alpha carried beside it.
fn reference_sketch_16(
    pixels: &[[u16; 4]],
    width: usize,
    height: usize,
    style: &str,
    line_strength: f64,
    hatch_density: f64,
    hatch_angle: f64,
    detail: f64,
    paper_texture: f64,
    color_retention: f64,
    blend: f64,
    seed: u64,
) -> Vec<[u16; 4]> {
    let picture = reference_sketch(
        &|index| {
            let pixel = pixels[index];
            [
                f64::from(pixel[0]) / 65535.0,
                f64::from(pixel[1]) / 65535.0,
                f64::from(pixel[2]) / 65535.0,
            ]
        },
        width,
        height,
        style,
        line_strength,
        hatch_density,
        hatch_angle,
        detail,
        paper_texture,
        color_retention,
        blend,
        seed,
    );
    picture
        .iter()
        .enumerate()
        .map(|(index, pixel)| {
            let mut out = [0u16; 4];
            for channel in 0..3 {
                out[channel] = (pixel[channel] * 65535.0).round().clamp(0.0, 65535.0) as u16;
            }
            out[3] = pixels[index][3];
            out
        })
        .collect()
}

// ---------------------------------------------------------------------------
// A real encoded picture, built in pure Rust
// ---------------------------------------------------------------------------

struct BitOut {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitOut {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bit(&mut self, b: bool) {
        self.cur = (self.cur << 1) | u8::from(b);
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn write_bits(&mut self, val: u32, count: u8) {
        for i in (0..count).rev() {
            self.write_bit(((val >> i) & 1) != 0);
        }
    }

    fn write_ue(&mut self, val: u32) {
        let code_num = val + 1;
        let bit_len = 32 - code_num.leading_zeros();
        for _ in 0..(bit_len - 1) {
            self.write_bit(false);
        }
        self.write_bits(code_num, bit_len as u8);
    }

    fn write_se(&mut self, val: i32) {
        let code_num = if val <= 0 {
            ((-val) as u32) * 2
        } else {
            (val as u32) * 2 - 1
        };
        self.write_ue(code_num);
    }

    fn align_zero(&mut self) {
        while self.bits != 0 {
            self.write_bit(false);
        }
    }

    fn write_raw_bytes(&mut self, data: &[u8]) {
        assert_eq!(self.bits, 0);
        self.bytes.extend_from_slice(data);
    }

    fn into_nal(mut self, header: u8) -> Vec<u8> {
        self.write_bit(true);
        self.align_zero();
        let mut out = Vec::with_capacity(self.bytes.len() + 16);
        out.push(header);
        let mut zeros = 0u8;
        for b in self.bytes {
            if zeros == 2 && b <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(b);
            if b == 0 {
                zeros = zeros.saturating_add(1);
            } else {
                zeros = 0;
            }
        }
        out
    }
}

/// Rec. 709 full-range planes for one colour, the ones the encoded picture
/// carries and the decoder reads back.
fn planes_of(colour: [u8; 3]) -> (u8, u8, u8) {
    let r = f64::from(colour[0]) / 255.0;
    let g = f64::from(colour[1]) / 255.0;
    let b = f64::from(colour[2]) / 255.0;
    let y = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
    let cb = ((b - y) / 1.8556 + 0.5).clamp(0.0, 1.0);
    let cr = ((r - y) / 1.5748 + 0.5).clamp(0.0, 1.0);
    (
        (y * 255.0).round() as u8,
        (cb * 255.0).round() as u8,
        (cr * 255.0).round() as u8,
    )
}

/// A real H.264 Baseline picture in an MP4, built bit-exactly here with
/// lossless I_PCM macroblocks so the decoded picture is the authored one.
/// `colour_of` names the backdrop colour of each 16x16 macroblock.
fn build_encoded_picture(
    width: usize,
    height: usize,
    colour_of: impl Fn(usize, usize) -> [u8; 3],
) -> Vec<u8> {
    assert_eq!(width % 16, 0);
    assert_eq!(height % 16, 0);
    let mb_w = (width / 16) as u32;
    let mb_h = (height / 16) as u32;

    let mut sps = BitOut::new();
    sps.write_bits(66, 8);
    sps.write_bits(0xC0, 8);
    sps.write_bits(31, 8);
    sps.write_ue(0);
    sps.write_ue(0);
    sps.write_ue(0);
    sps.write_ue(0);
    sps.write_ue(1);
    sps.write_bit(false);
    sps.write_ue(mb_w - 1);
    sps.write_ue(mb_h - 1);
    sps.write_bit(true);
    sps.write_bit(false);
    sps.write_bit(false);
    sps.write_bit(false);
    let sps = sps.into_nal(0x67);

    let mut pps = BitOut::new();
    pps.write_ue(0);
    pps.write_ue(0);
    pps.write_bit(false);
    pps.write_bit(false);
    pps.write_ue(0);
    pps.write_ue(0);
    pps.write_ue(0);
    pps.write_bit(false);
    pps.write_bits(0, 2);
    pps.write_se(0);
    pps.write_se(0);
    pps.write_se(0);
    pps.write_bit(false);
    pps.write_bit(false);
    pps.write_bit(false);
    let pps = pps.into_nal(0x68);

    let mut idr = BitOut::new();
    idr.write_ue(0);
    idr.write_ue(7);
    idr.write_ue(0);
    idr.write_bits(0, 4);
    idr.write_ue(0);
    idr.write_bits(0, 4);
    idr.write_bit(false);
    idr.write_bit(false);
    idr.write_se(0);
    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            let (y, cb, cr) = planes_of(colour_of(mb_x as usize, mb_y as usize));
            idr.write_ue(25);
            idr.align_zero();
            idr.write_raw_bytes(&[y; 256]);
            idr.write_raw_bytes(&[cb; 64]);
            idr.write_raw_bytes(&[cr; 64]);
        }
    }
    let idr = idr.into_nal(0x65);

    let mut avcc = Vec::new();
    avcc.extend_from_slice(&[1, sps[1], sps[2], sps[3], 0xFF, 0xE1]);
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&sps);
    avcc.push(1);
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&pps);

    let mut sample = Vec::with_capacity(4 + idr.len());
    sample.extend_from_slice(&(idr.len() as u32).to_be_bytes());
    sample.extend_from_slice(&idr);

    fn mp4_box(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        out
    }

    let count = 1u32;
    let duration = 40u32;
    let ftyp = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isom");
    let mdat_offset = (ftyp.len() + 8) as u32;
    let mdat = mp4_box(b"mdat", &sample);

    let mut mvhd = vec![0u8; 100];
    mvhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mvhd[16..20].copy_from_slice(&duration.to_be_bytes());
    mvhd[20..24].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[24..26].copy_from_slice(&0x0100u16.to_be_bytes());
    mvhd[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    mvhd[96..100].copy_from_slice(&2u32.to_be_bytes());

    let mut tkhd = vec![0u8; 84];
    tkhd[3] = 3;
    tkhd[12..16].copy_from_slice(&1u32.to_be_bytes());
    tkhd[20..24].copy_from_slice(&duration.to_be_bytes());
    tkhd[40..44].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[56..60].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[72..76].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    tkhd[76..80].copy_from_slice(&((width as u32) << 16).to_be_bytes());
    tkhd[80..84].copy_from_slice(&((height as u32) << 16).to_be_bytes());

    let mut mdhd = vec![0u8; 24];
    mdhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mdhd[16..20].copy_from_slice(&duration.to_be_bytes());

    let mut hdlr = vec![0u8; 25];
    hdlr[8..12].copy_from_slice(b"vide");

    let mut avc1 = vec![0u8; 78];
    avc1[6..8].copy_from_slice(&1u16.to_be_bytes());
    avc1[24..26].copy_from_slice(&(width as u16).to_be_bytes());
    avc1[26..28].copy_from_slice(&(height as u16).to_be_bytes());
    avc1[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    avc1[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    avc1[40..42].copy_from_slice(&1u16.to_be_bytes());
    avc1[74..76].copy_from_slice(&24u16.to_be_bytes());
    avc1[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());
    avc1.extend(mp4_box(b"avcC", &avcc));

    let mut stsd = vec![0u8; 8];
    stsd[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsd.extend(mp4_box(b"avc1", &avc1));

    let mut stts = vec![0u8; 16];
    stts[4..8].copy_from_slice(&1u32.to_be_bytes());
    stts[8..12].copy_from_slice(&count.to_be_bytes());
    stts[12..16].copy_from_slice(&40u32.to_be_bytes());

    let mut stsc = vec![0u8; 20];
    stsc[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsc[8..12].copy_from_slice(&1u32.to_be_bytes());
    stsc[12..16].copy_from_slice(&count.to_be_bytes());
    stsc[16..20].copy_from_slice(&1u32.to_be_bytes());

    // A uniform sample size of zero is what tells a reader the per-sample
    // entry list below is the one to read.
    let mut stsz = vec![0u8; 12];
    stsz[8..12].copy_from_slice(&count.to_be_bytes());
    stsz.extend_from_slice(&(sample.len() as u32).to_be_bytes());

    let mut stco = vec![0u8; 12];
    stco[4..8].copy_from_slice(&1u32.to_be_bytes());
    stco[8..12].copy_from_slice(&mdat_offset.to_be_bytes());

    let mut stss = vec![0u8; 12];
    stss[4..8].copy_from_slice(&1u32.to_be_bytes());
    stss[8..12].copy_from_slice(&1u32.to_be_bytes());

    let mut stbl = Vec::new();
    stbl.extend(mp4_box(b"stsd", &stsd));
    stbl.extend(mp4_box(b"stts", &stts));
    stbl.extend(mp4_box(b"stsc", &stsc));
    stbl.extend(mp4_box(b"stsz", &stsz));
    stbl.extend(mp4_box(b"stco", &stco));
    stbl.extend(mp4_box(b"stss", &stss));

    let mut minf = Vec::new();
    minf.extend(mp4_box(b"vmhd", &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]));
    minf.extend(mp4_box(b"stbl", &stbl));

    let mut mdia = Vec::new();
    mdia.extend(mp4_box(b"mdhd", &mdhd));
    mdia.extend(mp4_box(b"hdlr", &hdlr));
    mdia.extend(mp4_box(b"minf", &minf));

    let mut trak = Vec::new();
    trak.extend(mp4_box(b"tkhd", &tkhd));
    trak.extend(mp4_box(b"mdia", &mdia));

    let mut moov = Vec::new();
    moov.extend(mp4_box(b"mvhd", &mvhd));
    moov.extend(mp4_box(b"trak", &trak));

    let mut out = Vec::new();
    out.extend(ftyp);
    out.extend(mdat);
    out.extend(mp4_box(b"moov", &moov));
    out
}

fn mp4_atom(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(body);
    out
}

/// Build a valid QuickTime `.mov` carrying raw video frames with the given
/// 4CC (`b"b64a"`), BT.709 `colr/nclx`, and exact sample table.
fn build_quicktime_raw_mov(
    width: usize,
    height: usize,
    fourcc: [u8; 4],
    depth_field: u16,
    frames: &[Vec<u8>],
) -> Vec<u8> {
    assert!(!frames.is_empty());
    let count = frames.len() as u32;
    let frame_dur = 40u32;
    let total_dur = frame_dur * count;
    let ftyp = mp4_atom(b"ftyp", b"qt  \x00\x00\x02\x00qt  ");
    let mdat_data_start = (ftyp.len() + 8) as u32;
    let mut mdat_body = Vec::new();
    let mut offsets = Vec::with_capacity(frames.len());
    for frame in frames {
        offsets.push(mdat_data_start + mdat_body.len() as u32);
        mdat_body.extend_from_slice(frame);
    }
    let mdat = mp4_atom(b"mdat", &mdat_body);

    let mut mvhd = vec![0u8; 100];
    mvhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mvhd[16..20].copy_from_slice(&total_dur.to_be_bytes());
    mvhd[20..24].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[24..26].copy_from_slice(&0x0100u16.to_be_bytes());
    mvhd[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    mvhd[96..100].copy_from_slice(&2u32.to_be_bytes());

    let mut tkhd = vec![0u8; 84];
    tkhd[3] = 3;
    tkhd[12..16].copy_from_slice(&1u32.to_be_bytes());
    tkhd[20..24].copy_from_slice(&total_dur.to_be_bytes());
    tkhd[40..44].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[56..60].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[72..76].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    tkhd[76..80].copy_from_slice(&((width as u32) << 16).to_be_bytes());
    tkhd[80..84].copy_from_slice(&((height as u32) << 16).to_be_bytes());

    let mut mdhd = vec![0u8; 24];
    mdhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mdhd[16..20].copy_from_slice(&total_dur.to_be_bytes());

    let mut hdlr = vec![0u8; 25];
    hdlr[8..12].copy_from_slice(b"vide");

    let mut entry = vec![0u8; 78];
    entry[6..8].copy_from_slice(&1u16.to_be_bytes());
    entry[24..26].copy_from_slice(&(width as u16).to_be_bytes());
    entry[26..28].copy_from_slice(&(height as u16).to_be_bytes());
    entry[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    entry[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    entry[40..42].copy_from_slice(&1u16.to_be_bytes());
    entry[74..76].copy_from_slice(&depth_field.to_be_bytes());
    entry[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());
    // BT.709 limited-range nclx colr box.
    let mut colr = Vec::with_capacity(11);
    colr.extend_from_slice(b"nclx");
    colr.extend_from_slice(&1u16.to_be_bytes()); // BT.709 primaries
    colr.extend_from_slice(&1u16.to_be_bytes()); // BT.709 transfer
    colr.extend_from_slice(&1u16.to_be_bytes()); // BT.709 matrix
    colr.push(0x00); // video range
    entry.extend(mp4_atom(b"colr", &colr));

    let mut stsd = vec![0u8; 8];
    stsd[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsd.extend(mp4_atom(&fourcc, &entry));

    let mut stts = vec![0u8; 16];
    stts[4..8].copy_from_slice(&1u32.to_be_bytes());
    stts[8..12].copy_from_slice(&count.to_be_bytes());
    stts[12..16].copy_from_slice(&frame_dur.to_be_bytes());

    let mut stsc = vec![0u8; 20];
    stsc[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsc[8..12].copy_from_slice(&1u32.to_be_bytes());
    stsc[12..16].copy_from_slice(&1u32.to_be_bytes());
    stsc[16..20].copy_from_slice(&1u32.to_be_bytes());

    let mut stsz = vec![0u8; 12];
    stsz[8..12].copy_from_slice(&count.to_be_bytes());
    for frame in frames {
        stsz.extend_from_slice(&(frame.len() as u32).to_be_bytes());
    }

    let mut stco = vec![0u8; 8];
    stco[4..8].copy_from_slice(&count.to_be_bytes());
    for off in offsets {
        stco.extend_from_slice(&off.to_be_bytes());
    }

    let mut stss = vec![0u8; 8];
    stss[4..8].copy_from_slice(&count.to_be_bytes());
    for idx in 1..=count {
        stss.extend_from_slice(&idx.to_be_bytes());
    }

    let mut stbl = Vec::new();
    stbl.extend(mp4_atom(b"stsd", &stsd));
    stbl.extend(mp4_atom(b"stts", &stts));
    stbl.extend(mp4_atom(b"stsc", &stsc));
    stbl.extend(mp4_atom(b"stsz", &stsz));
    stbl.extend(mp4_atom(b"stco", &stco));
    stbl.extend(mp4_atom(b"stss", &stss));

    let mut minf = Vec::new();
    minf.extend(mp4_atom(b"vmhd", &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]));
    minf.extend(mp4_atom(b"stbl", &stbl));

    let mut mdia = Vec::new();
    mdia.extend(mp4_atom(b"mdhd", &mdhd));
    mdia.extend(mp4_atom(b"hdlr", &hdlr));
    mdia.extend(mp4_atom(b"minf", &minf));

    let mut trak = Vec::new();
    trak.extend(mp4_atom(b"tkhd", &tkhd));
    trak.extend(mp4_atom(b"mdia", &mdia));

    let mut moov = Vec::new();
    moov.extend(mp4_atom(b"mvhd", &mvhd));
    moov.extend(mp4_atom(b"trak", &trak));

    let mut out = Vec::new();
    out.extend(ftyp);
    out.extend(mdat);
    out.extend(mp4_atom(b"moov", &moov));
    out
}

fn pack_b64a_frame(pixels: &[[u16; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 8);
    for &[r, g, b, a] in pixels {
        out.extend_from_slice(&a.to_be_bytes());
        out.extend_from_slice(&r.to_be_bytes());
        out.extend_from_slice(&g.to_be_bytes());
        out.extend_from_slice(&b.to_be_bytes());
    }
    out
}

fn unpack_b64a_frame(data: &[u8]) -> Vec<[u16; 4]> {
    data.chunks_exact(8)
        .map(|px| {
            let a = u16::from_be_bytes([px[0], px[1]]);
            let r = u16::from_be_bytes([px[2], px[3]]);
            let g = u16::from_be_bytes([px[4], px[5]]);
            let b = u16::from_be_bytes([px[6], px[7]]);
            [r, g, b, a]
        })
        .collect()
}

/// Extract the video sample entry FourCC and the raw video sample byte slices
/// from an ISOBMFF/QuickTime container.
fn inspect_isobmff_video_samples(bytes: &[u8]) -> ([u8; 4], Vec<Vec<u8>>) {
    fn find_box<'a>(data: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
        let mut pos = 0usize;
        while pos + 8 <= data.len() {
            let size = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                as usize;
            if size < 8 || pos + size > data.len() {
                break;
            }
            if &data[pos + 4..pos + 8] == tag {
                return Some(&data[pos + 8..pos + size]);
            }
            pos += size;
        }
        None
    }
    let moov = find_box(bytes, b"moov").expect("moov");
    let trak = find_box(moov, b"trak").expect("trak");
    let mdia = find_box(trak, b"mdia").expect("mdia");
    let minf = find_box(mdia, b"minf").expect("minf");
    let stbl = find_box(minf, b"stbl").expect("stbl");
    let stsd = find_box(stbl, b"stsd").expect("stsd");
    let fourcc = [stsd[12], stsd[13], stsd[14], stsd[15]];
    let stsz = find_box(stbl, b"stsz").expect("stsz");
    let uniform = u32::from_be_bytes([stsz[4], stsz[5], stsz[6], stsz[7]]) as usize;
    let count = u32::from_be_bytes([stsz[8], stsz[9], stsz[10], stsz[11]]) as usize;
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        if uniform != 0 {
            sizes.push(uniform);
        } else {
            let o = 12 + i * 4;
            sizes.push(
                u32::from_be_bytes([stsz[o], stsz[o + 1], stsz[o + 2], stsz[o + 3]]) as usize,
            );
        }
    }
    let mut chunk_offsets = Vec::new();
    if let Some(stco) = find_box(stbl, b"stco") {
        let n = u32::from_be_bytes([stco[4], stco[5], stco[6], stco[7]]) as usize;
        for i in 0..n {
            let o = 8 + i * 4;
            chunk_offsets.push(
                u32::from_be_bytes([stco[o], stco[o + 1], stco[o + 2], stco[o + 3]]) as usize,
            );
        }
    } else if let Some(co64) = find_box(stbl, b"co64") {
        let n = u32::from_be_bytes([co64[4], co64[5], co64[6], co64[7]]) as usize;
        for i in 0..n {
            let o = 8 + i * 8;
            chunk_offsets.push(u64::from_be_bytes([
                co64[o],
                co64[o + 1],
                co64[o + 2],
                co64[o + 3],
                co64[o + 4],
                co64[o + 5],
                co64[o + 6],
                co64[o + 7],
            ]) as usize);
        }
    }
    let mut samples = Vec::with_capacity(count);
    if chunk_offsets.len() == count {
        for (off, sz) in chunk_offsets.into_iter().zip(sizes) {
            samples.push(bytes[off..off + sz].to_vec());
        }
    } else if let Some(&base) = chunk_offsets.first() {
        let mut cursor = base;
        for sz in sizes {
            samples.push(bytes[cursor..cursor + sz].to_vec());
            cursor += sz;
        }
    }
    (fourcc, samples)
}

// ---------------------------------------------------------------------------
// Real PNG fixture helpers
// ---------------------------------------------------------------------------

fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn png_adler32(data: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &byte in data {
        s1 = (s1 + u32::from(byte)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    out.extend_from_slice(&png_crc32(chunk_type, data).to_be_bytes());
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut pos = 0usize;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(65535);
        let is_final = pos + len == raw.len();
        out.push(if is_final { 1 } else { 0 });
        out.extend_from_slice(&(len as u16).to_le_bytes());
        out.extend_from_slice(&(!(len as u16)).to_le_bytes());
        out.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    out.extend_from_slice(&png_adler32(raw).to_be_bytes());
    out
}

fn write_rgb8_png(path: &Path, width: usize, height: usize, pixels: &[[u8; 3]]) {
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2;
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    let mut raw = Vec::with_capacity(height * (1 + width * 3));
    for y in 0..height {
        raw.push(0); // filter None
        for x in 0..width {
            raw.extend_from_slice(&pixels[y * width + x]);
        }
    }
    let idat = zlib_stored(&raw);
    push_png_chunk(&mut out, b"IDAT", &idat);
    push_png_chunk(&mut out, b"IEND", &[]);
    fs::write(path, out).unwrap();
}

fn read_png_ihdr(bytes: &[u8]) -> (u32, u32, u8, u8) {
    assert!(
        bytes.len() >= 33 && &bytes[..8] == b"\x89PNG\r\n\x1a\n",
        "invalid PNG signature"
    );
    assert_eq!(&bytes[12..16], b"IHDR", "first PNG chunk must be IHDR");
    let ihdr = &bytes[16..29];
    let width = u32::from_be_bytes([ihdr[0], ihdr[1], ihdr[2], ihdr[3]]);
    let height = u32::from_be_bytes([ihdr[4], ihdr[5], ihdr[6], ihdr[7]]);
    let bit_depth = ihdr[8];
    let color_type = ihdr[9];
    (width, height, bit_depth, color_type)
}

// ---------------------------------------------------------------------------
// Real picture material
// ---------------------------------------------------------------------------

fn write_ppm(path: &Path, pixels: &[[u8; 3]]) -> (u32, u32) {
    let width = pixels.len() as u32;
    let height = 1;
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    for pixel in pixels {
        bytes.extend_from_slice(pixel);
    }
    fs::write(path, bytes).unwrap();
    (width, height)
}

fn read_ppm(path: &Path) -> (u32, u32, Vec<[u8; 3]>) {
    let bytes = fs::read(path).unwrap();
    let mut at = 0;
    let token = |bytes: &[u8], at: &mut usize| -> String {
        while *at < bytes.len() && bytes[*at].is_ascii_whitespace() {
            *at += 1;
        }
        let start = *at;
        while *at < bytes.len() && !bytes[*at].is_ascii_whitespace() {
            *at += 1;
        }
        String::from_utf8(bytes[start..*at].to_vec()).unwrap()
    };
    assert_eq!(token(&bytes, &mut at), "P6");
    let width: u32 = token(&bytes, &mut at).parse().unwrap();
    let height: u32 = token(&bytes, &mut at).parse().unwrap();
    assert_eq!(token(&bytes, &mut at), "255");
    at += 1;
    let body = &bytes[at..];
    let count = (width * height) as usize;
    assert_eq!(body.len(), count * 3, "the picture body is short");
    let pixels = body.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
    (width, height, pixels)
}

/// The rows of a real picture, written as one PPM row each so the pencil has
/// more than one row to read.
fn write_ppm_rows(path: &Path, rows: &[Vec<[u8; 3]>]) -> (u32, u32) {
    let width = rows[0].len() as u32;
    let height = rows.len() as u32;
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    for row in rows {
        for pixel in row {
            bytes.extend_from_slice(pixel);
        }
    }
    fs::write(path, bytes).unwrap();
    (width, height)
}

// ---------------------------------------------------------------------------
// The checks
// ---------------------------------------------------------------------------

fn expected_cpu_simd_backend() -> (&'static str, &'static str) {
    let isa = disc_os_ffi::simd_kernels::detected_cpu_isa();
    if isa.contains(&"avx512f") {
        ("cpu_avx512f", "cpu_vector")
    } else if isa.contains(&"avx2") {
        ("cpu_avx2", "cpu_vector")
    } else if isa.contains(&"sse4.2") {
        ("cpu_sse42", "cpu_vector")
    } else if isa.contains(&"neon") {
        ("cpu_neon", "cpu_vector")
    } else {
        ("cpu_scalar", "cpu")
    }
}

fn assert_cpu_execution(measured: &Value) {
    let execution = &measured["execution"];
    let isa = disc_os_ffi::simd_kernels::detected_cpu_isa();
    assert_eq!(execution["cpu_isa"], json!(isa));
    assert_eq!(execution["requested"], "auto");
    assert_eq!(measured["accelerator"], "auto");
    let (backend, class) = expected_cpu_simd_backend();
    let selected = execution["selected"].as_str().unwrap_or("");
    if selected != "gpu" && selected != "npu" {
        assert_eq!(selected, backend);
        assert_eq!(execution["device_class"], class);
        assert_eq!(execution["transfer_bytes"], 0);
    }
}

/// A real still picture sketched over the command line: the picture that comes
/// out carries the strokes the published geometry lays down, and the receipt
/// names the pencil that laid them.
#[test]
fn a_real_still_is_sketched_and_the_bytes_match_the_published_geometry() {
    let home = ScratchDir::new("still");
    let source = home.join("picture.ppm");
    let rows = vec![
        vec![[0u8, 0, 0]; 12],
        vec![[64, 64, 64]; 12],
        vec![[128, 128, 128]; 12],
        vec![[192, 192, 192]; 12],
        vec![[255, 255, 255]; 12],
    ];
    let (width, height) = write_ppm_rows(&source, &rows);
    let output = home.join("sketch.ppm");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "style": "graphite",
            "line_strength": 1.0,
            "hatch_density": 1.0,
            "hatch_angle": 30.0,
            "detail": 1.0,
            "paper_texture": 1.0,
            "color_retention": 0.5,
            "blend": 1.0,
            "seed": 11,
        }),
    );

    assert_eq!(result["format"], json!("ppm"));
    assert_eq!(result["width"], json!(width));
    assert_eq!(result["height"], json!(height));
    assert_eq!(result["frames"], json!(1));
    assert_eq!(result["alpha"], json!(false));

    let measured = &result["pencil_sketch"];
    assert_eq!(measured["style"], json!("graphite"));
    assert_eq!(measured["line_strength"], json!(1.0));
    assert_eq!(measured["hatch_density"], json!(1.0));
    assert_eq!(measured["hatch_angle"], json!(30.0));
    assert_eq!(measured["detail"], json!(1.0));
    assert_eq!(measured["paper_texture"], json!(1.0));
    assert_eq!(measured["color_retention"], json!(0.5));
    assert_eq!(measured["blend"], json!(1.0));
    assert_eq!(measured["seed"], json!(11));
    assert_eq!(measured["pixels"], json!(width as u64 * height as u64));
    assert!(
        measured["ink_pixels"].as_u64().expect("the inked pixels") > 0,
        "the pencil laid no graphite on the picture"
    );
    let coverage = measured["coverage"].as_f64().expect("the coverage");
    assert!(
        coverage > 0.0 && coverage <= 1.0,
        "coverage out of range: {coverage}"
    );
    assert!(measured["workers"].as_u64().expect("the workers") >= 1);
    assert_cpu_execution(measured);
    assert_eq!(measured["execution"]["precision"], json!("rgba8_f64"));

    let (out_width, out_height, written) = read_ppm(&output);
    assert_eq!((out_width, out_height), (width, height));

    let expected = reference_sketch_8(&rows, "graphite", 1.0, 1.0, 30.0, 1.0, 1.0, 0.5, 1.0, 11);
    assert_eq!(
        written, expected,
        "the sketched picture does not match the published pencil geometry"
    );

    // The black row of the source draws darker than the white row of the
    // source: darkness is what the pencil fills with strokes.
    let mean = |pixels: &[[u8; 3]]| -> f64 {
        pixels
            .iter()
            .map(|p| (f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / 3.0)
            .sum::<f64>()
            / pixels.len() as f64
    };
    assert!(
        mean(&written[0..12]) < mean(&written[48..60]),
        "the black row did not draw darker than the white row"
    );
}

/// A white picture with every control turned to zero stays clean paper: no
/// outline, no hatching, no grain, no tint, exactly the style paper colour.
#[test]
fn a_white_paper_with_every_control_at_zero_stays_clean() {
    let home = ScratchDir::new("clean");
    let source = home.join("white.ppm");
    let rows = vec![vec![[255u8, 255, 255]; 32]; 32];
    write_ppm_rows(&source, &rows);
    let output = home.join("sketch.ppm");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "style": "graphite",
            "line_strength": 0.0,
            "hatch_density": 0.0,
            "paper_texture": 0.0,
            "color_retention": 0.0,
            "seed": 4,
        }),
    );
    let measured = &result["pencil_sketch"];
    assert_eq!(measured["pixels"], json!(32u64 * 32));
    assert_eq!(
        measured["ink_pixels"],
        json!(0),
        "the pencil laid graphite on clean white paper"
    );

    let (_, _, written) = read_ppm(&output);
    assert!(
        written.iter().all(|px| *px == [244, 241, 232]),
        "the white paper did not stay the clean graphite paper colour"
    );
}

/// The three pencil styles each lay their own drawing down, and the picture
/// carries the trace of the style: the coloured pencil keeps the hue of the
/// source and the charcoal presses darker than the graphite.
#[test]
fn the_styles_draw_the_picture_differently() {
    let home = ScratchDir::new("styles");
    let source = home.join("colour.ppm");
    let rows = vec![vec![[200u8, 60, 60]; 48]; 48];
    write_ppm_rows(&source, &rows);

    let mut pictures = Vec::new();
    for style in ["graphite", "colored_pencil", "charcoal"] {
        let output = home.join(format!("{style}.ppm"));
        let result = cli_ok(
            &home,
            &json!({
                "source": source,
                "output": output,
                "style": style,
                "seed": 2,
            }),
        );
        assert_eq!(
            result["pencil_sketch"]["style"],
            json!(style),
            "the receipt does not name the style that drew"
        );
        let (_, _, written) = read_ppm(&output);
        pictures.push(written);
    }
    assert_ne!(
        pictures[0], pictures[1],
        "the coloured pencil drew like graphite"
    );
    assert_ne!(pictures[0], pictures[2], "the charcoal drew like graphite");
    assert_ne!(
        pictures[1], pictures[2],
        "the charcoal drew like the coloured pencil"
    );

    let warmth = |pixels: &[[u8; 3]]| -> f64 {
        pixels
            .iter()
            .map(|p| f64::from(p[0]) - f64::from(p[2]))
            .sum::<f64>()
            / pixels.len() as f64
    };
    let mean = |pixels: &[[u8; 3]]| -> f64 {
        pixels
            .iter()
            .map(|p| (f64::from(p[0]) + f64::from(p[1]) + f64::from(p[2])) / 3.0)
            .sum::<f64>()
            / pixels.len() as f64
    };
    assert!(
        warmth(&pictures[1]) > warmth(&pictures[0]),
        "the coloured pencil did not keep the hue of the picture"
    );
    assert!(
        mean(&pictures[2]) < mean(&pictures[0]),
        "the charcoal did not press darker than the graphite"
    );
}

/// The seed draws a different but stable sketch: the same seed always draws
/// the same picture over the same source, and a different seed draws a
/// different, still deterministic, variation of it.
#[test]
fn the_seed_draws_a_different_but_stable_sketch() {
    let home = ScratchDir::new("seed");
    let source = home.join("picture.ppm");
    let rows = vec![vec![[110u8, 130, 90]; 32]; 32];
    write_ppm_rows(&source, &rows);

    let run = |tag: &str, seed: u64| -> (Value, Vec<[u8; 3]>) {
        let output = home.join(format!("sketch-{tag}.ppm"));
        let result = cli_ok(
            &home,
            &json!({
                "source": source,
                "output": output,
                "style": "graphite",
                "seed": seed,
            }),
        );
        assert_eq!(result["pencil_sketch"]["seed"], json!(seed));
        let (_, _, written) = read_ppm(&output);
        (result, written)
    };

    let (first, first_picture) = run("first", 0);
    let (again, again_picture) = run("again", 0);
    let (_turned, turned_picture) = run("turned", 7);

    assert_eq!(
        first_picture, again_picture,
        "the same seed drew a different grain the second time"
    );
    assert_eq!(
        first["pencil_sketch"]["ink_pixels"], again["pencil_sketch"]["ink_pixels"],
        "the same seed measured a different amount of graphite"
    );
    assert_ne!(
        first_picture, turned_picture,
        "the seed changed nothing in the drawing"
    );
}

/// The served surface publishes the pencil, publishes every one of its
/// controls with their ranges, and sketches the same picture the command line
/// sketches, byte for byte.
#[test]
fn the_served_surface_sketches_the_same_picture() {
    let home = ScratchDir::new("served");
    let source = home.join("picture.ppm");
    let rows = vec![vec![[90u8, 90, 90]; 12], vec![[210, 210, 210]; 12]];
    write_ppm_rows(&source, &rows);

    let cli_output = home.join("cli.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_output,
            "style": "graphite",
            "seed": 3,
        }),
    );

    let server = ServeHarness::start(&home);
    assert!(
        server
            .tool_names()
            .iter()
            .any(|name| name == "pencil_sketch"),
        "the catalog does not carry the pencil"
    );
    let tool = server.tool("pencil_sketch");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "style",
        "line_strength",
        "hatch_density",
        "hatch_angle",
        "detail",
        "paper_texture",
        "color_retention",
        "blend",
        "seed",
        "workers",
        "accelerator",
        "bitrate_kbps",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the catalog does not publish the {field} control"
        );
    }
    assert_eq!(
        properties["style"]["enum"],
        json!(["graphite", "colored_pencil", "charcoal"]),
        "the published style enum does not match the pencil"
    );
    assert_eq!(
        properties["accelerator"]["enum"],
        json!(["auto", "gpu", "npu", "simd", "cpu"]),
        "the published accelerator enum does not match the pencil"
    );
    for uncapped in [
        "line_strength",
        "hatch_density",
        "detail",
        "paper_texture",
        "color_retention",
        "blend",
        "seed",
        "workers",
    ] {
        assert_eq!(
            properties[uncapped]["minimum"],
            json!(0),
            "{uncapped} must declare non-negative minimum 0"
        );
        assert!(
            properties[uncapped].get("maximum").is_none(),
            "{uncapped} must not carry an artificial maximum: {}",
            properties[uncapped]
        );
    }
    assert_eq!(properties["hatch_angle"]["minimum"], json!(0));
    assert_eq!(properties["hatch_angle"]["maximum"], json!(180));
    assert_eq!(properties["bitrate_kbps"]["maximum"], json!(u32::MAX));

    let served_output = home.join("served.ppm");
    let result = server.call_ok(json!({
        "source": source,
        "output": served_output,
        "style": "graphite",
        "seed": 3,
    }));
    assert_eq!(result["pencil_sketch"]["style"], json!("graphite"));
    assert_eq!(result["pencil_sketch"]["seed"], json!(3));
    assert_cpu_execution(&result["pencil_sketch"]);

    assert_eq!(
        fs::read(&cli_output).expect("the command line picture"),
        fs::read(&served_output).expect("the served picture"),
        "the two surfaces sketched the picture differently"
    );
}

#[test]
fn upper_detail_values_reveal_fine_contours_over_cli_and_rpc() {
    let home = ScratchDir::new("detail");
    let source = home.join("lines.ppm");
    // An odd number of pixels exercises the scalar remainder of each vector width.
    let mut row = vec![[120; 3]; 17];
    row[8] = [72, 81, 90];
    let rows = vec![row; 5];
    write_ppm_rows(&source, &rows);
    let server = ServeHarness::start(&home);
    let mut previous = None;
    for detail in [2.0, 2.5, 3.0, 3.5, 4.0] {
        let output = home.join(format!("detail-{detail}.ppm"));
        let request = json!({
            "source": source, "output": output, "detail": detail,
            "hatch_density": 0, "paper_texture": 0, "color_retention": 0,
        });
        let result = if detail == 2.0 {
            cli_ok(&home, &request)
        } else {
            server.call_ok(request)
        };
        assert_eq!(result["pencil_sketch"]["detail"], detail);
        assert_cpu_execution(&result["pencil_sketch"]);
        let pixels = read_ppm(&output).2;
        let expected =
            reference_sketch_8(&rows, "graphite", 1.0, 0.0, 45.0, detail, 0.0, 0.0, 1.0, 0);
        assert_eq!(pixels, expected, "detail {detail}");
        if let Some(last) = previous {
            assert_ne!(pixels, last, "detail {detail} had no effect");
        }
        previous = Some(pixels);
    }
}

/// A pencil that cannot be run refuses the request and says why, over the
/// command line and over the served surface.
#[test]
fn the_sketch_refuses_a_request_it_cannot_run() {
    let home = ScratchDir::new("refused");
    let source = home.join("picture.ppm");
    write_ppm(&source, &[[128u8, 128, 128]; 8]);
    let output = home.join("sketch.ppm");

    let unknown = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "line_strength_typo": 1.0,
        }),
    );
    assert!(
        unknown.contains("line_strength_typo"),
        "the refusal did not name the field: {unknown}"
    );

    let range = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "line_strength": -1.0,
        }),
    );
    assert!(
        range.contains("line_strength"),
        "the refusal did not name the field: {range}"
    );

    // Positive control values above the old artificial cap of 4.0 succeed over CLI.
    let uncapped_output = home.join("uncapped.ppm");
    let uncapped = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": uncapped_output,
            "line_strength": 9.0,
            "hatch_density": 6.0,
            "detail": 6.0,
            "paper_texture": 5.0,
            "color_retention": 6.0,
            "blend": 6.0,
        }),
    );
    assert_eq!(uncapped["pencil_sketch"]["line_strength"], json!(9.0));
    assert!(uncapped_output.is_file());

    let angle = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "hatch_angle": 200.0,
        }),
    );
    assert!(
        angle.contains("hatch_angle"),
        "the refusal did not name the field: {angle}"
    );

    let style = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "style": "crayon",
        }),
    );
    assert!(
        style.contains("crayon"),
        "the refusal did not name the style: {style}"
    );

    let extension = cli_err(
        &home,
        &json!({
            "source": source,
            "output": home.join("sketch.tiff"),
        }),
    );
    assert!(
        extension.contains("tiff") || extension.contains("extension"),
        "the refusal did not name the output: {extension}"
    );

    let missing = cli_err(
        &home,
        &json!({
            "output": output,
        }),
    );
    assert!(
        missing.contains("source"),
        "the refusal did not name the missing input: {missing}"
    );

    let server = ServeHarness::start(&home);
    let refused = server.call_err(json!({
        "source": source,
        "output": output,
        "line_strength_typo": 1.0,
    }));
    assert!(
        refused.contains("line_strength_typo"),
        "the served refusal did not name the field: {refused}"
    );

    let bad_style = server.call_err(json!({
        "source": source,
        "output": output,
        "style": "crayon",
    }));
    assert!(
        bad_style.contains("crayon"),
        "the served refusal did not name the style: {bad_style}"
    );
}

#[test]
fn a_missing_source_does_not_poison_the_served_session() {
    let home = ScratchDir::new("recovery");
    let source = home.join("picture.ppm");
    let output = home.join("sketch.ppm");
    let request = json!({"source": source, "output": output});
    let server = ServeHarness::start(&home);
    server.call_err(request.clone());
    assert!(!output.exists());

    write_ppm_rows(&source, &vec![vec![[90, 120, 150]; 16]; 16]);
    let other = home.join("screen.ppm");
    let response = server.call_tool("halftone_print", json!({"source": source, "output": other}));
    assert_eq!(response["isError"], false, "{response}");
    assert_eq!(read_ppm(&other).2.len(), 256);
    let result = server.call_ok(request);
    assert_eq!(result["pencil_sketch"]["pixels"], 256);
    assert_eq!(read_ppm(&output).2.len(), 256);
}

#[test]
fn variable_frame_times_and_audio_packets_survive_the_sketch() {
    use disc_library::media_pipeline::{
        aac::AacEncoder,
        mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer},
        types::MediaTags,
    };

    let home = ScratchDir::new("timing");
    let picture = home.join("picture.mp4");
    fs::write(
        &picture,
        build_encoded_picture(32, 16, |x, y| [(x * 7) as u8, (y * 13) as u8, 90]),
    )
    .unwrap();
    let tracks = mp4::read_tracks(&picture).unwrap();
    let avc = tracks.iter().find(|t| t.is_video()).unwrap();
    let sample = mp4::read_sample(&mut fs::File::open(&picture).unwrap(), avc, 0).unwrap();
    // Both tracks cover 128 ms. A fixed average rate would move both cuts.
    let durations = [1800, 4320, 5400];
    let encoder = AacEncoder::new(48_000, 1, 128);
    let pcm: Vec<i16> = (0..6144)
        .map(|i| ((i as f32 * std::f32::consts::TAU / 100.0).sin() * 12000.0) as i16)
        .collect();
    let packets = encoder.encode_pcm(&pcm, 0);
    assert_eq!(packets.len(), 6);
    for (depth, extension) in [(8, "mov"), (8, "mp4"), (16, "mov")] {
        let source = home.join(format!("source-{depth}-{extension}.mov"));
        let mut writer =
            Mp4Writer::create(&source, 32, 16, 23, &MediaTags::default(), &[]).unwrap();
        writer.set_brand(Mp4Brand::QuickTime);
        writer.set_picture_rate(90_000, durations[0]).unwrap();
        let frame = if depth == 16 {
            writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
            writer.set_video_sample_depth(0x0040);
            pack_b64a_frame(&vec![[16000, 32000, 48000, 65535]; 32 * 16])
        } else {
            writer.set_video_config(avc.avcc_record.clone());
            sample.clone()
        };
        let sound = writer.add_audio(AudioTrackSpec::aac(
            "",
            *b"eng",
            48_000,
            1,
            encoder.audio_specific_config(),
        ));
        for _ in durations {
            writer.write_video_sample(&frame, true).unwrap();
        }
        writer.set_video_durations(&durations).unwrap();
        for packet in &packets {
            writer
                .write_audio_sample_with_duration(sound, &packet.data, 1024)
                .unwrap();
        }
        writer.finish().unwrap();

        let output = home.join(format!("sketched-{depth}.{extension}"));
        let result = cli_ok(&home, &json!({"source": source, "output": output}));
        assert_eq!(result["audio_preserved"], true);
        let tracks = mp4::read_tracks(&output).unwrap();
        let video = tracks.iter().find(|t| t.is_video()).unwrap();
        assert_eq!((video.width, video.height), (32, 16));
        assert_eq!(video.timescale, 90_000);
        assert_eq!(video.sample_durations, durations);
        let audio = tracks.iter().find(|t| t.handler == *b"soun").unwrap();
        assert_eq!(audio.timescale, 48_000);
        assert_eq!(audio.sample_durations, [1024; 6]);
        let mut file = fs::File::open(&output).unwrap();
        for (i, packet) in packets.iter().enumerate() {
            assert_eq!(mp4::read_sample(&mut file, audio, i).unwrap(), packet.data);
        }
    }
}

/// A real encoded clip sketched over the command line: every frame of the
/// clip carries the sketch, and the receipt counts the pixels the sketch
/// covered.
#[test]
fn a_real_clip_is_sketched_frame_by_frame() {
    let home = ScratchDir::new("clip");
    let source = home.join("clip.mp4");
    let encoded = build_encoded_picture(
        64,
        48,
        |x, _| {
            if x < 2 {
                [0, 0, 0]
            } else {
                [255, 255, 255]
            }
        },
    );
    fs::write(&source, &encoded).unwrap();
    let output = home.join("sketch.mov");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "style": "graphite",
            "seed": 6,
        }),
    );

    assert_eq!(result["format"], json!("video"));
    assert_eq!(result["container"], json!("mov"));
    assert_eq!(result["width"], json!(64));
    assert_eq!(result["height"], json!(48));
    assert_eq!(result["frames"], json!(1));
    assert!(
        result["codec"].is_string(),
        "the clip receipt names no codec"
    );

    let measured = &result["pencil_sketch"];
    assert_eq!(measured["pixels"], json!(64u64 * 48));
    assert!(
        measured["ink_pixels"].as_u64().expect("the inked pixels") > 0,
        "the pencil laid no graphite on the clip"
    );
    assert_eq!(measured["style"], json!("graphite"));
    assert_eq!(measured["seed"], json!(6));
    assert!(output.is_file(), "the sketched clip was not written");
}

/// A real raw 16-bit clip sketched frame by frame: the sketch stands still
/// across the frames of a clip that does not move, the sixteen bit samples
/// stay at sixteen bit precision, the alpha survives verbatim, and a
/// different seed draws a different, still stable, variation.
#[test]
fn the_sketch_stands_still_across_a_clip_and_the_seed_changes_it() {
    let home = ScratchDir::new("temporal");
    let width = 32usize;
    let height = 16usize;
    let alpha16: u16 = 40123;
    assert_ne!(alpha16 % 257, 0);

    let mut frame_pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let level: u16 = match y % 4 {
                0 => 0,
                1 => 16000,
                2 => 36000,
                _ => 65535,
            };
            let tweak = ((x as u16) * 173).min(65535 - level);
            frame_pixels.push([level + tweak, level, level, alpha16]);
        }
    }
    let raw_frame = pack_b64a_frame(&frame_pixels);
    let source = home.join("source-16bit.mov");
    fs::write(
        &source,
        build_quicktime_raw_mov(
            width,
            height,
            *b"b64a",
            0x0040,
            &[raw_frame.clone(), raw_frame.clone()],
        ),
    )
    .unwrap();

    let sketch = |tag: &str, seed: u64, detail: f64| -> (Value, Vec<Vec<[u16; 4]>>) {
        let output = home.join(format!("sketch-{tag}.mov"));
        let result = cli_ok(
            &home,
            &json!({
                "source": source,
                "output": output,
                "style": "graphite",
                "seed": seed,
                "detail": detail,
            }),
        );
        assert_eq!(result["format"], json!("video"));
        assert_eq!(result["container"], json!("mov"));
        assert_eq!(result["codec"], json!("b64a"));
        assert_eq!(result["bit_depth"], json!(16));
        assert_eq!(result["alpha"], json!(true));
        assert_eq!(result["frames"], json!(2));
        let measured = &result["pencil_sketch"];
        assert_eq!(measured["pixels"], json!((width * height * 2) as u64));
        assert_cpu_execution(measured);
        assert_eq!(measured["execution"]["precision"], json!("rgba16_f64"));
        assert!(measured["ink_pixels"].as_u64().expect("the inked pixels") > 0);

        let (fourcc, samples) = inspect_isobmff_video_samples(&fs::read(&output).unwrap());
        assert_eq!(
            &fourcc, b"b64a",
            "the sketched clip must carry b64a samples"
        );
        assert_eq!(samples.len(), 2);
        let frames: Vec<Vec<[u16; 4]>> = samples.iter().map(|s| unpack_b64a_frame(s)).collect();
        (result, frames)
    };

    let (first_result, frames) = sketch("first", 5, 1.0);
    assert_eq!(first_result["pencil_sketch"]["seed"], json!(5));

    // The clip does not move, so the sketch must not move either: the grain
    // carries no frame term, and both frames of the output are the same
    // drawing.
    assert_eq!(
        frames[0], frames[1],
        "the sketch shimmered across the frames of a still clip"
    );

    // Every sample of the sketch matches the published pencil geometry at
    // sixteen bit precision, and the alpha of the source survives verbatim.
    let expected = reference_sketch_16(
        &frame_pixels,
        width,
        height,
        "graphite",
        1.0,
        1.0,
        45.0,
        1.0,
        1.0,
        0.5,
        1.0,
        5,
    );
    for (frame_idx, decoded) in frames.iter().enumerate() {
        assert_eq!(decoded.len(), width * height);
        for (index, (actual, want)) in decoded.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                actual, want,
                "16-bit sketch mismatch frame={frame_idx} pixel={index}"
            );
            assert_eq!(
                actual[3], alpha16,
                "the 16-bit alpha was not preserved verbatim"
            );
        }
    }

    // A different seed draws a different, still stable, variation.
    let (_, turned) = sketch("turned", 9, 1.0);
    assert_eq!(
        turned[0], turned[1],
        "the turned sketch shimmered across frames"
    );
    assert_ne!(
        turned[0], frames[0],
        "the seed changed nothing in the drawing"
    );

    let (_, fine) = sketch("fine", 5, 3.5);
    let expected = reference_sketch_16(
        &frame_pixels,
        width,
        height,
        "graphite",
        1.0,
        1.0,
        45.0,
        3.5,
        1.0,
        0.5,
        1.0,
        5,
    );
    assert_eq!(fine[0], expected);
    assert_eq!(fine[1], expected);
}

/// An explicit worker count is honoured without clamping: a request above the
/// old sixty four worker ceiling runs on the workers it names, a request of
/// one runs on one, and a request of zero lets the resource policy choose.
#[test]
fn explicit_worker_counts_are_honoured_without_clamping() {
    let home = ScratchDir::new("workers");
    let source = home.join("picture.ppm");
    let rows = vec![vec![[128u8, 128, 128]; 16]; 128];
    write_ppm_rows(&source, &rows);

    let run = |tag: &str, workers: Value| -> Value {
        let output = home.join(format!("sketch-{tag}.ppm"));
        let result = cli_ok(
            &home,
            &json!({
                "source": source,
                "output": output,
                "workers": workers,
                "seed": 1,
            }),
        );
        assert_eq!(result["pencil_sketch"]["pixels"], json!(16u64 * 128));
        result
    };

    let single = run("single", json!(1));
    assert_eq!(single["pencil_sketch"]["workers"], json!(1));
    assert_eq!(single["pencil_sketch"]["execution"]["workers"], json!(1));

    let sixty_five = run("sixty-five", json!(65));
    assert_eq!(
        sixty_five["pencil_sketch"]["workers"],
        json!(65),
        "the worker count of 65 was clamped"
    );
    assert_eq!(
        sixty_five["pencil_sketch"]["execution"]["workers"],
        json!(65)
    );

    let ninety_six = run("ninety-six", json!(96));
    assert_eq!(
        ninety_six["pencil_sketch"]["workers"],
        json!(96),
        "the worker count of 96 was clamped"
    );
    assert_eq!(
        ninety_six["pencil_sketch"]["execution"]["workers"],
        json!(96)
    );

    let automatic = run("automatic", json!(0));
    assert!(
        automatic["pencil_sketch"]["workers"]
            .as_u64()
            .expect("the workers")
            >= 1,
        "the automatic worker count is zero"
    );
}

/// A real PNG still sketched to a real PNG: the non-PPM picture path reads
/// the PNG, the pencil draws it at sixteen bit sample precision, and the
/// PNG that comes out is a real PNG of the same geometry.
#[test]
fn a_png_still_is_sketched_to_png() {
    let home = ScratchDir::new("png");
    let source = home.join("picture.png");
    let pixels: Vec<[u8; 3]> = (0..24usize * 24)
        .map(|index| {
            let level = ((index * 7) % 256) as u8;
            [level, level, level]
        })
        .collect();
    write_rgb8_png(&source, 24, 24, &pixels);
    let output = home.join("sketch.png");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "style": "charcoal",
            "seed": 8,
        }),
    );

    assert_eq!(result["format"], json!("png"));
    assert_eq!(result["width"], json!(24));
    assert_eq!(result["height"], json!(24));
    assert_eq!(result["frames"], json!(1));
    assert_eq!(result["bit_depth"], json!(8));
    assert_eq!(result["alpha"], json!(true));

    let measured = &result["pencil_sketch"];
    assert_eq!(measured["style"], json!("charcoal"));
    assert_eq!(measured["seed"], json!(8));
    assert_eq!(measured["pixels"], json!(576u64));
    assert_eq!(measured["execution"]["precision"], json!("rgba16_f64"));

    let written = fs::read(&output).expect("the sketched PNG");
    let (width, height, bit_depth, color_type) = read_png_ihdr(&written);
    // The published PNG writer emits RGBA, so the sketched picture carries
    // color type 6 just as the receipt's alpha claim says.
    assert_eq!((width, height, bit_depth, color_type), (24, 24, 8, 6));
}

/// Accelerator dispatch modes (`auto`, `simd`, `cpu`, `gpu`, `npu`) produce
/// deterministic matching outputs over CLI and served MCP RPC, publish
/// truthful measured execution receipts and fallback details, and refuse
/// unknown accelerators without poisoning the served session.
#[test]
fn accelerator_dispatch_modes_and_fallbacks_work_over_cli_and_rpc() {
    let home = ScratchDir::new("accel");
    let source = home.join("gradient.ppm");
    let rows: Vec<Vec<[u8; 3]>> = (0..16)
        .map(|y| {
            (0..32)
                .map(|x| {
                    [
                        ((x * 8) % 256) as u8,
                        ((y * 16) % 256) as u8,
                        (((x + y) * 5) % 256) as u8,
                    ]
                })
                .collect()
        })
        .collect();
    write_ppm_rows(&source, &rows);

    let req = |output: &Path, accel: &str| {
        json!({
            "source": source,
            "output": output,
            "style": "graphite",
            "detail": 2.0,
            "workers": 4,
            "seed": 17,
            "accelerator": accel,
        })
    };

    let out_cpu = home.join("cpu.ppm");
    let out_simd = home.join("simd.ppm");
    let out_auto = home.join("auto.ppm");
    let out_gpu = home.join("gpu.ppm");
    let out_npu = home.join("npu.ppm");

    let res_cpu = cli_ok(&home, &req(&out_cpu, "cpu"));
    let res_simd = cli_ok(&home, &req(&out_simd, "simd"));
    let res_auto = cli_ok(&home, &req(&out_auto, "auto"));
    let res_gpu = cli_ok(&home, &req(&out_gpu, "gpu"));
    let res_npu = cli_ok(&home, &req(&out_npu, "npu"));

    let (expected_simd, expected_simd_class) = expected_cpu_simd_backend();
    let bytes_cpu = fs::read(&out_cpu).unwrap();
    let bytes_simd = fs::read(&out_simd).unwrap();
    let bytes_auto = fs::read(&out_auto).unwrap();
    let bytes_gpu = fs::read(&out_gpu).unwrap();
    let bytes_npu = fs::read(&out_npu).unwrap();

    assert_eq!(bytes_cpu, bytes_simd);
    assert_eq!(res_cpu["pencil_sketch"]["accelerator"], json!("cpu"));
    assert_eq!(
        res_cpu["pencil_sketch"]["execution"]["requested"],
        json!("cpu")
    );
    assert_eq!(
        res_cpu["pencil_sketch"]["execution"]["selected"],
        json!("cpu_scalar")
    );
    assert_eq!(
        res_cpu["pencil_sketch"]["execution"]["device_class"],
        json!("cpu")
    );
    assert!(res_cpu["pencil_sketch"]["execution"]["fallback"].is_null());

    assert_eq!(res_simd["pencil_sketch"]["accelerator"], json!("simd"));
    assert_eq!(
        res_simd["pencil_sketch"]["execution"]["requested"],
        json!("simd")
    );
    assert_eq!(
        res_simd["pencil_sketch"]["execution"]["selected"],
        json!(expected_simd)
    );
    assert_eq!(
        res_simd["pencil_sketch"]["execution"]["device_class"],
        json!(expected_simd_class)
    );
    assert!(res_simd["pencil_sketch"]["execution"]["fallback"].is_null());

    assert_eq!(res_auto["pencil_sketch"]["accelerator"], json!("auto"));
    assert_eq!(
        res_auto["pencil_sketch"]["execution"]["requested"],
        json!("auto")
    );
    if res_auto["pencil_sketch"]["execution"]["selected"] != json!("gpu")
        && res_auto["pencil_sketch"]["execution"]["selected"] != json!("npu")
    {
        assert_eq!(bytes_cpu, bytes_auto);
        assert_eq!(
            res_auto["pencil_sketch"]["execution"]["selected"],
            json!(expected_simd)
        );
    }

    for (accel, res, bytes) in [("gpu", &res_gpu, &bytes_gpu), ("npu", &res_npu, &bytes_npu)] {
        assert_eq!(res["pencil_sketch"]["accelerator"], json!(accel));
        assert_eq!(res["pencil_sketch"]["execution"]["requested"], json!(accel));
        if res["pencil_sketch"]["execution"]["selected"] != json!(accel) {
            assert_eq!(&bytes_cpu, bytes);
            assert_eq!(
                res["pencil_sketch"]["execution"]["selected"],
                json!(expected_simd)
            );
            assert_eq!(
                res["pencil_sketch"]["execution"]["fallback"]["from"],
                json!(accel)
            );
            assert!(
                res["pencil_sketch"]["execution"]["fallback"]["reason"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty()),
                "explicit {accel} fallback must explain why CPU ran: {}",
                res["pencil_sketch"]["execution"]
            );
        }
    }

    let bad_cli_out = home.join("bad-cli-accel.ppm");
    let cli_bad = cli_err(&home, &req(&bad_cli_out, "quantum"));
    assert!(cli_bad.contains("quantum"), "{cli_bad}");
    assert!(
        !bad_cli_out.exists(),
        "invalid CLI accelerator must not write an output file"
    );

    // Verify served MCP RPC publishes the accelerator enum, honors modes, and
    // keeps invalid-accelerator refusals scoped to the failed call.
    let server = ServeHarness::start(&home);
    let tool = server.tool("pencil_sketch");
    assert_eq!(
        tool["inputSchema"]["properties"]["accelerator"]["enum"],
        json!(["auto", "gpu", "npu", "simd", "cpu"])
    );

    let bad_out = home.join("bad-accel.ppm");
    let err = server.call_err(req(&bad_out, "quantum"));
    assert!(err.contains("quantum"), "{err}");
    assert!(
        !bad_out.exists(),
        "invalid accelerator must not write an output file"
    );

    let out_rpc_simd = home.join("rpc-simd.ppm");
    let res_rpc_simd = server.call_ok(req(&out_rpc_simd, "simd"));
    assert_eq!(bytes_cpu, fs::read(&out_rpc_simd).unwrap());
    assert_eq!(res_rpc_simd["pencil_sketch"]["accelerator"], json!("simd"));
    assert_eq!(
        res_rpc_simd["pencil_sketch"]["execution"]["requested"],
        json!("simd")
    );
    assert_eq!(
        res_rpc_simd["pencil_sketch"]["execution"]["selected"],
        json!(expected_simd)
    );

    let out_rpc_gpu = home.join("rpc-gpu.ppm");
    let res_rpc_gpu = server.call_ok(req(&out_rpc_gpu, "gpu"));
    assert_eq!(res_rpc_gpu["pencil_sketch"]["accelerator"], json!("gpu"));
    assert_eq!(
        res_rpc_gpu["pencil_sketch"]["execution"]["requested"],
        json!("gpu")
    );
    if res_rpc_gpu["pencil_sketch"]["execution"]["selected"] != json!("gpu") {
        assert_eq!(bytes_cpu, fs::read(&out_rpc_gpu).unwrap());
        assert_eq!(
            res_rpc_gpu["pencil_sketch"]["execution"]["fallback"]["from"],
            json!("gpu")
        );
    }
}
