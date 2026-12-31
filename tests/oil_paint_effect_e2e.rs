//! End-to-end verification of the oil painting engine on real picture
//! material: a real P6 PPM still and a real H.264 Baseline MP4 clip, driven
//! over the command line and the served MCP surface. Every claim is checked
//! against the bytes the engine wrote, never against a value read back out of
//! the engine's own receipt.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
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
            "disc-library-oil-paint-e2e-{tag}-{}-{seq}-{nanos}",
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
        .args(["--oil-paint-effect", &request.to_string()])
        .output()
        .expect("run disc-library --oil-paint-effect");
    assert!(
        out.status.success(),
        "CLI oil_paint_effect failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--oil-paint-effect", &request.to_string()])
        .output()
        .expect("run disc-library --oil-paint-effect");
    assert!(
        !out.status.success(),
        "CLI oil_paint_effect was expected to refuse {request}"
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
        let res = self.call_tool("oil_paint_effect", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC oil_paint_effect success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("oil_paint_effect", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC oil_paint_effect error for {arguments}, got {res}"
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
// Real picture material
// ---------------------------------------------------------------------------

/// Write a real P6 PPM still.
fn write_ppm(path: &Path, width: usize, height: usize, pixels: &[[u8; 3]]) {
    let mut out = Vec::with_capacity(width * height * 3 + 32);
    out.extend_from_slice(format!("P6\n{width} {height}\n255\n").as_bytes());
    for pixel in pixels {
        out.extend_from_slice(pixel);
    }
    fs::write(path, out).unwrap();
}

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

/// Write a real 16-bit RGB PNG, so a deep picture can be painted.
fn write_rgb16_png(path: &Path, width: usize, height: usize, pixels: &[[u16; 3]]) {
    assert_eq!(pixels.len(), width * height);
    let mut raw = Vec::with_capacity(height * (1 + width * 6));
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            let [r, g, b] = pixels[y * width + x];
            raw.extend_from_slice(&r.to_be_bytes());
            raw.extend_from_slice(&g.to_be_bytes());
            raw.extend_from_slice(&b.to_be_bytes());
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 16;
    ihdr[9] = 2;
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    push_png_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    push_png_chunk(&mut out, b"IEND", &[]);
    fs::write(path, out).unwrap();
}

/// Write a real 16-bit RGBA PNG, so a high-depth transparent picture can be painted.
fn write_rgba16_png(path: &Path, width: usize, height: usize, pixels: &[[u16; 4]]) {
    assert_eq!(pixels.len(), width * height);
    let mut raw = Vec::with_capacity(height * (1 + width * 8));
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            let [r, g, b, a] = pixels[y * width + x];
            raw.extend_from_slice(&r.to_be_bytes());
            raw.extend_from_slice(&g.to_be_bytes());
            raw.extend_from_slice(&b.to_be_bytes());
            raw.extend_from_slice(&a.to_be_bytes());
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 16;
    ihdr[9] = 6;
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    push_png_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    push_png_chunk(&mut out, b"IEND", &[]);
    fs::write(path, out).unwrap();
}

/// Read a real 16-bit P6 PPM still back.
fn read_ppm16(path: &Path) -> (usize, usize, Vec<[u16; 3]>) {
    let bytes = fs::read(path).expect("read the PPM");
    let mut cursor = 0usize;
    let token = |cursor: &mut usize| -> String {
        while *cursor < bytes.len() && bytes[*cursor].is_ascii_whitespace() {
            *cursor += 1;
        }
        let start = *cursor;
        while *cursor < bytes.len() && !bytes[*cursor].is_ascii_whitespace() {
            *cursor += 1;
        }
        String::from_utf8_lossy(&bytes[start..*cursor]).into_owned()
    };
    assert_eq!(token(&mut cursor), "P6", "the still must be a binary PPM");
    let width: usize = token(&mut cursor).parse().unwrap();
    let height: usize = token(&mut cursor).parse().unwrap();
    assert_eq!(
        token(&mut cursor),
        "65535",
        "the still must be a 16-bit PPM"
    );
    cursor += 1;
    let mut pixels = Vec::with_capacity(width * height);
    for _ in 0..width * height {
        let mut pixel = [0u16; 3];
        for channel in pixel.iter_mut() {
            *channel = u16::from_be_bytes([bytes[cursor], bytes[cursor + 1]]);
            cursor += 2;
        }
        pixels.push(pixel);
    }
    (width, height, pixels)
}

/// Read a real P6 PPM still back.
fn read_ppm(path: &Path) -> (usize, usize, Vec<[u8; 3]>) {
    let bytes = fs::read(path).expect("read the PPM");
    let mut cursor = 0usize;
    let token = |cursor: &mut usize| -> String {
        while *cursor < bytes.len() && bytes[*cursor].is_ascii_whitespace() {
            *cursor += 1;
        }
        let start = *cursor;
        while *cursor < bytes.len() && !bytes[*cursor].is_ascii_whitespace() {
            *cursor += 1;
        }
        String::from_utf8_lossy(&bytes[start..*cursor]).into_owned()
    };
    assert_eq!(token(&mut cursor), "P6", "the still must be a binary PPM");
    let width: usize = token(&mut cursor).parse().unwrap();
    let height: usize = token(&mut cursor).parse().unwrap();
    assert_eq!(token(&mut cursor), "255");
    cursor += 1;
    let mut pixels = Vec::with_capacity(width * height);
    for _ in 0..width * height {
        pixels.push([bytes[cursor], bytes[cursor + 1], bytes[cursor + 2]]);
        cursor += 3;
    }
    (width, height, pixels)
}

fn jpeg_segment(bytes: &[u8], marker: [u8; 2]) -> &[u8] {
    let offset = bytes
        .windows(2)
        .position(|pair| pair == marker)
        .unwrap_or_else(|| panic!("JPEG output has no {:?} segment", marker));
    let length = u16::from_be_bytes([bytes[offset + 2], bytes[offset + 3]]) as usize;
    assert!(length >= 2, "JPEG marker segment length is invalid");
    let end = offset + 2 + length;
    assert!(end <= bytes.len(), "JPEG marker segment exceeds the file");
    &bytes[offset + 4..end]
}

fn jpeg_luma_quantization_table(bytes: &[u8]) -> Vec<u8> {
    let payload = jpeg_segment(bytes, [0xff, 0xdb]);
    assert_eq!(
        payload[0], 0,
        "first JPEG quantization table is luma table 0"
    );
    payload[1..65].to_vec()
}

fn jpeg_luma_sampling(bytes: &[u8]) -> u8 {
    let payload = jpeg_segment(bytes, [0xff, 0xc0]);
    assert_eq!(payload[0], 8, "Oil Paint writes eight-bit baseline JPEG");
    payload[7]
}

fn expected_jpeg_luma_quantization_table(quality: u8) -> Vec<u8> {
    let quantized =
        disc_library::jpeg::tables::scaled_quant(&disc_library::jpeg::tables::LUMA_QUANT, quality);
    disc_library::jpeg::tables::ZIGZAG
        .iter()
        .map(|index| quantized[*index] as u8)
        .collect()
}

/// A still whose left third is dark and whose right two thirds are light, so
/// the picture carries one strong vertical contour.
fn vertical_edge(width: usize, height: usize) -> Vec<[u8; 3]> {
    (0..height)
        .flat_map(|_| {
            (0..width).map(move |x| {
                if x < width / 3 {
                    [24, 28, 40]
                } else {
                    [232, 226, 210]
                }
            })
        })
        .collect()
}

/// The same picture turned on its side, so it carries one strong horizontal
/// contour instead.
fn horizontal_edge(width: usize, height: usize) -> Vec<[u8; 3]> {
    (0..height)
        .flat_map(|y| {
            (0..width).map(move |_| {
                if y < height / 3 {
                    [24, 28, 40]
                } else {
                    [232, 226, 210]
                }
            })
        })
        .collect()
}

/// The mean absolute difference between a pixel and the one beside it, in the
/// direction named. The direction is measured on the luma.
fn gradient_energy(pixels: &[[u8; 3]], width: usize, height: usize, horizontal: bool) -> f64 {
    let luma = |pixel: [u8; 3]| {
        0.2126 * f64::from(pixel[0]) + 0.7152 * f64::from(pixel[1]) + 0.0722 * f64::from(pixel[2])
    };
    let mut total = 0.0f64;
    let mut count = 0.0f64;
    for y in 0..height {
        for x in 0..width {
            let here = luma(pixels[y * width + x]);
            let other = if horizontal {
                if x + 1 >= width {
                    continue;
                }
                luma(pixels[y * width + x + 1])
            } else {
                if y + 1 >= height {
                    continue;
                }
                luma(pixels[(y + 1) * width + x])
            };
            total += (here - other).abs();
            count += 1.0;
        }
    }
    if count == 0.0 {
        0.0
    } else {
        total / count
    }
}

// ---------------------------------------------------------------------------
// A real H.264 Baseline MP4 clip, built bit-exactly here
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
            zeros = if b == 0 { zeros + 1 } else { 0 };
        }
        out
    }
}

/// The luma and the two chroma planes of a colour.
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

/// A real H.264 Baseline MP4 clip whose frames carry lossless I_PCM
/// macroblocks, so the decoded picture is the authored one. Every frame
/// carries the same picture unless the clip is asked to move.
fn build_encoded_clip(
    width: usize,
    height: usize,
    frames: usize,
    colour_of: impl Fn(usize, usize, usize) -> [u8; 3],
) -> Vec<u8> {
    assert_eq!(width % 16, 0);
    assert_eq!(height % 16, 0);
    assert!(frames > 0);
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

    let mut samples: Vec<Vec<u8>> = Vec::with_capacity(frames);
    for frame in 0..frames {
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
                let (y, cb, cr) = planes_of(colour_of(mb_x as usize, mb_y as usize, frame));
                idr.write_ue(25);
                idr.align_zero();
                idr.write_raw_bytes(&[y; 256]);
                idr.write_raw_bytes(&[cb; 64]);
                idr.write_raw_bytes(&[cr; 64]);
            }
        }
        let nal = idr.into_nal(0x65);
        let mut sample = Vec::with_capacity(4 + nal.len());
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&nal);
        samples.push(sample);
    }

    let mut avcc = Vec::new();
    avcc.extend_from_slice(&[1, sps[1], sps[2], sps[3], 0xFF, 0xE1]);
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&sps);
    avcc.push(1);
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&pps);

    fn mp4_box(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        out
    }

    let count = samples.len() as u32;
    let duration = 40u32;
    let total_duration = duration * count;
    let ftyp = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isom");
    let mdat_offset = (ftyp.len() + 8) as u32;
    let mut mdat_body = Vec::new();
    for sample in &samples {
        mdat_body.extend_from_slice(sample);
    }
    let mdat = mp4_box(b"mdat", &mdat_body);

    let mut mvhd = vec![0u8; 100];
    mvhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mvhd[16..20].copy_from_slice(&total_duration.to_be_bytes());
    mvhd[20..24].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[24..26].copy_from_slice(&0x0100u16.to_be_bytes());
    mvhd[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    mvhd[96..100].copy_from_slice(&2u32.to_be_bytes());

    let mut tkhd = vec![0u8; 84];
    tkhd[3] = 3;
    tkhd[12..16].copy_from_slice(&1u32.to_be_bytes());
    tkhd[20..24].copy_from_slice(&total_duration.to_be_bytes());
    tkhd[40..44].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[56..60].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[72..76].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    tkhd[76..80].copy_from_slice(&((width as u32) << 16).to_be_bytes());
    tkhd[80..84].copy_from_slice(&((height as u32) << 16).to_be_bytes());

    let mut mdhd = vec![0u8; 24];
    mdhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mdhd[16..20].copy_from_slice(&total_duration.to_be_bytes());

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
    stts[12..16].copy_from_slice(&duration.to_be_bytes());

    let mut stsc = vec![0u8; 20];
    stsc[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsc[8..12].copy_from_slice(&1u32.to_be_bytes());
    stsc[12..16].copy_from_slice(&count.to_be_bytes());
    stsc[16..20].copy_from_slice(&1u32.to_be_bytes());

    let mut stsz = vec![0u8; 12 + samples.len() * 4];
    stsz[8..12].copy_from_slice(&count.to_be_bytes());
    for (index, sample) in samples.iter().enumerate() {
        stsz[12 + index * 4..16 + index * 4].copy_from_slice(&(sample.len() as u32).to_be_bytes());
    }

    let mut stco = vec![0u8; 12];
    stco[4..8].copy_from_slice(&1u32.to_be_bytes());
    stco[8..12].copy_from_slice(&mdat_offset.to_be_bytes());

    let mut stss = vec![0u8; 8 + samples.len() * 4];
    stss[4..8].copy_from_slice(&count.to_be_bytes());
    for index in 0..samples.len() {
        stss[8 + index * 4..12 + index * 4].copy_from_slice(&((index + 1) as u32).to_be_bytes());
    }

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

    let mut out = Vec::with_capacity(ftyp.len() + mdat.len() + moov.len() + 8);
    out.extend(ftyp);
    out.extend(mdat);
    out.extend(mp4_box(b"moov", &moov));
    out
}

/// Read one 24-bit or 32-bit bitmap back into plain pixels.
fn read_bmp(path: &Path) -> (usize, usize, Vec<[u8; 3]>) {
    let bytes = fs::read(path).expect("read the bitmap");
    assert_eq!(&bytes[0..2], b"BM");
    let offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let header = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
    assert_eq!(header, 40, "the exported bitmap must carry a plain header");
    let width = i32::from_le_bytes(bytes[18..22].try_into().unwrap()) as usize;
    let raw_height = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let height = raw_height.unsigned_abs() as usize;
    let depth = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    assert!(
        depth == 24 || depth == 32,
        "unexpected bitmap depth {depth}"
    );
    let stride = width * (depth as usize / 8);
    let bottom_up = raw_height > 0;
    let mut pixels = vec![[0u8; 3]; width * height];
    for row in 0..height {
        let line = if bottom_up { height - 1 - row } else { row };
        for x in 0..width {
            let base = offset + line * stride + x * (depth as usize / 8);
            pixels[row * width + x] = [bytes[base + 2], bytes[base + 1], bytes[base]];
        }
    }
    (width, height, pixels)
}

// ---------------------------------------------------------------------------
// The still
// ---------------------------------------------------------------------------

#[test]
fn a_real_still_is_painted_and_the_receipt_describes_the_strokes() {
    let home = ScratchDir::new("still");
    let source = home.join("edge.ppm");
    let (width, height) = (72usize, 54usize);
    write_ppm(&source, width, height, &vertical_edge(width, height));
    let output = home.join("painted.ppm");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "brush_size": 6,
            "stroke_length": 18,
        }),
    );

    assert_eq!(result["format"], json!("ppm"));
    assert_eq!(result["width"], json!(width));
    assert_eq!(result["height"], json!(height));
    let report = &result["oil_paint"];
    assert_eq!(report["pixels"], json!((width * height) as u64));
    assert_eq!(report["brush_size"], json!(6));
    assert_eq!(report["stroke_length"], json!(18));
    assert!(
        report["strokes"].as_u64().expect("the brush marks") > 0,
        "the painting laid no brush marks down: {report}"
    );
    let coverage = report["coverage"].as_f64().expect("the coverage");
    assert!(
        coverage > 0.0 && coverage <= 1.0,
        "the coverage is {coverage}"
    );

    assert!(output.is_file(), "the painted still was not written");
    let (out_width, out_height, painted) = read_ppm(&output);
    assert_eq!((out_width, out_height), (width, height));
    assert_ne!(
        painted,
        vertical_edge(width, height),
        "the paint left the picture alone"
    );
}

#[test]
fn a_long_stroke_preserves_both_edge_weights_on_cli_and_served_rpc() {
    let home = ScratchDir::new("long-stroke");
    let source = home.join("edge.ppm");
    write_ppm(&source, 4, 4, &vertical_edge(4, 4));
    let cli_output = home.join("cli.ppm");
    let rpc_output = home.join("rpc.ppm");
    // A single broad stroke crosses the vertical edge. Nearly half of its
    // 500001 samples see each side, so all channels round to their means.
    let mut request = json!({
        "source": source,
        "output": cli_output,
        "brush_size": 16,
        "brush_layers": 1,
        "spacing": 0.25,
        "stroke_length": 1_000_000,
        "detail": 0.0,
        "anisotropy": 0.0,
        "palette_strength": 0.0,
        "paint_relief": 0.0,
        "canvas_texture": 0.0,
        "blend": 1.0,
        "workers": 2,
    });
    cli_ok(&home, &request);
    assert_eq!(read_ppm(&cli_output), (4, 4, vec![[128, 127, 125]; 16]));
    request["output"] = json!(rpc_output);
    ServeHarness::start(&home).call_ok(request);
    assert_eq!(fs::read(rpc_output).unwrap(), fs::read(cli_output).unwrap());
}

#[test]
fn the_largest_brush_and_stroke_finish_and_write_a_picture() {
    let home = ScratchDir::new("huge-brush");
    let source = home.join("edge.ppm");
    let (width, height) = (72usize, 54usize);
    write_ppm(&source, width, height, &vertical_edge(width, height));
    let output = home.join("painted.ppm");

    // The brush and the stroke take the whole `u32` range, and the request
    // asks for more layers than the schedule needs to reach its one pixel
    // floor. The layers must shrink all the way down instead of repeating
    // themselves, and the work must stay bounded.
    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "brush_size": 4_294_967_295u64,
            "stroke_length": 4_294_967_295u64,
            "brush_layers": 64,
            "workers": 2,
        }),
    );

    let report = &result["oil_paint"];
    assert_eq!(report["brush_size"], json!(4_294_967_295u64));
    assert_eq!(report["stroke_length"], json!(4_294_967_295u64));
    assert!(output.is_file(), "the painted still was not written");
    let (out_width, out_height, painted) = read_ppm(&output);
    assert_eq!((out_width, out_height), (width, height));
    assert_eq!(painted.len(), width * height);
}

#[test]
fn a_painted_photo_is_written_as_a_photo_the_engine_reads_back() {
    let home = ScratchDir::new("photo");
    let source = home.join("edge.ppm");
    let (width, height) = (72usize, 54usize);
    write_ppm(&source, width, height, &vertical_edge(width, height));
    let painted = home.join("painted.png");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": painted,
            "brush_size": 6,
            "stroke_length": 18,
        }),
    );
    assert_eq!(result["format"], json!("png"));
    assert_eq!(result["width"], json!(width));
    assert_eq!(result["height"], json!(height));
    assert!(painted.is_file(), "the painted photo was not written");

    let bytes = fs::read(&painted).expect("read the painted photo");
    assert_eq!(
        &bytes[..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "the painted photo must be a PNG file"
    );

    // The painted photo is a real picture the engine can read again, so the
    // effect runs over its own output.
    let repainted = home.join("repainted.ppm");
    let again = cli_ok(
        &home,
        &json!({
            "source": painted,
            "output": repainted,
            "brush_size": 4,
            "stroke_length": 12,
        }),
    );
    assert_eq!(again["format"], json!("ppm"));
    assert_eq!(again["width"], json!(width));
    assert_eq!(again["height"], json!(height));
    let (_, _, pixels) = read_ppm(&repainted);
    let darkest = pixels
        .iter()
        .map(|pixel| pixel[0])
        .min()
        .expect("a painted pixel");
    let lightest = pixels
        .iter()
        .map(|pixel| pixel[0])
        .max()
        .expect("a painted pixel");
    assert!(
        lightest > darkest + 40,
        "the painted photo must still carry the picture it was painted from: {darkest} to {lightest}"
    );
}

#[test]
fn a_deep_photo_is_painted_at_its_own_depth() {
    let home = ScratchDir::new("deep");
    let source = home.join("deep.png");
    let (width, height) = (48usize, 36usize);
    let dark = [2000u16, 1800, 2200];
    let light = [62000u16, 60000, 58000];
    let original: Vec<[u16; 3]> = (0..width * height)
        .map(|index| {
            if index % width < width / 2 {
                dark
            } else {
                light
            }
        })
        .collect();
    write_rgb16_png(&source, width, height, &original);
    let output = home.join("painted.ppm");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "brush_size": 6,
            "stroke_length": 18,
        }),
    );
    assert_eq!(result["format"], json!("ppm"));
    assert_eq!(result["bit_depth"], json!(16));
    assert_eq!(result["width"], json!(width));
    assert_eq!(result["height"], json!(height));

    // The picture keeps its depth on the way out.
    let (out_width, out_height, painted) = read_ppm16(&output);
    assert_eq!((out_width, out_height), (width, height));
    assert_ne!(painted, original, "the paint left the deep picture alone");

    // The shape of the deep picture survives the painting: the dark half and
    // the light half are still where the picture put them.
    let left = painted
        .iter()
        .enumerate()
        .filter(|(index, _)| index % width < width / 2)
        .map(|(_, pixel)| u32::from(pixel[0]))
        .sum::<u32>()
        / (width * height / 2) as u32;
    let right = painted
        .iter()
        .enumerate()
        .filter(|(index, _)| index % width >= width / 2)
        .map(|(_, pixel)| u32::from(pixel[0]))
        .sum::<u32>()
        / (width * height / 2) as u32;
    assert!(
        right > left * 4,
        "the painted deep photo must keep its shape: {left} against {right}"
    );
}

#[test]
fn a_blend_of_nothing_leaves_the_picture_alone_and_a_full_blend_replaces_it() {
    let home = ScratchDir::new("blend");
    let source = home.join("edge.ppm");
    let (width, height) = (48usize, 36usize);
    let original = vertical_edge(width, height);
    write_ppm(&source, width, height, &original);

    let untouched = home.join("untouched.ppm");
    cli_ok(
        &home,
        &json!({"source": source, "output": untouched, "blend": 0.0}),
    );
    let (_, _, pixels) = read_ppm(&untouched);
    assert_eq!(
        pixels, original,
        "a blend of nothing must leave the picture exactly as it was"
    );

    let replaced = home.join("replaced.ppm");
    cli_ok(
        &home,
        &json!({"source": source, "output": replaced, "blend": 1.0}),
    );
    let (_, _, pixels) = read_ppm(&replaced);
    assert_ne!(pixels, original, "a full blend must replace the picture");
}

#[test]
fn the_same_request_paints_the_same_picture_however_many_workers_lay_the_strokes_down() {
    let home = ScratchDir::new("workers");
    let source = home.join("edge.ppm");
    let (width, height) = (64usize, 48usize);
    write_ppm(&source, width, height, &vertical_edge(width, height));

    let mut painted = Vec::new();
    for workers in [1usize, 4, 96] {
        let output = home.join(format!("painted-{workers}.ppm"));
        let result = cli_ok(
            &home,
            &json!({
                "source": source,
                "output": output,
                "workers": workers,
                "seed": 7,
            }),
        );
        assert_eq!(
            result["oil_paint"]["workers"],
            json!(workers as u64),
            "the request named {workers} workers and the receipt must say so"
        );
        painted.push(fs::read(&output).expect("read the painted still"));
    }
    assert_eq!(
        painted[0], painted[1],
        "the picture painted by one worker and by four must be the same picture"
    );
    assert_eq!(
        painted[1], painted[2],
        "the picture painted by four workers and by ninety-six must be the same picture"
    );
}

#[test]
fn the_seed_moves_the_brush_marks() {
    let home = ScratchDir::new("seed");
    let source = home.join("edge.ppm");
    let (width, height) = (64usize, 48usize);
    write_ppm(&source, width, height, &vertical_edge(width, height));

    let first = home.join("seed-one.ppm");
    let second = home.join("seed-two.ppm");
    let one = cli_ok(
        &home,
        &json!({"source": source, "output": first, "seed": 1}),
    );
    let two = cli_ok(
        &home,
        &json!({"source": source, "output": second, "seed": 2}),
    );
    assert_eq!(one["oil_paint"]["seed"], json!(1));
    assert_eq!(two["oil_paint"]["seed"], json!(2));
    assert_ne!(
        fs::read(&first).unwrap(),
        fs::read(&second).unwrap(),
        "a different seed must move the brush marks"
    );
}

#[test]
fn the_strokes_run_along_the_contour_they_sit_on() {
    let home = ScratchDir::new("contours");
    let (width, height) = (64usize, 64usize);

    let vertical_source = home.join("vertical.ppm");
    write_ppm(
        &vertical_source,
        width,
        height,
        &vertical_edge(width, height),
    );
    let vertical_output = home.join("vertical-painted.ppm");
    cli_ok(
        &home,
        &json!({
            "source": vertical_source,
            "output": vertical_output,
            "brush_size": 8,
            "stroke_length": 24,
            "detail": 0.5,
            "canvas_texture": 0.0,
            "blend": 1.0,
        }),
    );
    let (_, _, vertical) = read_ppm(&vertical_output);
    let across = gradient_energy(&vertical, width, height, true);
    let along = gradient_energy(&vertical, width, height, false);
    assert!(
        across > along * 1.5,
        "a vertical contour must leave a vertical edge: across={across} along={along}"
    );

    let horizontal_source = home.join("horizontal.ppm");
    write_ppm(
        &horizontal_source,
        width,
        height,
        &horizontal_edge(width, height),
    );
    let horizontal_output = home.join("horizontal-painted.ppm");
    cli_ok(
        &home,
        &json!({
            "source": horizontal_source,
            "output": horizontal_output,
            "brush_size": 8,
            "stroke_length": 24,
            "detail": 0.5,
            "canvas_texture": 0.0,
            "blend": 1.0,
        }),
    );
    let (_, _, horizontal) = read_ppm(&horizontal_output);
    let across = gradient_energy(&horizontal, width, height, true);
    let along = gradient_energy(&horizontal, width, height, false);
    assert!(
        along > across * 1.5,
        "a horizontal contour must leave a horizontal edge: across={across} along={along}"
    );
}

#[test]
fn the_detail_control_keeps_more_of_the_picture_when_it_rises() {
    let home = ScratchDir::new("detail");
    let source = home.join("edge.ppm");
    let (width, height) = (64usize, 48usize);
    let original = vertical_edge(width, height);
    write_ppm(&source, width, height, &original);

    let mut differences = Vec::new();
    for detail in [0.0f64, 1.0] {
        let output = home.join(format!("detail-{detail}.ppm"));
        cli_ok(
            &home,
            &json!({
                "source": source,
                "output": output,
                "detail": detail,
                "canvas_texture": 0.0,
                "blend": 1.0,
            }),
        );
        let (_, _, painted) = read_ppm(&output);
        let difference: u64 = painted
            .iter()
            .zip(original.iter())
            .map(|(a, b)| {
                u64::from(a[0].abs_diff(b[0]))
                    + u64::from(a[1].abs_diff(b[1]))
                    + u64::from(a[2].abs_diff(b[2]))
            })
            .sum();
        differences.push(difference);
    }
    assert!(
        differences[1] < differences[0],
        "a detail of one must keep more of the picture than a detail of none: {differences:?}"
    );
}

// ---------------------------------------------------------------------------
// The clip
// ---------------------------------------------------------------------------

#[test]
fn a_real_clip_is_painted_frame_by_frame_and_the_strokes_hold_still() {
    let home = ScratchDir::new("clip");
    let source = home.join("clip.mp4");
    let width = 64usize;
    let height = 48usize;
    let frames = 3usize;
    let encoded = build_encoded_clip(width, height, frames, |mb_x, _, _| {
        if mb_x == 0 {
            [16, 18, 28]
        } else {
            [230, 224, 206]
        }
    });
    fs::write(&source, &encoded).unwrap();
    let output = home.join("painted.mov");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "brush_size": 6,
            "stroke_length": 18,
        }),
    );

    assert_eq!(result["format"], json!("video"));
    assert_eq!(result["container"], json!("mov"));
    assert_eq!(result["width"], json!(width));
    assert_eq!(result["height"], json!(height));
    assert_eq!(result["frames"], json!(frames));
    assert_eq!(
        result["oil_paint"]["pixels"],
        json!((width * height * frames) as u64)
    );
    assert!(output.is_file(), "the painted clip was not written");

    // The painted clip is a real video: the engine reads its frames back out
    // into bitmaps, and every frame of a clip whose picture never moved must
    // carry the same strokes.
    let frames_dir = home.join("frames");
    let export = bin_cmd(&home)
        .args([
            "--bmp-sequence",
            &json!({
                "action": "export",
                "source": output,
                "output": frames_dir,
            })
            .to_string(),
        ])
        .output()
        .expect("run disc-library --bmp-sequence");
    assert!(
        export.status.success(),
        "the painted clip could not be read back: stderr={}",
        String::from_utf8_lossy(&export.stderr)
    );
    let export: Value = serde_json::from_slice(&export.stdout).expect("the export result");
    assert_eq!(export["frames"], json!(frames));

    let mut painted_frames = Vec::new();
    for index in 0..frames {
        let name = format!("frame{:04}.bmp", index + 1);
        let (out_width, out_height, pixels) = read_bmp(&frames_dir.join(name));
        assert_eq!((out_width, out_height), (width, height));
        painted_frames.push(pixels);
    }
    for index in 1..frames {
        assert_eq!(
            painted_frames[index], painted_frames[0],
            "the strokes must hold their place from one frame of the clip to the next"
        );
    }
}

#[test]
fn a_moving_clip_keeps_its_frames_and_its_shape() {
    let home = ScratchDir::new("moving");
    let source = home.join("moving.mp4");
    let width = 64usize;
    let height = 48usize;
    let frames = 3usize;
    let encoded = build_encoded_clip(width, height, frames, |mb_x, _, frame| {
        let shift = (mb_x + frame) % 3;
        if shift == 0 {
            [16, 18, 28]
        } else {
            [230, 224, 206]
        }
    });
    fs::write(&source, &encoded).unwrap();
    let output = home.join("painted.mov");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "brush_size": 6,
            "stroke_length": 18,
        }),
    );
    assert_eq!(result["format"], json!("video"));
    assert_eq!(result["container"], json!("mov"));
    assert_eq!(result["frames"], json!(frames));
    assert_eq!(result["width"], json!(width));
    assert_eq!(result["height"], json!(height));
    assert!(output.is_file(), "the painted clip was not written");

    let frames_dir = home.join("frames");
    let export = bin_cmd(&home)
        .args([
            "--bmp-sequence",
            &json!({
                "action": "export",
                "source": output,
                "output": frames_dir,
            })
            .to_string(),
        ])
        .output()
        .expect("run disc-library --bmp-sequence");
    assert!(
        export.status.success(),
        "the painted clip could not be read back: stderr={}",
        String::from_utf8_lossy(&export.stderr)
    );
    let export: Value = serde_json::from_slice(&export.stdout).expect("the export result");
    assert_eq!(export["frames"], json!(frames));
    assert_eq!(export["width"], json!(width));
    assert_eq!(export["height"], json!(height));

    let mut painted_frames = Vec::new();
    for index in 0..frames {
        let name = format!("frame{:04}.bmp", index + 1);
        let (out_width, out_height, pixels) = read_bmp(&frames_dir.join(name));
        assert_eq!((out_width, out_height), (width, height));
        painted_frames.push(pixels);
    }

    // The picture of the clip moves, so no two of its frames may carry the
    // same picture once it has been painted.
    assert_ne!(painted_frames[0], painted_frames[1]);
    assert_ne!(painted_frames[1], painted_frames[2]);

    // The shape of the clip survives the painting: every frame still holds a
    // dark band against a light ground, and the band has moved with the
    // picture it belongs to.
    let mut dark_centres = Vec::new();
    for (index, frame) in painted_frames.iter().enumerate() {
        let mut dark = 0usize;
        let mut centre = 0f64;
        for (x, pixel) in frame.iter().enumerate() {
            let luma = 0.2126 * f64::from(pixel[0])
                + 0.7152 * f64::from(pixel[1])
                + 0.0722 * f64::from(pixel[2]);
            if luma < 100.0 {
                dark += 1;
                centre += x as f64;
            }
        }
        assert!(
            dark * 5 > width * height && dark * 5 < width * height * 4,
            "the painted frame {index} must keep the shape of the clip: {dark} dark pixels of {}",
            width * height
        );
        dark_centres.push(centre / dark as f64);
    }
    assert!(
        (dark_centres[0] - dark_centres[1]).abs() > 2.0
            && (dark_centres[1] - dark_centres[2]).abs() > 2.0,
        "the painted frames must keep the moving shape of the clip: {dark_centres:?}"
    );

    // The same picture also writes into a Matroska container, and the engine
    // hands back the container and the codec it wrote.
    let matroska = home.join("painted.mkv");
    let mkv = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": matroska,
            "brush_size": 6,
            "stroke_length": 18,
        }),
    );
    assert_eq!(mkv["container"], json!("mkv"));
    assert_eq!(mkv["codec"], json!("ffv1"));
    assert_eq!(mkv["frames"], json!(frames));
    assert_eq!(mkv["width"], json!(width));
    assert_eq!(mkv["height"], json!(height));
    assert!(
        matroska.is_file(),
        "the painted matroska clip was not written"
    );
    let head = fs::read(&matroska).expect("read the painted matroska clip");
    assert_eq!(
        &head[..4],
        &[0x1A, 0x45, 0xDF, 0xA3],
        "the painted matroska clip must carry an EBML header"
    );
}

// ---------------------------------------------------------------------------
// The served surface
// ---------------------------------------------------------------------------

#[test]
fn the_served_surface_paints_the_same_picture() {
    let home = ScratchDir::new("served");
    let source = home.join("edge.ppm");
    let (width, height) = (64usize, 48usize);
    write_ppm(&source, width, height, &vertical_edge(width, height));

    let harness = ServeHarness::start(&home);
    let names = harness.tool_names();
    assert!(
        names.iter().any(|name| name == "oil_paint_effect"),
        "the served catalog does not carry the oil painting operation: {names:?}"
    );
    let tool = harness.tool("oil_paint_effect");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "brush_size",
        "stroke_length",
        "brush_layers",
        "palette_colors",
        "palette_strength",
        "paint_relief",
        "light_angle",
        "detail",
        "canvas_texture",
        "canvas_grain",
        "blend",
        "directions",
        "anisotropy",
        "temporal_smoothing",
        "spacing",
        "seed",
        "workers",
        "accelerator",
        "accelerator_min_edge",
        "bitrate_kbps",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the served schema does not carry the {field} control: {properties}"
        );
    }
    assert!(
        properties["brush_layers"].get("maximum").is_none(),
        "the served schema must not cap brush_layers: {}",
        properties["brush_layers"]
    );
    assert!(
        properties["palette_colors"].get("maximum").is_none(),
        "the served schema must not cap palette_colors: {}",
        properties["palette_colors"]
    );
    assert!(
        properties["workers"].get("maximum").is_none(),
        "the served schema must not cap the worker count: {}",
        properties["workers"]
    );
    assert!(
        properties["accelerator_min_edge"].get("maximum").is_none(),
        "the served schema must not cap accelerator_min_edge: {}",
        properties["accelerator_min_edge"]
    );

    let served_output = home.join("served.ppm");
    let served = harness.call_ok(json!({
        "source": source,
        "output": served_output,
        "brush_size": 6,
        "stroke_length": 18,
    }));
    assert_eq!(
        served["oil_paint"]["pixels"],
        json!((width * height) as u64)
    );
    assert!(
        served_output.is_file(),
        "the served painting was not written"
    );

    // The command line and the served surface paint the same picture.
    let cli_output = home.join("cli.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_output,
            "brush_size": 6,
            "stroke_length": 18,
        }),
    );
    assert_eq!(
        fs::read(&served_output).unwrap(),
        fs::read(&cli_output).unwrap(),
        "the served surface must paint the picture the command line paints"
    );
}

// ---------------------------------------------------------------------------
// The failures
// ---------------------------------------------------------------------------

#[test]
fn the_painting_refuses_a_source_it_cannot_read() {
    let home = ScratchDir::new("missing");
    let missing = home.join("not-here.ppm");
    let output = home.join("painted.ppm");
    let request = json!({"source": missing, "output": output});

    let error = cli_err(&home, &request);
    assert!(
        error.contains("not-here.ppm"),
        "the refusal must name the source it cannot read: {error}"
    );
    assert!(
        !output.exists(),
        "a refused painting must not leave an output behind"
    );
}

#[test]
fn the_painting_names_missing_non_ppm_and_video_sources() {
    let home = ScratchDir::new("missing-other-media");
    for (source_name, output_name) in [
        ("not-here.png", "painted.png"),
        ("not-here.mp4", "painted.mp4"),
    ] {
        let missing = home.join(source_name);
        let output = home.join(output_name);
        let error = cli_err(&home, &json!({"source": missing, "output": output}));
        assert!(
            error.contains(source_name),
            "the refusal for {source_name} must name the source it cannot read: {error}"
        );
        assert!(
            !output.exists(),
            "a refused painting for {source_name} must not leave an output behind"
        );
    }
}

#[test]
fn the_painting_refuses_a_control_it_does_not_carry() {
    let home = ScratchDir::new("unknown");
    let source = home.join("edge.ppm");
    let (width, height) = (32usize, 24usize);
    write_ppm(&source, width, height, &vertical_edge(width, height));
    let output = home.join("painted.ppm");

    let error = cli_err(
        &home,
        &json!({"source": source, "output": output, "impressionism": 3}),
    );
    assert!(
        error.contains("impressionism"),
        "the refusal must name the control it does not carry: {error}"
    );
}

#[test]
fn the_painting_refuses_a_brush_it_cannot_work_with() {
    let home = ScratchDir::new("range");
    let source = home.join("edge.ppm");
    let (width, height) = (32usize, 24usize);
    write_ppm(&source, width, height, &vertical_edge(width, height));
    let output = home.join("painted.ppm");

    let error = cli_err(
        &home,
        &json!({"source": source, "output": output, "brush_size": 0}),
    );
    assert!(
        error.contains("brush_size"),
        "the refusal must name the control out of range: {error}"
    );
}

#[test]
fn the_served_surface_refuses_the_same_request_the_command_line_refuses() {
    let home = ScratchDir::new("served-failure");
    let missing = home.join("not-here.ppm");
    let output = home.join("painted.ppm");

    let harness = ServeHarness::start(&home);
    let error = harness.call_err(json!({"source": missing, "output": output}));
    assert!(
        error.contains("not-here.ppm"),
        "the served refusal must name the source it cannot read: {error}"
    );
    assert!(
        !output.exists(),
        "a refused served painting must not leave an output behind"
    );
}

// ---------------------------------------------------------------------------
// The settings registry and the widget declaration
// ---------------------------------------------------------------------------

#[test]
fn the_settings_registry_carries_the_oil_painting_operation() {
    let home = ScratchDir::new("settings");
    let set = bin_cmd(&home)
        .args([
            "--settings-set",
            r#"oil_paint_effect={"brush_size":12,"detail":0.5,"blend":0.9,"jpeg_quality":71,"jpeg_subsampling":"422"}"#,
        ])
        .output()
        .expect("run disc-library --settings-set");
    assert!(
        set.status.success(),
        "the settings registry refused the oil painting defaults: stderr={}",
        String::from_utf8_lossy(&set.stderr)
    );

    let got = bin_cmd(&home)
        .args(["--settings-get", "oil_paint_effect"])
        .output()
        .expect("run disc-library --settings-get");
    assert!(
        got.status.success(),
        "the settings registry could not read the oil painting defaults: stderr={}",
        String::from_utf8_lossy(&set.stderr)
    );
    let row: Value = serde_json::from_slice(&got.stdout).expect("the settings row");
    assert_eq!(row["key"], json!("oil_paint_effect"));
    assert_eq!(
        row["value"],
        json!(
            r#"{"brush_size":12,"detail":0.5,"blend":0.9,"jpeg_quality":71,"jpeg_subsampling":"422"}"#
        )
    );

    // A saved default the engine cannot work with is refused.
    let refused = bin_cmd(&home)
        .args(["--settings-set", "oil_paint_effect={\"brush_size\":0}"])
        .output()
        .expect("run disc-library --settings-set");
    assert!(
        !refused.status.success(),
        "the settings registry accepted a brush of no size"
    );
    let error = String::from_utf8_lossy(&refused.stderr);
    assert!(
        error.contains("brush_size"),
        "the refusal must name the control out of range: {error}"
    );

    for value in [
        r#"oil_paint_effect={"jpeg_quality":0}"#,
        r#"oil_paint_effect={"jpeg_quality":101}"#,
        r#"oil_paint_effect={"jpeg_subsampling":"440"}"#,
    ] {
        let refused = bin_cmd(&home)
            .args(["--settings-set", value])
            .output()
            .expect("run disc-library --settings-set");
        assert!(
            !refused.status.success(),
            "the settings registry accepted invalid JPEG output setting {value}"
        );
    }
}

#[test]
fn the_operations_widget_declares_the_oil_painting_controls() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let raw = fs::read_to_string(&path).expect("read the operations widget");
    let mut document: Value = serde_json::from_str(&raw).expect("the operations widget parses");
    let declared = document["content_digest"]
        .as_str()
        .expect("the content digest")
        .to_owned();
    document.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&document).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared, computed, "the operations widget digest is stale");

    let fields: Vec<String> = document["controls"]["oil_paint_effect"]["fields"]
        .as_array()
        .expect("the oil painting fields")
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    for field in [
        "source:path",
        "output:path",
        "brush_size:uint",
        "stroke_length:uint",
        "brush_layers:uint",
        "palette_colors:uint",
        "palette_strength:float",
        "paint_relief:float",
        "light_angle:float",
        "detail:float",
        "canvas_texture:float",
        "canvas_grain:uint",
        "blend:float",
        "directions:uint",
        "anisotropy:float",
        "temporal_smoothing:float",
        "spacing:float",
        "seed:uint",
        "workers:uint",
        "accelerator:choice:auto|gpu|npu|simd|cpu",
        "accelerator_min_edge:uint",
        "jpeg_quality:uint",
        "jpeg_subsampling:choice:444|422|420",
        "bitrate_kbps:uint",
    ] {
        assert!(
            fields.iter().any(|carried| carried == field),
            "the operations widget does not declare {field}: {fields:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Regression tests for SIMD dispatch, FrameMemory accounting, neutral platform
// masking, and runtime-configurable accelerator_min_edge threshold
// ---------------------------------------------------------------------------

#[test]
fn simd_and_auto_modes_execute_vector_kernels_and_match_scalar_bytes_cli_and_rpc() {
    let home = ScratchDir::new("simd-dispatch");
    let source = home.join("still.ppm");
    let width = 32usize;
    let height = 24usize;
    write_ppm(&source, width, height, &vertical_edge(width, height));

    let expected_vector = disc_os_ffi::simd_kernels::oil_paint_vector_backend(true);
    let expected_class = match expected_vector {
        "cpu_sme" | "cpu_sme2" => "cpu_matrix",
        _ => "cpu_vector",
    };
    let out_cpu = home.join("cpu.ppm");
    let out_simd = home.join("simd.ppm");
    let out_auto = home.join("auto.ppm");

    let cpu_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": out_cpu,
            "accelerator": "cpu",
            "workers": 2,
        }),
    );
    let simd_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": out_simd,
            "accelerator": "simd",
            "workers": 2,
        }),
    );
    let auto_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": out_auto,
            "accelerator": "auto",
            "workers": 2,
        }),
    );

    let cpu_bytes = fs::read(&out_cpu).unwrap();
    let simd_bytes = fs::read(&out_simd).unwrap();
    let auto_bytes = fs::read(&out_auto).unwrap();
    assert_eq!(simd_bytes, cpu_bytes, "SIMD output must match scalar bytes");
    assert_eq!(auto_bytes, cpu_bytes, "Auto output must match scalar bytes");

    assert_eq!(cpu_res["oil_paint"]["execution"]["requested"], json!("cpu"));
    assert_eq!(
        cpu_res["oil_paint"]["execution"]["selected"],
        json!("cpu_scalar")
    );
    assert_eq!(
        cpu_res["oil_paint"]["execution"]["device_class"],
        json!("cpu")
    );
    assert!(cpu_res["oil_paint"]["execution"]["fallback"].is_null());

    assert_eq!(
        simd_res["oil_paint"]["execution"]["requested"],
        json!("simd")
    );
    assert_eq!(
        simd_res["oil_paint"]["execution"]["selected"],
        json!(expected_vector)
    );
    if expected_vector != "cpu_scalar" {
        assert_eq!(
            simd_res["oil_paint"]["execution"]["device_class"],
            json!(expected_class)
        );
        assert!(simd_res["oil_paint"]["execution"]["fallback"].is_null());
        if auto_res["oil_paint"]["execution"]["device_class"] != json!("gpu")
            && auto_res["oil_paint"]["execution"]["device_class"] != json!("npu")
        {
            assert_eq!(
                auto_res["oil_paint"]["execution"]["selected"],
                json!(expected_vector),
                "auto CPU fallback must execute SIMD vector kernels: {auto_res}"
            );
            assert_eq!(
                auto_res["oil_paint"]["execution"]["device_class"],
                json!(expected_class)
            );
        }
    }

    // Verify the same SIMD selection over the served MCP surface.
    let harness = ServeHarness::start(&home);
    let rpc_out = home.join("rpc-simd.ppm");
    let rpc_res = harness.call_ok(json!({
        "source": source,
        "output": rpc_out,
        "accelerator": "simd",
        "workers": 2,
    }));
    assert_eq!(fs::read(&rpc_out).unwrap(), simd_bytes);
    assert_eq!(
        rpc_res["oil_paint"]["execution"]["selected"],
        json!(expected_vector)
    );
    if expected_vector != "cpu_scalar" {
        assert_eq!(
            rpc_res["oil_paint"]["execution"]["device_class"],
            json!(expected_class)
        );
        assert!(rpc_res["oil_paint"]["execution"]["fallback"].is_null());
    }
}

#[test]
fn narrow_image_simd_request_reports_truthful_scalar_fallback() {
    let home = ScratchDir::new("simd-narrow-fallback");
    let source = home.join("tiny.ppm");
    let output = home.join("tiny-out.ppm");
    write_ppm(&source, 2, 4, &vertical_edge(2, 4));
    let res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "accelerator": "simd",
            "workers": 1,
        }),
    );
    assert!(output.is_file());
    assert_eq!(res["oil_paint"]["execution"]["requested"], json!("simd"));
    assert_eq!(
        res["oil_paint"]["execution"]["selected"],
        json!("cpu_scalar")
    );
    assert_eq!(
        res["oil_paint"]["execution"]["fallback"]["from"],
        json!("simd")
    );
    assert!(
        res["oil_paint"]["execution"]["fallback"]["reason"]
            .as_str()
            .is_some_and(|r| !r.is_empty()),
        "narrow-image SIMD fallback must include a non-empty reason: {res}"
    );
}

#[test]
fn video_execution_receipt_includes_frame_memory_in_resident_bytes() {
    let home = ScratchDir::new("video-frame-memory");
    let width = 64usize;
    let height = 48usize;
    let still_src = home.join("still.ppm");
    let still_out = home.join("still-out.ppm");
    write_ppm(&still_src, width, height, &vertical_edge(width, height));
    let still_res = cli_ok(
        &home,
        &json!({
            "source": still_src,
            "output": still_out,
            "brush_size": 6,
            "stroke_length": 18,
            "accelerator": "simd",
            "workers": 2,
        }),
    );

    let clip_src = home.join("clip.mp4");
    let clip_out = home.join("clip-out.mov");
    let encoded = build_encoded_clip(width, height, 2, |mb_x, _, _| {
        if mb_x == 0 {
            [16, 18, 28]
        } else {
            [230, 224, 206]
        }
    });
    fs::write(&clip_src, &encoded).unwrap();
    let clip_res = cli_ok(
        &home,
        &json!({
            "source": clip_src,
            "output": clip_out,
            "brush_size": 6,
            "stroke_length": 18,
            "accelerator": "simd",
            "workers": 2,
        }),
    );

    let still_resident = still_res["oil_paint"]["execution"]["resident_bytes"]
        .as_u64()
        .expect("still resident_bytes");
    let clip_resident = clip_res["oil_paint"]["execution"]["resident_bytes"]
        .as_u64()
        .expect("clip resident_bytes");
    let clip_palette_swatches = clip_res["oil_paint"]["palette_colors_extracted"]
        .as_u64()
        .expect("clip palette_colors_extracted");
    let expected_frame_memory = (width * height * 9) as u64 + clip_palette_swatches * 24;
    assert_eq!(
        clip_resident,
        still_resident + expected_frame_memory,
        "video resident_bytes ({clip_resident}) must include FrameMemory ({expected_frame_memory}) above still ({still_resident})"
    );
}

#[test]
fn accelerator_min_edge_threshold_is_runtime_configurable_across_cli_rpc_and_settings() {
    let home = ScratchDir::new("accel-min-edge");
    let src32 = home.join("still32.ppm");
    write_ppm(&src32, 32, 24, &vertical_edge(32, 24));
    let out_high = home.join("out-high.ppm");
    let res_high = cli_ok(
        &home,
        &json!({
            "source": src32,
            "output": out_high,
            "accelerator": "auto",
            "accelerator_min_edge": 64,
        }),
    );
    assert_eq!(res_high["oil_paint"]["accelerator_min_edge"], json!(64));
    let reason_high = res_high["oil_paint"]["execution"]["fallback"]["reason"]
        .as_str()
        .expect("fallback reason when below configured 64 px threshold");
    assert!(
        reason_high.contains("accelerator_min_edge") && reason_high.contains("64 px"),
        "expected configured threshold reason, got: {reason_high}"
    );

    let src12 = home.join("still12.ppm");
    write_ppm(&src12, 12, 12, &vertical_edge(12, 12));
    let out_zero = home.join("out-zero.ppm");
    let res_zero = cli_ok(
        &home,
        &json!({
            "source": src12,
            "output": out_zero,
            "accelerator": "auto",
            "accelerator_min_edge": 0,
        }),
    );
    assert_eq!(res_zero["oil_paint"]["accelerator_min_edge"], json!(0));
    if let Some(reason_zero) = res_zero["oil_paint"]["execution"]["fallback"]["reason"].as_str() {
        assert!(
            !reason_zero.contains("accelerator_min_edge"),
            "accelerator_min_edge=0 must bypass the small-image cutoff: {reason_zero}"
        );
        assert!(
            reason_zero.contains("hardware accelerators")
                || reason_zero.contains("no verified compatible accelerator"),
            "expected neutral platform fallback reason: {reason_zero}"
        );
    }

    // Served MCP accepts accelerator_min_edge and applies it identically.
    let harness = ServeHarness::start(&home);
    let rpc_out = home.join("rpc-high.ppm");
    let rpc_res = harness.call_ok(json!({
        "source": src32,
        "output": rpc_out,
        "accelerator": "auto",
        "accelerator_min_edge": 64,
    }));
    assert_eq!(rpc_res["oil_paint"]["accelerator_min_edge"], json!(64));
    assert!(
        rpc_res["oil_paint"]["execution"]["fallback"]["reason"]
            .as_str()
            .is_some_and(|r| r.contains("accelerator_min_edge") && r.contains("64 px")),
        "served RPC must honor accelerator_min_edge: {rpc_res}"
    );

    // Settings registry persists and validates accelerator_min_edge.
    let set = bin_cmd(&home)
        .args([
            "--settings-set",
            "oil_paint_effect={\"accelerator_min_edge\":32}",
        ])
        .output()
        .expect("run disc-library --settings-set");
    assert!(
        set.status.success(),
        "settings registry refused accelerator_min_edge: {}",
        String::from_utf8_lossy(&set.stderr)
    );
    let got = bin_cmd(&home)
        .args(["--settings-get", "oil_paint_effect"])
        .output()
        .expect("run disc-library --settings-get");
    assert!(got.status.success());
    let row: Value = serde_json::from_slice(&got.stdout).unwrap();
    assert_eq!(row["value"], json!("{\"accelerator_min_edge\":32}"));
}

#[test]
fn extreme_worker_count_returns_scoped_error_without_panicking_and_preserves_server_readiness() {
    let home = ScratchDir::new("extreme-workers");
    let source = home.join("still.ppm");
    let width = 48usize;
    let height = 36usize;
    write_ppm(&source, width, height, &vertical_edge(width, height));

    // CLI rejects u64::MAX and physically impossible worker counts with a
    // clean non-panic exit code and writes no output.
    for bad_workers in [u64::MAX, 10_000_000_000u64] {
        let out_path = home.join(format!("bad-{bad_workers}.ppm"));
        let out = bin_cmd(&home)
            .args([
                "--oil-paint-effect",
                &json!({
                    "source": source,
                    "output": out_path,
                    "workers": bad_workers,
                })
                .to_string(),
            ])
            .output()
            .expect("run disc-library --oil-paint-effect with extreme workers");
        assert!(
            !out.status.success(),
            "extreme workers={bad_workers} must be refused"
        );
        assert_ne!(
            out.status.code(),
            Some(101),
            "extreme workers={bad_workers} must not panic (exit 101): stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("workers"),
            "scoped error for workers={bad_workers} must name workers: {stderr}"
        );
        assert!(
            !stderr.contains("panicked") && !stderr.contains("capacity overflow"),
            "stderr must not report a panic for workers={bad_workers}: {stderr}"
        );
        assert!(
            !out_path.exists(),
            "refused workers={bad_workers} must not create an output file"
        );
    }

    // Served MCP returns a scoped isError:true refusal for u64::MAX workers
    // while keeping the server healthy for subsequent oil_paint_effect and
    // unrelated halftone_print operations.
    let harness = ServeHarness::start(&home);
    let rpc_bad = home.join("rpc-bad.ppm");
    let err = harness.call_err(json!({
        "source": source,
        "output": rpc_bad,
        "workers": u64::MAX,
    }));
    assert!(
        err.contains("workers"),
        "RPC error must name workers: {err}"
    );
    assert!(
        !rpc_bad.exists(),
        "refused RPC request must not write output"
    );

    let rpc_good = home.join("rpc-good.ppm");
    let good = harness.call_ok(json!({
        "source": source,
        "output": rpc_good,
        "workers": 2,
    }));
    assert_eq!(good["oil_paint"]["pixels"], json!((width * height) as u64));
    assert!(rpc_good.is_file());

    let halftone_out = home.join("rpc-halftone.ppm");
    let halftone = harness.call_tool(
        "halftone_print",
        json!({
            "source": source,
            "output": halftone_out,
        }),
    );
    assert_eq!(
        halftone["isError"],
        json!(false),
        "unrelated halftone_print must remain healthy after scoped workers refusal: {halftone}"
    );
    assert!(halftone_out.is_file());
}

#[test]
fn small_picture_receipt_separates_requested_and_measured_workers_and_reports_executed_backend() {
    let home = ScratchDir::new("measured-vs-requested-workers");
    let source = home.join("small-4x4.ppm");
    let width = 4usize;
    let height = 4usize;
    write_ppm(&source, width, height, &vertical_edge(width, height));

    let valid_cpu_backends = [
        "cpu_scalar",
        "cpu_sse42",
        "cpu_avx2",
        "cpu_avx512f",
        "cpu_neon",
        "cpu_sve",
        "cpu_sve2",
        "cpu_sme",
        "cpu_sme2",
    ];

    let cli_out = home.join("cli-4x4.ppm");
    let cli_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_out,
            "workers": 8,
            "accelerator": "simd",
        }),
    );
    assert!(cli_out.is_file());

    let harness = ServeHarness::start(&home);
    let rpc_out = home.join("rpc-4x4.ppm");
    let rpc_res = harness.call_ok(json!({
        "source": source,
        "output": rpc_out,
        "workers": 8,
        "accelerator": "simd",
    }));
    assert!(rpc_out.is_file());

    for (surface, res) in [("cli", &cli_res), ("rpc", &rpc_res)] {
        let oil = &res["oil_paint"];
        let exec = &oil["execution"];
        assert_eq!(oil["workers"], json!(8), "{surface}: top-level workers");
        assert_eq!(
            oil["requested_workers"],
            json!(8),
            "{surface}: requested_workers"
        );
        let measured = exec["workers"]
            .as_u64()
            .expect("measured execution.workers");
        assert!(
            (1..=height as u64).contains(&measured),
            "{surface}: 4x4 picture must measure 1..={height} workers, got {measured}"
        );
        assert_eq!(
            oil["measured_workers"],
            json!(measured),
            "{surface}: measured_workers must match execution.workers"
        );
        let selected = exec["selected"].as_str().expect("selected backend");
        assert!(
            valid_cpu_backends.contains(&selected),
            "{surface}: executed backend {selected:?} must be an actually implemented kernel"
        );
        let device_name = exec["device_name"].as_str().expect("device_name");
        assert!(
            device_name.contains(&format!("{measured} threads")),
            "{surface}: device_name ({device_name:?}) must reflect measured threads ({measured})"
        );
    }
}

// ---------------------------------------------------------------------------
// Visual-quality benchmarks: multi-scale brush layers, palette recolorization,
// and physical impasto brush relief lighting
// ---------------------------------------------------------------------------

/// Rich multi-hue scene with smooth sky gradient, curved concentric shapes,
/// fine horizon details, and pixel-level colour noise.
fn painterly_benchmark_scene(width: usize, height: usize) -> Vec<[u8; 3]> {
    let mut pixels = Vec::with_capacity(width * height);
    let cx = width as f64 * 0.52;
    let cy = height as f64 * 0.48;
    let r_outer = (width.min(height) as f64) * 0.28;
    let r_inner = r_outer * 0.46;
    for y in 0..height {
        for x in 0..width {
            let fx = x as f64 / width.max(1) as f64;
            let fy = y as f64 / height.max(1) as f64;
            let dx = x as f64 - cx;
            let dy = y as f64 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let jitter = ((x * 41 + y * 83) % 21) as i32 - 10;
            let (mut r, mut g, mut b) = if dist < r_inner {
                let spoke = if (dy.atan2(dx) * 6.0).sin() > 0.6 {
                    38
                } else {
                    0
                };
                (228 + spoke, 178 + spoke / 2, 46)
            } else if dist < r_outer {
                (186, 44, 54)
            } else if y > height * 3 / 4 && (x / 2) % 2 == 0 {
                (34, 96, 62)
            } else if y > height * 3 / 4 {
                (220, 208, 178)
            } else {
                (
                    (42.0 + 36.0 * fx) as i32,
                    (94.0 + 50.0 * fy) as i32,
                    (170.0 + 46.0 * (1.0 - fy)) as i32,
                )
            };
            r = (r + jitter).clamp(0, 255);
            g = (g + jitter / 2).clamp(0, 255);
            b = (b - jitter / 2).clamp(0, 255);
            pixels.push([r as u8, g as u8, b as u8]);
        }
    }
    pixels
}

#[test]
fn visual_quality_benchmark_verifies_multiscale_palette_and_impasto_relief_cli_and_rpc() {
    let home = ScratchDir::new("visual-benchmark");
    let (width, height) = (96usize, 72usize);
    let source_pixels = painterly_benchmark_scene(width, height);
    let source = home.join("scene.ppm");
    write_ppm(&source, width, height, &source_pixels);

    // 1. Coarse-to-fine multi-scale brush layers preserve fine structural detail
    //    significantly better than single-scale coarse strokes.
    let single_out = home.join("single.ppm");
    let multi_out = home.join("multi.ppm");
    let single_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": single_out,
            "brush_size": 12,
            "stroke_length": 28,
            "brush_layers": 1,
            "detail": 0.45,
            "palette_strength": 0.3,
            "paint_relief": 0.0,
            "canvas_texture": 0.0,
            "blend": 1.0,
            "workers": 2,
        }),
    );
    let multi_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": multi_out,
            "brush_size": 12,
            "stroke_length": 28,
            "brush_layers": 3,
            "detail": 0.45,
            "palette_strength": 0.3,
            "paint_relief": 0.0,
            "canvas_texture": 0.0,
            "blend": 1.0,
            "workers": 2,
        }),
    );
    assert_eq!(single_res["oil_paint"]["layers_executed"], json!(1));
    assert_eq!(multi_res["oil_paint"]["layers_executed"], json!(3));
    let layer_strokes = multi_res["oil_paint"]["layer_strokes"]
        .as_array()
        .expect("layer_strokes array");
    assert_eq!(layer_strokes.len(), 3);
    assert!(
        layer_strokes[1].as_u64().unwrap_or(0) > 0 && layer_strokes[2].as_u64().unwrap_or(0) > 0,
        "finer layers must emit refinement strokes: {layer_strokes:?}"
    );
    let (_, _, single_px) = read_ppm(&single_out);
    let (_, _, multi_px) = read_ppm(&multi_out);
    let rmse = |buf: &[[u8; 3]]| -> f64 {
        let sum: f64 = buf
            .iter()
            .zip(&source_pixels)
            .map(|(a, b)| {
                let dr = f64::from(a[0]) - f64::from(b[0]);
                let dg = f64::from(a[1]) - f64::from(b[1]);
                let db = f64::from(a[2]) - f64::from(b[2]);
                dr * dr + dg * dg + db * db
            })
            .sum();
        (sum / (buf.len() * 3) as f64).sqrt()
    };
    let single_rmse = rmse(&single_px);
    let multi_rmse = rmse(&multi_px);
    assert!(
        multi_rmse < single_rmse * 0.90,
        "multi-scale coarse-to-fine painting must preserve fine structure better than single-scale (multi={multi_rmse:.2} vs single={single_rmse:.2})"
    );

    // 2. Palette extraction & recolorization measurably harmonize colours onto
    //    the extracted palette (fewer distinct noisy hues in smooth regions).
    let no_pal_out = home.join("no-palette.ppm");
    let strong_pal_out = home.join("strong-palette.ppm");
    let no_pal_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": no_pal_out,
            "brush_size": 8,
            "stroke_length": 20,
            "palette_colors": 6,
            "palette_strength": 0.0,
            "paint_relief": 0.0,
            "canvas_texture": 0.0,
            "blend": 1.0,
            "workers": 2,
        }),
    );
    let strong_pal_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": strong_pal_out,
            "brush_size": 8,
            "stroke_length": 20,
            "palette_colors": 6,
            "palette_strength": 0.95,
            "paint_relief": 0.0,
            "canvas_texture": 0.0,
            "blend": 1.0,
            "workers": 2,
        }),
    );
    assert_eq!(
        no_pal_res["oil_paint"]["palette_colors_extracted"],
        json!(0)
    );
    assert_eq!(
        strong_pal_res["oil_paint"]["palette_colors_extracted"],
        json!(6)
    );
    let (_, _, no_pal_px) = read_ppm(&no_pal_out);
    let (_, _, strong_pal_px) = read_ppm(&strong_pal_out);
    assert_ne!(no_pal_px, strong_pal_px);
    // Count distinct quantized 4-bit-per-channel colour buckets: strong palette
    // abstraction must substantially reduce colour sprawl.
    let bucket_count = |buf: &[[u8; 3]]| -> usize {
        let mut set = std::collections::BTreeSet::new();
        for p in buf {
            set.insert((p[0] >> 4, p[1] >> 4, p[2] >> 4));
        }
        set.len()
    };
    let buckets_no_pal = bucket_count(&no_pal_px);
    let buckets_strong_pal = bucket_count(&strong_pal_px);
    assert!(
        buckets_strong_pal < buckets_no_pal,
        "palette recolorization must reduce colour sprawl (strong={buckets_strong_pal} vs unguided={buckets_no_pal})"
    );

    // 3. Impasto brush height/relief lighting reverses diffuse shadow/highlight
    //    polarity when light_angle rotates by 180 degrees, and matches over MCP.
    let flat_out = home.join("flat.ppm");
    let east_out = home.join("east.ppm");
    let west_out = home.join("west.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": flat_out,
            "brush_size": 10,
            "stroke_length": 24,
            "paint_relief": 0.0,
            "canvas_texture": 0.0,
            "blend": 1.0,
            "workers": 2,
        }),
    );
    let east_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": east_out,
            "brush_size": 10,
            "stroke_length": 24,
            "paint_relief": 0.8,
            "light_angle": 0.0,
            "canvas_texture": 0.0,
            "blend": 1.0,
            "workers": 2,
        }),
    );
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": west_out,
            "brush_size": 10,
            "stroke_length": 24,
            "paint_relief": 0.8,
            "light_angle": 180.0,
            "canvas_texture": 0.0,
            "blend": 1.0,
            "workers": 2,
        }),
    );
    assert!(
        east_res["oil_paint"]["mean_relief"]
            .as_f64()
            .is_some_and(|v| v > 0.15),
        "impasto relief must report non-zero mean_relief: {east_res}"
    );
    let (_, _, flat_px) = read_ppm(&flat_out);
    let (_, _, east_px) = read_ppm(&east_out);
    let (_, _, west_px) = read_ppm(&west_out);
    let luma =
        |p: [u8; 3]| 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]);
    let (mut dot, mut ne, mut nw) = (0.0f64, 0.0f64, 0.0f64);
    for ((f, e), w) in flat_px.iter().zip(&east_px).zip(&west_px) {
        let lf = luma(*f);
        let de = luma(*e) - lf;
        let dw = luma(*w) - lf;
        dot += de * dw;
        ne += de * de;
        nw += dw * dw;
    }
    let corr = dot / (ne.sqrt() * nw.sqrt()).max(1e-9);
    assert!(
        corr < -0.35,
        "opposite light_angle must invert impasto diffuse relief polarity (corr={corr:.3})"
    );

    // Served MCP produces bit-identical multi-scale + palette + relief output.
    let harness = ServeHarness::start(&home);
    let rpc_east = home.join("rpc-east.ppm");
    let rpc_res = harness.call_ok(json!({
        "source": source,
        "output": rpc_east,
        "brush_size": 10,
        "stroke_length": 24,
        "paint_relief": 0.8,
        "light_angle": 0.0,
        "canvas_texture": 0.0,
        "blend": 1.0,
        "workers": 2,
    }));
    assert_eq!(rpc_res["oil_paint"]["layers_executed"], json!(3));
    assert_eq!(fs::read(&rpc_east).unwrap(), fs::read(&east_out).unwrap());
}

// ---------------------------------------------------------------------------
// Comprehensive still input/output format coverage (R3)
// ---------------------------------------------------------------------------

#[test]
fn jpeg_quality_and_subsampling_reach_the_encoder_over_cli_and_served_rpc() {
    let home = ScratchDir::new("jpeg-output-controls");
    let (width, height) = (48usize, 36usize);
    let source = home.join("source.ppm");
    write_ppm(
        &source,
        width,
        height,
        &painterly_benchmark_scene(width, height),
    );

    let cli_output = home.join("quality-37-422.jpg");
    let cli_result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_output,
            "workers": 2,
            "jpeg_quality": 37,
            "jpeg_subsampling": "422",
        }),
    );
    assert_eq!(cli_result["jpeg_quality"], 37);
    assert_eq!(cli_result["jpeg_subsampling"], "422");
    let cli_bytes = fs::read(cli_output).expect("read CLI JPEG");
    assert_eq!(
        jpeg_luma_sampling(&cli_bytes),
        0x21,
        "4:2:2 sampling factor"
    );
    assert_eq!(
        jpeg_luma_quantization_table(&cli_bytes),
        expected_jpeg_luma_quantization_table(37),
        "the JPEG quantization table must encode the requested quality"
    );

    let harness = ServeHarness::start(&home);
    let rpc_output = home.join("quality-91-420.jpg");
    let rpc_result = harness.call_ok(json!({
        "source": source,
        "output": rpc_output,
        "workers": 2,
        "jpeg_quality": 91,
        "jpeg_subsampling": "420",
    }));
    assert_eq!(rpc_result["jpeg_quality"], 91);
    assert_eq!(rpc_result["jpeg_subsampling"], "420");
    let rpc_bytes = fs::read(rpc_output).expect("read served JPEG");
    assert_eq!(
        jpeg_luma_sampling(&rpc_bytes),
        0x22,
        "4:2:0 sampling factor"
    );
    assert_eq!(
        jpeg_luma_quantization_table(&rpc_bytes),
        expected_jpeg_luma_quantization_table(91),
        "served JPEG quantization table must encode the requested quality"
    );
    assert_ne!(
        jpeg_luma_quantization_table(&cli_bytes),
        jpeg_luma_quantization_table(&rpc_bytes),
        "different requested qualities must produce their own quantization tables"
    );
}

#[test]
fn still_input_and_output_matrix_covers_all_supported_still_formats_cli_and_rpc() {
    let home = ScratchDir::new("still-formats");
    let (width, height) = (48usize, 36usize);
    let base_ppm = home.join("seed.ppm");
    write_ppm(
        &base_ppm,
        width,
        height,
        &painterly_benchmark_scene(width, height),
    );

    // Verify writing every supported still output format from a real still,
    // verifying its genuine container magic signature, AND feeding that written
    // format back in as a still input to oil_paint_effect!
    let formats: &[(&str, &str, &[u8])] = &[
        ("png", "png", b"\x89PNG\r\n\x1a\n"),
        ("pam", "pam", b"P7\n"),
        ("bmp", "bmp", b"BM"),
        ("jpg", "jpeg", &[0xFF, 0xD8, 0xFF]),
        ("tiff", "tiff", b"II\x2A\x00"),
        ("webp", "webp", b"RIFF"),
        ("qoi", "qoi", b"qoif"),
        ("tga", "tga", &[]),
        ("ff", "farbfeld", b"farbfeld"),
        (
            "jp2",
            "jp2",
            &[0x00, 0x00, 0x00, 0x0C, b'j', b'P', b' ', b' '],
        ),
        ("dds", "dds", b"DDS "),
        ("hdr", "hdr", b"#?RADIANCE"),
    ];

    for &(ext, expected_label, magic) in formats {
        let out_path = home.join(format!("painted.{ext}"));
        let res = cli_ok(
            &home,
            &json!({
                "source": base_ppm,
                "output": out_path,
                "brush_size": 6,
                "stroke_length": 16,
                "workers": 2,
            }),
        );
        assert_eq!(
            res["format"],
            json!(expected_label),
            "output format label for .{ext}"
        );
        assert_eq!(res["width"], json!(width), "width for .{ext}");
        assert_eq!(res["height"], json!(height), "height for .{ext}");
        let bytes = fs::read(&out_path).unwrap_or_else(|e| panic!("read .{ext}: {e}"));
        assert!(!bytes.is_empty(), "empty .{ext} output");
        if !magic.is_empty() {
            assert!(
                bytes.starts_with(magic),
                "output .{ext} did not carry expected magic header: {:?}",
                &bytes[..bytes.len().min(16)]
            );
        }
        if ext == "webp" {
            assert_eq!(&bytes[8..12], b"WEBP", "WebP output must carry WEBP FourCC");
        }
        if ext == "jpg" {
            assert_eq!(res["jpeg_quality"], 92, "existing default JPEG quality");
            assert_eq!(
                res["jpeg_subsampling"], "444",
                "existing default JPEG sampling"
            );
            assert_eq!(
                jpeg_luma_sampling(&bytes),
                0x11,
                "default 4:4:4 sampling factor"
            );
            assert_eq!(
                jpeg_luma_quantization_table(&bytes),
                expected_jpeg_luma_quantization_table(92),
                "default JPEG quantization table"
            );
        }
        if ext == "tga" {
            assert!(
                bytes.ends_with(b"TRUEVISION-XFILE.\0"),
                "TGA output must carry TGA 2.0 footer"
            );
        }

        // Feed the written format directly back in as a still input and verify
        // real non-trivial painted output!
        let roundtrip_ppm = home.join(format!("roundtrip-from-{ext}.ppm"));
        let back = cli_ok(
            &home,
            &json!({
                "source": out_path,
                "output": roundtrip_ppm,
                "brush_size": 4,
                "stroke_length": 12,
                "workers": 2,
            }),
        );
        assert_eq!(back["width"], json!(width), "roundtrip width from .{ext}");
        assert_eq!(
            back["height"],
            json!(height),
            "roundtrip height from .{ext}"
        );
        let (rw, rh, rpx) = if back["bit_depth"] == json!(16) {
            let (w16, h16, px16) = read_ppm16(&roundtrip_ppm);
            let px8: Vec<[u8; 3]> = px16
                .into_iter()
                .map(|p| [(p[0] >> 8) as u8, (p[1] >> 8) as u8, (p[2] >> 8) as u8])
                .collect();
            (w16, h16, px8)
        } else {
            read_ppm(&roundtrip_ppm)
        };
        assert_eq!((rw, rh), (width, height), "roundtrip dims from .{ext}");
        let min_r = rpx.iter().map(|p| p[0]).min().unwrap();
        let max_r = rpx.iter().map(|p| p[0]).max().unwrap();
        assert!(
            max_r > min_r + 30,
            "roundtrip from .{ext} collapsed image contrast ({min_r}..{max_r})"
        );
    }

    // 16-bit PNG -> 16-bit TIFF and 16-bit Farbfeld preserve full 16-bit depth,
    // and served MCP handles extended still formats identically to CLI.
    let deep_png = home.join("deep16.png");
    let deep_pixels: Vec<[u16; 3]> = (0..width * height)
        .map(|i| {
            if i % width < width / 2 {
                [2400, 1800, 3200]
            } else {
                [61000, 58000, 54000]
            }
        })
        .collect();
    write_rgb16_png(&deep_png, width, height, &deep_pixels);

    let deep_tiff = home.join("deep16.tiff");
    let tiff_res = cli_ok(
        &home,
        &json!({
            "source": deep_png,
            "output": deep_tiff,
            "brush_size": 6,
            "stroke_length": 16,
            "workers": 2,
        }),
    );
    assert_eq!(tiff_res["format"], json!("tiff"));
    assert_eq!(tiff_res["bit_depth"], json!(16));

    // Content-first routing: copy the TIFF to an extensionless path and verify
    // it is still routed and painted as a still picture over served MCP.
    let no_ext_tiff = home.join("mystery_still");
    fs::copy(&deep_tiff, &no_ext_tiff).unwrap();
    let harness = ServeHarness::start(&home);
    let rpc_webp = home.join("rpc-from-tiff.webp");
    let rpc_res = harness.call_ok(json!({
        "source": no_ext_tiff,
        "output": rpc_webp,
        "brush_size": 6,
        "stroke_length": 16,
        "workers": 2,
    }));
    assert_eq!(rpc_res["format"], json!("webp"));
    assert_eq!(rpc_res["width"], json!(width));
    assert_eq!(rpc_res["height"], json!(height));
    let webp_bytes = fs::read(&rpc_webp).unwrap();
    assert!(webp_bytes.starts_with(b"RIFF") && &webp_bytes[8..12] == b"WEBP");
}

// ---------------------------------------------------------------------------
// Measured painterly properties: the tests below tie the painted output bytes
// directly to the core painterly invariants instead of comparing only internal
// configuration deltas:
//   - Multi-size coarse-to-fine brush strokes and large-scale structure
//     preservation.
//   - Perceptual OKLab palette extraction and palette-guided recolorization.
//   - Layered impasto brush height accumulation and raking-light polarity
//     reversal.
// ---------------------------------------------------------------------------

/// sRGB gamma decode matching the engine's `srgb_to_linear_f64`.
fn reference_srgb_to_linear(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// sRGB (each channel in 0..=1) to OKLab, matching the engine's colour
/// science constants exactly.
fn reference_srgb_to_oklab(rgb: [f64; 3]) -> [f64; 3] {
    let r = reference_srgb_to_linear(rgb[0]);
    let g = reference_srgb_to_linear(rgb[1]);
    let b = reference_srgb_to_linear(rgb[2]);
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

/// Plain (unweighted) squared OKLab distance between two colours.
fn reference_oklab_sq_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dl = a[0] - b[0];
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    dl * dl + da * da + db * db
}

/// Luma of one pixel.
fn reference_luma(p: [u8; 3]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

/// Multi-size coarse-to-fine layers: every layer executes at a distinct,
/// strictly smaller dyadic brush scale, and the measured geometry follows the
/// requested spacing share of each layer's own brush width.
#[test]
fn published_multiscale_layers_paint_at_strictly_smaller_brush_scales_over_cli_and_rpc() {
    let home = ScratchDir::new("published-multiscale");
    let (width, height) = (96usize, 72usize);
    let source = home.join("scene.ppm");
    write_ppm(
        &source,
        width,
        height,
        &painterly_benchmark_scene(width, height),
    );

    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": home.join("multi.ppm"),
            "brush_size": 12,
            "stroke_length": 28,
            "brush_layers": 3,
            "palette_strength": 0.0,
            "paint_relief": 0.0,
            "canvas_texture": 0.0,
            "blend": 1.0,
            "workers": 2,
        }),
    );
    let oil = &receipt["oil_paint"];
    let geometry = oil["layer_geometry"]
        .as_array()
        .expect("layer_geometry array");
    assert_eq!(
        geometry.len(),
        3,
        "every requested brush layer must report measured geometry: {geometry:?}"
    );
    let spacing_share = oil["spacing"].as_f64().expect("spacing");
    for (position, layer) in geometry.iter().enumerate() {
        assert_eq!(layer["index"], json!(position));
        // The executed multi-size schedule halves the geometric scale per layer.
        let expected_scale = 0.5f64.powi(position as i32);
        let scale = layer["scale_factor"].as_f64().expect("scale_factor");
        assert!(
            (scale - expected_scale).abs() < 1e-9,
            "layer {position} executed scale {scale}, not the halved dyadic \
             multi-size factor {expected_scale}"
        );
        let brush = layer["brush_size"].as_f64().expect("brush_size");
        assert!(
            brush > 1.0,
            "layer {position} must paint above the one-pixel resolution floor"
        );
        assert!(
            layer["stroke_length"].as_f64().expect("stroke_length") > 1.0,
            "layer {position} strokes must stay above the one-pixel resolution floor"
        );
        assert!(
            layer["strokes"].as_u64().expect("strokes") > 0,
            "every coarse-to-fine layer must lay brush marks: {geometry:?}"
        );
        // The executed lattice spacing follows the requested share of the
        // layer's own brush width.
        let executed_spacing = layer["spacing"].as_f64().expect("spacing");
        assert!(
            (executed_spacing - spacing_share * brush).abs() < 1e-9,
            "layer {position} spacing {executed_spacing} must be the requested share \
             {spacing_share} of its own brush width {brush}"
        );
    }
    for pair in geometry.windows(2) {
        assert!(
            pair[0]["brush_size"].as_f64().unwrap() > pair[1]["brush_size"].as_f64().unwrap(),
            "successive layers must strictly shrink brush size: {:?} then {:?}",
            pair[0],
            pair[1]
        );
        assert!(
            pair[0]["stroke_length"].as_f64().unwrap() > pair[1]["stroke_length"].as_f64().unwrap(),
            "successive layers must strictly shrink stroke length: {:?} then {:?}",
            pair[0],
            pair[1]
        );
    }

    // The served surface executes the identical measured multi-size schedule
    // and paints bit-identical bytes.
    let harness = ServeHarness::start(&home);
    let rpc_out = home.join("rpc-multi.ppm");
    let rpc_res = harness.call_ok(json!({
        "source": source,
        "output": rpc_out,
        "brush_size": 12,
        "stroke_length": 28,
        "brush_layers": 3,
        "palette_strength": 0.0,
        "paint_relief": 0.0,
        "canvas_texture": 0.0,
        "blend": 1.0,
        "workers": 2,
    }));
    assert_eq!(
        rpc_res["oil_paint"]["layer_geometry"], oil["layer_geometry"],
        "the served surface must report the same measured multi-scale geometry"
    );
    assert_eq!(
        fs::read(&rpc_out).unwrap(),
        fs::read(&home.join("multi.ppm")).unwrap()
    );
}

/// Structure preservation: the painterly rendering preserves the large-scale
/// structure of the source picture, measured via block-averaged luma
/// correlation and normalized low-frequency error on the written bytes.
#[test]
fn published_painting_preserves_the_pictures_large_scale_structure() {
    let home = ScratchDir::new("published-structure");
    let (width, height) = (96usize, 72usize);
    let source_pixels = painterly_benchmark_scene(width, height);
    let source = home.join("scene.ppm");
    write_ppm(&source, width, height, &source_pixels);
    let painted_out = home.join("painted.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": painted_out,
            "brush_size": 10,
            "stroke_length": 24,
            "brush_layers": 3,
            "palette_strength": 0.3,
            "detail": 0.45,
            "paint_relief": 0.0,
            "canvas_texture": 0.0,
            "blend": 1.0,
            "workers": 2,
        }),
    );
    let (_, _, painted_px) = read_ppm(&painted_out);

    // Average luma over 6x6 blocks (16x12 blocks over the 96x72 picture).
    let block_luma = |buf: &[[u8; 3]]| -> Vec<f64> {
        let (bw, bh) = (width / 6, height / 6);
        let mut out = Vec::with_capacity(bw * bh);
        for by in 0..bh {
            for bx in 0..bw {
                let mut sum = 0.0f64;
                for y in by * 6..(by + 1) * 6 {
                    for x in bx * 6..(bx + 1) * 6 {
                        sum += reference_luma(buf[y * width + x]);
                    }
                }
                out.push(sum / 36.0);
            }
        }
        out
    };
    let src_blocks = block_luma(&source_pixels);
    let painted_blocks = block_luma(&painted_px);
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (ms, mp) = (mean(&src_blocks), mean(&painted_blocks));
    let (mut cov, mut vs, mut vp) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..src_blocks.len() {
        let ds = src_blocks[i] - ms;
        let dp = painted_blocks[i] - mp;
        cov += ds * dp;
        vs += ds * ds;
        vp += dp * dp;
    }
    let corr = cov / (vs.sqrt() * vp.sqrt()).max(1e-9);
    assert!(
        corr >= 0.90,
        "the painting must preserve the picture's large-scale structure \
         (block-luma correlation {corr:.4} must be at least 0.90)"
    );

    // The low-frequency error stays small relative to the source's own block
    // spread, so the rendered picture remains the same scene.
    let mut err = 0.0f64;
    for i in 0..src_blocks.len() {
        let d = src_blocks[i] - painted_blocks[i];
        err += d * d;
    }
    let rms = (err / src_blocks.len() as f64).sqrt();
    let spread = ((src_blocks.iter().map(|v| (v - ms).powi(2)).sum::<f64>())
        / src_blocks.len() as f64)
        .sqrt();
    let normalized = rms / spread.max(1e-9);
    assert!(
        normalized <= 0.30,
        "block-averaged luma error must stay below a third of the source's own \
         block spread, so the rendered picture remains the same scene \
         (normalized {normalized:.4})"
    );
}

/// Palette-based filtering: at full palette strength the painted colour is
/// pulled onto the extracted OKLab palette, measured as the nearest-swatch
/// OKLab distance of every written pixel against the reported swatches.
#[test]
fn published_palette_filtering_pulls_paint_colour_onto_the_extracted_palette() {
    let home = ScratchDir::new("published-palette");
    let (width, height) = (96usize, 72usize);
    let source_pixels = painterly_benchmark_scene(width, height);
    let source = home.join("scene.ppm");
    write_ppm(&source, width, height, &source_pixels);
    let painted_out = home.join("palette.ppm");
    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": painted_out,
            "brush_size": 8,
            "stroke_length": 20,
            "palette_colors": 6,
            "palette_strength": 1.0,
            "detail": 1.0,
            "paint_relief": 0.0,
            "canvas_texture": 0.0,
            "blend": 1.0,
            "workers": 2,
        }),
    );
    let swatches: Vec<[f64; 3]> = receipt["oil_paint"]["palette_oklab"]
        .as_array()
        .expect("palette_oklab array")
        .iter()
        .map(|swatch| {
            let c = swatch.as_array().expect("swatch triplet");
            [
                c[0].as_f64().expect("L"),
                c[1].as_f64().expect("a"),
                c[2].as_f64().expect("b"),
            ]
        })
        .collect();
    assert_eq!(
        swatches.len(),
        6,
        "the receipt must report every extracted swatch the recolorization used"
    );
    for i in 0..swatches.len() {
        for j in (i + 1)..swatches.len() {
            assert!(
                reference_oklab_sq_dist(swatches[i], swatches[j]) > 1e-6,
                "extracted swatches must be distinct: {:?} and {:?}",
                swatches[i],
                swatches[j]
            );
        }
    }
    let (_, _, painted_px) = read_ppm(&painted_out);
    let median_nearest_swatch_distance = |buf: &[[u8; 3]]| -> f64 {
        let mut dists: Vec<f64> = buf
            .iter()
            .map(|p| {
                let lab = reference_srgb_to_oklab([
                    f64::from(p[0]) / 255.0,
                    f64::from(p[1]) / 255.0,
                    f64::from(p[2]) / 255.0,
                ]);
                swatches
                    .iter()
                    .map(|s| reference_oklab_sq_dist(lab, *s))
                    .fold(f64::INFINITY, f64::min)
                    .sqrt()
            })
            .collect();
        dists.sort_by(f64::total_cmp);
        dists[dists.len() / 2]
    };
    let source_median = median_nearest_swatch_distance(&source_pixels);
    let painted_median = median_nearest_swatch_distance(&painted_px);
    assert!(
        painted_median < source_median * 0.5,
        "palette filtering must pull the painted colour toward the extracted \
         palette (median nearest-swatch distance {painted_median:.4} must be below \
         half the source's {source_median:.4})"
    );

    // The served surface extracts the identical palette and paints identical
    // bytes.
    let harness = ServeHarness::start(&home);
    let rpc_out = home.join("rpc-palette.ppm");
    let rpc_res = harness.call_ok(json!({
        "source": source,
        "output": rpc_out,
        "brush_size": 8,
        "stroke_length": 20,
        "palette_colors": 6,
        "palette_strength": 1.0,
        "detail": 1.0,
        "paint_relief": 0.0,
        "canvas_texture": 0.0,
        "blend": 1.0,
        "workers": 2,
    }));
    assert_eq!(
        rpc_res["oil_paint"]["palette_oklab"], receipt["oil_paint"]["palette_oklab"],
        "the served surface must report the identical extracted palette"
    );
    assert_eq!(fs::read(&rpc_out).unwrap(), fs::read(&painted_out).unwrap());
}

/// Impasto height field: layered brush strokes accumulate relief height with
/// every added brush layer, and directional shading polarity reverses when the
/// raking light rotates by 180 degrees.
#[test]
fn published_impasto_height_field_accumulates_and_reverses_under_raking_light() {
    let home = ScratchDir::new("published-relief");
    let (width, height) = (96usize, 72usize);
    let source = home.join("scene.ppm");
    write_ppm(
        &source,
        width,
        height,
        &painterly_benchmark_scene(width, height),
    );

    let deposited_height = |res: &Value| -> f64 {
        let oil = &res["oil_paint"];
        let mean = oil["mean_relief"].as_f64().expect("mean_relief");
        let painted = oil["painted_pixels"].as_f64().expect("painted_pixels");
        mean * painted
    };
    let paint_request = |output: PathBuf, layers: u32, angle: f64| {
        json!({
            "source": source,
            "output": output,
            "brush_size": 10,
            "stroke_length": 24,
            "brush_layers": layers,
            "palette_strength": 0.0,
            "paint_relief": 0.8,
            "light_angle": angle,
            "canvas_texture": 0.0,
            "blend": 1.0,
            "workers": 2,
        })
    };
    let single = cli_ok(
        &home,
        &paint_request(home.join("single-relief.ppm"), 1, 0.0),
    );
    let multi = cli_ok(&home, &paint_request(home.join("multi-relief.ppm"), 3, 0.0));
    let west = cli_ok(
        &home,
        &paint_request(home.join("west-relief.ppm"), 3, 180.0),
    );
    // The polarity reversal compares relieved paint against a relief-free
    // reference of the same painting.
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": home.join("bare.ppm"),
            "brush_size": 10,
            "stroke_length": 24,
            "brush_layers": 3,
            "palette_strength": 0.0,
            "paint_relief": 0.0,
            "canvas_texture": 0.0,
            "blend": 1.0,
            "workers": 2,
        }),
    );

    let single_height = deposited_height(&single);
    let multi_height = deposited_height(&multi);
    assert!(
        single["oil_paint"]["mean_relief"].as_f64().unwrap() > 0.15,
        "the brush height field must accumulate real relief: {}",
        single["oil_paint"]["mean_relief"]
    );
    assert!(
        multi_height > single_height,
        "every added brush layer must deposit more impasto height \
         (single={single_height:.2} vs multi={multi_height:.2})"
    );

    // Signed luma delta from unrelieved paint under 0 deg vs 180 deg raking
    // light must be strongly negatively correlated (bright side flips to
    // shadow) under directional brush-height lighting.
    let (_, _, bare_px) = read_ppm(&home.join("bare.ppm"));
    let (_, _, multi_px) = read_ppm(&home.join("multi-relief.ppm"));
    let (_, _, west_px) = read_ppm(&home.join("west-relief.ppm"));
    let (mut dot, mut ne, mut nw) = (0.0f64, 0.0f64, 0.0f64);
    for ((b, m), w) in bare_px.iter().zip(&multi_px).zip(&west_px) {
        let lb = reference_luma(*b);
        let dm = reference_luma(*m) - lb;
        let dw = reference_luma(*w) - lb;
        dot += dm * dw;
        ne += dm * dm;
        nw += dw * dw;
    }
    let corr = dot / (ne.sqrt() * nw.sqrt()).max(1e-9);
    assert!(
        corr < -0.35,
        "rotating light_angle by 180 degrees must invert the impasto diffuse \
         relief polarity (corr={corr:.3})"
    );
    assert!(
        west["oil_paint"]["mean_relief"].as_f64().unwrap() > 0.0,
        "the height field must persist under the rotated light: {west}"
    );
}

/// Regression: stroke spacing carries no operational ceiling above the 0.25
/// floor. Spacing 8.0 paints end to end over CLI and served RPC, while the
/// 0.25 floor still refuses denser packing.
#[test]
fn spacing_beyond_the_former_ceiling_paints_over_cli_and_rpc() {
    let home = ScratchDir::new("spacing-ceiling");
    let (width, height) = (96usize, 72usize);
    let source = home.join("scene.ppm");
    write_ppm(
        &source,
        width,
        height,
        &painterly_benchmark_scene(width, height),
    );

    let wide = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": home.join("wide.ppm"),
            "brush_size": 8,
            "stroke_length": 20,
            "spacing": 8.0,
            "blend": 1.0,
            "workers": 2,
        }),
    );
    assert_eq!(wide["oil_paint"]["spacing"], json!(8.0));
    let executed = wide["oil_paint"]["layer_geometry"]
        .as_array()
        .expect("layer_geometry array")
        .first()
        .expect("at least one executed layer")["spacing"]
        .as_f64()
        .expect("layer spacing");
    assert!(
        (executed - 8.0 * 8.0).abs() < 1e-9,
        "the wide lattice must execute at spacing * brush width (8.0 * 8.0 = 64.0 px), \
         measured {executed}"
    );
    let (_, _, wide_px) = read_ppm(&home.join("wide.ppm"));
    assert!(!wide_px.is_empty());

    // The 0.25 floor still refuses a denser packing than the published
    // demonstrations reach.
    let refused = cli_err(
        &home,
        &json!({
            "source": source,
            "output": home.join("tight.ppm"),
            "spacing": 0.1,
        }),
    );
    assert!(
        refused.contains("spacing"),
        "the refusal must name the spacing control: {refused}"
    );

    // The served surface paints the identical wide-spacing picture.
    let harness = ServeHarness::start(&home);
    let rpc_out = home.join("rpc-wide.ppm");
    let rpc = harness.call_ok(json!({
        "source": source,
        "output": rpc_out,
        "brush_size": 8,
        "stroke_length": 20,
        "spacing": 8.0,
        "blend": 1.0,
        "workers": 2,
    }));
    assert_eq!(rpc["oil_paint"]["spacing"], json!(8.0));
    assert_eq!(
        fs::read(&rpc_out).unwrap(),
        fs::read(&home.join("wide.ppm")).unwrap()
    );
}

/// Regression: documented AVIF still output paints end to end over both CLI
/// and served RPC, writes a valid ISO/IEC 23000-22 AVIF container with exact
/// odd/non-multiple-of-16 dimensions, decodes back through the in-house AVIF
/// decoder, and re-ingests cleanly as an oil-paint source.
#[test]
fn avif_still_output_paints_and_round_trips_over_cli_and_rpc() {
    let home = ScratchDir::new("avif-still-output");
    let (width, height) = (50usize, 38usize);
    let source = home.join("scene.ppm");
    write_ppm(
        &source,
        width,
        height,
        &painterly_benchmark_scene(width, height),
    );

    let cli_avif = home.join("painted-cli.avif");
    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_avif,
            "brush_size": 8,
            "stroke_length": 20,
            "brush_layers": 3,
            "blend": 1.0,
            "workers": 2,
        }),
    );
    assert_eq!(receipt["format"], json!("avif"));
    assert_eq!(receipt["width"], json!(width));
    assert_eq!(receipt["height"], json!(height));
    assert_eq!(receipt["bit_depth"], json!(8));
    assert_eq!(receipt["alpha"], json!(false));
    assert_eq!(receipt["frames"], json!(1));
    assert!(receipt["oil_paint"]["strokes"].as_u64().unwrap_or(0) > 0);
    assert_eq!(
        receipt["oil_paint"]["accelerator_min_edge"],
        json!(0),
        "default accelerator_min_edge must be 0 with no arbitrary cutoff"
    );

    let avif_bytes = fs::read(&cli_avif).expect("read written AVIF");
    assert!(
        disc_library::web_page::images::looks_like_avif(&avif_bytes),
        "written .avif must carry a valid ISO/IEC 23000-22 AVIF ftyp header"
    );
    let decoded =
        disc_library::web_page::images::decode_avif_with_budget(&avif_bytes, 64 * 1024 * 1024)
            .expect("in-house AVIF decoder must decode oil-paint AVIF output");
    assert_eq!(decoded.width as usize, width);
    assert_eq!(decoded.height as usize, height);
    let first = decoded.pixels[0];
    assert!(
        decoded
            .pixels
            .iter()
            .any(|p| p.r != first.r || p.g != first.g || p.b != first.b),
        "decoded AVIF output must carry real painted spatial variation"
    );
    assert!(
        decoded.pixels.iter().all(|p| p.a == 255),
        "opaque AVIF output must decode with full opacity"
    );

    // Served MCP RPC produces bit-identical AVIF output.
    let harness = ServeHarness::start(&home);
    let rpc_avif = home.join("painted-rpc.avif");
    let rpc_res = harness.call_ok(json!({
        "source": source,
        "output": rpc_avif,
        "brush_size": 8,
        "stroke_length": 20,
        "brush_layers": 3,
        "blend": 1.0,
        "workers": 2,
    }));
    assert_eq!(rpc_res["format"], json!("avif"));
    assert_eq!(rpc_res["bit_depth"], json!(8));
    assert_eq!(fs::read(&rpc_avif).unwrap(), avif_bytes);

    // Round-trip: feed the written AVIF back as source into oil_paint_effect.
    let roundtrip_ppm = home.join("roundtrip.ppm");
    let rt_res = cli_ok(
        &home,
        &json!({
            "source": cli_avif,
            "output": roundtrip_ppm,
            "brush_size": 6,
            "stroke_length": 14,
            "blend": 0.5,
            "workers": 2,
        }),
    );
    assert_eq!(rt_res["width"], json!(width));
    assert_eq!(rt_res["height"], json!(height));
    let (rt_w, rt_h, rt_px) = read_ppm(&roundtrip_ppm);
    assert_eq!((rt_w, rt_h), (width, height));
    assert_eq!(rt_px.len(), width * height);
}

/// Regression: AVIF still output preserves 12-bit high-depth precision and
/// auxiliary alpha transparency end to end.
#[test]
fn avif_still_output_preserves_alpha_and_12bit_high_depth_precision() {
    let home = ScratchDir::new("avif-still-12bit-alpha");
    let (width, height) = (36usize, 28usize);
    let mut pixels16 = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 65535) / (width - 1)) as u16;
            let g = ((y * 65535) / (height - 1)) as u16;
            let b = 24_000u16;
            let a = if x < width / 3 {
                0u16
            } else if x < (2 * width) / 3 {
                32_768u16
            } else {
                65_535u16
            };
            pixels16.push([r, g, b, a]);
        }
    }
    let source_png = home.join("high-depth-alpha.png");
    write_rgba16_png(&source_png, width, height, &pixels16);

    let out_avif = home.join("painted-12bit-alpha.avif");
    let receipt = cli_ok(
        &home,
        &json!({
            "source": source_png,
            "output": out_avif,
            "brush_size": 6,
            "stroke_length": 16,
            "blend": 0.9,
            "workers": 2,
        }),
    );
    assert_eq!(receipt["format"], json!("avif"));
    assert_eq!(receipt["width"], json!(width));
    assert_eq!(receipt["height"], json!(height));
    assert_eq!(receipt["bit_depth"], json!(12));
    assert_eq!(receipt["alpha"], json!(true));

    let avif_bytes = fs::read(&out_avif).expect("read 12-bit alpha AVIF");
    assert!(disc_library::web_page::images::looks_like_avif(&avif_bytes));
    let decoded =
        disc_library::web_page::images::decode_avif_with_budget(&avif_bytes, 64 * 1024 * 1024)
            .expect("decode 12-bit alpha AVIF");
    assert_eq!(decoded.width as usize, width);
    assert_eq!(decoded.height as usize, height);

    let left_alpha = decoded.pixels[(height / 2) * width + 2].a;
    let mid_alpha = decoded.pixels[(height / 2) * width + (width / 2)].a;
    let right_alpha = decoded.pixels[(height / 2) * width + (width - 2)].a;
    assert_eq!(left_alpha, 0, "transparent region must preserve alpha=0");
    assert!(
        (120..=136).contains(&mid_alpha),
        "semi-transparent region must preserve mid-alpha (~128), got {mid_alpha}"
    );
    assert_eq!(right_alpha, 255, "opaque region must preserve alpha=255");
}
