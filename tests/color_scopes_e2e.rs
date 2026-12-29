//! End-to-end verification of `color_scopes` across real MP4/MOV/MKV video
//! inputs, PNG/JPEG/BMP/PPM still-picture inputs, rendered PNG/PPM broadcast
//! scope images, and strict `.json` report anti-spoofing + `symlink_metadata`
//! no-overwrite guards across CLI and `--serve` MCP RPC.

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
            "disc-library-color-scopes-e2e-{tag}-{}-{seq}-{nanos}",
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
        .args(["--color-scopes", &request.to_string()])
        .output()
        .expect("run disc-library --color-scopes");
    assert!(
        out.status.success(),
        "CLI color_scopes failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_shorthand_ok(data_dir: &Path, action: &str, request: &Value) -> Value {
    let out = bin_cmd(data_dir)
        .args(["--color-scopes", action, &request.to_string()])
        .output()
        .expect("run disc-library --color-scopes <action>");
    assert!(
        out.status.success(),
        "CLI --color-scopes {action} failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("shorthand stdout is not JSON: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--color-scopes", &request.to_string()])
        .output()
        .expect("run disc-library --color-scopes");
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
        let res = self.call_tool("color_scopes", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC color_scopes success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("color_scopes", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC color_scopes error for {arguments}, got {res}"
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

// ---------------------------------------------------------------------------
// Pure-Rust media & image fixture builders and independent verifiers
// ---------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn write_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut z = vec![0x78, 0x01];
    let mut chunks = raw.chunks(65_535).peekable();
    if raw.is_empty() {
        z.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    }
    while let Some(chunk) = chunks.next() {
        z.push(if chunks.peek().is_none() { 1 } else { 0 });
        let len = chunk.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(chunk);
    }
    z.extend_from_slice(&adler32(raw).to_be_bytes());
    z
}

/// Writes a genuine 8-bit RGB PNG cycling across all 5 PNG scanline filter modes (0..=4).
fn build_filtered_rgb8_png(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    assert_eq!(rgb.len(), width * height * 3);
    let row_bytes = width * 3;
    let mut raw = Vec::with_capacity(height * (1 + row_bytes));
    for y in 0..height {
        let filter = (y % 5) as u8;
        raw.push(filter);
        let row = &rgb[y * row_bytes..(y + 1) * row_bytes];
        for i in 0..row_bytes {
            let left = if i >= 3 { row[i - 3] } else { 0 };
            let up = if y > 0 {
                rgb[(y - 1) * row_bytes + i]
            } else {
                0
            };
            let up_left = if y > 0 && i >= 3 {
                rgb[(y - 1) * row_bytes + i - 3]
            } else {
                0
            };
            let filtered = match filter {
                0 => row[i],
                1 => row[i].wrapping_sub(left),
                2 => row[i].wrapping_sub(up),
                3 => row[i].wrapping_sub(((u16::from(left) + u16::from(up)) >> 1) as u8),
                4 => {
                    let p = i32::from(left) + i32::from(up) - i32::from(up_left);
                    let pa = (p - i32::from(left)).abs();
                    let pb = (p - i32::from(up)).abs();
                    let pc = (p - i32::from(up_left)).abs();
                    let pred = if pa <= pb && pa <= pc {
                        left
                    } else if pb <= pc {
                        up
                    } else {
                        up_left
                    };
                    row[i].wrapping_sub(pred)
                }
                _ => unreachable!(),
            };
            raw.push(filtered);
        }
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2; // RGB
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    write_png_chunk(&mut out, b"IEND", &[]);
    out
}

/// Writes a genuine 8-bit RGBA PNG (`color_type = 6`).
fn build_rgba8_png(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    assert_eq!(rgb.len(), width * height * 3);
    let mut raw = Vec::with_capacity(height * (1 + width * 4));
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            let o = (y * width + x) * 3;
            raw.extend_from_slice(&[rgb[o], rgb[o + 1], rgb[o + 2], 255]);
        }
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6; // RGBA
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    write_png_chunk(&mut out, b"IEND", &[]);
    out
}

/// Writes a genuine 16-bit RGB PNG (`bit_depth = 16, color_type = 2`).
fn build_rgb16_png(width: usize, height: usize, pixels: &[[u16; 3]]) -> Vec<u8> {
    assert_eq!(pixels.len(), width * height);
    let mut raw = Vec::with_capacity(height * (1 + width * 6));
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            let p = pixels[y * width + x];
            raw.extend_from_slice(&p[0].to_be_bytes());
            raw.extend_from_slice(&p[1].to_be_bytes());
            raw.extend_from_slice(&p[2].to_be_bytes());
        }
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 16;
    ihdr[9] = 2;
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    write_png_chunk(&mut out, b"IEND", &[]);
    out
}

/// Writes a genuine 24-bit Windows BMP.
fn build_bmp24(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    assert_eq!(rgb.len(), width * height * 3);
    let row_bytes = width * 3;
    let stride = (row_bytes + 3) & !3;
    let pad = stride - row_bytes;
    let pixel_bytes = (stride * height) as u32;
    let file_size = 54 + pixel_bytes;
    let mut out = Vec::with_capacity(file_size as usize);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    out.extend_from_slice(&(height as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&pixel_bytes.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for y in (0..height).rev() {
        for x in 0..width {
            let o = (y * width + x) * 3;
            out.extend_from_slice(&[rgb[o + 2], rgb[o + 1], rgb[o]]);
        }
        out.extend(std::iter::repeat_n(0u8, pad));
    }
    out
}

/// Writes a genuine 4:2:0 (`2x2` subsampled) or 4:4:4 (`1x1`) Baseline DCT JFIF JPEG.
fn build_jpeg(width: usize, height: usize, rgb: &[u8], subsample_420: bool) -> Vec<u8> {
    const ZIGZAG: [usize; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
        20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];
    const DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    const DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    const AC_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125];
    const AC_VALS: [u8; 162] = [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61,
        0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52,
        0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25,
        0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45,
        0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64,
        0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83,
        0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99,
        0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
        0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3,
        0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8,
        0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
    ];

    fn huff_codes(bits: &[u8; 16], vals: &[u8]) -> [(u16, u8); 256] {
        let mut t = [(0u16, 0u8); 256];
        let mut code = 0u16;
        let mut idx = 0;
        for (i, &c) in bits.iter().enumerate() {
            for _ in 0..c {
                t[vals[idx] as usize] = (code, (i + 1) as u8);
                code += 1;
                idx += 1;
            }
            code <<= 1;
        }
        t
    }

    struct Bits {
        out: Vec<u8>,
        acc: u32,
        len: u8,
    }
    impl Bits {
        fn push(&mut self, code: u16, n: u8) {
            if n == 0 {
                return;
            }
            self.acc = (self.acc << n) | (u32::from(code) & ((1u32 << n) - 1));
            self.len += n;
            while self.len >= 8 {
                self.len -= 8;
                let b = ((self.acc >> self.len) & 0xFF) as u8;
                self.out.push(b);
                if b == 0xFF {
                    self.out.push(0x00);
                }
            }
        }
    }

    let dc = huff_codes(&DC_BITS, &DC_VALS);
    let ac = huff_codes(&AC_BITS, &AC_VALS);
    let quant = [2u8; 64]; // High-fidelity near-lossless quantization
    let mut cos = [[0.0f64; 8]; 8];
    for u in 0..8 {
        let a = if u == 0 { (1.0f64 / 8.0).sqrt() } else { 0.5 };
        for x in 0..8 {
            cos[u][x] = a * (((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI) / 16.0).cos();
        }
    }

    let enc_block = |blk: &[f64; 64], prev_dc: &mut i32, bw: &mut Bits| {
        let mut tmp = [0.0f64; 64];
        for r in 0..8 {
            for c in 0..8 {
                for k in 0..8 {
                    tmp[r * 8 + c] += cos[r][k] * blk[k * 8 + c];
                }
            }
        }
        let mut zz = [0i32; 64];
        for (z, &nat) in ZIGZAG.iter().enumerate() {
            let (r, c) = (nat / 8, nat % 8);
            let mut sum = 0.0;
            for k in 0..8 {
                sum += tmp[r * 8 + k] * cos[c][k];
            }
            zz[z] = (sum / f64::from(quant[z])).round() as i32;
        }
        let diff = zz[0] - *prev_dc;
        *prev_dc = zz[0];
        let cat_bits = |v: i32| -> (u8, u16) {
            if v == 0 {
                return (0, 0);
            }
            let cat = (32 - v.unsigned_abs().leading_zeros()) as u8;
            let bits = if v > 0 {
                v as u16
            } else {
                ((1i32 << cat) - 1 + v) as u16
            };
            (cat, bits)
        };
        let (c, b) = cat_bits(diff);
        bw.push(dc[c as usize].0, dc[c as usize].1);
        bw.push(b, c);
        let mut run = 0u8;
        for &val in &zz[1..] {
            if val == 0 {
                run += 1;
            } else {
                while run >= 16 {
                    bw.push(ac[0xF0].0, ac[0xF0].1);
                    run -= 16;
                }
                let (cat, bits) = cat_bits(val);
                let sym = ((run << 4) | cat) as usize;
                bw.push(ac[sym].0, ac[sym].1);
                bw.push(bits, cat);
                run = 0;
            }
        }
        if run > 0 {
            bw.push(ac[0].0, ac[0].1);
        }
    };

    let mut out = vec![
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00, 0x00,
    ];
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    out.extend_from_slice(&quant);
    out.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 0x08]);
    out.extend_from_slice(&(height as u16).to_be_bytes());
    out.extend_from_slice(&(width as u16).to_be_bytes());
    let y_samp = if subsample_420 { 0x22 } else { 0x11 };
    out.extend_from_slice(&[3, 1, y_samp, 0, 2, 0x11, 0, 3, 0x11, 0]);
    for (info, bits, vals) in [
        (0x00u8, &DC_BITS, DC_VALS.as_slice()),
        (0x10u8, &AC_BITS, AC_VALS.as_slice()),
    ] {
        out.extend_from_slice(&[0xFF, 0xC4]);
        out.extend_from_slice(&((19 + vals.len()) as u16).to_be_bytes());
        out.push(info);
        out.extend_from_slice(bits);
        out.extend_from_slice(vals);
    }
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0x00, 0x3F, 0x00,
    ]);

    let sample_ycbcr = |x: usize, y: usize| -> (f64, f64, f64) {
        let sx = x.min(width - 1);
        let sy = y.min(height - 1);
        let o = (sy * width + sx) * 3;
        let (r, g, b) = (
            f64::from(rgb[o]),
            f64::from(rgb[o + 1]),
            f64::from(rgb[o + 2]),
        );
        (
            0.299 * r + 0.587 * g + 0.114 * b - 128.0,
            -0.168_736 * r - 0.331_264 * g + 0.5 * b,
            0.5 * r - 0.418_688 * g - 0.081_312 * b,
        )
    };

    let mut bw = Bits {
        out: Vec::new(),
        acc: 0,
        len: 0,
    };
    let (mut py, mut pcb, mut pcr) = (0i32, 0i32, 0i32);
    if subsample_420 {
        for my in (0..height).step_by(16) {
            for mx in (0..width).step_by(16) {
                for by_off in [0usize, 8] {
                    for bx_off in [0usize, 8] {
                        let mut blk = [0.0f64; 64];
                        for dy in 0..8 {
                            for dx in 0..8 {
                                blk[dy * 8 + dx] =
                                    sample_ycbcr(mx + bx_off + dx, my + by_off + dy).0;
                            }
                        }
                        enc_block(&blk, &mut py, &mut bw);
                    }
                }
                let mut b_cb = [0.0f64; 64];
                let mut b_cr = [0.0f64; 64];
                for dy in 0..8 {
                    for dx in 0..8 {
                        let mut cb_sum = 0.0;
                        let mut cr_sum = 0.0;
                        for sy in 0..2 {
                            for sx in 0..2 {
                                let (_, cb, cr) = sample_ycbcr(mx + dx * 2 + sx, my + dy * 2 + sy);
                                cb_sum += cb;
                                cr_sum += cr;
                            }
                        }
                        b_cb[dy * 8 + dx] = cb_sum * 0.25;
                        b_cr[dy * 8 + dx] = cr_sum * 0.25;
                    }
                }
                enc_block(&b_cb, &mut pcb, &mut bw);
                enc_block(&b_cr, &mut pcr, &mut bw);
            }
        }
    } else {
        for my in (0..height).step_by(8) {
            for mx in (0..width).step_by(8) {
                let (mut by, mut bcb, mut bcr) = ([0.0; 64], [0.0; 64], [0.0; 64]);
                for dy in 0..8 {
                    for dx in 0..8 {
                        let (y, cb, cr) = sample_ycbcr(mx + dx, my + dy);
                        by[dy * 8 + dx] = y;
                        bcb[dy * 8 + dx] = cb;
                        bcr[dy * 8 + dx] = cr;
                    }
                }
                enc_block(&by, &mut py, &mut bw);
                enc_block(&bcb, &mut pcb, &mut bw);
                enc_block(&bcr, &mut pcr, &mut bw);
            }
        }
    }
    if bw.len > 0 {
        let pad = 8 - bw.len;
        bw.push((1u16 << pad) - 1, pad);
    }
    out.extend_from_slice(&bw.out);
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

/// Builds an uncompressed 24-bit DIB AVI in pure Rust and encodes it via the
/// shipped `disc-library` binary's in-repo H.264 encoder into a real multi-frame
/// `.mp4`, plus a real QuickTime `.mov` (`ftypqt  `) and a real Matroska `.mkv`.
fn build_multi_frame_video_fixtures(
    dir: &Path,
    width: usize,
    height: usize,
    frame_colors: &[[u8; 3]],
) -> (PathBuf, PathBuf, PathBuf) {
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
    strh[24..28].copy_from_slice(&25u32.to_le_bytes()); // 25 fps (40 ms/frame)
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
    for &[r, g, b] in frame_colors {
        let mut dib = vec![0u8; stride * height];
        for y in 0..height {
            for x in 0..width {
                let off = y * stride + x * 3;
                dib[off] = b;
                dib[off + 1] = g;
                dib[off + 2] = r;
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

    let avi_path = dir.join("raw_source.avi");
    fs::write(&avi_path, avi).unwrap();

    let mp4_path = dir.join("multi.mp4");
    let enc_out = bin_cmd(dir)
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
        .expect("encode multi.mp4 via in-repo H.264 encoder");
    assert!(
        enc_out.status.success(),
        "in-repo MP4 encode failed: {}",
        String::from_utf8_lossy(&enc_out.stderr)
    );

    // Build genuine QuickTime .mov by replacing the leading ftyp major/compatible brand in place
    // with Apple QuickTime 'qt  ' while keeping identical box geometry and stco chunk offsets.
    let mp4_bytes = fs::read(&mp4_path).unwrap();
    let ftyp_len = u32::from_be_bytes(mp4_bytes[0..4].try_into().unwrap()) as usize;
    assert_eq!(&mp4_bytes[4..8], b"ftyp");
    assert!(ftyp_len >= 16);
    let mut mov_bytes = mp4_bytes.clone();
    mov_bytes[8..12].copy_from_slice(b"qt  ");
    mov_bytes[12..16].copy_from_slice(&0x2005_0300u32.to_be_bytes());
    for chunk in mov_bytes[16..ftyp_len].chunks_exact_mut(4) {
        chunk.copy_from_slice(b"qt  ");
    }
    let mov_path = dir.join("multi.mov");
    fs::write(&mov_path, &mov_bytes).unwrap();

    // Extract the avcC record and encoded H.264 access units from multi.mp4 to mux a genuine Matroska .mkv.
    let (avcc, samples) = extract_mp4_avc_samples(&mp4_bytes);
    assert_eq!(samples.len(), frame_colors.len());
    let mkv_bytes = mux_matroska_h264(width, height, &avcc, &samples, 40, &[]);
    let mkv_path = dir.join("multi.mkv");
    fs::write(&mkv_path, mkv_bytes).unwrap();

    (mp4_path, mov_path, mkv_path)
}

fn find_iso_box<'a>(data: &'a [u8], target: &[u8; 4]) -> Option<&'a [u8]> {
    let mut at = 0usize;
    while at + 8 <= data.len() {
        let sz = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        if sz < 8 || at + sz > data.len() {
            break;
        }
        if &data[at + 4..at + 8] == target {
            return Some(&data[at + 8..at + sz]);
        }
        at += sz;
    }
    None
}

fn extract_mp4_avc_samples(mp4: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let moov = find_iso_box(mp4, b"moov").expect("moov");
    let trak = find_iso_box(moov, b"trak").expect("trak");
    let mdia = find_iso_box(trak, b"mdia").expect("mdia");
    let minf = find_iso_box(mdia, b"minf").expect("minf");
    let stbl = find_iso_box(minf, b"stbl").expect("stbl");
    let stsd = find_iso_box(stbl, b"stsd").expect("stsd");
    let avc1 = find_iso_box(&stsd[8..], b"avc1").expect("avc1");
    let avcc = find_iso_box(&avc1[78..], b"avcC").expect("avcC").to_vec();

    let stsz = find_iso_box(stbl, b"stsz").expect("stsz");
    let count = u32::from_be_bytes(stsz[8..12].try_into().unwrap()) as usize;
    let sizes: Vec<usize> = (0..count)
        .map(|i| u32::from_be_bytes(stsz[12 + i * 4..16 + i * 4].try_into().unwrap()) as usize)
        .collect();
    let stco = find_iso_box(stbl, b"stco").expect("stco");
    let mut offset = u32::from_be_bytes(stco[8..12].try_into().unwrap()) as usize;
    let mut samples = Vec::with_capacity(count);
    for sz in sizes {
        samples.push(mp4[offset..offset + sz].to_vec());
        offset += sz;
    }
    (avcc, samples)
}

fn mux_matroska_h264(
    width: usize,
    height: usize,
    avcc: &[u8],
    samples: &[Vec<u8>],
    frame_ms: u16,
    ticks: &[i16],
) -> Vec<u8> {
    fn ebml_vint(mut len: u64) -> Vec<u8> {
        for w in 1..=8 {
            if len < ((1u64 << (7 * w)) - 1) {
                let mut out = vec![0u8; w];
                for b in out.iter_mut().rev() {
                    *b = len as u8;
                    len >>= 8;
                }
                out[0] |= 1 << (8 - w);
                return out;
            }
        }
        panic!("ebml length overflow");
    }
    fn elem(id: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(id);
        out.extend(ebml_vint(payload.len() as u64));
        out.extend_from_slice(payload);
        out
    }
    fn uint_elem(id: &[u8], val: u64) -> Vec<u8> {
        let be = val.to_be_bytes();
        let first = be.iter().position(|&b| b != 0).unwrap_or(7);
        elem(id, &be[first..])
    }

    let mut ebml_hdr = Vec::new();
    ebml_hdr.extend(uint_elem(&[0x42, 0x86], 1));
    ebml_hdr.extend(uint_elem(&[0x42, 0xF7], 1));
    ebml_hdr.extend(uint_elem(&[0x42, 0xF2], 4));
    ebml_hdr.extend(uint_elem(&[0x42, 0xF3], 8));
    ebml_hdr.extend(elem(&[0x42, 0x82], b"matroska"));
    ebml_hdr.extend(uint_elem(&[0x42, 0x87], 4));
    ebml_hdr.extend(uint_elem(&[0x42, 0x85], 2));

    let mut info = Vec::new();
    info.extend(uint_elem(&[0x2A, 0xD7, 0xB1], 1_000_000)); // 1 ms scale
    info.extend(elem(&[0x4D, 0x80], b"media"));
    info.extend(elem(&[0x57, 0x41], b"media"));
    let dur = ticks
        .last()
        .map_or(samples.len() as f64 * f64::from(frame_ms), |&last| {
            f64::from(last) + f64::from(frame_ms)
        });
    info.extend(elem(&[0x44, 0x89], &dur.to_be_bytes()));

    let mut video_dims = Vec::new();
    video_dims.extend(uint_elem(&[0xB0], width as u64));
    video_dims.extend(uint_elem(&[0xBA], height as u64));

    let mut track_entry = Vec::new();
    track_entry.extend(uint_elem(&[0xD7], 1));
    track_entry.extend(uint_elem(&[0x73, 0xC5], 1));
    track_entry.extend(uint_elem(&[0x83], 1)); // video
    track_entry.extend(uint_elem(
        &[0x23, 0xE3, 0x83],
        u64::from(frame_ms) * 1_000_000,
    ));
    track_entry.extend(elem(&[0x86], b"V_MPEG4/ISO/AVC"));
    track_entry.extend(elem(&[0x63, 0xA2], avcc));
    track_entry.extend(elem(&[0xE0], &video_dims));

    let mut cluster_body = uint_elem(&[0xE7], 0);
    for (idx, au) in samples.iter().enumerate() {
        let rel_ms = ticks
            .get(idx)
            .copied()
            .unwrap_or((idx as i16) * (frame_ms as i16));
        let mut sb = Vec::with_capacity(4 + au.len());
        sb.push(0x81); // track 1
        sb.extend_from_slice(&rel_ms.to_be_bytes());
        sb.push(if idx == 0 { 0x80 } else { 0x00 });
        sb.extend_from_slice(au);
        cluster_body.extend(elem(&[0xA3], &sb));
    }

    let mut segment_body = Vec::new();
    segment_body.extend(elem(&[0x15, 0x49, 0xA9, 0x66], &info));
    segment_body.extend(elem(
        &[0x16, 0x54, 0xAE, 0x6B],
        &elem(&[0xAE], &track_entry),
    ));
    segment_body.extend(elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster_body));

    let mut mkv = elem(&[0x1A, 0x45, 0xDF, 0xA3], &ebml_hdr);
    mkv.extend(elem(&[0x18, 0x53, 0x80, 0x67], &segment_body));
    mkv
}

/// Independently validates a written PNG's signature, chunk CRCs, absence of
/// digital-trail metadata chunks, IHDR geometry, and non-blank decoded pixels
/// by round-tripping it through `--color-scopes` `grade` to P6 PPM and reading
/// the exact RGB pixels back.
fn verify_png_structure_and_read_rgb(
    data_dir: &Path,
    png_path: &Path,
    expected_w: usize,
    expected_h: usize,
) -> Vec<[u8; 3]> {
    let bytes = fs::read(png_path)
        .unwrap_or_else(|e| panic!("failed to read PNG {}: {e}", png_path.display()));
    assert!(
        bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "{} lacks PNG magic",
        png_path.display()
    );
    let mut at = 8usize;
    let mut seen_ihdr = false;
    let mut seen_idat = false;
    let mut seen_iend = false;
    while at < bytes.len() {
        assert!(at + 12 <= bytes.len(), "truncated PNG chunk");
        let len = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = bytes[at + 4..at + 8].try_into().unwrap();
        let data_end = at + 8 + len;
        assert!(data_end + 4 <= bytes.len(), "truncated PNG chunk body");
        let expected_crc = u32::from_be_bytes(bytes[data_end..data_end + 4].try_into().unwrap());
        assert_eq!(
            crc32(&bytes[at + 4..data_end]),
            expected_crc,
            "CRC mismatch on chunk {:?}",
            String::from_utf8_lossy(&kind)
        );
        // Firm zero-digital-trail compliance: no text/timestamp/provenance chunks.
        assert!(
            !matches!(&kind, b"tEXt" | b"zTXt" | b"iTXt" | b"tIME" | b"eXIf"),
            "PNG must carry zero digital-trail metadata chunks, found {:?}",
            String::from_utf8_lossy(&kind)
        );
        match &kind {
            b"IHDR" => {
                assert_eq!(len, 13);
                let hdr = &bytes[at + 8..data_end];
                let w = u32::from_be_bytes(hdr[0..4].try_into().unwrap()) as usize;
                let h = u32::from_be_bytes(hdr[4..8].try_into().unwrap()) as usize;
                assert_eq!((w, h), (expected_w, expected_h), "PNG IHDR geometry");
                assert_eq!(hdr[8], 8, "8-bit depth");
                assert_eq!(hdr[9], 2, "RGB truecolour");
                seen_ihdr = true;
            }
            b"IDAT" => {
                assert!(len > 0);
                seen_idat = true;
            }
            b"IEND" => {
                assert_eq!(len, 0);
                seen_iend = true;
            }
            _ => {}
        }
        at = data_end + 4;
    }
    assert!(
        seen_ihdr && seen_idat && seen_iend,
        "complete PNG chunk sequence"
    );

    static PROBE_SEQ: AtomicU64 = AtomicU64::new(1);
    let id = PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
    let ppm_probe = data_dir.join(format!("verify-decode-{id}.ppm"));
    let _ = cli_ok(
        data_dir,
        &json!({
            "action": "grade",
            "source": png_path.to_str().unwrap(),
            "output": ppm_probe.to_str().unwrap(),
        }),
    );
    read_p6_ppm(&ppm_probe, expected_w, expected_h)
}

fn read_p6_ppm(ppm_path: &Path, expected_w: usize, expected_h: usize) -> Vec<[u8; 3]> {
    let bytes = fs::read(ppm_path).unwrap();
    let header = format!("P6\n{expected_w} {expected_h}\n255\n");
    assert!(
        bytes.starts_with(header.as_bytes()),
        "{} lacks expected P6 header {:?}",
        ppm_path.display(),
        header
    );
    let payload = &bytes[header.len()..];
    assert_eq!(payload.len(), expected_w * expected_h * 3);
    payload
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Real MP4, MOV, and MKV video inputs with frame & timestamp selection
// ---------------------------------------------------------------------------

#[test]
fn mp4_mov_and_mkv_video_inputs_support_frame_and_timestamp_selection_across_cli_and_rpc() {
    let dir = ScratchDir::new("video-inputs");
    let frame_colors = [
        [236u8, 18, 18], // Frame 0 @ 0 ms: Red
        [18, 236, 20],   // Frame 1 @ 40 ms: Green
        [18, 24, 236],   // Frame 2 @ 80 ms: Blue
        [240, 240, 240], // Frame 3 @ 120 ms: White
    ];
    let (mp4_path, mov_path, mkv_path) =
        build_multi_frame_video_fixtures(&dir, 64, 32, &frame_colors);

    let server = ServeHarness::start(&dir);

    for (container_path, expected_fmt) in
        [(&mp4_path, "mp4"), (&mov_path, "mov"), (&mkv_path, "mkv")]
    {
        let src = container_path.to_str().unwrap();

        // CLI default frame (Frame 0 = Red)
        let f0 = cli_ok(
            &dir,
            &json!({"action": "measure", "source": src, "scopes": "parade"}),
        );
        assert_eq!(f0["source_format"], json!(expected_fmt), "{expected_fmt}");
        assert_eq!(f0["width"], json!(64));
        assert_eq!(f0["height"], json!(32));
        assert_eq!(f0["frames"], json!(4));
        assert_eq!(f0["frame"], json!(0));
        assert_eq!(f0["timestamp_ms"], json!(0));
        assert!(
            f0["scopes"]["parade"]["red"]["statistics"]["mean"]
                .as_f64()
                .unwrap()
                > 45_000.0
                && f0["scopes"]["parade"]["green"]["statistics"]["mean"]
                    .as_f64()
                    .unwrap()
                    < 14_000.0
                && f0["scopes"]["parade"]["blue"]["statistics"]["mean"]
                    .as_f64()
                    .unwrap()
                    < 14_000.0,
            "{expected_fmt} frame 0 must measure Red: {f0}"
        );

        // CLI explicit frame=1 (Green) via action shorthand
        let f1 = cli_shorthand_ok(
            &dir,
            "measure",
            &json!({"source": src, "frame": 1, "scopes": "parade"}),
        );
        assert_eq!(f1["frame"], json!(1));
        assert_eq!(f1["timestamp_ms"], json!(40));
        assert!(
            f1["scopes"]["parade"]["green"]["statistics"]["mean"]
                .as_f64()
                .unwrap()
                > 45_000.0
                && f1["scopes"]["parade"]["red"]["statistics"]["mean"]
                    .as_f64()
                    .unwrap()
                    < 14_000.0,
            "{expected_fmt} frame 1 must measure Green: {f1}"
        );

        // --serve RPC timestamp_ms=85 -> Frame 2 @ 80 ms (Blue)
        let f2 = server.call_ok(json!({
            "action": "measure",
            "source": src,
            "timestamp_ms": 85,
            "scopes": "parade",
        }));
        assert_eq!(f2["source_format"], json!(expected_fmt));
        assert_eq!(f2["frame"], json!(2));
        assert_eq!(f2["timestamp_ms"], json!(80));
        assert!(
            f2["scopes"]["parade"]["blue"]["statistics"]["mean"]
                .as_f64()
                .unwrap()
                > 45_000.0
                && f2["scopes"]["parade"]["red"]["statistics"]["mean"]
                    .as_f64()
                    .unwrap()
                    < 14_000.0,
            "RPC {expected_fmt} timestamp_ms=85 must measure Blue: {f2}"
        );

        // --serve RPC wrapped {"input": ...} with timestamp_seconds=0.125 -> Frame 3 @ 120 ms (White)
        let f3 = server.call_ok(json!({
            "input": {
                "action": "measure",
                "source": src,
                "timestamp_seconds": 0.125,
                "scopes": "parade",
            }
        }));
        assert_eq!(f3["frame"], json!(3));
        assert_eq!(f3["timestamp_ms"], json!(120));
        for ch in ["red", "green", "blue"] {
            assert!(
                f3["scopes"]["parade"][ch]["statistics"]["mean"]
                    .as_f64()
                    .unwrap()
                    > 50_000.0,
                "RPC {expected_fmt} frame 3 channel {ch} must be bright white: {f3}"
            );
        }

        // Grade frame 2 (Blue) of each video container to a real PNG picture via --serve RPC.
        let graded_png = dir.join(format!("graded-{expected_fmt}-f2.png"));
        let grade_res = server.call_ok(json!({
            "action": "grade",
            "source": src,
            "frame": 2,
            "output": graded_png.to_str().unwrap(),
            "shadow_red": 0.30,
        }));
        assert_eq!(grade_res["output_format"], json!("png"));
        assert_eq!(grade_res["frame"], json!(2));
        let graded_pixels = verify_png_structure_and_read_rgb(&dir, &graded_png, 64, 32);
        // Lifted red shadow + original strong blue channel.
        assert!(
            graded_pixels[0][0] >= 70,
            "shadow_red lift applied on {expected_fmt}"
        );
        assert!(
            graded_pixels[0][2] >= 200,
            "blue preserved on {expected_fmt}"
        );

        // Out-of-range frame/timestamp and conflicting selectors fail cleanly across CLI and RPC.
        let untouched = dir.join(format!("never-{expected_fmt}.png"));
        for bad in [
            json!({"action": "measure", "source": src, "frame": 4, "output": untouched.to_str().unwrap()}),
            json!({"action": "measure", "source": src, "timestamp_ms": 5000, "output": untouched.to_str().unwrap()}),
            json!({"action": "measure", "source": src, "timestamp_seconds": -0.25}),
            json!({"action": "measure", "source": src, "frame": 1, "timestamp_ms": 40}),
            json!({"action": "grade", "source": src, "frame": 99, "output": untouched.to_str().unwrap()}),
        ] {
            let _ = cli_err(&dir, &bad);
            assert!(!untouched.exists());
            let _ = server.call_err(bad);
            assert!(!untouched.exists());
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Real PNG, JPEG, BMP, and PPM still-image inputs across CLI & --serve RPC
// ---------------------------------------------------------------------------

#[test]
fn png_jpeg_bmp_and_ppm_inputs_decode_and_grade_across_cli_and_rpc() {
    let dir = ScratchDir::new("still-inputs");
    let (w, h) = (32usize, 32usize);
    // 4-quadrant colour chart (16x16 blocks so 4:2:0 JPEG subsampling has clean interior blocks):
    // top-left Red, top-right Green, bottom-left Blue, bottom-right White.
    let mut chart_rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let px = match (x >= 16, y >= 16) {
                (false, false) => [255u8, 0, 0],
                (true, false) => [0, 255, 0],
                (false, true) => [0, 0, 255],
                (true, true) => [255, 255, 255],
            };
            chart_rgb.extend_from_slice(&px);
        }
    }

    let png_rgb_path = dir.join("chart_filtered.png");
    fs::write(&png_rgb_path, build_filtered_rgb8_png(w, h, &chart_rgb)).unwrap();

    let png_rgba_path = dir.join("chart_rgba.PNG");
    fs::write(&png_rgba_path, build_rgba8_png(w, h, &chart_rgb)).unwrap();

    let png16_path = dir.join("precision16.png");
    fs::write(
        &png16_path,
        build_rgb16_png(2, 1, &[[0x1234, 0x5678, 0x9ABC], [0x1234, 0x5678, 0x9ABC]]),
    )
    .unwrap();

    let jpg_444_path = dir.join("chart_444.jpg");
    fs::write(&jpg_444_path, build_jpeg(w, h, &chart_rgb, false)).unwrap();

    let jpeg_420_path = dir.join("chart_420.jpeg");
    fs::write(&jpeg_420_path, build_jpeg(w, h, &chart_rgb, true)).unwrap();

    let bmp_path = dir.join("chart.bmp");
    fs::write(&bmp_path, build_bmp24(w, h, &chart_rgb)).unwrap();

    let server = ServeHarness::start(&dir);

    for (img_path, expected_fmt) in [
        (&png_rgb_path, "png"),
        (&png_rgba_path, "png"),
        (&jpg_444_path, "jpeg"),
        (&jpeg_420_path, "jpeg"),
        (&bmp_path, "bmp"),
    ] {
        let cli_res = cli_ok(
            &dir,
            &json!({"action": "measure", "source": img_path.to_str().unwrap(), "scopes": "all"}),
        );
        assert_eq!(cli_res["source_format"], json!(expected_fmt));
        assert_eq!(cli_res["width"], json!(w));
        assert_eq!(cli_res["height"], json!(h));
        assert_eq!(cli_res["frames"], json!(1));
        assert_eq!(
            cli_res["scopes"]["vectorscope"]["statistics"]["count"],
            json!(w * h)
        );
        let luma_sum: u64 = cli_res["scopes"]["histogram"]["luma"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .sum();
        assert_eq!(luma_sum, (w * h) as u64);

        let rpc_res = server.call_ok(json!({
            "action": "measure",
            "source": img_path.to_str().unwrap(),
            "scopes": "parade",
        }));
        assert_eq!(rpc_res["source_format"], json!(expected_fmt));
        assert_eq!(rpc_res["scopes"]["parade"], cli_res["scopes"]["parade"]);
    }

    // 16-bit PNG preserves exact 16-bit sample values without narrowing to 8-bit.
    let p16 = cli_ok(
        &dir,
        &json!({"action": "measure", "source": png16_path.to_str().unwrap(), "scopes": "parade"}),
    );
    assert_eq!(
        p16["scopes"]["parade"]["red"]["statistics"]["low"],
        json!(0x1234)
    );
    assert_eq!(
        p16["scopes"]["parade"]["green"]["statistics"]["low"],
        json!(0x5678)
    );
    assert_eq!(
        p16["scopes"]["parade"]["blue"]["statistics"]["low"],
        json!(0x9ABC)
    );

    // Grade JPEG -> PNG and PNG -> JPEG across CLI and --serve RPC.
    let graded_from_jpeg = dir.join("from-jpeg.png");
    let g_cli = cli_ok(
        &dir,
        &json!({
            "action": "grade",
            "source": jpeg_420_path.to_str().unwrap(),
            "output": graded_from_jpeg.to_str().unwrap(),
            "highlight_green": 0.1,
        }),
    );
    assert_eq!(g_cli["source_format"], json!("jpeg"));
    assert_eq!(g_cli["output_format"], json!("png"));
    let decoded_png = verify_png_structure_and_read_rgb(&dir, &graded_from_jpeg, w, h);
    assert!(
        decoded_png[4 * w + 4][0] > 220 && decoded_png[4 * w + 4][1] < 30,
        "top-left red"
    );
    assert!(
        decoded_png[4 * w + 24][1] > 220 && decoded_png[4 * w + 24][0] < 30,
        "top-right green"
    );

    let graded_to_jpg = dir.join("from-png.jpg");
    let g_rpc = server.call_ok(json!({
        "action": "grade",
        "source": png_rgb_path.to_str().unwrap(),
        "output": graded_to_jpg.to_str().unwrap(),
    }));
    assert_eq!(g_rpc["output_format"], json!("jpeg"));
    let jpg_bytes = fs::read(&graded_to_jpg).unwrap();
    assert!(jpg_bytes.starts_with(&[0xFF, 0xD8, 0xFF]) && jpg_bytes.ends_with(&[0xFF, 0xD9]));

    // Still image rejects frame > 0 and timestamp_ms > 0, and corrupt PNG/JPEG headers fail cleanly.
    let _ = cli_err(
        &dir,
        &json!({"action": "measure", "source": png_rgb_path.to_str().unwrap(), "frame": 1}),
    );
    let _ = server.call_err(
        json!({"action": "measure", "source": jpg_444_path.to_str().unwrap(), "timestamp_ms": 20}),
    );

    let corrupt_png = dir.join("corrupt.png");
    fs::write(&corrupt_png, b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0DIHDRbadcrc").unwrap();
    let _ = cli_err(
        &dir,
        &json!({"action": "measure", "source": corrupt_png.to_str().unwrap()}),
    );
    let _ = server.call_err(json!({"action": "measure", "source": corrupt_png.to_str().unwrap()}));

    let corrupt_jpg = dir.join("corrupt.jpg");
    fs::write(&corrupt_jpg, &[0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x03]).unwrap();
    let _ = cli_err(
        &dir,
        &json!({"action": "measure", "source": corrupt_jpg.to_str().unwrap()}),
    );
    let _ = server.call_err(json!({"action": "measure", "source": corrupt_jpg.to_str().unwrap()}));
}

// ---------------------------------------------------------------------------
// 3. Rendered scope PNG & PPM images across parade, waveform, vectorscope, histogram, all
// ---------------------------------------------------------------------------

#[test]
fn rendered_scope_png_and_ppm_images_are_valid_and_signal_truthful_across_cli_and_rpc() {
    let dir = ScratchDir::new("scope-rendering");
    let frame_colors = [
        [240u8, 12, 12], // Frame 0: pure strong Red
        [12, 14, 240],   // Frame 1: pure strong Blue
    ];
    let (mp4_path, _, _) = build_multi_frame_video_fixtures(&dir, 64, 32, &frame_colors);
    let server = ServeHarness::start(&dir);

    for (scope_mode, expected_w, expected_h) in [
        ("parade", 768usize, 320usize),
        ("waveform", 768, 320),
        ("vectorscope", 512, 512),
        ("histogram", 768, 320),
        ("all", 1024, 640),
    ] {
        let cli_png = dir.join(format!("cli-{scope_mode}.png"));
        let res = cli_ok(
            &dir,
            &json!({
                "action": "measure",
                "source": mp4_path.to_str().unwrap(),
                "scopes": scope_mode,
                "output": cli_png.to_str().unwrap(),
            }),
        );
        assert_eq!(res["output"], json!(cli_png.to_str().unwrap()));
        assert_eq!(res["scope_format"], json!("png"));
        assert_eq!(res["scope_width"], json!(expected_w));
        assert_eq!(res["scope_height"], json!(expected_h));
        let pixels = verify_png_structure_and_read_rgb(&dir, &cli_png, expected_w, expected_h);
        let active = pixels
            .iter()
            .filter(|&&[r, g, b]| r > 60 || g > 60 || b > 60)
            .count();
        assert!(
            active > 300,
            "scope mode {scope_mode} PNG must contain rich non-blank signal traces, got {active}"
        );

        let rpc_ppm = dir.join(format!("rpc-{scope_mode}.PPM"));
        let rpc_res = server.call_ok(json!({
            "action": "measure",
            "source": mp4_path.to_str().unwrap(),
            "frame": 1,
            "scopes": scope_mode,
            "output": rpc_ppm.to_str().unwrap(),
        }));
        assert_eq!(rpc_res["scope_format"], json!("ppm"));
        assert_eq!(rpc_res["scope_width"], json!(expected_w));
        assert_eq!(rpc_res["scope_height"], json!(expected_h));
        let ppm_pixels = read_p6_ppm(&rpc_ppm, expected_w, expected_h);
        let ppm_active = ppm_pixels
            .iter()
            .filter(|&&[r, g, b]| r > 60 || g > 60 || b > 60)
            .count();
        assert!(
            ppm_active > 300,
            "scope mode {scope_mode} PPM must be non-blank"
        );
    }

    // Signal truthfulness check (R5 anti-fake):
    // Rendering RGB parade PNG for Frame 0 (Red) vs Frame 1 (Blue) must light up the upper half
    // of the Red left third for Frame 0 and the upper half of the Blue right third for Frame 1.
    let parade_red_png = dir.join("parade-frame0-red.png");
    let parade_blue_png = dir.join("parade-frame1-blue.png");
    let _ = server.call_ok(json!({
        "action": "measure",
        "source": mp4_path.to_str().unwrap(),
        "frame": 0,
        "scopes": "parade",
        "output": parade_red_png.to_str().unwrap(),
    }));
    let _ = server.call_ok(json!({
        "action": "measure",
        "source": mp4_path.to_str().unwrap(),
        "frame": 1,
        "scopes": "parade",
        "output": parade_blue_png.to_str().unwrap(),
    }));
    assert_ne!(
        fs::read(&parade_red_png).unwrap(),
        fs::read(&parade_blue_png).unwrap(),
        "rendered scope PNG must depend on the measured input signal"
    );
    let red_px = verify_png_structure_and_read_rgb(&dir, &parade_red_png, 768, 320);
    let blue_px = verify_png_structure_and_read_rgb(&dir, &parade_blue_png, 768, 320);

    let count_upper_hot = |px: &[[u8; 3]], x_range: std::ops::Range<usize>, ch: usize| -> usize {
        let mut hits = 0usize;
        for y in 24..140 {
            for x in x_range.clone() {
                if px[y * 768 + x][ch] > 150 {
                    hits += 1;
                }
            }
        }
        hits
    };
    assert!(
        count_upper_hot(&red_px, 35..260, 0) > count_upper_hot(&blue_px, 35..260, 0) + 100,
        "Frame 0 (Red) must illuminate upper Red parade column"
    );
    assert!(
        count_upper_hot(&blue_px, 510..745, 2) > count_upper_hot(&red_px, 510..745, 2) + 100,
        "Frame 1 (Blue) must illuminate upper Blue parade column"
    );

    // Measure output extension anti-spoofing: non-.png/.ppm paths are rejected with 0 bytes written.
    for bad_scope_out in [
        "scope.mp4",
        "scope.mov",
        "scope.jpg",
        "scope.cube",
        "scope.json",
        "scope.txt",
        "scope_no_ext",
    ] {
        let bad_p = dir.join(bad_scope_out);
        let err_cli = cli_err(
            &dir,
            &json!({
                "action": "measure",
                "source": mp4_path.to_str().unwrap(),
                "output": bad_p.to_str().unwrap(),
            }),
        );
        assert!(
            err_cli.contains(".png") && err_cli.contains(".ppm"),
            "{err_cli}"
        );
        assert!(!bad_p.exists());

        let err_rpc = server.call_err(json!({
            "action": "measure",
            "source": mp4_path.to_str().unwrap(),
            "output": bad_p.to_str().unwrap(),
        }));
        assert!(
            err_rpc.contains(".png") && err_rpc.contains(".ppm"),
            "{err_rpc}"
        );
        assert!(!bad_p.exists());
    }
}

// ---------------------------------------------------------------------------
// 4. R5 anti-spoofing, traversal, and symlink_metadata no-overwrite on `report`
// ---------------------------------------------------------------------------

#[test]
fn report_path_rejects_mp4_mov_spoofing_traversal_and_existing_symlinks_across_cli_and_rpc() {
    let dir = ScratchDir::new("report-anti-spoofing");
    let png_src = dir.join("src.png");
    fs::write(
        &png_src,
        build_filtered_rgb8_png(
            4,
            2,
            &[
                255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 32, 64, 96, 180, 90, 45,
                250, 250, 250,
            ],
        ),
    )
    .unwrap();
    let untouched_scope = dir.join("untouched-scope.png");
    let untouched_grade = dir.join("untouched-grade.png");
    let untouched_lut = dir.join("untouched-lut.cube");

    let server = ServeHarness::start(&dir);

    // 1. Wrong report extensions (.mp4, .mov, .mkv, .png, .ppm, .cube, .txt, none, dotfile)
    //    MUST fail with rc=1 on CLI and isError=true on --serve RPC with 0 bytes written.
    for bad_report_name in [
        "r.mp4", "r.mov", "r.MP4", "r.MOV", "r.mkv", "r.png", "r.ppm", "r.cube", "r.txt",
        "r_no_ext", ".json",
    ] {
        let bad_rep = dir.join(bad_report_name);
        for payload in [
            json!({
                "action": "measure",
                "source": png_src.to_str().unwrap(),
                "output": untouched_scope.to_str().unwrap(),
                "report": bad_rep.to_str().unwrap(),
            }),
            json!({
                "action": "grade",
                "source": png_src.to_str().unwrap(),
                "output": untouched_grade.to_str().unwrap(),
                "report": bad_rep.to_str().unwrap(),
            }),
            json!({
                "action": "export_lut",
                "output": untouched_lut.to_str().unwrap(),
                "lut_edge": 2,
                "report": bad_rep.to_str().unwrap(),
            }),
        ] {
            let stderr = cli_err(&dir, &payload);
            assert!(
                stderr.contains("report") && stderr.contains(".json"),
                "CLI refusal for {bad_report_name} must cite report and .json: {stderr}"
            );
            assert!(
                !bad_rep.exists(),
                "CLI wrote spoofed report {bad_report_name}"
            );
            assert!(!untouched_scope.exists());
            assert!(!untouched_grade.exists());
            assert!(!untouched_lut.exists());

            for rpc_args in [payload.clone(), json!({"input": payload.clone()})] {
                let rpc_err = server.call_err(rpc_args);
                assert!(
                    rpc_err.contains("report") && rpc_err.contains(".json"),
                    "RPC refusal for {bad_report_name} must cite report and .json: {rpc_err}"
                );
                assert!(
                    !bad_rep.exists(),
                    "RPC wrote spoofed report {bad_report_name}"
                );
                assert!(!untouched_scope.exists());
                assert!(!untouched_grade.exists());
                assert!(!untouched_lut.exists());
            }

            let direct_rpc = server.raw_rpc(json!({
                "jsonrpc": "2.0",
                "id": 77,
                "method": "color_scopes",
                "params": payload,
            }));
            assert!(
                direct_rpc.get("error").is_some(),
                "direct JSON-RPC must reject report={bad_report_name}: {direct_rpc}"
            );
            assert!(!bad_rep.exists());
        }
    }

    // 2. Parent-directory traversal ('..') on report (.json or .mp4) is refused across CLI & RPC.
    for trav_report in [
        "../../escape.json",
        "/tmp/sub/../../escape.json",
        "../../r.mp4",
    ] {
        let req = json!({
            "action": "measure",
            "source": png_src.to_str().unwrap(),
            "output": untouched_scope.to_str().unwrap(),
            "report": trav_report,
        });
        let stderr = cli_err(&dir, &req);
        assert!(
            stderr.contains("report") && stderr.contains(".."),
            "{stderr}"
        );
        assert!(!untouched_scope.exists());

        let rpc_err = server.call_err(req);
        assert!(
            rpc_err.contains("report") && rpc_err.contains(".."),
            "{rpc_err}"
        );
        assert!(!untouched_scope.exists());
    }

    // 3. No-overwrite via symlink_metadata: refuses existing regular .json files AND dangling symlinks
    //    (where Path::exists() is false!) with 0 bytes overwritten and 0 output bytes created.
    let existing_json = dir.join("existing.json");
    fs::write(&existing_json, b"{\"sentinel\":true}").unwrap();

    for req in [
        json!({
            "action": "measure",
            "source": png_src.to_str().unwrap(),
            "output": untouched_scope.to_str().unwrap(),
            "report": existing_json.to_str().unwrap(),
        }),
        json!({
            "action": "grade",
            "source": png_src.to_str().unwrap(),
            "output": untouched_grade.to_str().unwrap(),
            "report": existing_json.to_str().unwrap(),
        }),
    ] {
        let _ = cli_err(&dir, &req);
        assert_eq!(fs::read(&existing_json).unwrap(), b"{\"sentinel\":true}");
        assert!(!untouched_scope.exists());
        assert!(!untouched_grade.exists());

        let _ = server.call_err(req);
        assert_eq!(fs::read(&existing_json).unwrap(), b"{\"sentinel\":true}");
        assert!(!untouched_scope.exists());
        assert!(!untouched_grade.exists());
    }

    #[cfg(unix)]
    {
        let missing_target = dir.join("dangling-target.json");
        let dangling_report = dir.join("dangling-report.json");
        std::os::unix::fs::symlink(&missing_target, &dangling_report).unwrap();
        assert!(
            !dangling_report.exists(),
            "dangling symlink has exists() == false"
        );
        assert!(fs::symlink_metadata(&dangling_report).is_ok());

        let req = json!({
            "action": "measure",
            "source": png_src.to_str().unwrap(),
            "output": untouched_scope.to_str().unwrap(),
            "report": dangling_report.to_str().unwrap(),
        });
        let cli_msg = cli_err(&dir, &req);
        assert!(cli_msg.contains("already exists"), "{cli_msg}");
        assert!(
            !missing_target.exists(),
            "must never follow dangling symlink"
        );
        assert!(!untouched_scope.exists());

        let rpc_msg = server.call_err(req);
        assert!(rpc_msg.contains("already exists"), "{rpc_msg}");
        assert!(
            !missing_target.exists(),
            "RPC must never follow dangling symlink"
        );
        assert!(!untouched_scope.exists());
    }

    // 4. Valid case-insensitive .json / .JSON reports succeed across CLI and --serve RPC.
    let cli_rep = dir.join("valid-cli-report.JSON");
    let cli_receipt = cli_ok(
        &dir,
        &json!({
            "action": "measure",
            "source": png_src.to_str().unwrap(),
            "scopes": "histogram",
            "report": cli_rep.to_str().unwrap(),
        }),
    );
    let cli_rep_parsed: Value = serde_json::from_slice(&fs::read(&cli_rep).unwrap()).unwrap();
    assert_eq!(cli_rep_parsed, cli_receipt);

    let rpc_rep = dir.join("valid-rpc-report.json");
    let rpc_scope = dir.join("valid-rpc-scope.png");
    let rpc_receipt = server.call_ok(json!({
        "action": "measure",
        "source": png_src.to_str().unwrap(),
        "scopes": "all",
        "output": rpc_scope.to_str().unwrap(),
        "report": rpc_rep.to_str().unwrap(),
    }));
    let rpc_rep_parsed: Value = serde_json::from_slice(&fs::read(&rpc_rep).unwrap()).unwrap();
    assert_eq!(rpc_rep_parsed, rpc_receipt);
    let _ = verify_png_structure_and_read_rgb(&dir, &rpc_scope, 1024, 640);
}

// ---------------------------------------------------------------------------
// Regression tests for Blocker #3 (BT.709 H.264 MP4/MOV colorimetry) and
// Blocker #4 (transparent RGBA / Grayscale+Alpha / tRNS PNG premultiplication)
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

    fn rbsp_trailing_bits(&mut self) {
        self.write_bit(true);
        self.align_zero();
    }

    fn into_nal(mut self, header: u8) -> Vec<u8> {
        self.rbsp_trailing_bits();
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

/// Builds a pure-Rust, bit-exact CAVLC I_PCM H.264 Baseline MP4 of a solid
/// `(y, cb, cr)` frame with configurable SPS VUI and MP4 `colr` `nclx` box.
fn build_ipcm_h264_mp4(
    width: usize,
    height: usize,
    y_val: u8,
    cb_val: u8,
    cr_val: u8,
    vui: Option<(u8, bool)>,
    colr: Option<(u16, u16, u16, bool)>,
) -> Vec<u8> {
    assert_eq!(width % 16, 0);
    assert_eq!(height % 16, 0);
    let mb_w = (width / 16) as u32;
    let mb_h = (height / 16) as u32;

    // SPS NAL (Baseline profile 66, CAVLC)
    let mut sps_bits = BitOut::new();
    sps_bits.write_bits(66, 8); // profile_idc
    sps_bits.write_bits(0xC0, 8); // constraint_set flags
    sps_bits.write_bits(31, 8); // level_idc = 3.1
    sps_bits.write_ue(0); // seq_parameter_set_id
    sps_bits.write_ue(0); // log2_max_frame_num_minus4
    sps_bits.write_ue(0); // pic_order_cnt_type
    sps_bits.write_ue(0); // log2_max_pic_order_cnt_lsb_minus4
    sps_bits.write_ue(1); // max_num_ref_frames
    sps_bits.write_bit(false); // gaps_in_frame_num_value_allowed_flag
    sps_bits.write_ue(mb_w - 1);
    sps_bits.write_ue(mb_h - 1);
    sps_bits.write_bit(true); // frame_mbs_only_flag
    sps_bits.write_bit(false); // direct_8x8_inference_flag
    sps_bits.write_bit(false); // frame_cropping_flag
    if let Some((matrix_code, full_range)) = vui {
        sps_bits.write_bit(true); // vui_parameters_present_flag
        sps_bits.write_bit(false); // aspect_ratio_info_present_flag
        sps_bits.write_bit(false); // overscan_info_present_flag
        sps_bits.write_bit(true); // video_signal_type_present_flag
        sps_bits.write_bits(5, 3); // video_format = Unspecified
        sps_bits.write_bit(full_range); // video_full_range_flag
        sps_bits.write_bit(true); // colour_description_present_flag
        sps_bits.write_bits(u32::from(matrix_code), 8); // colour_primaries
        sps_bits.write_bits(u32::from(matrix_code), 8); // transfer_characteristics
        sps_bits.write_bits(u32::from(matrix_code), 8); // matrix_coefficients
        sps_bits.write_bit(false); // chroma_loc_info_present_flag
        sps_bits.write_bit(false); // timing_info_present_flag
        sps_bits.write_bit(false); // nal_hrd_parameters_present_flag
        sps_bits.write_bit(false); // vcl_hrd_parameters_present_flag
        sps_bits.write_bit(false); // pic_struct_present_flag
        sps_bits.write_bit(false); // bitstream_restriction_flag
    } else {
        sps_bits.write_bit(false); // vui_parameters_present_flag = 0
    }
    let sps = sps_bits.into_nal(0x67);

    // PPS NAL (CAVLC)
    let mut pps_bits = BitOut::new();
    pps_bits.write_ue(0); // pic_parameter_set_id
    pps_bits.write_ue(0); // seq_parameter_set_id
    pps_bits.write_bit(false); // entropy_coding_mode_flag = CAVLC
    pps_bits.write_bit(false); // bottom_field_pic_order_in_frame_present_flag
    pps_bits.write_ue(0); // num_slice_groups_minus1
    pps_bits.write_ue(0); // num_ref_idx_l0_default_active_minus1
    pps_bits.write_ue(0); // num_ref_idx_l1_default_active_minus1
    pps_bits.write_bit(false); // weighted_pred_flag
    pps_bits.write_bits(0, 2); // weighted_bipred_idc
    pps_bits.write_se(0); // pic_init_qp_minus26
    pps_bits.write_se(0); // pic_init_qs_minus26
    pps_bits.write_se(0); // chroma_qp_index_offset
    pps_bits.write_bit(false); // deblocking_filter_control_present_flag
    pps_bits.write_bit(false); // constrained_intra_pred_flag
    pps_bits.write_bit(false); // redundant_pic_cnt_present_flag
    let pps = pps_bits.into_nal(0x68);

    // IDR slice NAL using exact CAVLC I_PCM macroblocks (mb_type = 25).
    let mut idr_bits = BitOut::new();
    idr_bits.write_ue(0); // first_mb_in_slice
    idr_bits.write_ue(7); // slice_type = I (all slices I)
    idr_bits.write_ue(0); // pic_parameter_set_id
    idr_bits.write_bits(0, 4); // frame_num (4 bits since log2_max_frame_num_minus4 = 0)
    idr_bits.write_ue(0); // idr_pic_id
    idr_bits.write_bits(0, 4); // pic_order_cnt_lsb (4 bits)
    idr_bits.write_bit(false); // no_output_of_prior_pics_flag
    idr_bits.write_bit(false); // long_term_reference_flag
    idr_bits.write_se(0); // slice_qp_delta
    let luma_mb = [y_val; 256];
    let cb_mb = [cb_val; 64];
    let cr_mb = [cr_val; 64];
    for _ in 0..(mb_w * mb_h) {
        idr_bits.write_ue(25); // I_PCM
        idr_bits.align_zero();
        idr_bits.write_raw_bytes(&luma_mb);
        idr_bits.write_raw_bytes(&cb_mb);
        idr_bits.write_raw_bytes(&cr_mb);
    }
    let idr = idr_bits.into_nal(0x65);

    // Build avcC box body.
    let mut avcc = Vec::new();
    avcc.extend_from_slice(&[1, sps[1], sps[2], sps[3], 0xFF, 0xE1]);
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&sps);
    avcc.push(1);
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&pps);

    // AVCC sample = 4-byte BE length + IDR NAL.
    let mut sample = Vec::with_capacity(4 + idr.len());
    sample.extend_from_slice(&(idr.len() as u32).to_be_bytes());
    sample.extend_from_slice(&idr);

    picture_mp4(width, height, &avcc, &[sample], &[], colr)
}

// Each file has one track and one chunk, with an optional signed composition table.
fn picture_mp4(
    width: usize,
    height: usize,
    config: &[u8],
    samples: &[Vec<u8>],
    presentation: &[i32],
    colr: Option<(u16, u16, u16, bool)>,
) -> Vec<u8> {
    let hevc = !presentation.is_empty();
    let count = samples.len() as u32;
    let duration = count * 40;
    fn mp4_box(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        out
    }

    let ftyp = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isom");
    let mdat_offset = (ftyp.len() + 8) as u32;
    let mdat = mp4_box(b"mdat", &samples.concat());

    let mut mvhd_body = vec![0u8; 100];
    mvhd_body[12..16].copy_from_slice(&1000u32.to_be_bytes()); // timescale
    mvhd_body[16..20].copy_from_slice(&duration.to_be_bytes()); // duration
    mvhd_body[20..24].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // rate
    mvhd_body[24..26].copy_from_slice(&0x0100u16.to_be_bytes()); // volume
    mvhd_body[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd_body[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd_body[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    mvhd_body[96..100].copy_from_slice(&2u32.to_be_bytes()); // next_track_id

    let mut tkhd_body = vec![0u8; 84];
    tkhd_body[3] = 3; // enabled + in_movie
    tkhd_body[12..16].copy_from_slice(&1u32.to_be_bytes()); // track_id
    tkhd_body[20..24].copy_from_slice(&duration.to_be_bytes()); // duration
    tkhd_body[40..44].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd_body[56..60].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd_body[72..76].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    tkhd_body[76..80].copy_from_slice(&((width as u32) << 16).to_be_bytes());
    tkhd_body[80..84].copy_from_slice(&((height as u32) << 16).to_be_bytes());

    let mut mdhd_body = vec![0u8; 24];
    mdhd_body[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mdhd_body[16..20].copy_from_slice(&duration.to_be_bytes());

    let mut hdlr_body = vec![0u8; 25];
    hdlr_body[8..12].copy_from_slice(b"vide");

    let mut avc1_body = vec![0u8; 78];
    avc1_body[6..8].copy_from_slice(&1u16.to_be_bytes()); // data_reference_index
    avc1_body[24..26].copy_from_slice(&(width as u16).to_be_bytes());
    avc1_body[26..28].copy_from_slice(&(height as u16).to_be_bytes());
    avc1_body[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    avc1_body[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    avc1_body[40..42].copy_from_slice(&1u16.to_be_bytes());
    avc1_body[74..76].copy_from_slice(&24u16.to_be_bytes());
    avc1_body[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());
    avc1_body.extend(mp4_box(if hevc { b"hvcC" } else { b"avcC" }, config));
    if let Some((primaries, transfer, matrix, full_range)) = colr {
        let mut colr_body = Vec::with_capacity(11);
        colr_body.extend_from_slice(b"nclx");
        colr_body.extend_from_slice(&primaries.to_be_bytes());
        colr_body.extend_from_slice(&transfer.to_be_bytes());
        colr_body.extend_from_slice(&matrix.to_be_bytes());
        colr_body.push(if full_range { 0x80 } else { 0x00 });
        avc1_body.extend(mp4_box(b"colr", &colr_body));
    }

    let mut stsd_body = vec![0u8; 8];
    stsd_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsd_body.extend(mp4_box(if hevc { b"hvc1" } else { b"avc1" }, &avc1_body));

    let mut stts_body = vec![0u8; 16];
    stts_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stts_body[8..12].copy_from_slice(&count.to_be_bytes());
    stts_body[12..16].copy_from_slice(&40u32.to_be_bytes());

    let mut stsc_body = vec![0u8; 20];
    stsc_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsc_body[8..12].copy_from_slice(&1u32.to_be_bytes());
    stsc_body[12..16].copy_from_slice(&count.to_be_bytes());
    stsc_body[16..20].copy_from_slice(&1u32.to_be_bytes());

    let mut stsz_body = vec![0u8; 12];
    stsz_body[8..12].copy_from_slice(&count.to_be_bytes());
    for sample in samples {
        stsz_body.extend_from_slice(&(sample.len() as u32).to_be_bytes());
    }

    let mut stco_body = vec![0u8; 12];
    stco_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stco_body[8..12].copy_from_slice(&mdat_offset.to_be_bytes());

    let mut stss_body = vec![0u8; 12];
    stss_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stss_body[8..12].copy_from_slice(&1u32.to_be_bytes());

    let mut stbl_body = Vec::new();
    stbl_body.extend(mp4_box(b"stsd", &stsd_body));
    stbl_body.extend(mp4_box(b"stts", &stts_body));
    if hevc {
        assert_eq!(samples.len(), presentation.len());
        let mut ctts = vec![1, 0, 0, 0];
        ctts.extend(count.to_be_bytes());
        for (index, &pts) in presentation.iter().enumerate() {
            ctts.extend(1u32.to_be_bytes());
            ctts.extend((pts - 40 * index as i32).to_be_bytes());
        }
        stbl_body.extend(mp4_box(b"ctts", &ctts));
    }
    stbl_body.extend(mp4_box(b"stsc", &stsc_body));
    stbl_body.extend(mp4_box(b"stsz", &stsz_body));
    stbl_body.extend(mp4_box(b"stco", &stco_body));
    stbl_body.extend(mp4_box(b"stss", &stss_body));

    let mut minf_body = Vec::new();
    minf_body.extend(mp4_box(b"vmhd", &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]));
    minf_body.extend(mp4_box(b"stbl", &stbl_body));

    let mut mdia_body = Vec::new();
    mdia_body.extend(mp4_box(b"mdhd", &mdhd_body));
    mdia_body.extend(mp4_box(b"hdlr", &hdlr_body));
    mdia_body.extend(mp4_box(b"minf", &minf_body));

    let mut trak_body = Vec::new();
    trak_body.extend(mp4_box(b"tkhd", &tkhd_body));
    trak_body.extend(mp4_box(b"mdia", &mdia_body));

    let mut moov_body = Vec::new();
    moov_body.extend(mp4_box(b"mvhd", &mvhd_body));
    moov_body.extend(mp4_box(b"trak", &trak_body));

    let mut out = Vec::new();
    out.extend(ftyp);
    out.extend(mdat);
    out.extend(mp4_box(b"moov", &moov_body));
    out
}

#[test]
fn reordered_main_and_main_ten_select_the_display_picture_once() {
    // Eight neutral 128-square test pictures. The luma rises by twenty
    // 8-bit steps every 40 ms. Only parameter sets and picture data are kept.
    fn bytes(hex: &str) -> Vec<u8> {
        hex.as_bytes()
            .chunks_exact(2)
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
            .collect()
    }
    let dir = ScratchDir::new("presentation-order");
    for (depth, config, payload) in [
        (8, concat!(
            "0101600000009000000000001ef000fcfdf8f800001303",
            "a00001001c40010c02ffff01600000030090000003000003001e00009594aca048",
            "a10001002c42010201600000030090000003000003001e0000a01020205965652b2c9265780b4040000003004000000642",
            "a2000100074401c172b42240"),
         concat!("000000142801af1d80f701b2fffc63efb1c007f44ca50918",
            "0000000e0201d02149e292602918ecf98be80000000a0201e044957861248d53",
            "0000000b0402e024fd7e8b0a608bc20000000b0402e066b5fd4614408bc2",
            "000000100201d0389755f7328181f98e40f98be80000001a0201e0c22555fdc612c0d39e3358ff193b24674c0a23d049e20e",
            "0000000b0402e0a6f5ff48b0a28bc2")),
        (10, concat!(
            "0102200000009000000000001ef000fcfdfafa00000f03",
            "a00001001840010c01ffff02200000030090000003000003001e959409",
            "a10001002c42010102200000030090000003000003001ea01020204d96565924caf016a122012080000003008000000c84",
            "a2000100074401c172b42240"),
         concat!("000000142801af1d80f70209fffce36fb1c007f44ca50918",
            "0000000e0201d02149e292602918ecf98be80000000a0201e044957861248d53",
            "0000000b0001e024fd7e8b0a608bc20000000b0001e066b5fd4614408bc2",
            "000000100201d0389755f72920602198e4f98be80000001a0201e0c22555fdc612c0d39e3358ff193b24674c0a23d049e20e",
            "0000000b0001e0a6f5ff48b0a28bc2")),
    ] {
        let mut samples = Vec::new();
        let raw = bytes(payload);
        let mut packet = raw.as_slice();
        while !packet.is_empty() {
            let len = u32::from_be_bytes(packet[..4].try_into().unwrap()) as usize + 4;
            samples.push(packet[..len].to_vec());
            packet = &packet[len..];
        }
        let file = dir.join(format!("neutral-{depth}bit.mp4"));
        let times = [0, 160, 80, 40, 120, 280, 240, 200];
        fs::write(&file, picture_mp4(128, 128, &bytes(config), &samples, &times, None)).unwrap();
        for (seek, index) in [7, 0, 3, 1, 2, 4, 5, 6, 1].into_iter().enumerate() {
            let code = if depth == 8 { 32 + index * 20 } else { 131 + index * 80 };
            let scale = if depth == 8 { 1 } else { 4 };
            let expected = (f64::from(code - scale * 16) * 65535.0 / f64::from(219 * scale)).round() as u64;
            let measured = cli_ok(&dir, &json!({"action":"measure","source":file,
                "frame":index,"scopes":"parade","workers":2}));
            assert_eq!(measured["timestamp_ms"], 40 * index);
            assert_eq!(measured["signal"]["depth"], depth);
            assert_eq!(measured["scopes"]["parade"]["red"]["statistics"]["low"], expected);
            assert_eq!(measured["scopes"]["parade"]["red"]["statistics"]["high"], expected);
            let dest = dir.join(format!("picture-{depth}-{index}-{seek}.ppm"));
            let grade = cli_ok(&dir, &json!({"action":"grade","source":file,
                "timestamp_ms":index*40+1, "output_depth":16, "output":dest,"workers":2}));
            assert_eq!(grade["frame"], index);
            let pixels = fs::read(dest).unwrap();
            let picture = pixels.strip_prefix(b"P6\n128 128\n65535\n").unwrap();
            assert!(picture.chunks_exact(2).all(|s| u16::from_be_bytes([s[0],s[1]]) as u64 == expected));
        }
    }
}

#[test]
fn irregular_matroska_clock_and_colour_survive_selection() {
    let dir = ScratchDir::new("irregular-clock");
    let mut samples = Vec::new();
    let mut config = Vec::new();
    let reference = dir.join("reference.mp4");
    for y in [32, 52, 72, 92] {
        let mp4 = build_ipcm_h264_mp4(32, 32, y, 90, 180, Some((1, false)), None);
        if y == 52 {
            fs::write(&reference, &mp4).unwrap();
        }
        let (avcc, sample) = extract_mp4_avc_samples(&mp4);
        config = avcc;
        samples.extend(sample);
    }
    let mkv = dir.join("irregular.mkv");
    fs::write(
        &mkv,
        mux_matroska_h264(32, 32, &config, &samples, 40, &[0, 40, 400, 440]),
    )
    .unwrap();
    let expected = cli_ok(
        &dir,
        &json!({"action":"measure","source":reference,"scopes":"parade"}),
    );
    for time in [40, 200, 399] {
        let actual = cli_ok(
            &dir,
            &json!({"action":"measure","source":mkv,"scopes":"parade","timestamp_ms":time}),
        );
        assert_eq!(actual["frame"], 1);
        assert_eq!(actual["timestamp_ms"], 40);
        assert_eq!(actual["scopes"], expected["scopes"]);
    }
    let next = cli_ok(
        &dir,
        &json!({"action":"measure","source":mkv,"scopes":"parade","timestamp_ms":400}),
    );
    assert_eq!(next["frame"], 2);
    assert_eq!(next["timestamp_ms"], 400);
    assert_ne!(next["scopes"], expected["scopes"]);
}

#[test]
fn queued_movie_matches_the_same_grade_on_each_display_picture() {
    let dir = ScratchDir::new("timeline");
    let colors = [[10, 50, 30], [10, 120, 210], [12, 140, 40]];
    let (source, _, _) = build_multi_frame_video_fixtures(&dir, 64, 32, &colors);
    let movie = dir.join("graded.mov");
    let result = bin_cmd(&dir)
        .args([
            "--render-queue",
            &json!({
                "action":"render","source":source,"output":movie,"workers":1,
                "color_scopes":{"shadow_red":0.25}
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    for i in 0..colors.len() {
        let reference = dir.join(format!("reference-{i}.ppm"));
        let delivered = dir.join(format!("delivered-{i}.ppm"));
        cli_ok(
            &dir,
            &json!({"action":"grade","source":source,"frame":i,"output":reference,"shadow_red":0.25}),
        );
        let got = cli_ok(
            &dir,
            &json!({"action":"grade","source":movie,"frame":i,"output":delivered}),
        );
        assert_eq!(got["timestamp_ms"], i * 40);
        assert_eq!(got["frames"], colors.len());
        assert_eq!(fs::read(reference).unwrap(), fs::read(delivered).unwrap());
    }
}

#[test]
fn hd_bt709_colr_and_sd_bt601_h264_mp4_decode_without_colorimetry_shift() {
    let dir = ScratchDir::new("bt709-colorimetry");
    // Target colour: #20C040 (R=32, G=192, B=64).
    // Limited-range BT.709 YCbCr: Y=144, Cb=88, Cr=63.
    // Limited-range BT.601 YCbCr: Y=127, Cb=96, Cr=67.
    // Full-range BT.709 YCbCr:    Y=149, Cb=82, Cr=54.
    let assert_means_close = |receipt: &Value, label: &str| {
        let parade = &receipt["scopes"]["parade"];
        let r8 = parade["red"]["statistics"]["mean"].as_f64().unwrap() / 257.0;
        let g8 = parade["green"]["statistics"]["mean"].as_f64().unwrap() / 257.0;
        let b8 = parade["blue"]["statistics"]["mean"].as_f64().unwrap() / 257.0;
        assert!(
            (r8 - 32.0).abs() <= 2.0 && (g8 - 192.0).abs() <= 2.0 && (b8 - 64.0).abs() <= 2.0,
            "{label}: expected ~(32, 192, 64) within +/-2, got ({r8:.2}, {g8:.2}, {b8:.2})"
        );
    };

    // 1. 1280x720 HD BT.709 limited-range H.264 MP4 with explicit SPS VUI matrix=1.
    let hd_vui = dir.join("hd_720p_bt709_vui.mp4");
    fs::write(
        &hd_vui,
        build_ipcm_h264_mp4(1280, 720, 144, 88, 63, Some((1, false)), None),
    )
    .unwrap();
    let r1 = cli_ok(
        &dir,
        &json!({"action": "measure", "source": hd_vui.to_str().unwrap(), "scopes": "parade"}),
    );
    assert_eq!(r1["width"], json!(1280));
    assert_eq!(r1["height"], json!(720));
    assert_means_close(&r1, "720p BT.709 SPS VUI");

    // 2. 1280x720 HD H.264 MP4 with NO VUI and NO colr -> HD dimension fallback selects BT.709.
    let hd_unspec = dir.join("hd_720p_unspec.mp4");
    fs::write(
        &hd_unspec,
        build_ipcm_h264_mp4(1280, 720, 144, 88, 63, None, None),
    )
    .unwrap();
    let r2 = cli_ok(
        &dir,
        &json!({"action": "measure", "source": hd_unspec.to_str().unwrap(), "scopes": "parade"}),
    );
    assert_means_close(&r2, "720p unspecified-VUI HD fallback");

    // 3. 320x240 SD H.264 MP4 with NO VUI, ONLY MP4 colr nclx BT.709 -> honours colr box.
    let sd_colr = dir.join("sd_colr_bt709.mp4");
    fs::write(
        &sd_colr,
        build_ipcm_h264_mp4(320, 240, 144, 88, 63, None, Some((1, 1, 1, false))),
    )
    .unwrap();
    let r3 = cli_ok(
        &dir,
        &json!({"action": "measure", "source": sd_colr.to_str().unwrap(), "scopes": "parade"}),
    );
    assert_means_close(&r3, "SD MP4 colr nclx BT.709");

    // 4. 320x240 SD H.264 MP4 with explicit BT.601 VUI -> stays accurate on SD BT.601.
    let sd_601 = dir.join("sd_bt601.mp4");
    fs::write(
        &sd_601,
        build_ipcm_h264_mp4(320, 240, 127, 96, 67, Some((6, false)), None),
    )
    .unwrap();
    let r4 = cli_ok(
        &dir,
        &json!({"action": "measure", "source": sd_601.to_str().unwrap(), "scopes": "parade"}),
    );
    assert_means_close(&r4, "SD BT.601 SPS VUI");

    // 5. Full-range BT.709 H.264 MP4 (video_full_range_flag = 1).
    let full_709 = dir.join("hd_full_range_bt709.mp4");
    fs::write(
        &full_709,
        build_ipcm_h264_mp4(64, 64, 149, 82, 54, Some((1, true)), None),
    )
    .unwrap();
    let r5 = cli_ok(
        &dir,
        &json!({"action": "measure", "source": full_709.to_str().unwrap(), "scopes": "parade"}),
    );
    assert_means_close(&r5, "Full-range BT.709 SPS VUI");
}

#[test]
fn transparent_rgba_grayscale_alpha_and_trns_png_pixels_premultiply_over_black() {
    let dir = ScratchDir::new("png-alpha-premul");

    // 1. RGBA8 PNG (color_type = 6, bit_depth = 8):
    //    pixel 0 = transparent bright red (255, 0, 0, 0) -> (0, 0, 0)
    //    pixel 1 = 50% green (0, 255, 0, 128) -> (0, 32896, 0)
    //    pixel 2 = opaque blue (0, 0, 255, 255) -> (0, 0, 65535)
    let rgba8_path = dir.join("transparent_rgba8.png");
    let mut raw = Vec::new();
    raw.push(0); // filter None
    raw.extend_from_slice(&[255, 0, 0, 0, 0, 255, 0, 128, 0, 0, 255, 255]);
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&3u32.to_be_bytes());
    ihdr[4..8].copy_from_slice(&1u32.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6; // RGBA
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib_stored(&raw));
    write_png_chunk(&mut png, b"IEND", &[]);
    fs::write(&rgba8_path, png).unwrap();

    let r_rgba8 = cli_ok(
        &dir,
        &json!({"action": "measure", "source": rgba8_path.to_str().unwrap(), "scopes": "parade"}),
    );
    assert_eq!(
        r_rgba8["scopes"]["parade"]["red"]["statistics"]["high"],
        json!(0),
        "transparent red pixel must premultiply to 0: {r_rgba8}"
    );
    assert_eq!(
        r_rgba8["scopes"]["parade"]["red"]["statistics"]["above"],
        json!(0),
        "transparent red pixel must not trigger above-legal excursion"
    );
    let g_high = r_rgba8["scopes"]["parade"]["green"]["statistics"]["high"]
        .as_u64()
        .unwrap();
    assert!(
        g_high.abs_diff(32_896) <= 2,
        "50% alpha green expected ~32896, got {g_high}"
    );
    assert_eq!(
        r_rgba8["scopes"]["parade"]["blue"]["statistics"]["high"],
        json!(65_535)
    );

    // 2. RGBA16 PNG (color_type = 6, bit_depth = 16):
    //    pixel 0 = transparent red (65535, 0, 0, 0) -> (0, 0, 0)
    //    pixel 1 = translucent white (65535, 65535, 65535, 32768) -> (32768, 32768, 32768)
    let rgba16_path = dir.join("transparent_rgba16.png");
    let mut raw16 = vec![0u8];
    for ch in [65535u16, 0, 0, 0, 65535, 65535, 65535, 32768] {
        raw16.extend_from_slice(&ch.to_be_bytes());
    }
    let mut png16 = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr16 = [0u8; 13];
    ihdr16[0..4].copy_from_slice(&2u32.to_be_bytes());
    ihdr16[4..8].copy_from_slice(&1u32.to_be_bytes());
    ihdr16[8] = 16;
    ihdr16[9] = 6;
    write_png_chunk(&mut png16, b"IHDR", &ihdr16);
    write_png_chunk(&mut png16, b"IDAT", &zlib_stored(&raw16));
    write_png_chunk(&mut png16, b"IEND", &[]);
    fs::write(&rgba16_path, png16).unwrap();

    let r_rgba16 = cli_ok(
        &dir,
        &json!({"action": "measure", "source": rgba16_path.to_str().unwrap(), "scopes": "parade"}),
    );
    assert_eq!(
        r_rgba16["scopes"]["parade"]["red"]["statistics"]["low"],
        json!(0)
    );
    assert_eq!(
        r_rgba16["scopes"]["parade"]["red"]["statistics"]["high"],
        json!(32_768)
    );

    let preserved = dir.join("preserved.png");
    cli_ok(
        &dir,
        &json!({"action":"grade","source":rgba16_path,"alpha":"preserve","output":preserved}),
    );
    assert_eq!(&fs::read(&preserved).unwrap()[24..26], &[16, 6]);
    let reread = cli_ok(
        &dir,
        &json!({"action":"measure","source":preserved,"scopes":"parade"}),
    );
    assert_eq!(reread["scopes"], r_rgba16["scopes"]);

    // 3. Grayscale+Alpha 8-bit and 16-bit (color_type = 4): fully transparent white -> 0.
    for bit_depth in [8u8, 16u8] {
        let ga_path = dir.join(format!("transparent_ga{bit_depth}.png"));
        let mut raw_ga = vec![0u8];
        if bit_depth == 8 {
            raw_ga.extend_from_slice(&[255, 0, 200, 0]);
        } else {
            for v in [65535u16, 0, 50000, 0] {
                raw_ga.extend_from_slice(&v.to_be_bytes());
            }
        }
        let mut png_ga = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr_ga = [0u8; 13];
        ihdr_ga[0..4].copy_from_slice(&2u32.to_be_bytes());
        ihdr_ga[4..8].copy_from_slice(&1u32.to_be_bytes());
        ihdr_ga[8] = bit_depth;
        ihdr_ga[9] = 4; // Grayscale + Alpha
        write_png_chunk(&mut png_ga, b"IHDR", &ihdr_ga);
        write_png_chunk(&mut png_ga, b"IDAT", &zlib_stored(&raw_ga));
        write_png_chunk(&mut png_ga, b"IEND", &[]);
        fs::write(&ga_path, png_ga).unwrap();

        let r_ga = cli_ok(
            &dir,
            &json!({"action": "measure", "source": ga_path.to_str().unwrap(), "scopes": "waveform"}),
        );
        assert_eq!(
            r_ga["scopes"]["waveform"]["statistics"]["high"],
            json!(0),
            "transparent GA{bit_depth} pixels must premultiply to 0: {r_ga}"
        );
    }

    // 4. Indexed PNG (color_type = 3) with tRNS alpha=0 on entry 0 (pure red).
    let idx_path = dir.join("transparent_indexed.png");
    let mut png_idx = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr_idx = [0u8; 13];
    ihdr_idx[0..4].copy_from_slice(&2u32.to_be_bytes());
    ihdr_idx[4..8].copy_from_slice(&1u32.to_be_bytes());
    ihdr_idx[8] = 8;
    ihdr_idx[9] = 3; // Indexed
    write_png_chunk(&mut png_idx, b"IHDR", &ihdr_idx);
    write_png_chunk(&mut png_idx, b"PLTE", &[255, 0, 0, 0, 255, 0]);
    write_png_chunk(&mut png_idx, b"tRNS", &[0, 255]);
    write_png_chunk(&mut png_idx, b"IDAT", &zlib_stored(&[0, 0, 1]));
    write_png_chunk(&mut png_idx, b"IEND", &[]);
    fs::write(&idx_path, png_idx).unwrap();

    let r_idx = cli_ok(
        &dir,
        &json!({"action": "measure", "source": idx_path.to_str().unwrap(), "scopes": "parade"}),
    );
    assert_eq!(
        r_idx["scopes"]["parade"]["red"]["statistics"]["high"],
        json!(0)
    );
    assert_eq!(
        r_idx["scopes"]["parade"]["green"]["statistics"]["high"],
        json!(65_535)
    );
}

#[test]
fn clip_color_match_keeps_each_display_picture_and_the_matroska_clock() {
    let dir = ScratchDir::new("clip-timeline");
    let colors = [[20, 38, 57], [101, 76, 34], [180, 142, 102], [33, 130, 200]];
    let (mp4, mov, mkv) = build_multi_frame_video_fixtures(&dir, 64, 32, &colors);
    let (config, samples) = extract_mp4_avc_samples(&fs::read(&mp4).unwrap());
    let times = [0, 40, 400, 440];
    fs::write(
        &mkv,
        mux_matroska_h264(64, 32, &config, &samples, 40, &times),
    )
    .unwrap();
    let avi = dir.join("raw_source.avi");
    let unnamed = dir.join("capture");
    fs::copy(&mkv, &unnamed).unwrap();
    let mislabeled = dir.join("capture.mov");
    fs::copy(&mkv, &mislabeled).unwrap();
    for (source, tag) in [
        (&avi, "avi"),
        (&mkv, "mkv"),
        (&mov, "mov"),
        (&mp4, "mp4"),
        (&unnamed, "mkv"),
        (&mislabeled, "mkv"),
    ] {
        let folder = dir.join(format!(
            "out-{}-{tag}",
            source.file_name().unwrap().to_string_lossy()
        ));
        fs::create_dir(&folder).unwrap();
        let matched = folder.join(format!(
            "{}.matched.mov",
            source.file_stem().unwrap().to_string_lossy()
        ));
        let raw = bin_cmd(&dir)
            .args([
                "--clip-color-match",
                &json!({
                    "action":"match","reference":mp4,"targets":[source],"output_dir":folder,
                    "analysis_frames":300,"match_strength":0,"output_depth":16,"workers":1
                })
                .to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            raw.status.success(),
            "{tag}: {}",
            String::from_utf8_lossy(&raw.stderr)
        );
        let result: Value = serde_json::from_slice(&raw.stdout).unwrap();
        assert_eq!(result["outputs"][0]["output"], json!(matched));
        assert_eq!(result["outputs"][0]["frames"], 4);
        assert_eq!(result["outputs"][0]["output_depth"], 16);
        assert_eq!(result["shots"][0]["before"]["frames"], 4);
        for i in 0..colors.len() {
            let measure = |path: &Path| {
                cli_ok(
                    &dir,
                    &json!({
                        "action":"measure","source":path,"frame":i,"scopes":"parade"
                    }),
                )
            };
            let before = measure(source);
            let after = measure(&matched);
            assert_eq!(after["frames"], 4);
            assert_eq!(after["source_format"], "mov");
            assert_eq!(after["timestamp_ms"], before["timestamp_ms"]);
            assert_eq!(after["scopes"], before["scopes"], "{tag} frame {i}");
        }
    }
}
