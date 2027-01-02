//! End-to-end coverage for the posterize effect: real picture material (a real
//! P6 PPM still, a real RGBA PNG still, and a real playable H.264 clip), driven
//! over the command line and the served MCP surface. Every output byte is held
//! against a number computed here from the published ladder rather than read
//! back from the engine.

use disc_library::posterize_effect::{parse_json, JsonValue as Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// Product-owned conversion into `JsonValue` by shared reference so `json!`
/// never moves local `PathBuf` / `String` / `Value` bindings (zero third-party deps, R1).
trait ToJsonValue {
    fn to_json_value(&self) -> Value;
}
impl<T: ToJsonValue + ?Sized> ToJsonValue for &T {
    fn to_json_value(&self) -> Value {
        (**self).to_json_value()
    }
}
impl ToJsonValue for Value {
    fn to_json_value(&self) -> Value {
        self.clone()
    }
}
impl ToJsonValue for bool {
    fn to_json_value(&self) -> Value {
        Value::Bool(*self)
    }
}
impl ToJsonValue for i32 {
    fn to_json_value(&self) -> Value {
        Value::from(*self)
    }
}
impl ToJsonValue for i64 {
    fn to_json_value(&self) -> Value {
        Value::from(*self)
    }
}
impl ToJsonValue for u32 {
    fn to_json_value(&self) -> Value {
        Value::from(*self)
    }
}
impl ToJsonValue for u64 {
    fn to_json_value(&self) -> Value {
        Value::from(*self)
    }
}
impl ToJsonValue for usize {
    fn to_json_value(&self) -> Value {
        Value::from(*self)
    }
}
impl ToJsonValue for f64 {
    fn to_json_value(&self) -> Value {
        Value::from(*self)
    }
}
impl ToJsonValue for str {
    fn to_json_value(&self) -> Value {
        Value::Str(self.to_owned())
    }
}
impl ToJsonValue for String {
    fn to_json_value(&self) -> Value {
        Value::Str(self.clone())
    }
}
impl ToJsonValue for Path {
    fn to_json_value(&self) -> Value {
        Value::Str(self.to_string_lossy().into_owned())
    }
}
impl ToJsonValue for PathBuf {
    fn to_json_value(&self) -> Value {
        Value::Str(self.to_string_lossy().into_owned())
    }
}

/// Product-owned JSON literal builder producing `disc_library::posterize_effect::JsonValue`
/// with zero third-party dependencies (R1).
macro_rules! json {
    (@array [$($elems:expr,)*]) => {
        Value::Array(vec![$($elems),*])
    };
    (@array [$($elems:expr,)*] { $($inner:tt)* } , $($rest:tt)*) => {
        json!(@array [$($elems,)* json!({ $($inner)* }),] $($rest)*)
    };
    (@array [$($elems:expr,)*] { $($inner:tt)* }) => {
        json!(@array [$($elems,)* json!({ $($inner)* }),])
    };
    (@array [$($elems:expr,)*] [ $($inner:tt)* ] , $($rest:tt)*) => {
        json!(@array [$($elems,)* json!([ $($inner)* ]),] $($rest)*)
    };
    (@array [$($elems:expr,)*] [ $($inner:tt)* ]) => {
        json!(@array [$($elems,)* json!([ $($inner)* ]),])
    };
    (@array [$($elems:expr,)*] null , $($rest:tt)*) => {
        json!(@array [$($elems,)* Value::Null,] $($rest)*)
    };
    (@array [$($elems:expr,)*] null) => {
        json!(@array [$($elems,)* Value::Null,])
    };
    (@array [$($elems:expr,)*] $val:expr , $($rest:tt)*) => {
        json!(@array [$($elems,)* ToJsonValue::to_json_value(&($val)),] $($rest)*)
    };
    (@array [$($elems:expr,)*] $val:expr) => {
        json!(@array [$($elems,)* ToJsonValue::to_json_value(&($val)),])
    };

    (@object $map:ident ()) => {};
    (@object $map:ident ($key:tt : { $($inner:tt)* } , $($rest:tt)*)) => {
        $map.insert(String::from($key), json!({ $($inner)* }));
        json!(@object $map ($($rest)*));
    };
    (@object $map:ident ($key:tt : { $($inner:tt)* })) => {
        $map.insert(String::from($key), json!({ $($inner)* }));
    };
    (@object $map:ident ($key:tt : [ $($inner:tt)* ] , $($rest:tt)*)) => {
        $map.insert(String::from($key), json!([ $($inner)* ]));
        json!(@object $map ($($rest)*));
    };
    (@object $map:ident ($key:tt : [ $($inner:tt)* ])) => {
        $map.insert(String::from($key), json!([ $($inner)* ]));
    };
    (@object $map:ident ($key:tt : null , $($rest:tt)*)) => {
        $map.insert(String::from($key), Value::Null);
        json!(@object $map ($($rest)*));
    };
    (@object $map:ident ($key:tt : null)) => {
        $map.insert(String::from($key), Value::Null);
    };
    (@object $map:ident ($key:tt : $val:expr , $($rest:tt)*)) => {
        $map.insert(String::from($key), ToJsonValue::to_json_value(&($val)));
        json!(@object $map ($($rest)*));
    };
    (@object $map:ident ($key:tt : $val:expr)) => {
        $map.insert(String::from($key), ToJsonValue::to_json_value(&($val)));
    };

    (null) => {
        Value::Null
    };
    (true) => {
        Value::Bool(true)
    };
    (false) => {
        Value::Bool(false)
    };
    ([ $($tt:tt)* ]) => {
        json!(@array [] $($tt)*)
    };
    ({ $($tt:tt)* }) => {{
        let mut map = std::collections::BTreeMap::new();
        json!(@object map ($($tt)*));
        Value::Object(map)
    }};
    ($other:expr) => {
        ToJsonValue::to_json_value(&($other))
    };
}

fn parse_json_bytes(bytes: &[u8]) -> Result<Value, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 JSON: {e}"))?;
    parse_json(text)
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(scratch_directory_name(tag));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

/// Builds the scratch directory name. The process id separates names between
/// processes and the nanosecond clock separates names over time, so repeated
/// names stay unique without carrying a sequence number.
fn scratch_directory_name(tag: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!(
        "disc-library-posterize-effect-e2e-{tag}-{}-{nanos}",
        std::process::id()
    )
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
        .args(["--posterize-effect", &request.to_string()])
        .output()
        .expect("run disc-library --posterize-effect");
    assert!(
        out.status.success(),
        "CLI posterize_effect failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    parse_json_bytes(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--posterize-effect", &request.to_string()])
        .output()
        .expect("run disc-library --posterize-effect");
    assert!(
        !out.status.success(),
        "CLI posterize_effect was expected to refuse {request}"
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
        let xdg_cache = data_dir.join("xdg-cache");
        let xdg_config = data_dir.join("xdg-config");
        let xdg_data = data_dir.join("xdg-data");
        let xdg_state = data_dir.join("xdg-state");
        let xdg_runtime = data_dir.join("xdg-runtime");
        for dir in [&xdg_cache, &xdg_config, &xdg_data, &xdg_state, &xdg_runtime] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(
            data_dir.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();

        let stderr_path = data_dir.join("serve.stderr.log");
        let stderr_file = fs::File::create(&stderr_path).unwrap();

        // Bind port 0 atomically inside `--serve` to eliminate TOCTOU port races
        // when parallel E2E tests spawn concurrent servers.
        let mut child = bin_cmd(data_dir)
            .env("HOME", data_dir)
            .env("XDG_CACHE_HOME", &xdg_cache)
            .env("XDG_CONFIG_HOME", &xdg_config)
            .env("XDG_DATA_HOME", &xdg_data)
            .env("XDG_STATE_HOME", &xdg_state)
            .env("XDG_RUNTIME_DIR", &xdg_runtime)
            .args(["--serve", "0"])
            .stdout(Stdio::piped())
            .stderr(Stdio::from(stderr_file))
            .spawn()
            .expect("spawn disc-library --serve 0");

        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        let mut seen = Vec::new();
        let banner = loop {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            if n == 0 {
                let status = child.wait().ok();
                let stderr_text = fs::read_to_string(&stderr_path).unwrap_or_default();
                panic!(
                    "--serve 0 exited before printing startup banner; status={status:?} seen={seen:?} stderr={stderr_text:?}"
                );
            }
            let trimmed = line.trim();
            if trimmed.starts_with("http://127.0.0.1:") {
                break trimmed.to_owned();
            }
            if !trimmed.is_empty() {
                seen.push(trimmed.to_owned());
            }
        };
        let host_port = banner
            .strip_prefix("http://127.0.0.1:")
            .expect("loopback startup banner");
        let port_str = host_port.split('/').next().unwrap_or(host_port);
        let port: u16 = port_str
            .parse()
            .unwrap_or_else(|e| panic!("could not parse port from --serve banner {banner:?}: {e}"));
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
        parse_json_bytes(&resp[sep + 4..]).expect("JSON-RPC response body")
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
        let res = self.call_tool("posterize_effect", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC posterize_effect success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("posterize_effect", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC posterize_effect error for {arguments}, got {res}"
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
// The published ladder, computed here and never read back from the engine
// ---------------------------------------------------------------------------

/// The ordered dither matrix the effect publishes, eight rows by eight
/// columns, as Bayer values.
const BAYER8: [[f64; 8]; 8] = [
    [0.0, 32.0, 8.0, 40.0, 2.0, 34.0, 10.0, 42.0],
    [48.0, 16.0, 56.0, 24.0, 50.0, 18.0, 58.0, 26.0],
    [12.0, 44.0, 4.0, 36.0, 14.0, 46.0, 6.0, 38.0],
    [60.0, 28.0, 52.0, 20.0, 62.0, 30.0, 54.0, 22.0],
    [3.0, 35.0, 11.0, 43.0, 1.0, 33.0, 9.0, 41.0],
    [51.0, 19.0, 59.0, 27.0, 49.0, 17.0, 57.0, 25.0],
    [15.0, 47.0, 7.0, 39.0, 13.0, 45.0, 5.0, 37.0],
    [63.0, 31.0, 55.0, 23.0, 61.0, 29.0, 53.0, 21.0],
];

/// The step between two neighbouring rungs of the ladder.
fn ladder_step(levels: u32) -> f64 {
    255.0 / f64::from(levels - 1)
}

/// The rung a channel value falls on.
fn quantize(value: f64, step: f64) -> f64 {
    ((value / step).round() * step).clamp(0.0, 255.0)
}

/// The bias an ordered dither gives a pixel before it is quantized.
fn ordered_offset(row: usize, column: usize, step: f64) -> f64 {
    let threshold = BAYER8[row & 7][column & 7];
    ((threshold + 0.5) / 64.0 - 0.5) * step
}

/// The picture the effect lays down when every pixel stands on its own: the
/// ladder, with or without the ordered bias in front of it.
fn reference_picture(
    pixels: &[[u8; 3]],
    width: usize,
    levels: u32,
    dither: &str,
    strength: f64,
) -> Vec<[u8; 3]> {
    if levels == 1 {
        let target = (255.0_f64 * 0.5).round();
        return pixels
            .iter()
            .map(|pixel| {
                let mut rgb = [0u8; 3];
                for channel in 0..3 {
                    let value = f64::from(pixel[channel]);
                    rgb[channel] = (value + strength * (target - value))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
                rgb
            })
            .collect();
    }
    let step = ladder_step(levels);
    let mut out = Vec::with_capacity(pixels.len());
    for (index, pixel) in pixels.iter().enumerate() {
        let row = index / width;
        let column = index % width;
        let mut rgb = [0u8; 3];
        for channel in 0..3 {
            let value = f64::from(pixel[channel]);
            let offset = match dither {
                "ordered" => ordered_offset(row, column, step),
                _ => 0.0,
            };
            let biased = (value + offset).clamp(0.0, 255.0);
            let rung = quantize(biased, step);
            rgb[channel] = (value + strength * (rung - value))
                .round()
                .clamp(0.0, 255.0) as u8;
        }
        out.push(rgb);
    }
    out
}

/// The picture the effect lays down when the residual of a pixel is carried
/// along the row and into the row below.
fn reference_diffused(
    pixels: &[[u8; 3]],
    width: usize,
    height: usize,
    levels: u32,
    strength: f64,
) -> Vec<[u8; 3]> {
    if levels == 1 {
        return reference_picture(pixels, width, 1, "none", strength);
    }
    let step = ladder_step(levels);
    let mut out = vec![[0u8; 3]; pixels.len()];
    let mut vertical = vec![[0.0f64; 3]; width];
    let mut right = vec![[0.0f64; 3]; width];
    let mut below = vec![[0.0f64; 3]; width];
    for row in 0..height {
        for column in 0..width {
            let index = row * width + column;
            for channel in 0..3 {
                let original = f64::from(pixels[index][channel]);
                let source = (original + vertical[column][channel] + right[column][channel])
                    .clamp(0.0, 255.0);
                let rung = quantize(source, step);
                let value = original + strength * (rung - original);
                let residual = source - value;
                out[index][channel] = value.round().clamp(0.0, 255.0) as u8;
                if column + 1 < width {
                    right[column + 1][channel] += residual * (7.0 / 16.0);
                }
                if row + 1 < height {
                    if column > 0 {
                        below[column - 1][channel] += residual * (3.0 / 16.0);
                    }
                    below[column][channel] += residual * (5.0 / 16.0);
                    if column + 1 < width {
                        below[column + 1][channel] += residual * (1.0 / 16.0);
                    }
                }
            }
        }
        std::mem::swap(&mut vertical, &mut below);
        for slot in below.iter_mut() {
            *slot = [0.0; 3];
        }
        for slot in right.iter_mut() {
            *slot = [0.0; 3];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Real picture material
// ---------------------------------------------------------------------------

fn write_ppm_rows(path: &Path, rows: &[Vec<[u8; 3]>]) -> (u32, u32) {
    let width = rows.first().map(Vec::len).unwrap_or(0) as u32;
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

fn read_ppm(path: &Path) -> (u32, u32, Vec<[u8; 3]>) {
    let bytes = fs::read(path).unwrap();
    let mut at = 0usize;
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
    let magic = token(&bytes, &mut at);
    assert_eq!(magic, "P6", "the file is a binary PPM");
    let width: u32 = token(&bytes, &mut at).parse().unwrap();
    let height: u32 = token(&bytes, &mut at).parse().unwrap();
    let peak: u32 = token(&bytes, &mut at).parse().unwrap();
    assert_eq!(peak, 255, "the PPM carries eight bit samples");
    at += 1;
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for chunk in bytes[at..].chunks_exact(3) {
        pixels.push([chunk[0], chunk[1], chunk[2]]);
    }
    assert_eq!(pixels.len(), (width * height) as usize);
    (width, height, pixels)
}

/// Write an eight bit RGBA PNG with a stored deflate stream, so the alpha of
/// the picture can be held against the alpha that comes back.
fn write_rgba8_png(path: &Path, width: usize, height: usize, pixels: &[[u8; 4]]) {
    let mut raw = Vec::new();
    for row in 0..height {
        raw.push(0u8);
        for column in 0..width {
            raw.extend_from_slice(&pixels[row * width + column]);
        }
    }
    // One stored deflate block, inside the zlib wrapper.
    let mut body = Vec::new();
    body.extend_from_slice(&[0x78, 0x01]);
    body.push(0x01);
    let length = raw.len() as u16;
    body.extend_from_slice(&length.to_le_bytes());
    body.extend_from_slice(&(!length).to_le_bytes());
    body.extend_from_slice(&raw);
    body.extend_from_slice(&adler32(&raw).to_be_bytes());

    fn crc32(data: &[u8]) -> u32 {
        let mut table = [0u32; 256];
        for (index, entry) in table.iter_mut().enumerate() {
            let mut value = index as u32;
            for _ in 0..8 {
                value = if value & 1 != 0 {
                    0xEDB8_8320 ^ (value >> 1)
                } else {
                    value >> 1
                };
            }
            *entry = value;
        }
        let mut crc = 0xFFFF_FFFFu32;
        for byte in data {
            crc = table[((crc ^ u32::from(*byte)) & 0xFF) as usize] ^ (crc >> 8);
        }
        crc ^ 0xFFFF_FFFF
    }
    fn adler32(data: &[u8]) -> u32 {
        let mut a = 1u32;
        let mut b = 0u32;
        for byte in data {
            a = (a + u32::from(*byte)) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }
    fn chunk(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + payload.len());
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        let mut crc_input = Vec::with_capacity(4 + payload.len());
        crc_input.extend_from_slice(kind);
        crc_input.extend_from_slice(payload);
        out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
        out
    }

    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);

    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    bytes.extend(chunk(b"IHDR", &ihdr));
    bytes.extend(chunk(b"IDAT", &body));
    bytes.extend(chunk(b"IEND", &[]));
    fs::write(path, bytes).unwrap();
}

/// Read an eight bit RGBA PNG back, decompressing the fixed Huffman stream
/// the product's own encoder writes.
fn read_rgba8_png(path: &Path) -> (usize, usize, Vec<[u8; 4]>) {
    let bytes = fs::read(path).unwrap();
    parse_rgba8_png_bytes(&bytes)
}

fn parse_rgba8_png_bytes(bytes: &[u8]) -> (usize, usize, Vec<[u8; 4]>) {
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "the file is a PNG");
    let mut at = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut depth = 0u8;
    let mut colour = 0u8;
    let mut stream = Vec::new();
    while at + 12 <= bytes.len() {
        let len =
            u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize;
        let kind = [bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]];
        let payload = &bytes[at + 8..at + 8 + len];
        match &kind {
            b"IHDR" => {
                width =
                    u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
                height =
                    u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
                depth = payload[8];
                colour = payload[9];
            }
            b"IDAT" => stream.extend_from_slice(payload),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + len;
    }
    assert_eq!(depth, 8, "the PNG carries eight bit samples");
    assert_eq!(colour, 6, "the PNG carries RGBA");
    assert_eq!(&stream[..2], &[0x78, 0x9C], "the PNG carries a zlib stream");
    let raw = inflate_fixed(&stream[2..]);

    // Every row is filtered; the filter byte names the one.
    let stride = 1 + width * 4;
    assert_eq!(raw.len(), height * stride, "the PNG carries every scanline");
    let mut pixels = Vec::with_capacity(width * height);
    let mut previous = vec![0u8; width * 4];
    for row in 0..height {
        let line = &raw[row * stride..(row + 1) * stride];
        let filter = line[0];
        let mut current = vec![0u8; width * 4];
        for index in 0..width * 4 {
            let raw_byte = line[1 + index];
            let left = if index >= 4 { current[index - 4] } else { 0 };
            let above = previous[index];
            let corner = if index >= 4 { previous[index - 4] } else { 0 };
            let restored = match filter {
                0 => raw_byte,
                1 => raw_byte.wrapping_add(left),
                2 => raw_byte.wrapping_add(above),
                3 => raw_byte.wrapping_add(((u16::from(left) + u16::from(above)) / 2) as u8),
                4 => raw_byte.wrapping_add(paeth(left, above, corner)),
                other => panic!("the PNG row names an unknown filter {other}"),
            };
            current[index] = restored;
        }
        for column in 0..width {
            let at = column * 4;
            pixels.push([
                current[at],
                current[at + 1],
                current[at + 2],
                current[at + 3],
            ]);
        }
        previous = current;
    }
    (width, height, pixels)
}

/// The predictor the PNG filters name.
fn paeth(left: u8, above: u8, corner: u8) -> u8 {
    let estimate = i16::from(left) + i16::from(above) - i16::from(corner);
    let left_distance = (estimate - i16::from(left)).abs();
    let above_distance = (estimate - i16::from(above)).abs();
    let corner_distance = (estimate - i16::from(corner)).abs();
    if left_distance <= above_distance && left_distance <= corner_distance {
        left
    } else if above_distance <= corner_distance {
        above
    } else {
        corner
    }
}

// ---------------------------------------------------------------------------
// A DEFLATE reader for the fixed Huffman stream the product's encoder writes
// ---------------------------------------------------------------------------

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    bit: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit: 0,
        }
    }

    /// The next bit of the stream, the low bit of a byte first.
    fn bit(&mut self) -> u32 {
        let byte = self.data[self.pos];
        let value = (byte >> self.bit) & 1;
        self.bit += 1;
        if self.bit == 8 {
            self.bit = 0;
            self.pos += 1;
        }
        u32::from(value)
    }

    /// The next bits of the stream, the low bit first.
    fn bits(&mut self, count: u32) -> u32 {
        let mut value = 0;
        for index in 0..count {
            value |= self.bit() << index;
        }
        value
    }

    /// The next bits of the stream, the high bit first, the way a Huffman
    /// code is laid down.
    fn code(&mut self, count: u32) -> u32 {
        let mut value = 0;
        for _ in 0..count {
            value = (value << 1) | self.bit();
        }
        value
    }

    fn align(&mut self) {
        if self.bit != 0 {
            self.bit = 0;
            self.pos += 1;
        }
    }
}

/// The symbol a fixed Huffman code carries.
fn fixed_symbol(bits: &mut Bits) -> u32 {
    let seven = bits.code(7);
    if seven <= 0b001_0111 {
        return 256 + seven;
    }
    let eight = (seven << 1) | bits.bit();
    if (0b0011_0000..=0b1011_1111).contains(&eight) {
        return eight - 0b0011_0000;
    }
    if (0b1100_0000..=0b1100_0111).contains(&eight) {
        return 280 + (eight - 0b1100_0000);
    }
    let nine = (eight << 1) | bits.bit();
    if (0b1100_10000..=0b1111_11111).contains(&nine) {
        return 144 + (nine - 0b1100_10000);
    }
    panic!("the deflate stream carries a code outside the fixed table");
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Come apart a DEFLATE stream that lays its blocks down with the fixed
/// Huffman table.
fn inflate_fixed(data: &[u8]) -> Vec<u8> {
    let mut bits = Bits::new(data);
    let mut out: Vec<u8> = Vec::new();
    loop {
        let last = bits.bit();
        let kind = bits.bits(2);
        match kind {
            0 => {
                bits.align();
                let length =
                    u16::from_le_bytes([bits.data[bits.pos], bits.data[bits.pos + 1]]) as usize;
                let complement =
                    u16::from_le_bytes([bits.data[bits.pos + 2], bits.data[bits.pos + 3]]);
                assert_eq!(
                    complement, !length as u16,
                    "the stored block agrees on its length"
                );
                bits.pos += 4;
                out.extend_from_slice(&bits.data[bits.pos..bits.pos + length]);
                bits.pos += length;
            }
            1 => loop {
                let symbol = fixed_symbol(&mut bits);
                if symbol == 256 {
                    break;
                }
                if symbol < 256 {
                    out.push(symbol as u8);
                    continue;
                }
                let index = (symbol - 257) as usize;
                let length = LENGTH_BASE[index] as usize + bits.bits(LENGTH_EXTRA[index]) as usize;
                let mut distance_code = 0u32;
                for _ in 0..5 {
                    distance_code = (distance_code << 1) | bits.bit();
                }
                let distance = DISTANCE_BASE[distance_code as usize] as usize
                    + bits.bits(DISTANCE_EXTRA[distance_code as usize]) as usize;
                let start = out.len() - distance;
                for offset in 0..length {
                    let byte = out[start + offset];
                    out.push(byte);
                }
            },
            other => panic!("the deflate stream carries a block of kind {other}"),
        }
        if last == 1 {
            break;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Real playable clip material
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

fn mp4_box(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(body);
    out
}

/// A real H.264 Baseline clip in an MP4 at 25 fps, built bit-exactly here with
/// lossless I_PCM macroblocks so the decoded picture is the authored one. Every
/// frame is its own IDR, so the clip plays from any frame onwards.
fn build_encoded_clip(width: usize, height: usize, colours: &[[u8; 3]]) -> Vec<u8> {
    build_encoded_clip_with_timing(width, height, colours, 1000, 40)
}

/// Build a real H.264 Baseline clip in an MP4 with explicit `mdhd` timescale
/// and per-frame duration (`fps = timescale / frame_dur`).
fn build_encoded_clip_with_timing(
    width: usize,
    height: usize,
    colours: &[[u8; 3]],
    timescale: u32,
    frame_dur: u32,
) -> Vec<u8> {
    assert!(!colours.is_empty());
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
    pps.write_bits(0, 2);
    let pps = pps.into_nal(0x68);

    let mut avcc = Vec::new();
    avcc.extend_from_slice(&[1, sps[1], sps[2], sps[3], 0xFF, 0xE1]);
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&sps);
    avcc.push(1);
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&pps);

    let count = colours.len() as u32;
    let mut samples = Vec::with_capacity(colours.len());
    for colour in colours {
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
        for _ in 0..mb_h {
            for _ in 0..mb_w {
                let (y, cb, cr) = planes_of(*colour);
                idr.write_ue(25);
                idr.align_zero();
                idr.write_raw_bytes(&[y; 256]);
                idr.write_raw_bytes(&[cb; 64]);
                idr.write_raw_bytes(&[cr; 64]);
            }
        }
        let idr = idr.into_nal(0x65);
        let mut sample = Vec::with_capacity(4 + idr.len());
        sample.extend_from_slice(&(idr.len() as u32).to_be_bytes());
        sample.extend_from_slice(&idr);
        samples.push(sample);
    }

    let duration = frame_dur * count;
    let ftyp = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isom");
    let mdat_offset = (ftyp.len() + 8) as u32;
    let mut mdat_body = Vec::new();
    for sample in &samples {
        mdat_body.extend_from_slice(sample);
    }
    let mdat = mp4_box(b"mdat", &mdat_body);

    let mut mvhd = vec![0u8; 100];
    mvhd[12..16].copy_from_slice(&timescale.to_be_bytes());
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
    mdhd[12..16].copy_from_slice(&timescale.to_be_bytes());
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
    stts[12..16].copy_from_slice(&frame_dur.to_be_bytes());

    let mut stsc = vec![0u8; 20];
    stsc[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsc[8..12].copy_from_slice(&1u32.to_be_bytes());
    stsc[12..16].copy_from_slice(&count.to_be_bytes());
    stsc[16..20].copy_from_slice(&1u32.to_be_bytes());

    let mut stsz = vec![0u8; 12];
    stsz[8..12].copy_from_slice(&count.to_be_bytes());
    for sample in &samples {
        stsz.extend_from_slice(&(sample.len() as u32).to_be_bytes());
    }

    let mut stco = vec![0u8; 12];
    stco[4..8].copy_from_slice(&1u32.to_be_bytes());
    stco[8..12].copy_from_slice(&mdat_offset.to_be_bytes());

    let mut stss = vec![0u8; 8];
    stss[4..8].copy_from_slice(&count.to_be_bytes());
    for index in 0..count {
        stss.extend_from_slice(&(index + 1).to_be_bytes());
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

    let mut out = Vec::new();
    out.extend(ftyp);
    out.extend(mdat);
    out.extend(mp4_box(b"moov", &moov));
    out
}

/// The video sample entry FourCC and the raw video samples of an ISOBMFF
/// container.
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
    let entry_size = u32::from_be_bytes([stsd[8], stsd[9], stsd[10], stsd[11]]) as usize;
    let fourcc = [stsd[12], stsd[13], stsd[14], stsd[15]];
    let _entry_body = &stsd[16..8 + entry_size];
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
// The effect over a real still
// ---------------------------------------------------------------------------

/// A real P6 PPM still is reduced to the published ladder, byte for byte.
#[test]
fn a_real_still_is_reduced_to_the_published_ladder() {
    let home = ScratchDir::new("still");
    let source = home.join("picture.ppm");
    let rows = vec![
        vec![[0u8, 0, 0]; 8],
        vec![[64, 64, 64]; 8],
        vec![[128, 128, 128]; 8],
        vec![[192, 192, 192]; 8],
        vec![[255, 255, 255]; 8],
    ];
    let (width, height) = write_ppm_rows(&source, &rows);
    let output = home.join("ladder.ppm");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "levels": 4,
            "dither": "none",
        }),
    );

    let measured = &result["posterize"];
    assert_eq!(measured["levels"], json!(4));
    assert_eq!(measured["dither"], json!("none"));
    assert_eq!(measured["strength"], json!(1.0));
    assert_eq!(measured["frames"], json!(1));
    assert_eq!(measured["active_frames"], json!(1));
    assert_eq!(measured["pixels"], json!(width as u64 * height as u64));
    assert_eq!(result["width"], json!(width));
    assert_eq!(result["height"], json!(height));

    let (_, _, written) = read_ppm(&output);
    let mut flat = Vec::new();
    for row in &rows {
        flat.extend_from_slice(row);
    }
    let expected = reference_picture(&flat, width as usize, 4, "none", 1.0);
    assert_eq!(written, expected, "the picture did not land on the ladder");

    // The rungs of a four step ladder are 85 wide, so a grey ramp lands on
    // 0, 85, 170, 170 and 255.
    let steps: Vec<u8> = (0..5).map(|row| written[row * 8][0]).collect();
    assert_eq!(steps, vec![0, 85, 170, 170, 255]);
}

/// The audit probed a still with a range that belongs to clips and found
/// the still reduced in full: a still carries no timeline, so the range
/// never gates it. Pin that behavior so a future change cannot quietly
/// skip the still when a range is present.
#[test]
fn a_still_is_reduced_whole_even_with_a_clip_range() {
    let home = ScratchDir::new("still-range");
    let source = home.join("picture.ppm");
    let rows = vec![
        vec![[0u8, 0, 0]; 8],
        vec![[64, 64, 64]; 8],
        vec![[128, 128, 128]; 8],
        vec![[192, 192, 192]; 8],
        vec![[255, 255, 255]; 8],
    ];
    let (width, height) = write_ppm_rows(&source, &rows);
    let output = home.join("ladder.ppm");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "levels": 4,
            "dither": "none",
            "start_seconds": 1.0,
            "end_seconds": 2.0,
        }),
    );

    let measured = &result["posterize"];
    assert_eq!(measured["frames"], json!(1));
    assert_eq!(measured["active_frames"], json!(1));
    assert_eq!(measured["pixels"], json!(width as u64 * height as u64));
    assert!(
        measured["changed_pixels"].as_u64().expect("changed pixels") > 0,
        "the still must be reduced even though a clip range is present"
    );

    // The picture lands on the ladder exactly as an ungated still does.
    let (_, _, written) = read_ppm(&output);
    let mut flat = Vec::new();
    for row in &rows {
        flat.extend_from_slice(row);
    }
    let expected = reference_picture(&flat, width as usize, 4, "none", 1.0);
    assert_eq!(written, expected, "the range must not gate a still");
}

/// The ordered dither spreads a flat tone over two neighbouring rungs, and
/// lands on the same rungs the effect publishes.
#[test]
fn the_ordered_dither_spreads_a_flat_tone_over_two_rungs() {
    let home = ScratchDir::new("ordered");
    let source = home.join("flat.ppm");
    let rows = vec![vec![[128u8, 128, 128]; 16]; 16];
    write_ppm_rows(&source, &rows);

    let plain = home.join("plain.ppm");
    let dithered = home.join("dithered.ppm");
    cli_ok(
        &home,
        &json!({"source": source, "output": plain, "levels": 2, "dither": "none"}),
    );
    cli_ok(
        &home,
        &json!({"source": source, "output": dithered, "levels": 2, "dither": "ordered"}),
    );

    let (_, _, plain_pixels) = read_ppm(&plain);
    let (_, _, dithered_pixels) = read_ppm(&dithered);
    assert!(
        plain_pixels.iter().all(|px| px[0] == plain_pixels[0][0]),
        "the plain ladder lays down one flat tone"
    );
    let rungs: Vec<u8> = dithered_pixels.iter().map(|px| px[0]).collect();
    assert!(
        rungs.contains(&0) && rungs.contains(&255),
        "the ordered dither spreads the flat tone over both rungs"
    );

    let mut flat = Vec::new();
    for row in &rows {
        flat.extend_from_slice(row);
    }
    let expected = reference_picture(&flat, 16, 2, "ordered", 1.0);
    assert_eq!(dithered_pixels, expected);
}

/// The Floyd-Steinberg dither carries the residual along the row, and lands
/// on the same picture the effect publishes.
#[test]
fn the_floyd_steinberg_dither_carries_the_residual_along_the_row() {
    let home = ScratchDir::new("diffused");
    let source = home.join("ramp.ppm");
    let mut rows = Vec::new();
    for y in 0..8 {
        let mut row = Vec::new();
        for x in 0..16 {
            let level = ((x * 17 + y * 3) % 256) as u8;
            row.push([level, 255 - level, (level / 2) as u8]);
        }
        rows.push(row);
    }
    write_ppm_rows(&source, &rows);
    let output = home.join("diffused.ppm");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "levels": 6,
            "dither": "floyd_steinberg",
        }),
    );
    assert_eq!(result["posterize"]["dither"], json!("floyd_steinberg"));

    let (_, _, written) = read_ppm(&output);
    let mut flat = Vec::new();
    for row in &rows {
        flat.extend_from_slice(row);
    }
    let expected = reference_diffused(&flat, 16, 8, 6, 1.0);
    assert_eq!(written, expected);

    // The residual carries the mean of the picture along with it.
    let before: u64 = flat.iter().map(|px| u64::from(px[0])).sum();
    let after: u64 = written.iter().map(|px| u64::from(px[0])).sum();
    let drift = (after as f64 - before as f64).abs() / before as f64;
    assert!(
        drift < 0.05,
        "the diffused picture drifted {drift} from its mean"
    );
}

/// The strength blends the picture back towards the original, and the blend
/// lands on the number the effect publishes.
#[test]
fn the_strength_blends_the_picture_back_towards_the_original() {
    let home = ScratchDir::new("strength");
    let source = home.join("picture.ppm");
    let rows = vec![vec![[100u8, 140, 200]; 8]; 4];
    write_ppm_rows(&source, &rows);
    let output = home.join("blended.ppm");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "levels": 2,
            "dither": "none",
            "strength": 0.5,
        }),
    );
    assert_eq!(result["posterize"]["strength"], json!(0.5));

    let (_, _, written) = read_ppm(&output);
    let mut flat = Vec::new();
    for row in &rows {
        flat.extend_from_slice(row);
    }
    let expected = reference_picture(&flat, 8, 2, "none", 0.5);
    assert_eq!(written, expected);

    // At a strength of zero the picture is left exactly as it was.
    let untouched = home.join("untouched.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": untouched,
            "levels": 2,
            "dither": "none",
            "strength": 0.0,
        }),
    );
    let (_, _, written) = read_ppm(&untouched);
    assert_eq!(written, flat, "a strength of zero left the picture alone");
}

/// A real RGBA PNG keeps its alpha and its depth across the effect.
#[test]
fn a_real_png_keeps_its_alpha_and_its_depth() {
    let home = ScratchDir::new("png");
    let source = home.join("picture.png");
    let width = 4usize;
    let height = 3usize;
    let mut pixels = Vec::new();
    for index in 0..(width * height) {
        let level = (index as u8).wrapping_mul(37);
        pixels.push([level, level.wrapping_add(60), 200, (index as u8 % 4) * 85]);
    }
    write_rgba8_png(&source, width, height, &pixels);
    let output = home.join("posterized.png");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "levels": 3,
            "dither": "none",
        }),
    );
    assert_eq!(result["bit_depth"], json!(8));
    assert_eq!(result["alpha"], json!(true));

    let (out_width, out_height, written) = read_rgba8_png(&output);
    assert_eq!((out_width, out_height), (width, height));
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(
            written[index][3], pixel[3],
            "the alpha of pixel {index} did not survive the effect"
        );
    }
    // The colour channels land on the ladder of the sixteen bit range the
    // eight bit source was carried into.
    let step = 65535.0 / 2.0;
    for (index, pixel) in pixels.iter().enumerate() {
        for channel in 0..3 {
            let original = f64::from(pixel[channel]) * 257.0;
            let rung = (original / step).round() * step;
            let expected = (rung / 257.0).round() as u8;
            assert_eq!(
                written[index][channel], expected,
                "the red channel of pixel {index} did not land on the ladder"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The effect over a real playable clip
// ---------------------------------------------------------------------------

/// A real H.264 clip is reduced frame by frame, and the clip that comes out
/// still plays.
#[test]
fn a_real_clip_is_reduced_frame_by_frame() {
    let home = ScratchDir::new("clip");
    let source = home.join("clip.mp4");
    let colours = [[200u8, 40, 90], [40, 200, 90], [90, 40, 200]];
    fs::write(&source, build_encoded_clip(32, 16, &colours)).unwrap();
    let output = home.join("posterized.mov");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "levels": 4,
            "dither": "none",
        }),
    );
    let measured = &result["posterize"];
    assert_eq!(measured["frames"], json!(3));
    assert_eq!(measured["active_frames"], json!(3));
    assert_eq!(measured["pixels"], json!(3 * 32 * 16));
    assert!(measured["changed_pixels"].as_u64().unwrap() > 0);
    assert_eq!(result["width"], json!(32));
    assert_eq!(result["height"], json!(16));
    assert_eq!(result["frames"], json!(3));
    assert!(output.is_file(), "the clip was not published");

    // The published clip carries the three frames it was given.
    let bytes = fs::read(&output).unwrap();
    let (fourcc, samples) = inspect_isobmff_video_samples(&bytes);
    assert_eq!(&fourcc, b"png ", "the clip carries QuickTime PNG frames");
    assert_eq!(samples.len(), 3, "the clip kept its three frames");

    // A picture that is already on the ladder does not move again, so the
    // clip that came out is the picture the effect laid down.
    let again = home.join("again.mov");
    let second = cli_ok(
        &home,
        &json!({
            "source": output,
            "output": again,
            "levels": 4,
            "dither": "none",
        }),
    );
    assert_eq!(
        second["posterize"]["changed_pixels"],
        json!(0),
        "the published clip was not already on the ladder"
    );
}

/// The keyframes carry the ladder over the timeline, and the frames outside
/// the active range are left alone.
#[test]
fn the_keyframes_carry_the_ladder_over_the_timeline() {
    let home = ScratchDir::new("keyframes");
    let source = home.join("clip.mp4");
    // Five frames at 25 frames a second: 0 ms, 40 ms, 80 ms, 120 ms, 160 ms.
    let colours = [
        [200u8, 40, 90],
        [40, 200, 90],
        [90, 40, 200],
        [200, 200, 40],
        [40, 40, 200],
    ];
    fs::write(&source, build_encoded_clip(32, 16, &colours)).unwrap();
    let output = home.join("keyframed.mov");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "levels": 8,
            "dither": "none",
            "keyframes": [
                {"time_ms": 0, "levels": 2, "easing": "linear"},
                {"time_ms": 160, "levels": 8, "easing": "linear"}
            ],
        }),
    );
    assert_eq!(result["posterize"]["frames"], json!(5));
    assert_eq!(result["posterize"]["active_frames"], json!(5));
    assert!(output.is_file());

    // The receipt carries the ladder over the timeline it ran.
    let receipted = result["posterize"]["keyframes"]
        .as_array()
        .expect("the receipt carries the keyframes");
    assert_eq!(receipted.len(), 2);
    assert_eq!(receipted[0]["time_ms"], json!(0));
    assert_eq!(receipted[0]["levels"], json!(2));
    assert_eq!(receipted[0]["easing"], json!("linear"));
    assert_eq!(receipted[1]["time_ms"], json!(160));
    assert_eq!(receipted[1]["levels"], json!(8));

    // The active range holds the effect to the frames it names.
    let ranged = home.join("ranged.mov");
    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": ranged,
            "levels": 8,
            "dither": "none",
            "start_seconds": 0.08,
            "end_seconds": 0.12,
        }),
    );
    assert_eq!(
        result["posterize"]["active_frames"],
        json!(2),
        "the frames at 80 ms and 120 ms are the active ones"
    );
    assert_eq!(result["posterize"]["frames"], json!(5));
    assert!(ranged.is_file());
}

// ---------------------------------------------------------------------------
// The served surface
// ---------------------------------------------------------------------------

/// The served surface reduces the same picture the command line does.
#[test]
fn the_served_surface_reduces_the_same_picture() {
    let home = ScratchDir::new("served");
    let source = home.join("picture.ppm");
    let rows = vec![vec![[90u8, 90, 90]; 12], vec![[210, 210, 210]; 12]];
    write_ppm_rows(&source, &rows);

    let cli_output = home.join("cli.ppm");
    let cli_result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_output,
            "levels": 3,
            "dither": "ordered",
        }),
    );
    assert_eq!(cli_result["posterize"]["dither"], json!("ordered"));

    let server = ServeHarness::start(&home.join("data"));
    assert!(
        server
            .tool_names()
            .iter()
            .any(|name| name == "posterize_effect"),
        "the served catalog does not carry the posterize effect"
    );
    let rpc_output = home.join("rpc.ppm");
    let rpc_result = server.call_ok(json!({
        "source": source,
        "output": rpc_output,
        "levels": 3,
        "dither": "ordered",
    }));
    assert_eq!(
        rpc_result["posterize"]["levels"],
        json!(3),
        "the served surface did not carry the ladder"
    );
    assert_eq!(
        fs::read(&cli_output).unwrap(),
        fs::read(&rpc_output).unwrap(),
        "the served surface laid down a different picture"
    );
}

/// The served catalog publishes the ladder the effect reads.
#[test]
fn the_served_catalog_publishes_the_ladder() {
    let home = ScratchDir::new("schema");
    let server = ServeHarness::start(&home.join("data"));
    let tool = server.tool("posterize_effect");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "levels",
        "dither",
        "strength",
        "keyframes",
        "start_seconds",
        "end_seconds",
        "workers",
        "accelerator",
        "bitrate_kbps",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the catalog does not publish the {field} control"
        );
    }
    assert_eq!(properties["levels"]["type"], json!("integer"));
    assert_eq!(properties["levels"]["minimum"].as_f64(), Some(1.0));
    assert!(
        properties["levels"].get("maximum").is_none(),
        "levels must not publish an artificial ceiling: {}",
        properties["levels"]
    );
    assert_eq!(
        properties["dither"]["enum"],
        json!(["none", "ordered", "floyd_steinberg"])
    );
    assert_eq!(
        properties["accelerator"]["enum"],
        json!(["auto", "gpu", "npu", "simd", "cpu"])
    );
    assert_eq!(properties["strength"]["minimum"].as_f64(), Some(0.0));
    assert_eq!(properties["strength"]["maximum"].as_f64(), Some(1.0));
    assert_eq!(properties["start_seconds"]["minimum"].as_f64(), Some(0.0));
    assert_eq!(properties["end_seconds"]["minimum"].as_f64(), Some(0.0));
    assert_eq!(properties["bitrate_kbps"]["minimum"].as_f64(), Some(1.0));
    assert_eq!(properties["keyframes"]["type"], json!("array"));
    let items = &properties["keyframes"]["items"];
    assert_eq!(items["required"], json!(["time_ms"]));
    assert_eq!(items["additionalProperties"], json!(false));
    for field in ["time_ms", "levels", "strength", "dither", "easing"] {
        assert!(
            items["properties"].get(field).is_some(),
            "the published keyframe schema does not carry {field}"
        );
    }
    assert_eq!(items["properties"]["levels"]["minimum"].as_f64(), Some(1.0));
    assert!(
        items["properties"]["levels"].get("maximum").is_none(),
        "keyframe levels must not publish an artificial ceiling: {}",
        items["properties"]["levels"]
    );
    assert_eq!(
        items["properties"]["easing"]["enum"],
        json!(["ease_in_out", "linear", "ease_in", "ease_out", "hold"])
    );
}

// ---------------------------------------------------------------------------
// The refusals
// ---------------------------------------------------------------------------

/// The effect refuses a request it cannot run, and publishes nothing.
#[test]
fn the_effect_refuses_a_request_it_cannot_run() {
    let home = ScratchDir::new("refuse");
    let source = home.join("picture.ppm");
    let rows: Vec<Vec<[u8; 3]>> = (0..4).map(|_| vec![[128u8, 128, 128]; 8]).collect();
    write_ppm_rows(&source, &rows);

    let cases: Vec<(Value, &str)> = vec![
        (
            json!({"source": source, "output": home.join("a.ppm"), "levels": 0}),
            "levels",
        ),
        (
            json!({"source": source, "output": home.join("b.ppm"), "bitrate_kbps": 0}),
            "bitrate_kbps",
        ),
        (
            json!({"source": source, "output": home.join("c.ppm"), "dither": "nonsense"}),
            "dither",
        ),
        (
            json!({"source": source, "output": home.join("d.ppm"), "strength": 1.5}),
            "strength",
        ),
        (
            json!({"source": source, "output": home.join("e.ppm"), "cell_size": 4}),
            "cell_size",
        ),
        (
            json!({"source": source, "output": home.join("f.ppm"), "start_seconds": -1.0}),
            "start_seconds",
        ),
    ];
    for (request, field) in cases {
        let message = cli_err(&home, &request);
        assert!(
            message.contains(field),
            "the refusal of {request} did not name {field}: {message}"
        );
        let output = request["output"].as_str().unwrap();
        assert!(
            !Path::new(output).exists(),
            "the refused request published {output}"
        );
    }
}

/// The served surface refuses the same requests and stays healthy.
#[test]
fn the_served_surface_refuses_a_request_it_cannot_run() {
    let home = ScratchDir::new("served-refuse");
    let source = home.join("picture.ppm");
    let rows: Vec<Vec<[u8; 3]>> = (0..4).map(|_| vec![[128u8, 128, 128]; 8]).collect();
    write_ppm_rows(&source, &rows);
    let server = ServeHarness::start(&home.join("data"));

    let failed_output = home.join("should-not-exist.ppm");
    let refused = server.call_err(json!({
        "source": source,
        "output": failed_output,
        "levels": 0,
    }));
    assert!(refused.contains("levels"), "{refused}");
    assert!(
        !failed_output.exists(),
        "the scoped failure published an output file"
    );

    // The server is still healthy after the refusal.
    let output = home.join("accepted.ppm");
    let accepted = server.call_ok(json!({
        "source": source,
        "output": output,
        "levels": 4,
    }));
    assert_eq!(accepted["posterize"]["levels"], json!(4));
    assert!(output.is_file());
}

/// Regression: `levels=1` is a valid published setting and runs cleanly across
/// CLI, served RPC, saved defaults, RGBA PNG, keyframes, and real H.264 clips.
#[test]
fn levels_one_runs_across_cli_served_rpc_settings_png_and_clip() {
    let home = ScratchDir::new("levels-one");
    let source = home.join("picture.ppm");
    let rows = vec![
        vec![
            [0u8, 64, 255],
            [128, 128, 128],
            [200, 100, 50],
            [255, 0, 127],
        ],
        vec![
            [10, 20, 30],
            [240, 220, 200],
            [64, 192, 128],
            [128, 128, 128],
        ],
    ];
    let (width, height) = write_ppm_rows(&source, &rows);
    let mut flat = Vec::new();
    for row in &rows {
        flat.extend_from_slice(row);
    }

    let server = ServeHarness::start(&home.join("data"));
    for dither in ["none", "ordered", "floyd_steinberg"] {
        let cli_out = home.join(format!("cli-{dither}.ppm"));
        let cli_res = cli_ok(
            &home,
            &json!({
                "source": source,
                "output": cli_out,
                "levels": 1,
                "dither": dither,
                "strength": 1.0,
            }),
        );
        assert_eq!(cli_res["posterize"]["levels"], json!(1));
        assert_eq!(cli_res["posterize"]["dither"], json!(dither));
        assert_eq!(
            cli_res["posterize"]["pixels"],
            json!(width as u64 * height as u64)
        );
        assert_eq!(
            cli_res["posterize"]["changed_pixels"],
            json!(6),
            "6 of 8 pixels differed from the single midpoint [128, 128, 128]"
        );

        let rpc_out = home.join(format!("rpc-{dither}.ppm"));
        let rpc_res = server.call_ok(json!({
            "source": source,
            "output": rpc_out,
            "levels": 1,
            "dither": dither,
            "strength": 1.0,
        }));
        assert_eq!(rpc_res["posterize"]["levels"], json!(1));
        assert_eq!(
            fs::read(&cli_out).unwrap(),
            fs::read(&rpc_out).unwrap(),
            "CLI and served RPC disagreed for levels=1 ({dither})"
        );

        let (_, _, written) = read_ppm(&cli_out);
        let expected = if dither == "floyd_steinberg" {
            reference_diffused(&flat, width as usize, height as usize, 1, 1.0)
        } else {
            reference_picture(&flat, width as usize, 1, dither, 1.0)
        };
        assert_eq!(written, expected);
        assert!(
            written.iter().all(|px| *px == [128, 128, 128]),
            "every pixel collapses to midpoint [128, 128, 128]"
        );
    }

    // Strength blending at levels=1.
    let half_out = home.join("half.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": half_out,
            "levels": 1,
            "dither": "none",
            "strength": 0.5,
        }),
    );
    let (_, _, half_pixels) = read_ppm(&half_out);
    assert_eq!(
        half_pixels,
        reference_picture(&flat, width as usize, 1, "none", 0.5)
    );

    // Real RGBA PNG preserves alpha while collapsing RGB to 128.
    let png_in = home.join("alpha.png");
    let png_pixels = vec![
        [0u8, 64, 255, 0],
        [200, 100, 50, 85],
        [128, 128, 128, 170],
        [255, 0, 127, 255],
    ];
    write_rgba8_png(&png_in, 2, 2, &png_pixels);
    let png_out = home.join("alpha-level-one.png");
    let png_res = cli_ok(
        &home,
        &json!({
            "source": png_in,
            "output": png_out,
            "levels": 1,
            "dither": "none",
        }),
    );
    assert_eq!(png_res["posterize"]["levels"], json!(1));
    assert_eq!(png_res["alpha"], json!(true));
    let (pw, ph, written_png) = read_rgba8_png(&png_out);
    assert_eq!((pw, ph), (2, 2));
    for (got, orig) in written_png.iter().zip(&png_pixels) {
        assert_eq!(&got[..3], &[128, 128, 128]);
        assert_eq!(got[3], orig[3], "alpha must survive levels=1");
    }

    // Real H.264 clip with keyframes starting at levels=1.
    let clip = home.join("clip.mp4");
    let colours = [[200u8, 40, 90], [40, 200, 90], [90, 40, 200]];
    fs::write(&clip, build_encoded_clip(32, 16, &colours)).unwrap();
    let clip_out = home.join("level-one-clip.mov");
    let clip_res = server.call_ok(json!({
        "source": clip,
        "output": clip_out,
        "levels": 1,
        "dither": "none",
        "keyframes": [
            {"time_ms": 0, "levels": 1, "easing": "linear"},
            {"time_ms": 80, "levels": 4, "easing": "linear"}
        ],
    }));
    assert_eq!(clip_res["posterize"]["levels"], json!(1));
    assert_eq!(clip_res["posterize"]["keyframes"][0]["levels"], json!(1));
    assert_eq!(clip_res["posterize"]["frames"], json!(3));
    assert_eq!(clip_res["posterize"]["active_frames"], json!(3));
    assert!(clip_out.is_file());

    // Saved defaults accept levels=1 and reject levels=0.
    let set_one = bin_cmd(&home)
        .args(["--settings-set", r#"posterize_effect={"levels":1}"#])
        .output()
        .expect("run --settings-set for levels=1");
    assert!(
        set_one.status.success(),
        "saved defaults must accept levels=1: stderr={}",
        String::from_utf8_lossy(&set_one.stderr)
    );
    let set_zero = bin_cmd(&home)
        .args(["--settings-set", r#"posterize_effect={"levels":0}"#])
        .output()
        .expect("run --settings-set for levels=0");
    assert!(
        !set_zero.status.success(),
        "saved defaults must reject levels=0"
    );
}

/// User levels above 256 are accepted across CLI, served RPC, and keyframes
/// rather than refused by an artificial 8-bit ceiling.
#[test]
fn levels_above_256_run_across_cli_and_served_rpc() {
    let home = ScratchDir::new("above-256");
    let source = home.join("picture.ppm");
    let rows = vec![
        vec![[0u8, 17, 33]; 8],
        vec![[64, 128, 192]; 8],
        vec![[210, 240, 255]; 8],
    ];
    let (width, _) = write_ppm_rows(&source, &rows);
    let mut flat = Vec::new();
    for row in &rows {
        flat.extend_from_slice(row);
    }

    let server = ServeHarness::start(&home.join("data"));
    for levels in [257u32, 1024] {
        let cli_out = home.join(format!("cli-{levels}.ppm"));
        let cli_res = cli_ok(
            &home,
            &json!({
                "source": source,
                "output": cli_out,
                "levels": levels,
                "dither": "none",
            }),
        );
        assert_eq!(cli_res["posterize"]["levels"], json!(levels));

        let rpc_out = home.join(format!("rpc-{levels}.ppm"));
        let rpc_res = server.call_ok(json!({
            "source": source,
            "output": rpc_out,
            "levels": levels,
            "dither": "none",
        }));
        assert_eq!(rpc_res["posterize"]["levels"], json!(levels));

        let (_, _, written) = read_ppm(&cli_out);
        let expected = reference_picture(&flat, width as usize, levels, "none", 1.0);
        assert_eq!(written, expected, "levels={levels} did not match reference");
        assert_eq!(
            fs::read(&cli_out).unwrap(),
            fs::read(&rpc_out).unwrap(),
            "CLI and served RPC disagreed for levels={levels}"
        );
    }

    // Keyframed levels above 256 also run cleanly over a real encoded clip.
    let clip = home.join("clip.mp4");
    let colours = [[200u8, 40, 90], [40, 200, 90], [90, 40, 200]];
    fs::write(&clip, build_encoded_clip(32, 16, &colours)).unwrap();
    let clip_out = home.join("keyframed-above-256.mov");
    let clip_res = server.call_ok(json!({
        "source": clip,
        "output": clip_out,
        "levels": 512,
        "dither": "none",
        "keyframes": [
            {"time_ms": 0, "levels": 512, "easing": "linear"},
            {"time_ms": 80, "levels": 1024, "easing": "linear"}
        ],
    }));
    assert_eq!(clip_res["posterize"]["levels"], json!(512));
    assert_eq!(clip_res["posterize"]["keyframes"][0]["levels"], json!(512));
    assert_eq!(clip_res["posterize"]["keyframes"][1]["levels"], json!(1024));
    assert!(clip_out.is_file());
}

/// The scratch directory name must stay unique across processes and over
/// time without carrying a sequence number, so the only numeric components
/// are the process id and the nanosecond clock.
#[test]
fn the_scratch_directory_name_carries_no_sequence() {
    let mut names: Vec<String> = Vec::new();
    for _ in 0..16 {
        let name = scratch_directory_name("naming");
        assert!(
            !names.contains(&name),
            "scratch names must stay unique without a sequence: {name}"
        );
        names.push(name);
    }
    for name in &names {
        let parts: Vec<&str> = name.split('-').collect();
        assert_eq!(parts.len(), 8, "unexpected scratch name shape: {name}");
        assert_eq!(
            &parts[..6],
            &["disc", "library", "posterize", "effect", "e2e", "naming"]
        );
        assert_eq!(
            parts[6],
            std::process::id().to_string(),
            "the penultimate component is the process id: {name}"
        );
        let clock: u128 = parts[7].parse().expect("the clock component");
        assert!(
            clock >= 1_000_000_000_000_000,
            "the final component is the nanosecond clock, not a sequence: {name}"
        );
    }
}

/// The integration audit found posterize-effect registered against a master
/// that had moved on: kaleidoscope, tilt-shift, motion blur and bloom had
/// landed on master while this feature was being finished. The merge kept
/// both sides; this pins the wiring of every operation added on either side
/// so a dropped registration fails here rather than silently at the GUI,
/// catalog, or settings boundary.
#[test]
fn the_merged_surface_keeps_both_sides_wired() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let widget: Value = parse_json(
        &fs::read_to_string(manifest.join("design/widgets/widget.disc-library.operations.dzv3"))
            .expect("read the operations widget declaration"),
    )
    .expect("the operations widget declaration is JSON");
    let controls = &widget["controls"];
    for name in [
        "posterize_effect",
        "kaleidoscope",
        "tilt_shift",
        "motion_blur",
        "bloom_effect",
        "watercolor_effect",
        "halftone_print",
        "library_playlists",
        "audio_vibrato",
        "teletext_subtitles",
        "capture_performance",
        "audio_stereo_widening",
        "generation_loss_detection",
    ] {
        assert!(
            controls.get(name).is_some(),
            "the merged widget declaration lost the {name} control"
        );
    }
    let vibrato_fields: Vec<&str> = controls["audio_vibrato"]["fields"]
        .as_array()
        .expect("the audio vibrato control fields")
        .iter()
        .map(|field| field.as_str().expect("a field name"))
        .collect();
    for field in [
        "rate_hz:float",
        "depth_cents:float",
        "waveform:choice:sine|triangle|smoothed_square",
    ] {
        assert!(
            vibrato_fields.contains(&field),
            "the audio vibrato control lost the {field} field: {vibrato_fields:?}"
        );
    }
    let playlist_fields: Vec<&str> = controls["library_playlists"]["fields"]
        .as_array()
        .expect("the library playlist control fields")
        .iter()
        .map(|field| field.as_str().expect("a field name"))
        .collect();
    for field in [
        "mode:choice:sequential|shuffle|repeat_one|repeat_all",
        "items:list:path.path",
    ] {
        assert!(
            playlist_fields.contains(&field),
            "the library playlist control lost the {field} field: {playlist_fields:?}"
        );
    }
    let posterize_fields: Vec<&str> = controls["posterize_effect"]["fields"]
        .as_array()
        .expect("the posterize control fields")
        .iter()
        .map(|field| field.as_str().expect("a field name"))
        .collect();
    for field in [
        "source:path",
        "output:path",
        "levels:uint",
        "dither:choice:none|ordered|floyd_steinberg",
        "strength:float",
        "keyframes:list:time_ms.uint|levels.uint|strength.float|dither.text|easing.text",
        "start_seconds:float",
        "end_seconds:float",
        "workers:uint",
        "accelerator:choice:auto|gpu|npu|simd|cpu",
        "bitrate_kbps:uint",
    ] {
        assert!(
            posterize_fields.contains(&field),
            "the posterize control lost the {field} field: {posterize_fields:?}"
        );
    }
    // The master side of the merge contributes its own operations; every
    // one of them must keep its widget controls alongside the posterize
    // controls this lane adds.
    let merged_fields: [(&str, &[&str]); 4] = [
        (
            "teletext_subtitles",
            &[
                "source:path",
                "output:path",
                "page:uint",
                "format:choice:srt|vtt|ttml",
                "boxes:choice:auto|boxed|all",
                "final_hold_ms:uint",
            ],
        ),
        (
            "capture_performance",
            &[
                "cpu_warn_percent:float",
                "cpu_critical_percent:float",
                "memory_warn_percent:float",
                "window_frames:uint",
                "ring_capacity:uint",
            ],
        ),
        (
            "audio_stereo_widening",
            &[
                "width:float",
                "low_width:float",
                "mid_width:float",
                "high_width:float",
                "bass_mono_hz:float",
                "mix:float",
            ],
        ),
        (
            "generation_loss_detection",
            &[
                "source:path",
                "output:path",
                "frame_start:uint",
                "frame_count:uint",
                "sensitivity:float",
                "cut_threshold:float",
                "min_repetitions:uint",
            ],
        ),
    ];
    for (name, fields) in merged_fields {
        let declared: Vec<&str> = controls[name]["fields"]
            .as_array()
            .unwrap_or_else(|| panic!("the {name} control fields"))
            .iter()
            .map(|field| field.as_str().expect("a field name"))
            .collect();
        for field in fields {
            assert!(
                declared.contains(field),
                "the {name} control lost the {field} field: {declared:?}"
            );
        }
    }

    let home = ScratchDir::new("wiring");
    let server = ServeHarness::start(&home.join("data"));
    let posterize = &server.tool("posterize_effect")["inputSchema"]["properties"];
    for field in [
        "levels",
        "dither",
        "strength",
        "keyframes",
        "start_seconds",
        "end_seconds",
        "workers",
        "accelerator",
        "bitrate_kbps",
    ] {
        assert!(
            posterize.get(field).is_some(),
            "the served catalog lost the posterize {field} control"
        );
    }
    let master_side: [(&str, &[&str]); 9] = [
        (
            "kaleidoscope",
            &[
                "segments", "center_x", "rotation", "zoom", "blend", "sampling",
            ],
        ),
        (
            "tilt_shift",
            &[
                "position",
                "angle",
                "focus_width",
                "max_blur",
                "preview_focus",
            ],
        ),
        (
            "motion_blur",
            &[
                "mode",
                "strength",
                "angle",
                "samples",
                "temporal",
                "max_cached_frames",
            ],
        ),
        (
            "bloom_effect",
            &[
                "threshold",
                "softness",
                "radius",
                "intensity",
                "tint",
                "blend",
            ],
        ),
        (
            "audio_vibrato",
            &[
                "waveform",
                "rate_hz",
                "depth_cents",
                "phase_deg",
                "stereo_offset_deg",
                "fade_in_ms",
                "mix",
                "square_smoothing",
            ],
        ),
        (
            "teletext_subtitles",
            &["page", "pid", "output_pid", "final_hold_ms"],
        ),
        ("capture_performance", &["action", "thresholds"]),
        ("audio_stereo_widening", &["width", "mix", "bass_mono_hz"]),
        (
            "generation_loss_detection",
            &["sensitivity", "cut_threshold", "min_repetitions"],
        ),
    ];
    for (name, fields) in master_side {
        let properties = &server.tool(name)["inputSchema"]["properties"];
        for field in fields {
            assert!(
                properties.get(field).is_some(),
                "the served catalog lost the master-side {name} {field} control"
            );
        }
    }
    let playlists = &server.tool("library_playlists")["inputSchema"]["properties"];
    let playlist_actions = playlists["action"]["enum"]
        .as_array()
        .expect("the library playlist action enum");
    for action in ["status", "play", "set_mode"] {
        assert!(
            playlist_actions.iter().any(|a| a.as_str() == Some(action)),
            "the served catalog lost the library playlist {action} action"
        );
    }
    assert!(
        playlists.get("items").is_some(),
        "the served catalog lost the library playlist items control"
    );

    // Every merged operations row must validate and be described by the
    // shipped binary; a row dropped or broken on either side fails here.
    let described = bin_cmd(&home)
        .args(["--settings-describe"])
        .output()
        .expect("run disc-library --settings-describe");
    assert!(
        described.status.success(),
        "--settings-describe failed: {}",
        String::from_utf8_lossy(&described.stderr)
    );
    let rows: Value =
        parse_json_bytes(&described.stdout).expect("--settings-describe returns JSON");
    let rows = rows.as_array().expect("an array of setting rows");
    for key in [
        "posterize_effect",
        "kaleidoscope",
        "tilt_shift",
        "motion_blur",
        "bloom_effect",
        "library_playlists",
        "audio_vibrato",
        "teletext_subtitles",
        "capture_performance",
        "audio_stereo_widening",
        "generation_loss_detection",
    ] {
        assert!(
            rows.iter().any(|row| row["key"].as_str() == Some(key)),
            "--settings-describe lost the {key} row"
        );
    }
}

// ---------------------------------------------------------------------------
// 16-bit PPM and 8-bit/high-depth timeline boundary regression coverage
// ---------------------------------------------------------------------------

fn write_ppm16_rows(path: &Path, rows: &[Vec<[u16; 3]>]) -> (u32, u32) {
    let width = rows.first().map(Vec::len).unwrap_or(0) as u32;
    let height = rows.len() as u32;
    let mut bytes = format!("P6\n{width} {height}\n65535\n").into_bytes();
    for row in rows {
        for pixel in row {
            for channel in pixel {
                bytes.extend_from_slice(&channel.to_be_bytes());
            }
        }
    }
    fs::write(path, bytes).unwrap();
    (width, height)
}

fn read_ppm16(path: &Path) -> (u32, u32, Vec<[u16; 3]>) {
    let bytes = fs::read(path).unwrap();
    let mut at = 0usize;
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
    let magic = token(&bytes, &mut at);
    assert_eq!(magic, "P6", "the file is a binary PPM");
    let width: u32 = token(&bytes, &mut at).parse().unwrap();
    let height: u32 = token(&bytes, &mut at).parse().unwrap();
    let peak: u32 = token(&bytes, &mut at).parse().unwrap();
    assert_eq!(peak, 65535, "the PPM carries 16-bit samples");
    at += 1;
    let payload = &bytes[at..];
    assert_eq!(payload.len(), (width as usize) * (height as usize) * 6);
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for chunk in payload.chunks_exact(6) {
        pixels.push([
            u16::from_be_bytes([chunk[0], chunk[1]]),
            u16::from_be_bytes([chunk[2], chunk[3]]),
            u16::from_be_bytes([chunk[4], chunk[5]]),
        ]);
    }
    (width, height, pixels)
}

fn read_rgb16_png(path: &Path) -> (usize, usize, Vec<[u16; 3]>) {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "the file is a PNG");
    let mut at = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut depth = 0u8;
    let mut colour = 0u8;
    let mut stream = Vec::new();
    while at + 12 <= bytes.len() {
        let len =
            u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize;
        let kind = [bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]];
        let payload = &bytes[at + 8..at + 8 + len];
        match &kind {
            b"IHDR" => {
                width =
                    u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
                height =
                    u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
                depth = payload[8];
                colour = payload[9];
            }
            b"IDAT" => stream.extend_from_slice(payload),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + len;
    }
    assert_eq!(depth, 16, "the PNG carries 16-bit samples");
    assert_eq!(colour, 2, "the PNG carries 16-bit RGB without alpha");
    let raw = inflate_fixed(&stream[2..]);
    let bpp = 6usize;
    let stride = 1 + width * bpp;
    assert_eq!(raw.len(), height * stride);
    let mut pixels = Vec::with_capacity(width * height);
    let mut previous = vec![0u8; width * bpp];
    for row in 0..height {
        let line = &raw[row * stride..(row + 1) * stride];
        let filter = line[0];
        let mut current = vec![0u8; width * bpp];
        for index in 0..width * bpp {
            let raw_byte = line[1 + index];
            let left = if index >= bpp {
                current[index - bpp]
            } else {
                0
            };
            let above = previous[index];
            let corner = if index >= bpp {
                previous[index - bpp]
            } else {
                0
            };
            current[index] = match filter {
                0 => raw_byte,
                1 => raw_byte.wrapping_add(left),
                2 => raw_byte.wrapping_add(above),
                3 => raw_byte.wrapping_add(((u16::from(left) + u16::from(above)) / 2) as u8),
                4 => raw_byte.wrapping_add(paeth(left, above, corner)),
                other => panic!("unexpected PNG filter {other}"),
            };
        }
        for col in 0..width {
            let off = col * 6;
            pixels.push([
                u16::from_be_bytes([current[off], current[off + 1]]),
                u16::from_be_bytes([current[off + 2], current[off + 3]]),
                u16::from_be_bytes([current[off + 4], current[off + 5]]),
            ]);
        }
        previous = current;
    }
    (width, height, pixels)
}

fn reference_picture16(
    pixels: &[[u16; 3]],
    width: usize,
    levels: u32,
    dither: &str,
    strength: f64,
) -> Vec<[u16; 3]> {
    if levels == 1 {
        let target = (65535.0_f64 * 0.5).round();
        return pixels
            .iter()
            .map(|pixel| {
                let mut rgb = [0u16; 3];
                for channel in 0..3 {
                    let value = f64::from(pixel[channel]);
                    rgb[channel] = (value + strength * (target - value))
                        .round()
                        .clamp(0.0, 65535.0) as u16;
                }
                rgb
            })
            .collect();
    }
    let step = 65535.0 / f64::from(levels - 1);
    let mut out = Vec::with_capacity(pixels.len());
    for (index, pixel) in pixels.iter().enumerate() {
        let row = index / width;
        let column = index % width;
        let mut rgb = [0u16; 3];
        for channel in 0..3 {
            let value = f64::from(pixel[channel]);
            let offset = match dither {
                "ordered" => ordered_offset(row, column, step),
                _ => 0.0,
            };
            let biased = (value + offset).clamp(0.0, 65535.0);
            let rung = ((biased / step).round() * step).clamp(0.0, 65535.0);
            rgb[channel] = (value + strength * (rung - value))
                .round()
                .clamp(0.0, 65535.0) as u16;
        }
        out.push(rgb);
    }
    out
}

/// Regression: 16-bit P6 PPM stills (`maxval = 65535`) must render at full
/// 16-bit depth to both 16-bit P6 PPM and 16-bit PNG over CLI and served RPC.
#[test]
fn a_sixteen_bit_ppm_still_renders_at_full_depth_to_ppm_and_png() {
    let home = ScratchDir::new("ppm16");
    let source = home.join("picture16.ppm");
    let rows = vec![
        vec![
            [0u16, 123, 1000],
            [16384, 21845, 32768],
            [45000, 54321, 65535],
        ],
        vec![
            [777u16, 8888, 19999],
            [30001, 40002, 50003],
            [60004, 62500, 65400],
        ],
    ];
    let (width, height) = write_ppm16_rows(&source, &rows);
    let mut flat = Vec::new();
    for row in &rows {
        flat.extend_from_slice(row);
    }

    let server = ServeHarness::start(&home.join("data"));

    // 16-bit PPM -> 16-bit PPM at 4 levels, 512 levels (above 8-bit), and 1 level.
    for (levels, dither, strength) in [
        (4u32, "none", 1.0),
        (512, "none", 1.0),
        (1, "none", 1.0),
        (4, "ordered", 0.75),
    ] {
        let cli_out = home.join(format!("cli-{levels}-{dither}.ppm"));
        let cli_res = cli_ok(
            &home,
            &json!({
                "source": source,
                "output": cli_out,
                "levels": levels,
                "dither": dither,
                "strength": strength,
            }),
        );
        assert_eq!(cli_res["bit_depth"], json!(16));
        assert_eq!(cli_res["format"], json!("ppm"));
        assert_eq!(cli_res["alpha"], json!(false));
        assert_eq!(cli_res["width"], json!(width));
        assert_eq!(cli_res["height"], json!(height));

        let (out_w, out_h, written) = read_ppm16(&cli_out);
        assert_eq!((out_w, out_h), (width, height));
        let expected = reference_picture16(&flat, width as usize, levels, dither, strength);
        assert_eq!(
            written, expected,
            "16-bit PPM output diverged for levels={levels} dither={dither}"
        );

        let rpc_out = home.join(format!("rpc-{levels}-{dither}.ppm"));
        let rpc_res = server.call_ok(json!({
            "source": source,
            "output": rpc_out,
            "levels": levels,
            "dither": dither,
            "strength": strength,
        }));
        assert_eq!(rpc_res["bit_depth"], json!(16));
        assert_eq!(
            fs::read(&cli_out).unwrap(),
            fs::read(&rpc_out).unwrap(),
            "CLI and served RPC disagreed for 16-bit PPM levels={levels}"
        );
    }

    // 16-bit PPM -> 16-bit PNG preserves full 16-bit precision without alpha.
    let png_out = home.join("out16.png");
    let png_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": png_out,
            "levels": 512,
            "dither": "none",
        }),
    );
    assert_eq!(png_res["bit_depth"], json!(16));
    assert_eq!(png_res["format"], json!("png"));
    assert_eq!(png_res["alpha"], json!(false));
    let (pw, ph, png_pixels) = read_rgb16_png(&png_out);
    assert_eq!((pw, ph), (width as usize, height as usize));
    assert_eq!(
        png_pixels,
        reference_picture16(&flat, width as usize, 512, "none", 1.0)
    );
}

/// Build a real QuickTime MOV carrying uncompressed 16-bit ARGB (`b64a`)
/// frames at exact rational frame rate `timescale / frame_dur`.
fn build_b64a_mov(
    width: usize,
    height: usize,
    colours: &[[u8; 3]],
    timescale: u32,
    frame_dur: u32,
) -> Vec<u8> {
    let count = colours.len() as u32;
    let mut samples = Vec::with_capacity(colours.len());
    for colour in colours {
        let mut frame = Vec::with_capacity(width * height * 8);
        let r = u16::from(colour[0]) * 257;
        let g = u16::from(colour[1]) * 257;
        let b = u16::from(colour[2]) * 257;
        for _ in 0..(width * height) {
            for ch in [65535u16, r, g, b] {
                frame.extend_from_slice(&ch.to_be_bytes());
            }
        }
        samples.push(frame);
    }

    let duration = frame_dur * count;
    let ftyp = mp4_box(b"ftyp", b"qt  \x00\x00\x00\x00qt  ");
    let mdat_offset = (ftyp.len() + 8) as u32;
    let mut mdat_body = Vec::new();
    for sample in &samples {
        mdat_body.extend_from_slice(sample);
    }
    let mdat = mp4_box(b"mdat", &mdat_body);

    let mut mvhd = vec![0u8; 100];
    mvhd[12..16].copy_from_slice(&timescale.to_be_bytes());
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
    mdhd[12..16].copy_from_slice(&timescale.to_be_bytes());
    mdhd[16..20].copy_from_slice(&duration.to_be_bytes());

    let mut hdlr = vec![0u8; 25];
    hdlr[8..12].copy_from_slice(b"vide");

    let mut b64a = vec![0u8; 78];
    b64a[6..8].copy_from_slice(&1u16.to_be_bytes());
    b64a[24..26].copy_from_slice(&(width as u16).to_be_bytes());
    b64a[26..28].copy_from_slice(&(height as u16).to_be_bytes());
    b64a[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    b64a[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    b64a[40..42].copy_from_slice(&1u16.to_be_bytes());
    b64a[74..76].copy_from_slice(&64u16.to_be_bytes());
    b64a[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());

    let mut stsd = vec![0u8; 8];
    stsd[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsd.extend(mp4_box(b"b64a", &b64a));

    let mut stts = vec![0u8; 16];
    stts[4..8].copy_from_slice(&1u32.to_be_bytes());
    stts[8..12].copy_from_slice(&count.to_be_bytes());
    stts[12..16].copy_from_slice(&frame_dur.to_be_bytes());

    let mut stsc = vec![0u8; 20];
    stsc[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsc[8..12].copy_from_slice(&1u32.to_be_bytes());
    stsc[12..16].copy_from_slice(&count.to_be_bytes());
    stsc[16..20].copy_from_slice(&1u32.to_be_bytes());

    let mut stsz = vec![0u8; 12];
    stsz[8..12].copy_from_slice(&count.to_be_bytes());
    for sample in &samples {
        stsz.extend_from_slice(&(sample.len() as u32).to_be_bytes());
    }

    let mut stco = vec![0u8; 12];
    stco[4..8].copy_from_slice(&1u32.to_be_bytes());
    stco[8..12].copy_from_slice(&mdat_offset.to_be_bytes());

    let mut stbl = Vec::new();
    stbl.extend(mp4_box(b"stsd", &stsd));
    stbl.extend(mp4_box(b"stts", &stts));
    stbl.extend(mp4_box(b"stsc", &stsc));
    stbl.extend(mp4_box(b"stsz", &stsz));
    stbl.extend(mp4_box(b"stco", &stco));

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

/// Regression: 8-bit and high-depth clip renderers must use the exact same
/// millisecond frame timestamps at 24 fps (frame 1 = 42 ms, not 41 ms vs 42 ms)
/// so `start_seconds`, `end_seconds`, and keyframes apply identically.
#[test]
fn eight_bit_and_high_depth_clips_agree_on_twenty_four_fps_boundaries() {
    let home = ScratchDir::new("fps24-boundary");
    // 3 frames at 24 fps: frame 0 = 0 ms, frame 1 = 42 ms, frame 2 = 83 ms.
    let colours = [[100u8, 100, 100], [100u8, 100, 100], [100u8, 100, 100]];
    let clip8 = home.join("clip8_24fps.mp4");
    fs::write(
        &clip8,
        build_encoded_clip_with_timing(32, 16, &colours, 24000, 1000),
    )
    .unwrap();

    let clip16 = home.join("clip16_24fps.mov");
    fs::write(&clip16, build_b64a_mov(32, 16, &colours, 24000, 1000)).unwrap();

    // Boundary 1: start_seconds = 0.042 includes frame 1 (42 ms) and frame 2 (83 ms).
    let out8_start = home.join("out8_start.mov");
    let out16_start = home.join("out16_start.mov");
    let res8_start = cli_ok(
        &home,
        &json!({
            "source": clip8,
            "output": out8_start,
            "levels": 2,
            "dither": "none",
            "start_seconds": 0.042,
        }),
    );
    let res16_start = cli_ok(
        &home,
        &json!({
            "source": clip16,
            "output": out16_start,
            "levels": 2,
            "dither": "none",
            "start_seconds": 0.042,
        }),
    );
    assert_eq!(res8_start["bit_depth"], json!(8));
    assert_eq!(res16_start["bit_depth"], json!(16));
    assert_eq!(
        res8_start["posterize"]["active_frames"],
        json!(2),
        "8-bit path treats frame 1 at 24 fps as 42 ms"
    );
    assert_eq!(
        res16_start["posterize"]["active_frames"],
        json!(2),
        "high-depth path must also treat frame 1 at 24 fps as 42 ms"
    );

    // Boundary 2: end_seconds = 0.041 excludes frame 1 (42 ms), leaving only frame 0.
    let out8_end = home.join("out8_end.mov");
    let out16_end = home.join("out16_end.mov");
    let res8_end = cli_ok(
        &home,
        &json!({
            "source": clip8,
            "output": out8_end,
            "levels": 2,
            "dither": "none",
            "end_seconds": 0.041,
        }),
    );
    let res16_end = cli_ok(
        &home,
        &json!({
            "source": clip16,
            "output": out16_end,
            "levels": 2,
            "dither": "none",
            "end_seconds": 0.041,
        }),
    );
    assert_eq!(res8_end["posterize"]["active_frames"], json!(1));
    assert_eq!(res16_end["posterize"]["active_frames"], json!(1));

    // Boundary 3: keyframe at time_ms = 42 switches levels from 2 (100 -> 0)
    // to 8 (100 -> 109) on frame 1 in both paths.
    let out8_kf = home.join("out8_kf.mov");
    let out16_kf = home.join("out16_kf.mov");
    let kf_req = |src: &Path, dst: &Path| {
        json!({
            "source": src,
            "output": dst,
            "levels": 2,
            "dither": "none",
            "keyframes": [
                {"time_ms": 0, "levels": 2, "easing": "hold"},
                {"time_ms": 42, "levels": 8, "easing": "hold"}
            ],
        })
    };
    let res8_kf = cli_ok(&home, &kf_req(&clip8, &out8_kf));
    let res16_kf = cli_ok(&home, &kf_req(&clip16, &out16_kf));
    assert_eq!(res8_kf["posterize"]["active_frames"], json!(3));
    assert_eq!(res16_kf["posterize"]["active_frames"], json!(3));

    // Verify frame 0 landed on levels=2 (0) and frame 1 landed on levels=8 (~109 / ~28086)
    // in both the 8-bit PNG-in-MOV and the 16-bit b64a-in-MOV outputs.
    let (fourcc16, samples16) = inspect_isobmff_video_samples(&fs::read(&out16_kf).unwrap());
    assert_eq!(&fourcc16, b"b64a");
    assert_eq!(samples16.len(), 3);
    let f0_r16 = u16::from_be_bytes([samples16[0][2], samples16[0][3]]);
    let f1_r16 = u16::from_be_bytes([samples16[1][2], samples16[1][3]]);
    assert_eq!(f0_r16, 0, "high-depth frame 0 uses levels=2");
    let step16 = 65535.0_f64 / 7.0;
    let expected_f1_r16 = ((25700.0_f64 / step16).round() * step16).round() as u16;
    assert_eq!(
        f1_r16, expected_f1_r16,
        "high-depth frame 1 hits the time_ms=42 keyframe (levels=8)"
    );

    let (fourcc8, samples8) = inspect_isobmff_video_samples(&fs::read(&out8_kf).unwrap());
    assert_eq!(&fourcc8, b"png ");
    assert_eq!(samples8.len(), 3);
    let (_, _, f0_px) = parse_rgba8_png_bytes(&samples8[0]);
    let (_, _, f1_px) = parse_rgba8_png_bytes(&samples8[1]);
    assert_eq!(f0_px[0][0], 0, "8-bit frame 0 uses levels=2");
    assert_eq!(
        f1_px[0][0], 109,
        "8-bit frame 1 hits the time_ms=42 keyframe (levels=8)"
    );
}

/// Regression (Finding 1, R7): when a small strength causes every blended
/// channel to round back to the original integer sample, `changed_pixels` must
/// be `0` and must always equal the exact count of pixels whose written output
/// samples differ from the input across 8-bit PPM, 8-bit PNG, 16-bit PPM, and
/// Floyd-Steinberg on both CLI and served MCP.
#[test]
fn low_strength_unchanged_outputs_report_zero_changed_pixels_across_cli_and_rpc() {
    let home = ScratchDir::new("low-strength-changed");
    let server = ServeHarness::start(&home.join("data"));

    // 1. Real 8-bit P6 PPM still with levels=4, dither=none, strength=0.001.
    let ppm_in = home.join("probe8.ppm");
    write_ppm_rows(&ppm_in, &[vec![[40u8, 120, 200], [100, 150, 210]]]);
    let ppm_bytes_in = fs::read(&ppm_in).unwrap();

    for dither in ["none", "ordered", "floyd_steinberg"] {
        let cli_out = home.join(format!("cli-probe8-{dither}.ppm"));
        let cli_res = cli_ok(
            &home,
            &json!({
                "source": ppm_in,
                "output": cli_out,
                "levels": 4,
                "dither": dither,
                "strength": 0.001,
            }),
        );
        let cli_bytes = fs::read(&cli_out).unwrap();
        assert_eq!(
            cli_bytes, ppm_bytes_in,
            "8-bit PPM bytes must be unchanged for tiny strength ({dither})"
        );
        assert_eq!(
            cli_res["posterize"]["changed_pixels"],
            json!(0),
            "CLI changed_pixels must be 0 when output bytes equal input ({dither})"
        );

        let rpc_out = home.join(format!("rpc-probe8-{dither}.ppm"));
        let rpc_res = server.call_ok(json!({
            "source": ppm_in,
            "output": rpc_out,
            "levels": 4,
            "dither": dither,
            "strength": 0.001,
        }));
        assert_eq!(fs::read(&rpc_out).unwrap(), ppm_bytes_in);
        assert_eq!(
            rpc_res["posterize"]["changed_pixels"],
            json!(0),
            "MCP changed_pixels must be 0 when output bytes equal input ({dither})"
        );
    }

    // 2. Real 8-bit RGBA PNG still with levels=4, dither=none, strength=0.001.
    let png_in = home.join("probe8.png");
    let png_pixels = vec![[40u8, 120, 200, 255], [100, 150, 210, 128]];
    write_rgba8_png(&png_in, 2, 1, &png_pixels);
    let png_out = home.join("probe8-out.png");
    let png_res = cli_ok(
        &home,
        &json!({
            "source": png_in,
            "output": png_out,
            "levels": 4,
            "dither": "none",
            "strength": 0.001,
        }),
    );
    let (_, _, png_out_pixels) = read_rgba8_png(&png_out);
    assert_eq!(
        png_out_pixels, png_pixels,
        "8-bit PNG pixels must be unchanged for tiny strength"
    );
    assert_eq!(
        png_res["posterize"]["changed_pixels"],
        json!(0),
        "8-bit PNG changed_pixels must be 0 when written 8-bit output matches input"
    );

    // 3. Real 16-bit P6 PPM still with levels=4, dither=none, strength=0.00001.
    let ppm16_in = home.join("probe16.ppm");
    write_ppm16_rows(
        &ppm16_in,
        &[vec![[10_000u16, 30_000, 50_000], [20_000, 40_000, 60_000]]],
    );
    let ppm16_bytes_in = fs::read(&ppm16_in).unwrap();
    let ppm16_out = home.join("probe16-out.ppm");
    let ppm16_res = cli_ok(
        &home,
        &json!({
            "source": ppm16_in,
            "output": ppm16_out,
            "levels": 4,
            "dither": "none",
            "strength": 0.00001,
        }),
    );
    assert_eq!(fs::read(&ppm16_out).unwrap(), ppm16_bytes_in);
    assert_eq!(
        ppm16_res["posterize"]["changed_pixels"],
        json!(0),
        "16-bit PPM changed_pixels must be 0 when output bytes equal input"
    );
}

/// Regression (Finding 2, R20): every posterize CLI and served MCP execution
/// reports an R20 compute execution receipt (`selected`, `device_name`,
/// `device_class`, `cpu_isa`, `workers`, `resident_bytes`, `transfer_bytes`,
/// `memory_mode`, `precision`, `elapsed_us`, `fallback`, `discovered_accelerators`),
/// dispatches runtime CPU SIMD kernels by default, agrees bit-for-bit across
/// `auto`, `simd`, `cpu`, `gpu`, and `npu`, and refuses invalid accelerator names.
#[test]
fn r20_accelerator_dispatch_and_execution_receipt_agree_across_backends_and_surfaces() {
    let home = ScratchDir::new("r20-accel");
    let server = ServeHarness::start(&home.join("data"));

    let ppm_in = home.join("gradient.ppm");
    let rows: Vec<Vec<[u8; 3]>> = (0..8)
        .map(|y| {
            (0..33)
                .map(|x| {
                    [
                        ((x * 7 + y * 13) % 256) as u8,
                        ((x * 11 + y * 5) % 256) as u8,
                        ((x * 3 + y * 29) % 256) as u8,
                    ]
                })
                .collect()
        })
        .collect();
    write_ppm_rows(&ppm_in, &rows);

    let cpu_out = home.join("out-cpu.ppm");
    let cpu_res = cli_ok(
        &home,
        &json!({
            "source": ppm_in,
            "output": cpu_out,
            "levels": 5,
            "dither": "ordered",
            "strength": 0.85,
            "accelerator": "cpu",
        }),
    );
    let cpu_bytes = fs::read(&cpu_out).unwrap();
    let cpu_exec = &cpu_res["posterize"]["execution"];
    assert_eq!(cpu_exec["requested"], json!("cpu"));
    assert_eq!(cpu_exec["selected"], json!("cpu_scalar"));
    assert_eq!(cpu_exec["device_class"], json!("cpu"));
    assert_eq!(cpu_exec["precision"], json!("rgba8_f64"));
    assert!(cpu_exec["resident_bytes"].as_u64().unwrap_or(0) > 0);
    assert_eq!(cpu_exec["transfer_bytes"], json!(0));
    assert!(cpu_exec["fallback"].is_null());
    assert!(!cpu_exec["cpu_isa"]
        .as_array()
        .expect("cpu_isa array")
        .is_empty());

    for accel in ["auto", "simd", "gpu", "npu"] {
        let cli_out = home.join(format!("cli-{accel}.ppm"));
        let cli_res = cli_ok(
            &home,
            &json!({
                "source": ppm_in,
                "output": cli_out,
                "levels": 5,
                "dither": "ordered",
                "strength": 0.85,
                "accelerator": accel,
            }),
        );
        assert_eq!(
            fs::read(&cli_out).unwrap(),
            cpu_bytes,
            "CLI accelerator={accel} must be bit-identical to cpu scalar"
        );
        let exec = &cli_res["posterize"]["execution"];
        assert_eq!(exec["requested"], json!(accel));
        assert!(exec["workers"].as_u64().unwrap_or(0) >= 1);
        assert!(exec["resident_bytes"].as_u64().unwrap_or(0) > 0);
        assert!(exec["memory_mode"].as_str().is_some());
        assert!(exec["discovered_accelerators"].is_array());
        if matches!(accel, "gpu" | "npu") {
            assert!(
                exec["fallback"].is_object(),
                "accelerator={accel} on CPU-only/nonlinear ladder must record truthful fallback: {exec}"
            );
        }

        let rpc_out = home.join(format!("rpc-{accel}.ppm"));
        let rpc_res = server.call_ok(json!({
            "source": ppm_in,
            "output": rpc_out,
            "levels": 5,
            "dither": "ordered",
            "strength": 0.85,
            "accelerator": accel,
        }));
        assert_eq!(
            fs::read(&rpc_out).unwrap(),
            cpu_bytes,
            "MCP accelerator={accel} must be bit-identical to cpu scalar"
        );
        assert_eq!(rpc_res["posterize"]["accelerator"], json!(accel));
        assert_eq!(rpc_res["posterize"]["execution"]["requested"], json!(accel));
    }

    // Invalid accelerator name is refused cleanly on CLI and MCP without harming server health.
    let bad_out = home.join("bad-accel.ppm");
    let cli_refusal = cli_err(
        &home,
        &json!({
            "source": ppm_in,
            "output": bad_out,
            "levels": 4,
            "accelerator": "invalid_device",
        }),
    );
    assert!(cli_refusal.contains("accelerator"), "{cli_refusal}");
    assert!(!bad_out.exists());

    let rpc_refusal = server.call_err(json!({
        "source": ppm_in,
        "output": bad_out,
        "levels": 4,
        "accelerator": "invalid_device",
    }));
    assert!(rpc_refusal.contains("accelerator"), "{rpc_refusal}");
    assert!(!bad_out.exists());
}
