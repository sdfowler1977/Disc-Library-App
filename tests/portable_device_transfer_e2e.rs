use disc_library::audio_track_splitter::{audio_codecs::PcmTrack, stream};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::Duration,
};

const NAME: &str = "portable_device_transfer";
const CLI: &str = "--portable-device-transfer";
const BIN: &str = env!("CARGO_BIN_EXE_disc-library");

// ---------------------------------------------------------------------------
// Pure-std RFC 8259 JSON and NIST FIPS 180-4 SHA-256 (zero external crates)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    UInt(u64),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

impl Json {
    fn obj(entries: Vec<(&str, Json)>) -> Self {
        let mut map = BTreeMap::new();
        for (k, v) in entries {
            map.insert(k.to_owned(), v);
        }
        Self::Object(map)
    }

    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    fn as_object_mut(&mut self) -> Option<&mut BTreeMap<String, Json>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&Vec<Json>> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt(v) => Some(*v),
            Self::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    fn to_compact(&self) -> String {
        let mut out = String::new();
        write_json(self, &mut out);
        out
    }
}

fn write_json_str(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json(value: &Json, out: &mut String) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(true) => out.push_str("true"),
        Json::Bool(false) => out.push_str("false"),
        Json::UInt(n) => out.push_str(&n.to_string()),
        Json::Int(n) => out.push_str(&n.to_string()),
        Json::Float(f) => {
            let s = f.to_string();
            out.push_str(&s);
            if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                out.push_str(".0");
            }
        }
        Json::Str(s) => write_json_str(s, out),
        Json::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Json::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json_str(k, out);
                out.push(':');
                write_json(v, out);
            }
            out.push('}');
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn parse(text: &'a str) -> Result<Json, String> {
        let mut p = Self {
            bytes: text.as_bytes(),
            pos: 0,
        };
        p.ws();
        let val = p.value()?;
        p.ws();
        if p.pos != p.bytes.len() {
            return Err("trailing characters in JSON".into());
        }
        Ok(val)
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => self.lit(b"true", Json::Bool(true)),
            Some(b'f') => self.lit(b"false", Json::Bool(false)),
            Some(b'n') => self.lit(b"null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            other => Err(format!("unexpected byte {other:?} at {}", self.pos)),
        }
    }

    fn lit(&mut self, expected: &[u8], val: Json) -> Result<Json, String> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(val)
        } else {
            Err("invalid JSON literal".into())
        }
    }

    fn object(&mut self) -> Result<Json, String> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Object(map));
        }
        loop {
            self.ws();
            let k = self.string()?;
            self.ws();
            if self.next() != Some(b':') {
                return Err("expected ':'".into());
            }
            self.ws();
            let v = self.value()?;
            map.insert(k, v);
            self.ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err("expected ',' or '}'".into()),
            }
        }
        Ok(Json::Object(map))
    }

    fn array(&mut self) -> Result<Json, String> {
        self.pos += 1;
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Array(items));
        }
        loop {
            self.ws();
            items.push(self.value()?);
            self.ws();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => break,
                _ => return Err("expected ',' or ']'".into()),
            }
        }
        Ok(Json::Array(items))
    }

    fn hex4(&mut self) -> Result<u16, String> {
        let mut v = 0u16;
        for _ in 0..4 {
            let d = match self.next() {
                Some(b @ b'0'..=b'9') => u16::from(b - b'0'),
                Some(b @ b'a'..=b'f') => u16::from(b - b'a' + 10),
                Some(b @ b'A'..=b'F') => u16::from(b - b'A' + 10),
                _ => return Err("invalid \\uXXXX".into()),
            };
            v = (v << 4) | d;
        }
        Ok(v)
    }

    fn string(&mut self) -> Result<String, String> {
        if self.next() != Some(b'"') {
            return Err("expected '\"'".into());
        }
        let mut out = String::new();
        while let Some(b) = self.next() {
            match b {
                b'"' => return Ok(out),
                b'\\' => match self.next() {
                    Some(b'"') => out.push('"'),
                    Some(b'\\') => out.push('\\'),
                    Some(b'/') => out.push('/'),
                    Some(b'b') => out.push('\u{08}'),
                    Some(b'f') => out.push('\u{0C}'),
                    Some(b'n') => out.push('\n'),
                    Some(b'r') => out.push('\r'),
                    Some(b't') => out.push('\t'),
                    Some(b'u') => {
                        let first = self.hex4()?;
                        if (0xD800..=0xDBFF).contains(&first) {
                            if self.next() != Some(b'\\') || self.next() != Some(b'u') {
                                return Err("unpaired surrogate".into());
                            }
                            let second = self.hex4()?;
                            let scalar = 0x10000
                                + (((u32::from(first) - 0xD800) << 10)
                                    | (u32::from(second) - 0xDC00));
                            out.push(char::from_u32(scalar).ok_or("bad scalar")?);
                        } else {
                            out.push(char::from_u32(u32::from(first)).ok_or("bad scalar")?);
                        }
                    }
                    _ => return Err("invalid escape".into()),
                },
                b if b < 0x80 => out.push(b as char),
                first => {
                    let start = self.pos - 1;
                    let w = if first & 0xE0 == 0xC0 {
                        2
                    } else if first & 0xF0 == 0xE0 {
                        3
                    } else {
                        4
                    };
                    let s = std::str::from_utf8(&self.bytes[start..start + w])
                        .map_err(|_| "bad utf8")?;
                    out.push_str(s);
                    self.pos = start + w;
                }
            }
        }
        Err("unterminated string".into())
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "bad number")?;
        if !is_float {
            if !raw.starts_with('-') {
                if let Ok(u) = raw.parse::<u64>() {
                    return Ok(Json::UInt(u));
                }
            } else if let Ok(i) = raw.parse::<i64>() {
                return Ok(Json::Int(i));
            }
        }
        Ok(Json::Float(raw.parse::<f64>().map_err(|_| "bad float")?))
    }
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = String::with_capacity(64);
    for word in state {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

// ---------------------------------------------------------------------------
// Pure-std JSON-RPC helper for `--serve`
// ---------------------------------------------------------------------------

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn enable_mcp_settings(data_dir: &Path) {
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(data_dir.join("settings"), rows.join("\n")).expect("settings write");
}

fn start_serve(data_dir: &Path) -> (ChildGuard, u16, String) {
    let port = TcpListener::bind("127.0.0.1:0")
        .expect("free port")
        .local_addr()
        .expect("port")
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
        .expect("serve output");
    assert!(
        line.contains("/mcp"),
        "--serve failed to advertise /mcp: {line:?}"
    );
    let key = fs::read_to_string(data_dir.join("server.key")).expect("server.key");
    (child, port, key.trim().to_owned())
}

fn rpc_reply(port: u16, key: &str, method: &str, params: Json) -> Json {
    let body = Json::obj(vec![
        ("jsonrpc", Json::Str("2.0".into())),
        ("id", Json::UInt(1)),
        ("method", Json::Str(method.into())),
        ("params", params),
    ])
    .to_compact();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .expect("timeout");
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("write");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("read");
    let (_, payload) = response
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("bad RPC reply: {response}"));
    Parser::parse(payload).unwrap_or_else(|e| panic!("bad RPC JSON: {e}: {response}"))
}

fn rpc_call(port: u16, key: &str, method: &str, params: Json) -> Json {
    rpc_reply(port, key, method, params)
        .get("result")
        .cloned()
        .expect("result")
}

fn tool_call(port: u16, key: &str, name: &str, arguments: Json) -> Json {
    let result = rpc_call(
        port,
        key,
        "tools/call",
        Json::obj(vec![
            ("name", Json::Str(name.into())),
            ("arguments", arguments),
        ]),
    );
    assert_eq!(
        result.get("isError").and_then(Json::as_bool),
        Some(false),
        "tool call failed: {result:?}"
    );
    result
        .get("structuredContent")
        .cloned()
        .expect("structuredContent")
}

// ---------------------------------------------------------------------------
// Test fixtures (all pure-Rust, silent, zero external tools)
// ---------------------------------------------------------------------------

#[test]
fn feature_documentation_cites_verifiable_reference_floor() {
    let documentation = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/portable-device-transfer.md"),
    )
    .expect("feature documentation is available");
    assert!(documentation.contains("## Method notes"));
    assert!(documentation.contains("## Reference floor"));
    for citation in [
        "RFC 8259",
        "FIPS 180-4",
        "RFC 9639",
        "WAVEFORMATEX",
        "GetDriveTypeW",
        "ISO/IEC 14496",
        "IEC 80000-13",
        "https://",
    ] {
        assert!(
            documentation.contains(citation),
            "missing reference floor citation {citation}"
        );
    }
}

#[test]
fn operations_widget_declares_portable_transfer_with_canonical_digest() {
    let raw = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("design/widgets/widget.disc-library.operations.dzv3"),
    )
    .expect("operations widget is available");
    let mut document = Parser::parse(&raw).expect("operations widget parses");
    let control = document
        .get("controls")
        .and_then(|c| c.get("portable_device_transfer"))
        .expect("portable_device_transfer control");
    let actions: Vec<&str> = control
        .get("actions")
        .and_then(Json::as_array)
        .expect("actions")
        .iter()
        .filter_map(Json::as_str)
        .collect();
    for expected in [
        "scan",
        "plan",
        "transfer",
        "status",
        "profile_save",
        "profile_list",
        "profile_delete",
    ] {
        assert!(actions.contains(&expected), "missing action {expected}");
    }
    let fields: Vec<&str> = control
        .get("fields")
        .and_then(Json::as_array)
        .expect("fields")
        .iter()
        .filter_map(Json::as_str)
        .map(|spec| spec.split(':').next().unwrap_or_default())
        .collect();
    for expected in [
        "destination",
        "format",
        "collision",
        "verify",
        "items",
        "playlist",
        "collection",
        "workers",
    ] {
        assert!(fields.contains(&expected), "missing field {expected}");
    }
    let declared = document
        .get("content_digest")
        .and_then(Json::as_str)
        .expect("widget digest")
        .to_owned();
    document.as_object_mut().unwrap().remove("content_digest");
    let canonical = document.to_compact();
    let computed = format!("sha256:{}", sha256_hex(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations widget digest matches its content"
    );
}

/// Silent one-second mono 16-bit WAV made with the product's own codec.
fn silent_wav(root: &Path, name: &str) -> PathBuf {
    let rate = 8000u32;
    let samples = (0..rate)
        .map(|i| 0.5 * (std::f32::consts::TAU * 440. * i as f32 / rate as f32).sin())
        .collect();
    let track = PcmTrack::new(rate, 1, samples);
    let path = root.join(name);
    fs::write(&path, stream::write_wav(&track).unwrap()).unwrap();
    path
}

/// Valid Microsoft WAVE_FORMAT_PCM (tag 1), mono, 8 kHz, 8-bit unsigned PCM WAV.
fn wav_8bit_pcm(root: &Path, name: &str) -> PathBuf {
    let rate = 8_000u32;
    let frames = rate as usize;
    let mut bytes = Vec::with_capacity(44 + frames);
    let data_len = frames as u32;
    let riff_len = 36 + data_len;
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&riff_len.to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&8u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for i in 0..frames {
        let s = (std::f32::consts::TAU * 440.0 * i as f32 / rate as f32).sin();
        bytes.push((128.0 + s * 64.0).round() as u8);
    }
    let path = root.join(name);
    fs::write(&path, bytes).unwrap();
    path
}

struct Lab {
    data: PathBuf,
    root: PathBuf,
    dest: PathBuf,
}
impl Lab {
    fn new(test: &str) -> Self {
        let data =
            std::env::temp_dir().join(format!("portable-transfer-{test}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&data);
        let root = data.join("media");
        let dest = data.join("destination");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&dest).unwrap();
        Self { data, root, dest }
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(BIN);
        cmd.env("DISC_LIBRARY_DATA", &self.data);
        cmd
    }
    fn action(&self, action: &str, mut request: Json) -> Json {
        request
            .as_object_mut()
            .unwrap()
            .insert("action".into(), Json::Str(action.into()));
        let raw = request.to_compact();
        let out = self.command().args([CLI, &raw]).output().unwrap();
        assert!(
            out.status.success(),
            "{raw}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        Parser::parse(&stdout).unwrap_or_else(|e| panic!("bad stdout JSON: {e}: {stdout}"))
    }
    fn refusal(&self, action: &str, mut request: Json) -> String {
        request
            .as_object_mut()
            .unwrap()
            .insert("action".into(), Json::Str(action.into()));
        let raw = request.to_compact();
        let out = self.command().args([CLI, &raw]).output().unwrap();
        assert!(
            !out.status.success(),
            "{raw}: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        String::from_utf8_lossy(&out.stderr).to_string()
    }
    fn rooted(&self, mut request: Json) -> Json {
        let map = request.as_object_mut().unwrap();
        map.insert("root".into(), Json::Str(self.root.to_str().unwrap().into()));
        map.insert(
            "destination".into(),
            Json::Str(self.dest.to_str().unwrap().into()),
        );
        request
    }
}
impl Drop for Lab {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.data);
    }
}

#[test]
fn cli_transfer_copies_sidecars_verifies_and_resumes() {
    let lab = Lab::new("success");
    let sweep = silent_wav(&lab.root, "Sweep.wav");
    let other = silent_wav(&lab.root, "Alternate.wav");
    fs::write(
        lab.root.join("Sweep.srt"),
        b"1\n00:00:00,000 --> 00:00:01,000\nHello\n",
    )
    .unwrap();
    let originals = [fs::read(&sweep).unwrap(), fs::read(&other).unwrap()];

    // A named destination scan reports free space without enumerating fixed mounts.
    let scan = lab.action(
        "scan",
        Json::obj(vec![(
            "destination",
            Json::Str(lab.dest.to_str().unwrap().into()),
        )]),
    );
    assert_eq!(scan.get("action").and_then(Json::as_str), Some("scan"));
    let dests = scan.get("destinations").and_then(Json::as_array).unwrap();
    assert_eq!(dests.len(), 1);
    assert!(dests[0].get("free_bytes").and_then(Json::as_u64).unwrap() > 0);

    let report = lab.action(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("Sweep.wav".into())])),
            ("workers", Json::UInt(1)),
        ])),
    );
    assert_eq!(
        report
            .get("totals")
            .and_then(|t| t.get("transferred"))
            .and_then(Json::as_u64),
        Some(2)
    );
    assert_eq!(
        report
            .get("totals")
            .and_then(|t| t.get("failed"))
            .and_then(Json::as_u64),
        Some(0)
    );
    assert_eq!(report.get("workers_used").and_then(Json::as_u64), Some(1));
    assert_eq!(report.get("cancelled").and_then(Json::as_bool), Some(false));
    for file in report.get("files").and_then(Json::as_array).unwrap() {
        assert_eq!(
            file.get("digest").and_then(Json::as_str).map(str::len),
            Some(64)
        );
        assert!(file.get("size_bytes").and_then(Json::as_u64).unwrap() > 0);
    }
    assert!(lab.dest.join("Sweep/Sweep.wav").is_file());
    assert!(lab.dest.join("Sweep/Sweep.srt").is_file());
    assert!(!lab.dest.join("Alternate").exists());
    assert_eq!(fs::read(&sweep).unwrap(), originals[0]);
    assert_eq!(fs::read(&other).unwrap(), originals[1]);

    let status = lab.action("status", Json::obj(vec![]));
    assert_eq!(status.get("action").and_then(Json::as_str), Some("status"));
    assert!(
        status
            .get("state")
            .and_then(|s| s.get("entries"))
            .and_then(Json::as_array)
            .unwrap()
            .len()
            >= 2
    );

    // Second identical run resumes both verified files.
    let again = lab.action(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("Sweep.wav".into())])),
            ("workers", Json::UInt(1)),
        ])),
    );
    assert_eq!(again.get("resumed").and_then(Json::as_u64), Some(2));
    assert_eq!(
        again
            .get("totals")
            .and_then(|t| t.get("transferred"))
            .and_then(Json::as_u64),
        Some(0)
    );
}

#[test]
fn cli_scoped_failures_keep_sources_and_existing_files() {
    let lab = Lab::new("failures");
    let sweep = silent_wav(&lab.root, "Sweep.wav");
    let original = fs::read(&sweep).unwrap();

    // Missing selection fails before anything publishes.
    let error = lab.refusal(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("Missing.wav".into())])),
            ("workers", Json::UInt(1)),
        ])),
    );
    assert!(error.contains("Missing.wav"), "{error}");
    assert_eq!(fs::read_dir(&lab.dest).unwrap().count(), 0);

    // Empty selection fails the same way.
    let empty = lab.refusal(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![])),
            ("workers", Json::UInt(1)),
        ])),
    );
    assert!(empty.contains("selection"), "{empty}");

    // Collision with fail policy reports the conflict and keeps existing file and source.
    fs::create_dir_all(lab.dest.join("Sweep")).unwrap();
    fs::write(lab.dest.join("Sweep/Sweep.wav"), b"keep me").unwrap();
    let report = lab.action(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("Sweep.wav".into())])),
            ("collision", Json::Str("fail".into())),
            ("workers", Json::UInt(1)),
        ])),
    );
    assert_eq!(
        report
            .get("totals")
            .and_then(|t| t.get("failed"))
            .and_then(Json::as_u64),
        Some(1)
    );
    assert_eq!(
        fs::read(lab.dest.join("Sweep/Sweep.wav")).unwrap(),
        b"keep me"
    );
    assert_eq!(fs::read(&sweep).unwrap(), original);

    // Rename policy publishes beside the occupied file with no sequence number and no 999 cap.
    for n in 2..=1001u32 {
        fs::write(lab.dest.join(format!("Sweep/Sweep ({n}).wav")), b"occupied").unwrap();
    }
    let renamed = lab.action(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("Sweep.wav".into())])),
            ("collision", Json::Str("rename".into())),
            ("workers", Json::UInt(1)),
        ])),
    );
    assert_eq!(
        renamed
            .get("totals")
            .and_then(|t| t.get("transferred"))
            .and_then(Json::as_u64),
        Some(1)
    );
    let published = renamed.get("files").and_then(Json::as_array).unwrap()[0]
        .get("destination")
        .and_then(Json::as_str)
        .unwrap();
    assert!(Path::new(published).is_file());
    assert!(
        !published.contains("(2)"),
        "rename must not use sequence numbers: {published}"
    );
    assert_eq!(
        fs::read(lab.dest.join("Sweep/Sweep.wav")).unwrap(),
        b"keep me"
    );

    // Enormous reserve makes plan report shortfall and transfer refuse.
    let planned = lab.action(
        "plan",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("Sweep.wav".into())])),
            ("reserve_bytes", Json::UInt(u64::MAX / 2)),
        ])),
    );
    assert_eq!(
        planned
            .get("capacity")
            .and_then(|c| c.get("fits"))
            .and_then(Json::as_bool),
        Some(false)
    );
    let short = lab.refusal(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("Sweep.wav".into())])),
            ("reserve_bytes", Json::UInt(u64::MAX / 2)),
            ("restart", Json::Bool(true)),
            ("workers", Json::UInt(1)),
        ])),
    );
    assert!(short.contains("short by"), "{short}");
}

#[test]
fn cli_regression_covers_audit_defects_end_to_end() {
    let lab = Lab::new("audit-regressions");
    let track = silent_wav(&lab.root, "Track.wav");
    fs::write(
        lab.root.join("Track.srt"),
        b"1\n00:00:00,000 --> 00:00:01,000\nLine\n",
    )
    .unwrap();
    let wav8 = wav_8bit_pcm(&lab.root, "EightBit.wav");

    // Finding 3: default scan never classifies `/` or `/boot/efi` as portable.
    let scan = lab.action("scan", Json::obj(vec![]));
    for entry in scan.get("destinations").and_then(Json::as_array).unwrap() {
        let path = entry.get("path").and_then(Json::as_str).unwrap_or_default();
        assert_ne!(path, "/", "root filesystem must not be classified portable");
        assert_ne!(
            path, "/boot/efi",
            "EFI partition must not be classified portable"
        );
    }

    // Finding 9: absolute path outside library root is refused.
    let outside_dir = lab.data.join("outside");
    fs::create_dir_all(&outside_dir).unwrap();
    let outside_wav = silent_wav(&outside_dir, "Secret.wav");
    let escape_err = lab.refusal(
        "transfer",
        lab.rooted(Json::obj(vec![(
            "items",
            Json::Array(vec![Json::Str(outside_wav.to_str().unwrap().into())]),
        )])),
    );
    assert!(
        escape_err.contains("outside the library root"),
        "{escape_err}"
    );

    // Finding 7 & 8: 8-bit tag-1 PCM WAV converts to FLAC and passes codec verification.
    let conv8 = lab.action(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("EightBit.wav".into())])),
            ("format", Json::Str("flac".into())),
            ("verify", Json::Bool(true)),
            ("workers", Json::UInt(5000)), // Finding 12: >4096 workers accepted without cap
        ])),
    );
    assert_eq!(
        conv8
            .get("totals")
            .and_then(|t| t.get("transferred"))
            .and_then(Json::as_u64),
        Some(1)
    );
    let flac_out = lab.dest.join("EightBit/EightBit.flac");
    assert!(flac_out.is_file());
    assert!(wav8.is_file());

    // Finding 6: capacity plan for FLAC -> WAV counts converted WAV bytes (16,044), not FLAC input bytes.
    fs::copy(&flac_out, lab.root.join("EightBit.flac")).unwrap();
    let wav_plan = lab.action(
        "plan",
        lab.rooted(Json::obj(vec![
            (
                "items",
                Json::Array(vec![Json::Str("EightBit.flac".into())]),
            ),
            ("format", Json::Str("wav".into())),
        ])),
    );
    assert_eq!(
        wav_plan
            .get("capacity")
            .and_then(|c| c.get("required_bytes"))
            .and_then(Json::as_u64),
        Some(16_044)
    );

    // Finding 5: transferring Track.wav as FLAC then requesting format:"source" publishes Track.wav (resumed:0).
    let as_flac = lab.action(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("Track.wav".into())])),
            ("format", Json::Str("flac".into())),
            ("include_subtitles", Json::Bool(false)),
        ])),
    );
    assert_eq!(
        as_flac
            .get("totals")
            .and_then(|t| t.get("transferred"))
            .and_then(Json::as_u64),
        Some(1)
    );
    assert!(lab.dest.join("Track/Track.flac").is_file());

    let as_source = lab.action(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("Track.wav".into())])),
            ("format", Json::Str("source".into())),
            ("include_subtitles", Json::Bool(false)),
        ])),
    );
    assert_eq!(as_source.get("resumed").and_then(Json::as_u64), Some(0));
    assert_eq!(
        as_source
            .get("totals")
            .and_then(|t| t.get("transferred"))
            .and_then(Json::as_u64),
        Some(1)
    );
    assert!(lab.dest.join("Track/Track.wav").is_file());

    // Finding 4: collision:"overwrite" replaces existing Track.wav in place without creating a sibling.
    fs::write(lab.dest.join("Track/Track.wav"), b"old data").unwrap();
    let overwritten = lab.action(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("Track.wav".into())])),
            ("format", Json::Str("source".into())),
            ("collision", Json::Str("overwrite".into())),
            ("include_subtitles", Json::Bool(false)),
            ("restart", Json::Bool(true)),
        ])),
    );
    assert_eq!(
        overwritten
            .get("totals")
            .and_then(|t| t.get("transferred"))
            .and_then(Json::as_u64),
        Some(1)
    );
    let target = overwritten.get("files").and_then(Json::as_array).unwrap()[0]
        .get("destination")
        .and_then(Json::as_str)
        .unwrap();
    assert_eq!(target, lab.dest.join("Track/Track.wav").to_str().unwrap());
    assert_eq!(
        fs::read(lab.dest.join("Track/Track.wav")).unwrap(),
        fs::read(&track).unwrap()
    );

    // Finding 10: custom file_template renames subtitle sidecar to match the rendered media stem.
    let renamed = lab.action(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("Track.wav".into())])),
            ("file_template", Json::Str("Renamed".into())),
            ("folder_template", Json::Str("Custom".into())),
            ("restart", Json::Bool(true)),
        ])),
    );
    assert_eq!(
        renamed
            .get("totals")
            .and_then(|t| t.get("transferred"))
            .and_then(Json::as_u64),
        Some(2)
    );
    assert!(lab.dest.join("Custom/Renamed.wav").is_file());
    assert!(lab.dest.join("Custom/Renamed.srt").is_file());
    assert!(!lab.dest.join("Custom/Track.srt").exists());

    // Finding 1: unwritable transfer-state.json (occupied by a directory) warns without failing the CLI run.
    let _ = fs::remove_file(lab.data.join("transfer-state.json"));
    fs::create_dir_all(lab.data.join("transfer-state.json")).unwrap();
    let state_dir_run = lab.action(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("Track.wav".into())])),
            ("folder_template", Json::Str("StateWarn".into())),
            ("include_subtitles", Json::Bool(false)),
            ("restart", Json::Bool(true)),
        ])),
    );
    assert_eq!(
        state_dir_run
            .get("totals")
            .and_then(|t| t.get("transferred"))
            .and_then(Json::as_u64),
        Some(1)
    );
    assert_eq!(
        state_dir_run.get("state_persisted").and_then(Json::as_bool),
        Some(false)
    );
    assert!(!state_dir_run
        .get("warnings")
        .and_then(Json::as_array)
        .unwrap()
        .is_empty());
    assert!(lab.dest.join("StateWarn/Track.wav").is_file());
}

#[test]
fn cli_profiles_fill_a_later_transfer_and_conversion_uses_the_codec() {
    let lab = Lab::new("profiles");
    let sweep = silent_wav(&lab.root, "Sweep.wav");
    let other = silent_wav(&lab.root, "Alternate.wav");
    let original = fs::read(&sweep).unwrap();

    let saved = lab.action(
        "profile_save",
        Json::obj(vec![
            ("name", Json::Str("Phone".into())),
            ("destination", Json::Str(lab.dest.to_str().unwrap().into())),
            ("format", Json::Str("flac".into())),
            ("workers", Json::UInt(1)),
        ]),
    );
    assert_eq!(
        saved.get("action").and_then(Json::as_str),
        Some("profile_save")
    );
    assert_eq!(saved.get("name").and_then(Json::as_str), Some("Phone"));

    let listed = lab.action("profile_list", Json::obj(vec![]));
    assert_eq!(listed.get("count").and_then(Json::as_u64), Some(1));

    let report = lab.action(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("items", Json::Array(vec![Json::Str("Sweep.wav".into())])),
            ("profile", Json::Str("Phone".into())),
        ])),
    );
    assert_eq!(
        report
            .get("totals")
            .and_then(|t| t.get("transferred"))
            .and_then(Json::as_u64),
        Some(1)
    );
    assert!(lab.dest.join("Sweep/Sweep.flac").is_file());
    assert_eq!(fs::read(&sweep).unwrap(), original);

    fs::write(
        lab.data.join("library_playlists.json"),
        Json::obj(vec![
            ("version", Json::UInt(1)),
            (
                "playlists",
                Json::Array(vec![Json::obj(vec![
                    ("id", Json::Str("p1".into())),
                    ("name", Json::Str("Weekend".into())),
                    (
                        "items",
                        Json::Array(vec![
                            Json::Str("Sweep.wav".into()),
                            Json::Str("Alternate.wav".into()),
                        ]),
                    ),
                    ("created_ms", Json::UInt(0)),
                    ("updated_ms", Json::UInt(0)),
                ])]),
            ),
            ("active", Json::Null),
        ])
        .to_compact(),
    )
    .unwrap();

    let playlist = lab.action(
        "transfer",
        lab.rooted(Json::obj(vec![
            ("playlist", Json::Str("Weekend".into())),
            ("format", Json::Str("source".into())),
            ("collision", Json::Str("rename".into())),
            ("workers", Json::UInt(1)),
        ])),
    );
    assert_eq!(
        playlist
            .get("totals")
            .and_then(|t| t.get("transferred"))
            .and_then(Json::as_u64),
        Some(2)
    );
    assert!(lab.dest.join("Sweep/Sweep.wav").is_file());
    assert!(lab.dest.join("Alternate/Alternate.wav").is_file());

    let deleted = lab.action(
        "profile_delete",
        Json::obj(vec![("name", Json::Str("Phone".into()))]),
    );
    assert_eq!(deleted.get("deleted").and_then(Json::as_bool), Some(true));
    assert!(other.is_file());
}

#[test]
fn served_rpc_transfer_schema_preferences_and_failure_isolation() {
    let lab = Lab::new("served");
    let sweep = silent_wav(&lab.root, "Sweep.wav");
    silent_wav(&lab.root, "Alternate.wav");
    enable_mcp_settings(&lab.data);
    let (_server, port, key) = start_serve(&lab.data);

    let tools = rpc_call(port, &key, "tools/list", Json::obj(vec![]));
    let tool = tools
        .get("tools")
        .and_then(Json::as_array)
        .unwrap()
        .iter()
        .find(|t| t.get("name").and_then(Json::as_str) == Some(NAME))
        .expect("portable_device_transfer advertised");
    let schema = tool.get("inputSchema").expect("inputSchema");
    let props = schema.get("properties").expect("properties");
    let envelope = props
        .get("input")
        .and_then(|v| v.get("type"))
        .and_then(Json::as_array)
        .unwrap();
    for expected in ["object", "string"] {
        assert!(envelope.iter().any(|k| k.as_str() == Some(expected)));
    }
    assert_eq!(
        props
            .get("items")
            .and_then(|v| v.get("items"))
            .and_then(|v| v.get("type"))
            .and_then(Json::as_str),
        Some("string")
    );
    assert_eq!(
        schema.get("additionalProperties").and_then(Json::as_bool),
        Some(false)
    );
    assert!(
        props
            .get("workers")
            .and_then(|v| v.get("maximum"))
            .is_none(),
        "workers schema must not carry a fixed upper cap"
    );

    // Saved preference applies to a later bare request.
    let pref = Json::obj(vec![
        ("format", Json::Str("flac".into())),
        ("workers", Json::UInt(1)),
    ])
    .to_compact();
    tool_call(
        port,
        &key,
        "settings_set",
        Json::obj(vec![
            ("key", Json::Str(NAME.into())),
            ("value", Json::Str(pref)),
        ]),
    );
    let transfer = tool_call(
        port,
        &key,
        NAME,
        Json::obj(vec![(
            "input",
            Json::obj(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(lab.root.to_str().unwrap().into())),
                ("destination", Json::Str(lab.dest.to_str().unwrap().into())),
                ("items", Json::Array(vec![Json::Str("Sweep.wav".into())])),
            ]),
        )]),
    );
    assert_eq!(
        transfer
            .get("totals")
            .and_then(|t| t.get("transferred"))
            .and_then(Json::as_u64),
        Some(1)
    );
    assert!(lab.dest.join("Sweep/Sweep.flac").is_file());

    // Flat request form runs the same handler.
    let flat = tool_call(
        port,
        &key,
        NAME,
        Json::obj(vec![
            ("action", Json::Str("transfer".into())),
            ("root", Json::Str(lab.root.to_str().unwrap().into())),
            ("destination", Json::Str(lab.dest.to_str().unwrap().into())),
            (
                "items",
                Json::Array(vec![Json::Str("Alternate.wav".into())]),
            ),
            ("format", Json::Str("source".into())),
        ]),
    );
    assert_eq!(
        flat.get("totals")
            .and_then(|t| t.get("transferred"))
            .and_then(Json::as_u64),
        Some(1)
    );
    assert!(lab.dest.join("Alternate/Alternate.wav").is_file());

    // Scoped failures leave published state and sources intact.
    let state = lab.data.join("transfer-state.json");
    let before = fs::read(&state).unwrap();
    for bad in [
        Json::obj(vec![(
            "input",
            Json::obj(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(lab.root.to_str().unwrap().into())),
                ("destination", Json::Str(lab.dest.to_str().unwrap().into())),
                ("items", Json::Array(vec![Json::Str("Missing.wav".into())])),
            ]),
        )]),
        Json::obj(vec![(
            "input",
            Json::obj(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(lab.root.to_str().unwrap().into())),
                ("destination", Json::Str(lab.dest.to_str().unwrap().into())),
                ("items", Json::Array(vec![Json::Str("Sweep.wav".into())])),
                ("format", Json::Str("bogus".into())),
            ]),
        )]),
        Json::obj(vec![(
            "input",
            Json::obj(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(lab.root.to_str().unwrap().into())),
                ("destination", Json::Str(lab.dest.to_str().unwrap().into())),
            ]),
        )]),
        Json::obj(vec![(
            "input",
            Json::obj(vec![
                ("action", Json::Str("transfer".into())),
                ("root", Json::Str(lab.root.to_str().unwrap().into())),
                ("destination", Json::Str(lab.dest.to_str().unwrap().into())),
                ("items", Json::Array(vec![Json::Str("Sweep.wav".into())])),
                ("collision", Json::Str("teleport".into())),
            ]),
        )]),
    ] {
        let reply = rpc_reply(
            port,
            &key,
            "tools/call",
            Json::obj(vec![("name", Json::Str(NAME.into())), ("arguments", bad)]),
        );
        let is_err = reply.get("error").is_some()
            || reply
                .get("result")
                .and_then(|r| r.get("isError"))
                .and_then(Json::as_bool)
                == Some(true);
        assert!(is_err, "expected RPC error: {reply:?}");
    }
    assert_eq!(before, fs::read(&state).unwrap());
    assert!(fs::read(&sweep).is_ok());
}
