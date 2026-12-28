//! End-to-end coverage of the playback gain operation: the compiled binary's
//! command line against generated fixture audio in every measured format, the
//! saved-settings and environment merge, the served MCP surface, and the
//! failure messages. Every claim here is measured from the shipped binary;
//! the fixtures are synthesized in this file so the suite needs no media
//! assets.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The fixture rate every assertion below is computed against.
const RATE: f64 = 44_100.0;
/// The fixture length: a little over one second of steady tone.
const SECONDS: f64 = 1.2;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the lane's bloat tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("playback-gain-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Fixtures: generated in-process, encoded by the product's own encoders.
// ---------------------------------------------------------------------------

/// One second-plus of a steady stereo tone at the given amplitude.
fn tone(amplitude: f64, frequency: f64) -> Vec<i16> {
    let count = (SECONDS * RATE).round() as usize;
    (0..count)
        .flat_map(|index| {
            let time = index as f64 / RATE;
            let value =
                ((std::f64::consts::TAU * frequency * time).sin() * amplitude * 32_767.0).round();
            [value as i16, value as i16]
        })
        .collect()
}

fn write_wav(path: &Path, samples: &[i16]) {
    let bytes = samples.len() as u32 * 2;
    let mut data = Vec::with_capacity(samples.len() * 2 + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&2u16.to_le_bytes());
    data.extend_from_slice(&(RATE as u32).to_le_bytes());
    data.extend_from_slice(&((RATE * 4.0) as u32).to_le_bytes());
    data.extend_from_slice(&4u16.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    for sample in samples {
        data.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, data).expect("the fixture wave is written");
}

// ---------------------------------------------------------------------------
// Command line helpers.
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn normalize_windows_json_arg(arg: &str) -> String {
    let trimmed = arg.trim_start();
    if !trimmed.starts_with('{') || serde_json::from_str::<Value>(arg).is_ok() {
        return arg.to_owned();
    }
    // Several test calls interpolate `Path::display()` directly into raw JSON
    // templates. On Windows those paths contain unescaped `\` separators.
    let mut out = String::with_capacity(arg.len() + 32);
    let mut chars = arg.chars().peekable();
    let mut in_str = false;
    while let Some(ch) = chars.next() {
        if ch == '"' {
            in_str = !in_str;
            out.push(ch);
        } else if in_str && ch == '\\' {
            match chars.peek().copied() {
                Some('"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' | 'u') => {
                    out.push('\\');
                    out.push('\\');
                }
                _ => {
                    out.push('\\');
                    out.push('\\');
                }
            }
        } else {
            out.push(ch);
        }
    }
    if serde_json::from_str::<Value>(&out).is_ok() {
        out
    } else {
        arg.to_owned()
    }
}

fn command(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    #[cfg(windows)]
    let normalized: Vec<String> = args
        .iter()
        .map(|a| normalize_windows_json_arg(a))
        .collect();
    #[cfg(windows)]
    command.args(&normalized).env("DISC_LIBRARY_DATA", data);
    #[cfg(not(windows))]
    command.args(args).env("DISC_LIBRARY_DATA", data);
    for (name, value) in envs {
        command.env(name, value);
    }
    command
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Value {
    let output = command(data, args, envs)
        .output()
        .expect("the product binary runs");
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> String {
    let output = command(data, args, envs)
        .output()
        .expect("the product binary runs");
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// One playback gain request over the command line.
fn gain_request(data: &Path, request: &Value) -> Value {
    cli_ok(data, &["--playback-gain", &request.to_string()], &[])
}

/// Encode one fixture wave into the album folder with the product's own
/// encoder and return the written file.
fn encode(data: &Path, album: &Path, wav: &Path, format: &str) -> PathBuf {
    let answer = cli_ok(
        data,
        &[
            "--audio-track-splitter",
            &json!({
                "action": "split",
                "input": wav.display().to_string(),
                "output_dir": album.display().to_string(),
                "output_format": format
            })
            .to_string(),
        ],
        &[],
    );
    let files = answer["files"].as_array().expect("the split writes a file");
    Path::new(files[0]["path"].as_str().expect("the path is reported")).to_path_buf()
}

// ---------------------------------------------------------------------------
// Tag readers: the tags the product writes, parsed back out of the bytes.
// ---------------------------------------------------------------------------

fn be32(bytes: &[u8]) -> usize {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize
}

/// Vorbis comment lengths are little-endian, unlike the MP4 atom sizes that
/// reuse the big-endian reader above.
fn le32(bytes: &[u8]) -> usize {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize
}

fn synchsafe(bytes: &[u8]) -> usize {
    ((bytes[0] as usize & 0x7f) << 21)
        | ((bytes[1] as usize & 0x7f) << 14)
        | ((bytes[2] as usize & 0x7f) << 7)
        | (bytes[3] as usize & 0x7f)
}

fn cstr(bytes: &[u8]) -> (String, usize) {
    let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
    (String::from_utf8_lossy(&bytes[..end]).into_owned(), end + 1)
}

/// The Vorbis comment fields of a FLAC file's first comment block.
fn flac_comment_fields(bytes: &[u8]) -> Vec<(String, String)> {
    let mut pos = 4usize;
    while pos + 4 <= bytes.len() {
        let header = bytes[pos];
        let last = header & 0x80 != 0;
        let kind = header & 0x7f;
        let length =
            ((bytes[pos + 1] as usize) << 16) | ((bytes[pos + 2] as usize) << 8) | bytes[pos + 3] as usize;
        pos += 4;
        if pos + length > bytes.len() {
            return Vec::new();
        }
        if kind == 4 {
            return vorbis_fields(&bytes[pos..pos + length]);
        }
        pos += length;
        if last {
            break;
        }
    }
    Vec::new()
}

/// Decode a Vorbis comment block into upper-case key and value pairs.
fn vorbis_fields(block: &[u8]) -> Vec<(String, String)> {
    if block.len() < 8 {
        return Vec::new();
    }
    let vendor = le32(block);
    let mut pos = match 4usize.checked_add(vendor) {
        Some(value) if value <= block.len() => value,
        _ => return Vec::new(),
    };
    if pos + 4 > block.len() {
        return Vec::new();
    }
    let count = le32(&block[pos..pos + 4]);
    pos += 4;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if pos + 4 > block.len() {
            break;
        }
        let length = le32(&block[pos..pos + 4]);
        pos += 4;
        let end = match pos.checked_add(length) {
            Some(value) if value <= block.len() => value,
            _ => break,
        };
        let field = String::from_utf8_lossy(&block[pos..end]).into_owned();
        pos = end;
        if let Some((key, value)) = field.split_once('=') {
            out.push((key.trim().to_ascii_uppercase(), value.trim().to_owned()));
        }
    }
    out
}

/// The Vorbis comment fields of an Ogg or Opus file's comment header packet.
fn ogg_comment_fields(bytes: &[u8]) -> Vec<(String, String)> {
    assert!(bytes.starts_with(b"OggS"), "the fixture is an Ogg stream");
    let mut pos = 0usize;
    let mut payload: Vec<u8> = Vec::new();
    let mut packets: Vec<Vec<u8>> = Vec::new();
    while pos + 27 <= bytes.len() && packets.len() < 2 {
        assert_eq!(&bytes[pos..pos + 4], b"OggS");
        let segments = bytes[pos + 26] as usize;
        if pos + 27 + segments > bytes.len() {
            break;
        }
        let table = &bytes[pos + 27..pos + 27 + segments];
        let body_len: usize = table.iter().map(|&s| s as usize).sum();
        let body = pos + 27 + segments;
        if body + body_len > bytes.len() {
            break;
        }
        // A single stream shares one serial across every page, so each page
        // body belongs to the same packet sequence; payload carries a packet
        // across a page boundary until a segment below 255 closes it.
        let mut cursor = body;
        for &segment in table {
            let take = segment as usize;
            payload.extend_from_slice(&bytes[cursor..cursor + take]);
            cursor += take;
            if segment < 255 {
                packets.push(std::mem::take(&mut payload));
                if packets.len() >= 2 {
                    break;
                }
            }
        }
        pos = body + body_len;
    }
    let packet = packets.get(1).cloned().expect("the comment packet");
    if packet.len() >= 8 && &packet[..8] == b"OpusTags" {
        return vorbis_fields(&packet[8..]);
    }
    if packet.len() >= 7 && packet[0] == 0x03 && &packet[1..7] == b"vorbis" {
        return vorbis_fields(&packet[7..]);
    }
    Vec::new()
}

/// The comment fields of a FLAC, Ogg or Opus file, whichever it is.
fn container_comment_fields(path: &Path) -> Vec<(String, String)> {
    let bytes = fs::read(path).expect("the tagged file reads back");
    if bytes.starts_with(b"fLaC") {
        flac_comment_fields(&bytes)
    } else {
        ogg_comment_fields(&bytes)
    }
}

/// The free-form `----` items of an MP4 item list, as key and value.
fn mp4_free_items(path: &Path) -> Vec<(String, String)> {
    let bytes = fs::read(path).expect("the tagged file reads back");
    let mut out = Vec::new();
    let mut search = 0usize;
    while let Some(offset) = bytes[search..]
        .windows(4)
        .position(|window| window == b"----")
        .map(|found| found + search)
    {
        // The box opens with its size and the `----` fourcc, then four
        // reserved bytes; the null-terminated namespace starts right after.
        let mut cursor = offset + 8;
        if cursor >= bytes.len() {
            break;
        }
        let (namespace, next) = cstr(&bytes[cursor..]);
        cursor += next;
        if namespace != "com.apple.iTunes" {
            search = offset + 4;
            continue;
        }
        let (key, next) = cstr(&bytes[cursor..]);
        cursor += next;
        if cursor + 8 > bytes.len() {
            break;
        }
        let meta_size = be32(&bytes[cursor..cursor + 4]);
        cursor += meta_size;
        if cursor + 8 > bytes.len() || &bytes[cursor + 4..cursor + 8] != b"data" {
            search = offset + 4;
            continue;
        }
        let data_size = be32(&bytes[cursor..cursor + 4]);
        let end = (cursor + data_size).min(bytes.len());
        // The data box carries four version and flag bytes, four payload
        // selector bytes, then the UTF-8 value.
        let value = String::from_utf8_lossy(&bytes[(cursor + 16).min(end)..end]).into_owned();
        out.push((key, value));
        search = offset + 4;
    }
    out
}

/// The user-defined text frames of an ID3 tag block, as description and value.
fn id3_txxx_from(bytes: &[u8]) -> Vec<(String, String)> {
    assert!(bytes.starts_with(b"ID3"), "the fixture carries an ID3 tag");
    let mut body: &[u8] = &bytes[10..10 + synchsafe(&bytes[6..10]).min(bytes.len() - 10)];
    if bytes[5] & 0x80 != 0 {
        // Undo the unsynchronisation before reading the frames.
        let mut clean = Vec::with_capacity(body.len());
        let mut index = 0;
        while index < body.len() {
            clean.push(body[index]);
            if body[index] == 0xff && index + 1 < body.len() && body[index + 1] == 0x00 {
                index += 1;
            }
            index += 1;
        }
        body = Vec::leak(clean);
    }
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos + 10 <= body.len() {
        let id = &body[pos..pos + 4];
        if !id.iter().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit()) {
            break;
        }
        let size = synchsafe(&body[pos + 4..pos + 8]);
        let frame = &body[pos + 10..(pos + 10 + size).min(body.len())];
        if id == b"TXXX" && frame.len() > 2 && frame[0] == 0x03 {
            if let Some(zero) = frame[1..].iter().position(|b| *b == 0) {
                let description = String::from_utf8_lossy(&frame[1..1 + zero]).into_owned();
                let value = String::from_utf8_lossy(&frame[2 + zero..]).into_owned();
                out.push((description, value));
            }
        }
        pos += 10 + size;
    }
    out
}

/// The gain tags of one file in whatever form its container carries them.
fn gain_tags_of(path: &Path) -> Vec<(String, String)> {
    let bytes = fs::read(path).expect("the tagged file reads back");
    if bytes.starts_with(b"fLaC") || bytes.starts_with(b"OggS") {
        container_comment_fields(path)
    } else if bytes.starts_with(b"ID3") {
        id3_txxx_from(&bytes)
    } else if bytes.starts_with(b"RIFF") {
        // The wave file carries its tags in an ID3 chunk ahead of the audio.
        let mut cursor = 12usize;
        while cursor + 8 <= bytes.len() {
            let kind = &bytes[cursor..cursor + 4];
            let size = u32::from_le_bytes(bytes[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
            let end = (cursor + 8 + size).min(bytes.len());
            if kind == b"ID3 " {
                return id3_txxx_from(&bytes[cursor + 8..end]);
            }
            cursor = end + (size % 2);
        }
        Vec::new()
    } else if bytes.starts_with(b"FORM") {
        // AIFF / AIFC carries an `ID3 ` IFF chunk.
        let mut cursor = 12usize;
        while cursor + 8 <= bytes.len() {
            let kind = &bytes[cursor..cursor + 4];
            let size = u32::from_be_bytes(bytes[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
            let end = (cursor + 8 + size).min(bytes.len());
            if kind == b"ID3 " {
                return id3_txxx_from(&bytes[cursor + 8..end]);
            }
            cursor = end + (size % 2);
        }
        Vec::new()
    } else if bytes.len() >= 4 && bytes[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        mkv_simple_tags(&bytes)
    } else {
        mp4_free_items(path)
    }
}

/// Extract `(TagName, TagString)` pairs from Matroska `SimpleTag` elements.
fn mkv_simple_tags(bytes: &[u8]) -> Vec<(String, String)> {
    fn read_vint(data: &[u8], pos: usize, mask_first: bool) -> Option<(u64, usize)> {
        let first = *data.get(pos)?;
        if first == 0 {
            return None;
        }
        let len = first.leading_zeros() as usize + 1;
        if len > 8 || pos + len > data.len() {
            return None;
        }
        let mut val = if mask_first {
            u64::from(first & if len == 8 { 0 } else { 0xFFu8 >> len })
        } else {
            u64::from(first)
        };
        for &b in &data[pos + 1..pos + len] {
            val = (val << 8) | u64::from(b);
        }
        Some((val, pos + len))
    }
    let mut out = Vec::new();
    let mut search = 0usize;
    while let Some(offset) = bytes[search..]
        .windows(2)
        .position(|w| w == [0x67, 0xC8])
        .map(|found| found + search)
    {
        if let Some((size, start)) = read_vint(bytes, offset + 2, true) {
            let end = start.saturating_add(size as usize).min(bytes.len());
            let mut pos = start;
            let mut name = None;
            let mut value = None;
            while pos < end {
                let Some((id, after_id)) = read_vint(bytes, pos, false) else {
                    break;
                };
                let Some((sz, data_start)) = read_vint(bytes, after_id, true) else {
                    break;
                };
                let data_end = data_start.saturating_add(sz as usize).min(end);
                if id == 0x45A3 {
                    name = Some(
                        String::from_utf8_lossy(&bytes[data_start..data_end])
                            .trim()
                            .to_ascii_uppercase(),
                    );
                } else if id == 0x4487 {
                    value = Some(
                        String::from_utf8_lossy(&bytes[data_start..data_end])
                            .trim()
                            .to_owned(),
                    );
                }
                if data_end <= pos {
                    break;
                }
                pos = data_end;
            }
            if let (Some(k), Some(v)) = (name, value) {
                if k.starts_with("REPLAYGAIN_") {
                    out.push((k, v));
                }
            }
        }
        search = offset + 2;
    }
    out
}

// ---------------------------------------------------------------------------
// The served RPC harness.
// ---------------------------------------------------------------------------

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The sixteen-line settings file the served product reads; line index 9 is
/// the MCP door and must be true before --serve will listen.
fn seed_settings(data: &Path) {
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let port = free_port();
        seed_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()], &[])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("server.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))
            .expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("the request head is sent");
        stream.write_all(payload.as_bytes()).expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body = &raw[split + 4..];
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body)
                .unwrap_or_else(|e| panic!("the response parses: {e}: {}", String::from_utf8_lossy(body)))
        };
        (status, value)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .get("result")
            .unwrap_or_else(|| panic!("the {method} request returns a result: {value}"))
            .clone()
    }

    fn tools_list(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc("tools/call", json!({ "name": name, "arguments": arguments }))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

/// The six-file album used by the success tests: one folder holding every
/// measured format, encoded by the product's own encoders from two tones.
struct Album {
    folder: PathBuf,
    files: Vec<PathBuf>,
}

fn build_album(data: &Path, scratch: &Scratch) -> Album {
    let folder = scratch.path().join("album-one");
    fs::create_dir_all(&folder).expect("the album folder is created");
    let quiet = scratch.path().join("quiet.wav");
    let loud = scratch.path().join("loud.wav");
    write_wav(&quiet, &tone(0.10, 440.0));
    write_wav(&loud, &tone(0.50, 880.0));
    let mut files = Vec::new();
    files.push(encode(data, &folder, &quiet, "flac"));
    files.push(encode(data, &folder, &loud, "mp3"));
    files.push(encode(data, &folder, &quiet, "ogg"));
    files.push(encode(data, &folder, &loud, "opus"));
    files.push(encode(data, &folder, &quiet, "m4a"));
    files.push(loud.clone());
    fs::copy(&loud, folder.join("loud.wav")).expect("the wave copy lands");
    let files: Vec<PathBuf> = files
        .into_iter()
        .map(|path| {
            if path == loud {
                folder.join("loud.wav")
            } else {
                path
            }
        })
        .collect();
    Album { folder, files }
}

#[test]
fn an_album_of_every_format_is_measured_tagged_and_reported() {
    let scratch = Scratch::new("album");
    let data = scratch.data();
    let album = build_album(&data, &scratch);

    // One unrelated tag on the FLAC fixture must survive the retagging.
    let title_target = album.files[0].display().to_string();
    cli_ok(
        &data,
        &[
            "--audio-track-splitter",
            &json!({"action": "tag", "input": title_target, "tags": {"title": "Keep me"}}).to_string(),
        ],
        &[],
    );

    let report = scratch.path().join("report.json");
    let answer = gain_request(
        &data,
        &json!({
            "source": album.folder.display().to_string(),
            "report": report.display().to_string(),
        }),
    );

    assert_eq!(answer["operation"], json!("playback_gain"));
    assert_eq!(answer["reference_lufs"], json!(-23.0));
    assert_eq!(answer["peak_ceiling_db"], json!(-1.0));
    assert_eq!(answer["summary"]["sources"], json!(6));
    assert_eq!(answer["summary"]["tagged"], json!(6));
    assert_eq!(answer["summary"]["converted"], json!(0));
    assert_eq!(answer["summary"]["preview_only"], json!(false));
    let albums = answer["albums"].as_array().expect("one album");
    assert_eq!(albums.len(), 1, "every file groups into the folder's album");
    let album_lufs = albums[0]["loudness_lufs"].as_f64().expect("the album loudness");
    assert!(
        (-40.0..-5.0).contains(&album_lufs),
        "the album loudness is plausible: {album_lufs}"
    );
    let album_gain = albums[0]["album_gain_db"].as_f64().expect("the album gain");
    assert!(
        (album_gain - (-23.0 - album_lufs)).abs() < 0.05,
        "the album gain is the reference minus the album loudness"
    );

    let files = answer["files"].as_array().expect("six measurements");
    assert_eq!(files.len(), 6);
    for file in files {
        let source = file["source"].as_str().expect("the source is reported");
        assert!(Path::new(source).is_file(), "the measured file exists");
        assert_eq!(file["channels"], json!(2));
        // An Opus decoder delivers 48 kHz whatever rate the source wave
        // carried; every other format decodes at the fixture's own rate.
        let expected_rate = if Path::new(source)
            .extension()
            .and_then(|ext| ext.to_str())
            == Some("opus")
        {
            48_000
        } else {
            44_100
        };
        assert_eq!(
            file["sample_rate"],
            json!(expected_rate),
            "the sample rate of {source}"
        );
        assert!((file["seconds"].as_f64().unwrap() - SECONDS).abs() < 0.05);
        let lufs = file["integrated_lufs"].as_f64().expect("the integrated loudness");
        let gain = file["track_gain_db"].as_f64().expect("the track gain");
        assert!(
            (gain - (-23.0 - lufs)).abs() < 0.005,
            "the track gain is the reference minus the loudness of {source}"
        );
        let peak = file["true_peak_db"].as_f64().expect("the true peak");
        let sample_peak = file["sample_peak_db"].as_f64().expect("the sample peak");
        assert!(
            (sample_peak - peak).abs() < 0.5,
            "the oversampled peak tracks the sample peak of a steady tone"
        );
        // The quiet tone sits well under full scale and the loud tone just
        // under it; both readings are finite decibel figures.
        assert!(peak.is_finite() && peak < 0.0);
    }

    // Every format carries the gain tags, and the values match the report.
    for file in files {
        let source = Path::new(file["source"].as_str().unwrap());
        let tags = gain_tags_of(source);
        let gain_tag = tags
            .iter()
            .find(|(key, _)| key == "REPLAYGAIN_TRACK_GAIN")
            .unwrap_or_else(|| panic!("{} carries the track gain tag: {tags:?}", source.display()));
        let expected = format!("{:+.2} dB", file["track_gain_db"].as_f64().unwrap());
        assert_eq!(gain_tag.1, expected, "the tag carries the reported gain");
        assert!(tags.iter().any(|(key, _)| key == "REPLAYGAIN_TRACK_PEAK"));
        assert!(tags.iter().any(|(key, _)| key == "REPLAYGAIN_ALBUM_GAIN"));
        assert!(tags.iter().any(|(key, _)| key == "REPLAYGAIN_ALBUM_PEAK"));
        assert!(tags.iter().any(|(key, _)| key == "REPLAYGAIN_REFERENCE_LOUDNESS"));
        let peak_tag = tags
            .iter()
            .find(|(key, _)| key == "REPLAYGAIN_TRACK_PEAK")
            .unwrap()
            .1
            .clone();
        let ratio: f64 = peak_tag.parse().expect("the peak tag is a plain ratio");
        assert!(
            (20.0 * ratio.log10() - file["true_peak_db"].as_f64().unwrap()).abs() < 0.01,
            "the peak tag carries the measured true peak"
        );
    }

    // The unrelated tag survived and the tracking tags did not appear.
    let flac_tags = flac_comment_fields(&fs::read(&album.files[0]).unwrap());
    assert!(
        flac_tags.iter().any(|(key, value)| key == "TITLE" && value == "Keep me"),
        "the unrelated title tag survives: {flac_tags:?}"
    );
    assert!(
        !flac_tags.iter().any(|(key, _)| key == "ENCODER"),
        "no encoder tag survives the tracking strip"
    );

    // The wave file carries the tags in an ID3 chunk ahead of its audio, and
    // the audio bytes are untouched.
    let wav = fs::read(folder_path(&album, "loud.wav")).unwrap();
    assert_eq!(&wav[..4], b"RIFF");
    let mut cursor = 12usize;
    let mut saw_id3 = false;
    let mut data_payload: Option<&[u8]> = None;
    while cursor + 8 <= wav.len() {
        let kind = &wav[cursor..cursor + 4];
        let size = u32::from_le_bytes(wav[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
        let end = (cursor + 8 + size).min(wav.len());
        if kind == b"ID3 " {
            saw_id3 = true;
        } else if kind == b"data" {
            data_payload = Some(&wav[cursor + 8..end]);
        }
        cursor = end + (size % 2);
    }
    assert!(saw_id3, "the wave file carries an ID3 tag chunk");
    let original = fs::read(scratch.path().join("loud.wav")).unwrap();
    let original_payload = &original[44..];
    assert_eq!(
        data_payload.expect("the data chunk"),
        &original_payload[..data_payload.map(|p| p.len()).unwrap_or(0)],
        "the wave audio bytes are untouched"
    );

    // The report file carries the same document the command answered.
    let report_text = fs::read_to_string(&report).expect("the report is written");
    let report: Value = serde_json::from_str(&report_text).expect("the report is JSON");
    assert_eq!(report["summary"]["sources"], json!(6));
    assert_eq!(report["operation"], json!("playback_gain"));
    assert_eq!(
        report["files"].as_array().map(|rows| rows.len()),
        Some(6)
    );
}

fn folder_path(album: &Album, name: &str) -> PathBuf {
    album.folder.join(name)
}

#[test]
fn preview_only_measures_without_touching_a_single_byte() {
    let scratch = Scratch::new("preview");
    let data = scratch.data();
    let album = build_album(&data, &scratch);
    let target = album.files[0].clone();
    let before = fs::read(&target).unwrap();

    let answer = gain_request(
        &data,
        &json!({
            "source": target.display().to_string(),
            "preview_only": true,
        }),
    );
    assert_eq!(answer["summary"]["sources"], json!(1));
    assert_eq!(answer["summary"]["tagged"], json!(0));
    assert_eq!(answer["summary"]["preview_only"], json!(true));
    assert_eq!(
        fs::read(&target).unwrap(),
        before,
        "the preview leaves the file byte-for-byte unchanged"
    );
    // A preview still reports the measurement.
    assert!(answer["files"][0]["integrated_lufs"].as_f64().is_some());
}

#[test]
fn applying_the_gain_converts_to_the_reference_under_the_ceiling() {
    let scratch = Scratch::new("apply");
    let data = scratch.data();
    let quiet = scratch.path().join("quiet.wav");
    write_wav(&quiet, &tone(0.10, 440.0));
    let converted_dir = scratch.path().join("converted");
    fs::create_dir_all(&converted_dir).unwrap();

    let answer = gain_request(
        &data,
        &json!({
            "source": quiet.display().to_string(),
            "output": converted_dir.display().to_string(),
            "apply_gain": true,
            "format": "flac",
            "reference_lufs": -18.0,
            "peak_ceiling_db": -1.0,
        }),
    );
    assert_eq!(answer["summary"]["converted"], json!(1));
    let outputs = answer["outputs"].as_array().expect("one output");
    assert_eq!(outputs.len(), 1);
    let output = Path::new(outputs[0].as_str().expect("the output path"));
    assert!(output.is_file(), "the converted copy exists");

    // The converted copy measures at the reference under the ceiling, and it
    // carries the gain tags of its own.
    let round = gain_request(
        &data,
        &json!({
            "source": output.display().to_string(),
            "preview_only": true,
            "reference_lufs": -18.0,
        }),
    );
    let lufs = round["files"][0]["integrated_lufs"].as_f64().expect("the loudness");
    assert!(
        (lufs - (-18.0)).abs() < 0.5,
        "the gained copy sits at the reference loudness: {lufs}"
    );
    let peak = round["files"][0]["true_peak_db"].as_f64().expect("the peak");
    assert!(
        peak <= -0.95,
        "the gained copy stays under the true-peak ceiling: {peak}"
    );
    let tags = container_comment_fields(output);
    assert!(
        tags.iter().any(|(key, _)| key == "REPLAYGAIN_TRACK_GAIN"),
        "the converted copy carries the gain tags: {tags:?}"
    );
    let applied = answer["files"][0]["applied_gain_db"].as_f64().expect("the applied gain");
    assert!(applied.is_finite() && applied > 0.0, "the quiet fixture is gained up");
}

#[test]
fn saved_settings_and_the_environment_seed_the_request() {
    let scratch = Scratch::new("settings");
    let data = scratch.data();
    let album = build_album(&data, &scratch);
    let source = album.files[0].display().to_string();

    // A saved setting fills the field the request leaves unset.
    cli_ok(&data, &["--settings-set", "playback_gain.reference_lufs=-21"], &[]);
    let answer = gain_request(&data, &json!({"source": source.clone()}));
    assert_eq!(answer["reference_lufs"], json!(-21.0), "the saved reference applies");

    // An environment variable outranks the built-in default of the switch.
    let preview = cli_ok(
        &data,
        &["--playback-gain", &json!({"source": source.clone()}).to_string()],
        &[("DISC_LIBRARY_PLAYBACK_GAIN_PREVIEW_ONLY", "true")],
    );
    assert_eq!(preview["summary"]["preview_only"], json!(true));

    // An explicit request field outranks both.
    let explicit = cli_ok(
        &data,
        &[
            "--playback-gain",
            &json!({"source": source, "reference_lufs": -16.0}).to_string(),
        ],
        &[("DISC_LIBRARY_PLAYBACK_GAIN_REFERENCE_LUFS", "-14.0")],
    );
    assert_eq!(explicit["reference_lufs"], json!(-16.0));
}

#[test]
fn existing_gain_tags_are_replaced_and_tracking_follows_the_switch() {
    let scratch = Scratch::new("retag");
    let data = scratch.data();
    let album = build_album(&data, &scratch);
    let target = album.files[0].clone();

    // The first pass writes the gain tags.
    let first = gain_request(&data, &json!({"source": target.display().to_string()}));
    let expected = format!(
        "{:+.2} dB",
        first["files"][0]["track_gain_db"].as_f64().unwrap()
    );

    // A second pass with the switches off keeps exactly one copy of each tag.
    let kept = gain_request(
        &data,
        &json!({
            "source": target.display().to_string(),
            "remove_existing": false,
            "strip_tracking": false,
        }),
    );
    assert_eq!(kept["files"][0]["track_gain_db"], first["files"][0]["track_gain_db"]);
    let tags = container_comment_fields(&target);
    let gains: Vec<&(String, String)> = tags
        .iter()
        .filter(|(key, _)| key == "REPLAYGAIN_TRACK_GAIN")
        .collect();
    assert_eq!(gains.len(), 1, "the tag is not duplicated: {tags:?}");
    assert_eq!(gains[0].1, expected);

    // A pass with removal on replaces the stale value instead of keeping it.
    let replaced = gain_request(
        &data,
        &json!({
            "source": target.display().to_string(),
            "reference_lufs": -18.0,
        }),
    );
    let expected = format!(
        "{:+.2} dB",
        replaced["files"][0]["track_gain_db"].as_f64().unwrap()
    );
    let tags = container_comment_fields(&target);
    let gains: Vec<&(String, String)> = tags
        .iter()
        .filter(|(key, _)| key == "REPLAYGAIN_TRACK_GAIN")
        .collect();
    assert_eq!(gains.len(), 1, "the stale tag is replaced once: {tags:?}");
    assert_eq!(gains[0].1, expected, "the stale gain value is replaced");
}

#[test]
fn missing_and_unmeasured_sources_fail_with_a_scoped_message() {
    let scratch = Scratch::new("failure");
    let data = scratch.data();

    // A source that does not exist fails before anything is written.
    let text = cli_fails(
        &data,
        &[
            "--playback-gain",
            &json!({"source": scratch.path().join("absent").display().to_string()}).to_string(),
        ],
        &[],
    );
    assert!(
        text.contains("does not exist"),
        "the failure names the missing source: {text}"
    );

    // A folder that holds no measured file fails on the folder alone.
    let empty = scratch.path().join("empty");
    fs::create_dir_all(&empty).unwrap();
    fs::write(empty.join("notes.txt"), b"not audio").unwrap();
    let text = cli_fails(
        &data,
        &[
            "--playback-gain",
            &json!({"source": empty.display().to_string()}).to_string(),
        ],
        &[],
    );
    assert!(
        text.contains("holds no file this operation measures"),
        "the failure names the unmeasured folder: {text}"
    );

    // A single unmeasured file fails on that file alone.
    let text = cli_fails(
        &data,
        &[
            "--playback-gain",
            &json!({"source": empty.join("notes.txt").display().to_string()}).to_string(),
        ],
        &[],
    );
    assert!(
        text.contains("is not a format this operation measures"),
        "the failure names the unmeasured file: {text}"
    );

    // A reference outside the readable loudness range is refused.
    let text = cli_fails(
        &data,
        &[
            "--playback-gain",
            &json!({"source": empty.display().to_string(), "reference_lufs": 40.0}).to_string(),
        ],
        &[],
    );
    assert!(
        text.contains("reference_lufs") && text.contains("out of range"),
        "the failure names the out-of-range reference: {text}"
    );
}

#[test]
fn the_served_surface_lists_and_runs_playback_gain() {
    let scratch = Scratch::new("served");
    let data = scratch.data();
    let album = build_album(&data, &scratch);
    let server = Server::start(&data);

    // The operation is in the served catalog with bounded numeric fields.
    let tools = server.tools_list()["tools"]
        .as_array()
        .expect("the tool catalog")
        .clone();
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("playback_gain"))
        .unwrap_or_else(|| panic!("the playback gain operation is served: {}", tools.len()));
    let schema = &tool["inputSchema"];
    let bounded = |field: &str| {
        schema
            .get("properties")
            .and_then(|properties| properties.get(field))
            .unwrap_or_else(|| panic!("the served schema declares {field}"))
            .clone()
    };
    assert_eq!(bounded("reference_lufs")["minimum"], json!(-60.0));
    assert_eq!(bounded("reference_lufs")["maximum"], json!(6.0));
    assert_eq!(bounded("peak_ceiling_db")["minimum"], json!(-24.0));
    assert_eq!(bounded("peak_ceiling_db")["maximum"], json!(0.0));
    assert_eq!(bounded("bitrate_kbps")["minimum"], json!(0));
    assert_eq!(bounded("bitrate_kbps")["maximum"], json!(2304));
    assert_eq!(bounded("group_album")["type"], json!("boolean"));
    assert_eq!(bounded("preview_only")["type"], json!("boolean"));
    assert_eq!(bounded("track")["type"], json!("integer"));
    assert_eq!(bounded("track")["minimum"], json!(0));
    assert_eq!(bounded("workers")["type"], json!("integer"));
    assert_eq!(bounded("workers")["minimum"], json!(0));
    assert!(
        bounded("workers").get("maximum").is_none(),
        "workers must have no artificial upper cap"
    );
    let track_desc = bounded("track")["description"]
        .as_str()
        .expect("track has a schema description")
        .to_ascii_lowercase();
    assert!(
        track_desc.contains("zero-based") && !track_desc.contains("stereo"),
        "track schema must accurately describe zero-based stream indexing: {track_desc}"
    );

    // The served run measures the album and answers with the same document.
    let run = server.call(
        "playback_gain",
        json!({"source": album.folder.display().to_string()}),
    );
    assert_eq!(run["isError"], json!(false), "{run}");
    let content: Value = serde_json::from_str(
        run["content"][0]["text"].as_str().expect("the content text"),
    )
    .expect("the content is JSON");
    assert_eq!(content["summary"]["sources"], json!(6));
    assert_eq!(content["summary"]["tagged"], json!(6));
    assert_eq!(run["structuredContent"]["summary"]["sources"], json!(6));

    // A reference outside the published range is refused by the schema.
    let refused = server.call(
        "playback_gain",
        json!({"source": album.folder.display().to_string(), "reference_lufs": 42.0}),
    );
    assert_eq!(refused["isError"], json!(true), "the schema bounds the reference");

    // The failure path is reported through content with no structured payload.
    let failed = server.call(
        "playback_gain",
        json!({"source": scratch.path().join("absent").display().to_string()}),
    );
    assert_eq!(failed["isError"], json!(true));
    assert!(failed.get("structuredContent").is_none());
    assert!(
        failed["content"][0]["text"]
            .as_str()
            .expect("the error text")
            .contains("does not exist"),
        "the error names the missing source"
    );
}

#[test]
fn report_collisions_with_source_or_output_are_rejected_without_touching_audio() {
    let scratch = Scratch::new("report-collision");
    let data = scratch.data();
    let wav = scratch.path().join("collision.wav");
    write_wav(&wav, &tone(0.25, 440.0));
    let original = fs::read(&wav).expect("original wav bytes");

    // Direct report == source collision must fail and preserve RIFF bytes.
    let err = cli_fails(
        &data,
        &[
            "--playback-gain",
            &json!({
                "source": wav.display().to_string(),
                "report": wav.display().to_string(),
            })
            .to_string(),
        ],
        &[],
    );
    assert!(err.contains("report"), "error explains collision: {err}");
    assert_eq!(
        fs::read(&wav).unwrap(),
        original,
        "source WAV must remain byte-for-byte untouched"
    );

    // Equivalent path via parent traversal (`sub/../collision.wav`) must fail.
    let sub = scratch.path().join("sub");
    fs::create_dir_all(&sub).unwrap();
    let equiv_source = sub.join("..").join("collision.wav");
    let err = cli_fails(
        &data,
        &[
            "--playback-gain",
            &json!({
                "source": wav.display().to_string(),
                "report": equiv_source.display().to_string(),
            })
            .to_string(),
        ],
        &[],
    );
    assert!(err.contains("report"), "error explains equivalent collision: {err}");
    assert_eq!(fs::read(&wav).unwrap(), original);

    // Symlink pointing to the source must also be rejected on Unix.
    #[cfg(unix)]
    {
        let link = scratch.path().join("link-to-collision.wav");
        std::os::unix::fs::symlink(&wav, &link).expect("create symlink");
        let err = cli_fails(
            &data,
            &[
                "--playback-gain",
                &json!({
                    "source": wav.display().to_string(),
                    "report": link.display().to_string(),
                })
                .to_string(),
            ],
            &[],
        );
        assert!(err.contains("report"), "error explains symlink collision: {err}");
        assert_eq!(fs::read(&wav).unwrap(), original);
    }

    // Folder source with report pointing at a source file inside the folder must fail
    // before tagging any file in the folder.
    let folder = scratch.path().join("folder-src");
    fs::create_dir_all(&folder).unwrap();
    let track_a = folder.join("a.wav");
    let track_b = folder.join("b.wav");
    write_wav(&track_a, &tone(0.10, 440.0));
    write_wav(&track_b, &tone(0.50, 880.0));
    let orig_a = fs::read(&track_a).unwrap();
    let orig_b = fs::read(&track_b).unwrap();
    let err = cli_fails(
        &data,
        &[
            "--playback-gain",
            &json!({
                "source": folder.display().to_string(),
                "report": folder.join(".").join("a.wav").display().to_string(),
            })
            .to_string(),
        ],
        &[],
    );
    assert!(err.contains("report"), "error explains folder-member collision: {err}");
    assert_eq!(fs::read(&track_a).unwrap(), orig_a, "track_a untouched");
    assert_eq!(fs::read(&track_b).unwrap(), orig_b, "track_b untouched");

    // Report == output (exact and equivalent) must fail before writing anything.
    let out_file = scratch.path().join("converted.flac");
    let equiv_out = sub.join("..").join("converted.flac");
    let err = cli_fails(
        &data,
        &[
            "--playback-gain",
            &json!({
                "source": wav.display().to_string(),
                "output": out_file.display().to_string(),
                "report": equiv_out.display().to_string(),
                "apply_gain": true,
                "format": "flac",
            })
            .to_string(),
        ],
        &[],
    );
    assert!(err.contains("report"), "error explains report==output collision: {err}");
    assert!(!out_file.exists(), "output file must not be created");
    assert_eq!(fs::read(&wav).unwrap(), original, "source untouched on output collision");

    // Report pointing to a planned converted output inside an output directory must fail.
    let out_dir = scratch.path().join("out-dir");
    fs::create_dir_all(&out_dir).unwrap();
    let planned_converted = out_dir.join("collision.gain.flac");
    let err = cli_fails(
        &data,
        &[
            "--playback-gain",
            &json!({
                "source": wav.display().to_string(),
                "output": out_dir.display().to_string(),
                "report": planned_converted.display().to_string(),
                "apply_gain": true,
                "format": "flac",
            })
            .to_string(),
        ],
        &[],
    );
    assert!(err.contains("report"), "error explains planned output collision: {err}");
    assert!(!planned_converted.exists(), "converted file must not be written");
    assert_eq!(fs::read(&wav).unwrap(), original, "source untouched");
}

#[test]
fn group_album_false_computes_and_applies_per_track_gain() {
    let scratch = Scratch::new("per-track");
    let data = scratch.data();
    let folder = scratch.path().join("album");
    let out_dir = scratch.path().join("converted");
    fs::create_dir_all(&folder).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    let quiet = folder.join("01-quiet.wav");
    let loud = folder.join("02-loud.wav");
    write_wav(&quiet, &tone(0.10, 440.0));
    write_wav(&loud, &tone(0.50, 880.0));

    let report_path = scratch.path().join("report.json");
    let answer = gain_request(
        &data,
        &json!({
            "source": folder.display().to_string(),
            "output": out_dir.display().to_string(),
            "report": report_path.display().to_string(),
            "format": "flac",
            "reference_lufs": -18.0,
            "peak_ceiling_db": -1.0,
            "apply_gain": true,
            "group_album": false,
        }),
    );

    assert_eq!(answer["summary"]["sources"], json!(2));
    assert_eq!(answer["summary"]["tagged"], json!(2));
    assert_eq!(answer["summary"]["converted"], json!(2));
    assert_eq!(answer["summary"]["albums"], json!(0));
    assert!(
        answer["albums"].as_array().expect("albums array").is_empty(),
        "group_album=false must not emit any album aggregate"
    );

    let files = answer["files"].as_array().expect("two files");
    assert_eq!(files.len(), 2);
    let quiet_row = files
        .iter()
        .find(|row| row["source"].as_str().unwrap().ends_with("01-quiet.wav"))
        .expect("quiet row");
    let loud_row = files
        .iter()
        .find(|row| row["source"].as_str().unwrap().ends_with("02-loud.wav"))
        .expect("loud row");

    assert!(quiet_row["album_gain_db"].is_null());
    assert!(loud_row["album_gain_db"].is_null());
    let quiet_track_gain = quiet_row["track_gain_db"].as_f64().unwrap();
    let loud_track_gain = loud_row["track_gain_db"].as_f64().unwrap();
    let quiet_applied = quiet_row["applied_gain_db"].as_f64().unwrap();
    let loud_applied = loud_row["applied_gain_db"].as_f64().unwrap();

    assert!(quiet_track_gain > 0.0, "quiet track needs positive gain: {quiet_track_gain}");
    assert!(loud_track_gain < 0.0, "loud track needs negative gain: {loud_track_gain}");
    assert!(
        (quiet_applied - quiet_track_gain).abs() < 0.01,
        "quiet applied gain matches per-track gain: {quiet_applied} vs {quiet_track_gain}"
    );
    assert!(
        (loud_applied - loud_track_gain).abs() < 0.01,
        "loud applied gain matches per-track gain: {loud_applied} vs {loud_track_gain}"
    );

    // Re-measure both converted FLAC files to confirm both independently reach -18 LUFS.
    for row in [quiet_row, loud_row] {
        let converted = Path::new(row["output"].as_str().unwrap());
        let check = gain_request(
            &data,
            &json!({
                "source": converted.display().to_string(),
                "preview_only": true,
                "reference_lufs": -18.0,
            }),
        );
        let lufs = check["files"][0]["integrated_lufs"].as_f64().unwrap();
        assert!(
            (lufs - (-18.0)).abs() < 0.6,
            "per-track converted file {} sits at -18 LUFS: {lufs}",
            converted.display()
        );
        let tags = gain_tags_of(converted);
        assert!(tags.iter().any(|(k, _)| k == "REPLAYGAIN_TRACK_GAIN"));
        assert!(tags.iter().any(|(k, _)| k == "REPLAYGAIN_TRACK_PEAK"));
        assert!(tags.iter().any(|(k, _)| k == "REPLAYGAIN_REFERENCE_LOUDNESS"));
        assert!(
            !tags.iter().any(|(k, _)| k == "REPLAYGAIN_ALBUM_GAIN"),
            "per-track mode must not write album gain tag: {tags:?}"
        );
        assert!(
            !tags.iter().any(|(k, _)| k == "REPLAYGAIN_ALBUM_PEAK"),
            "per-track mode must not write album peak tag: {tags:?}"
        );
    }

    // Source WAV tags also carry track gain/peak/reference and no album tags.
    for src in [&quiet, &loud] {
        let tags = gain_tags_of(src);
        assert!(tags.iter().any(|(k, _)| k == "REPLAYGAIN_TRACK_GAIN"));
        assert!(!tags.iter().any(|(k, _)| k == "REPLAYGAIN_ALBUM_GAIN"));
    }
}

#[test]
fn multi_stream_track_selection_matches_zero_based_schema_on_cli_and_rpc() {
    use disc_library::audio_track_splitter::audio_codecs::{ogg::encode_ogg_vorbis, PcmTrack};

    let scratch = Scratch::new("multi-stream");
    let data = scratch.data();

    // Stream 0: mono quiet (440 Hz, amplitude 0.10)
    // Stream 1: stereo loud (880 Hz, amplitude 0.50)
    let frames = (SECONDS * RATE).round() as usize;
    let mono_samples: Vec<f32> = (0..frames)
        .map(|i| {
            let t = i as f64 / RATE;
            ((std::f64::consts::TAU * 440.0 * t).sin() * 0.10) as f32
        })
        .collect();
    let stereo_samples: Vec<f32> = (0..frames)
        .flat_map(|i| {
            let t = i as f64 / RATE;
            let s = ((std::f64::consts::TAU * 880.0 * t).sin() * 0.50) as f32;
            [s, s]
        })
        .collect();
    let mut track0 = PcmTrack::new(RATE as u32, 1, mono_samples);
    track0.name = "MonoQuiet".to_owned();
    let mut track1 = PcmTrack::new(RATE as u32, 2, stereo_samples);
    track1.name = "StereoLoud".to_owned();

    let ogg_bytes = encode_ogg_vorbis(&[track0, track1], 128).expect("encode 2-stream ogg");
    let multi_path = scratch.path().join("multi.ogg");
    fs::write(&multi_path, ogg_bytes).expect("write multi-stream ogg");

    // Default (omitted track) and explicit track=0 both select stream 0 (mono quiet).
    let default_run = gain_request(
        &data,
        &json!({
            "source": multi_path.display().to_string(),
            "preview_only": true,
        }),
    );
    let track0_run = gain_request(
        &data,
        &json!({
            "source": multi_path.display().to_string(),
            "track": 0,
            "preview_only": true,
        }),
    );
    assert_eq!(default_run["files"][0]["track"], json!(0));
    assert_eq!(default_run["files"][0]["channels"], json!(1));
    assert_eq!(track0_run["files"][0]["track"], json!(0));
    assert_eq!(track0_run["files"][0]["channels"], json!(1));

    // Explicit track=1 selects stream 1 (stereo loud).
    let track1_run = gain_request(
        &data,
        &json!({
            "source": multi_path.display().to_string(),
            "track": 1,
            "preview_only": true,
        }),
    );
    assert_eq!(track1_run["files"][0]["track"], json!(1));
    assert_eq!(track1_run["files"][0]["channels"], json!(2));

    let lufs0 = track0_run["files"][0]["integrated_lufs"].as_f64().unwrap();
    let lufs1 = track1_run["files"][0]["integrated_lufs"].as_f64().unwrap();
    assert!(
        lufs1 - lufs0 > 8.0,
        "stream 1 (loud stereo) must measure much louder than stream 0 (quiet mono): {lufs0} vs {lufs1}"
    );

    // Out-of-range track=2 fails cleanly with a scoped error.
    let err = cli_fails(
        &data,
        &[
            "--playback-gain",
            &json!({
                "source": multi_path.display().to_string(),
                "track": 2,
                "preview_only": true,
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        err.contains("track 2 does not exist"),
        "out-of-range track reports exact error: {err}"
    );

    // Served RPC also honors track=0 (mono) and track=1 (stereo) consistently.
    let server = Server::start(&data);
    let rpc0 = server.call(
        "playback_gain",
        json!({"source": multi_path.display().to_string(), "track": 0, "preview_only": true}),
    );
    assert_eq!(rpc0["isError"], json!(false), "{rpc0}");
    assert_eq!(rpc0["structuredContent"]["files"][0]["track"], json!(0));
    assert_eq!(rpc0["structuredContent"]["files"][0]["channels"], json!(1));

    let rpc1 = server.call(
        "playback_gain",
        json!({"source": multi_path.display().to_string(), "track": 1, "preview_only": true}),
    );
    assert_eq!(rpc1["isError"], json!(false), "{rpc1}");
    assert_eq!(rpc1["structuredContent"]["files"][0]["track"], json!(1));
    assert_eq!(rpc1["structuredContent"]["files"][0]["channels"], json!(2));
}

#[test]
fn default_source_format_works_over_cli_without_explicit_format() {
    let scratch = Scratch::new("default-source-format");
    let data = scratch.data();
    let src_dir = scratch.path().join("src");
    let out_dir = scratch.path().join("out");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    let wav = src_dir.join("01-quiet.wav");
    write_wav(&wav, &tone(0.10, 440.0));
    let flac = encode(&data, &src_dir, &wav, "flac");
    assert!(flac.is_file());

    // Omit "format" so the settings registry default ("source") is used.
    let answer = gain_request(
        &data,
        &json!({
            "source": src_dir.display().to_string(),
            "output": out_dir.display().to_string(),
            "apply_gain": true,
            "reference_lufs": -18.0,
            "peak_ceiling_db": -1.0,
        }),
    );
    assert_eq!(answer["summary"]["sources"], json!(2));
    assert_eq!(answer["summary"]["converted"], json!(2));
    let outputs = answer["outputs"].as_array().expect("two outputs");
    assert_eq!(outputs.len(), 2);

    let has_wav = outputs
        .iter()
        .any(|p| p.as_str().unwrap_or("").ends_with(".gain.wav"));
    let has_flac = outputs
        .iter()
        .any(|p| p.as_str().unwrap_or("").ends_with(".gain.flac"));
    assert!(has_wav, "WAV input preserved WAV container: {outputs:?}");
    assert!(has_flac, "FLAC input preserved FLAC container: {outputs:?}");

    for out in outputs {
        let path = Path::new(out.as_str().unwrap());
        assert!(path.is_file());
        let tags = gain_tags_of(path);
        assert!(
            tags.iter().any(|(k, _)| k == "REPLAYGAIN_TRACK_GAIN"),
            "default-format output {} carries gain tags: {tags:?}",
            path.display()
        );
    }
}

#[test]
fn multistream_conversion_respects_selected_stream_and_true_peak_ceiling() {
    use disc_library::audio_track_splitter::audio_codecs::{ogg::encode_ogg_vorbis, PcmTrack};

    let scratch = Scratch::new("multistream-ceiling-e2e");
    let data = scratch.data();
    let out_dir = scratch.path().join("converted");
    fs::create_dir_all(&out_dir).unwrap();

    // Stream 0: mono quiet (~-23.7 LUFS, ~-19.7 dBTP)
    // Stream 1: stereo loud (~-6.2 LUFS, ~-5.8 dBTP)
    let frames = (SECONDS * RATE).round() as usize;
    let mono_samples: Vec<f32> = (0..frames)
        .map(|i| {
            let t = i as f64 / RATE;
            ((std::f64::consts::TAU * 440.0 * t).sin() * 0.10) as f32
        })
        .collect();
    let stereo_samples: Vec<f32> = (0..frames)
        .flat_map(|i| {
            let t = i as f64 / RATE;
            let s = ((std::f64::consts::TAU * 880.0 * t).sin() * 0.50) as f32;
            [s, s]
        })
        .collect();
    let track0 = PcmTrack::new(RATE as u32, 1, mono_samples);
    let track1 = PcmTrack::new(RATE as u32, 2, stereo_samples);
    let multi_path = scratch.path().join("multi.ogg");
    fs::write(
        &multi_path,
        encode_ogg_vorbis(&[track0, track1], 128).expect("encode 2-stream ogg"),
    )
    .unwrap();

    let before1 = gain_request(
        &data,
        &json!({
            "source": multi_path.display().to_string(),
            "track": 1,
            "preview_only": true,
        }),
    );
    let before1_peak = before1["files"][0]["true_peak_db"].as_f64().unwrap();
    let before1_lufs = before1["files"][0]["integrated_lufs"].as_f64().unwrap();

    let converted = gain_request(
        &data,
        &json!({
            "source": multi_path.display().to_string(),
            "output": out_dir.display().to_string(),
            "track": 0,
            "group_album": false,
            "reference_lufs": -18.0,
            "peak_ceiling_db": -1.0,
            "apply_gain": true,
            "format": "mp4",
        }),
    );
    assert_eq!(converted["summary"]["converted"], json!(1));
    let out_mp4 = PathBuf::from(converted["outputs"][0].as_str().unwrap());
    assert!(out_mp4.is_file());

    let after0 = gain_request(
        &data,
        &json!({
            "source": out_mp4.display().to_string(),
            "track": 0,
            "preview_only": true,
        }),
    );
    let after1 = gain_request(
        &data,
        &json!({
            "source": out_mp4.display().to_string(),
            "track": 1,
            "preview_only": true,
        }),
    );

    let after0_lufs = after0["files"][0]["integrated_lufs"].as_f64().unwrap();
    let after0_peak = after0["files"][0]["true_peak_db"].as_f64().unwrap();
    let after1_lufs = after1["files"][0]["integrated_lufs"].as_f64().unwrap();
    let after1_peak = after1["files"][0]["true_peak_db"].as_f64().unwrap();

    assert!(
        (after0_lufs - (-18.0)).abs() < 0.8,
        "selected stream 0 gained to -18 LUFS: {after0_lufs}"
    );
    assert!(after0_peak <= -0.95, "stream 0 peak <= -1 dBTP: {after0_peak}");
    assert!(
        after1_peak <= -0.95,
        "unselected stream 1 peak must respect -1 dBTP ceiling: {after1_peak}"
    );
    assert!(
        (after1_lufs - before1_lufs).abs() < 0.8,
        "unselected stream 1 loudness untouched: before={before1_lufs}, after={after1_lufs}"
    );
    assert!(
        (after1_peak - before1_peak).abs() < 0.8,
        "unselected stream 1 peak untouched: before={before1_peak}, after={after1_peak}"
    );
}

#[test]
fn alac_and_advertised_formats_convert_tag_and_failures_leave_no_partial_file() {
    let scratch = Scratch::new("all-formats-e2e");
    let data = scratch.data();
    let src = scratch.path().join("source.wav");
    write_wav(&src, &tone(0.15, 440.0));

    for fmt in [
        "alac", "wav", "flac", "m4a", "mp3", "mp2", "aac", "ac3", "aiff", "aifc", "ogg", "opus",
        "mp4", "mkv", "mov",
    ] {
        let out_dir = scratch.path().join(format!("out-{fmt}"));
        fs::create_dir_all(&out_dir).unwrap();
        let answer = gain_request(
            &data,
            &json!({
                "source": src.display().to_string(),
                "output": out_dir.display().to_string(),
                "format": fmt,
                "apply_gain": true,
                "preview_only": true,
                "reference_lufs": -18.0,
                "peak_ceiling_db": -1.0,
            }),
        );
        assert_eq!(answer["summary"]["converted"], json!(1), "format {fmt}");
        let out_path = PathBuf::from(answer["outputs"][0].as_str().unwrap());
        assert!(out_path.is_file(), "format {fmt} wrote output file");
        let tags = gain_tags_of(&out_path);
        assert!(
            tags.iter().any(|(k, _)| k == "REPLAYGAIN_TRACK_GAIN"),
            "format {fmt} output carries REPLAYGAIN_TRACK_GAIN: {tags:?}"
        );
        let recheck = gain_request(
            &data,
            &json!({
                "source": out_path.display().to_string(),
                "preview_only": true,
            }),
        );
        assert!(
            recheck["files"][0]["integrated_lufs"].as_f64().is_some(),
            "format {fmt} output re-measures cleanly"
        );
    }

    // A conversion failure must never leave a partial or untagged file behind.
    // MP3 legal range is 32..=320 kbps, so 500 kbps fails inside conversion.
    let fail_dir = scratch.path().join("fail-mp3-bitrate");
    fs::create_dir_all(&fail_dir).unwrap();
    let err = cli_fails(
        &data,
        &[
            "--playback-gain",
            &json!({
                "source": src.display().to_string(),
                "output": fail_dir.display().to_string(),
                "format": "mp3",
                "bitrate_kbps": 500,
                "apply_gain": true,
                "preview_only": true,
            })
            .to_string(),
        ],
        &[],
    );
    assert!(err.contains("bitrate"), "{err}");
    let leftovers: Vec<_> = fs::read_dir(&fail_dir)
        .unwrap()
        .filter_map(Result::ok)
        .collect();
    assert!(
        leftovers.is_empty(),
        "failed conversion must leave zero files behind: {leftovers:?}"
    );
}

#[test]
fn folder_batch_workers_configurable_via_settings_env_cli_and_rpc_with_deterministic_order() {
    let scratch = Scratch::new("workers-e2e");
    let data = scratch.data();
    let folder = scratch.path().join("batch");
    let out1 = scratch.path().join("out-w1");
    let out4 = scratch.path().join("out-w4");
    fs::create_dir_all(&folder).unwrap();
    fs::create_dir_all(&out1).unwrap();
    fs::create_dir_all(&out4).unwrap();

    for (i, amp) in [0.10, 0.25, 0.40, 0.15, 0.35].iter().enumerate() {
        write_wav(
            &folder.join(format!("{:02}-track.wav", i + 1)),
            &tone(*amp, 440.0 + i as f64 * 60.0),
        );
    }

    // Saved setting playback_gain.workers applies when omitted from request.
    cli_ok(&data, &["--settings-set", "playback_gain.workers=3"], &[]);
    let from_setting = gain_request(
        &data,
        &json!({
            "source": folder.display().to_string(),
            "preview_only": true,
        }),
    );
    assert_eq!(from_setting["workers"], json!(3));
    assert_eq!(from_setting["summary"]["workers"], json!(3));

    // Env var overrides saved setting.
    let from_env = cli_ok(
        &data,
        &[
            "--playback-gain",
            &json!({"source": folder.display().to_string(), "preview_only": true}).to_string(),
        ],
        &[("DISC_LIBRARY_PLAYBACK_GAIN_WORKERS", "2")],
    );
    assert_eq!(from_env["workers"], json!(2));

    // Explicit workers=1 vs workers=4 produce identical deterministic ordering and results.
    let serial = gain_request(
        &data,
        &json!({
            "source": folder.display().to_string(),
            "output": out1.display().to_string(),
            "format": "flac",
            "apply_gain": true,
            "workers": 1,
        }),
    );
    let parallel = gain_request(
        &data,
        &json!({
            "source": folder.display().to_string(),
            "output": out4.display().to_string(),
            "format": "flac",
            "apply_gain": true,
            "workers": 4,
        }),
    );
    assert_eq!(serial["workers"], json!(1));
    assert_eq!(parallel["workers"], json!(4));
    let s_files = serial["files"].as_array().unwrap();
    let p_files = parallel["files"].as_array().unwrap();
    assert_eq!(s_files.len(), 5);
    assert_eq!(p_files.len(), 5);
    for (s, p) in s_files.iter().zip(p_files.iter()) {
        assert_eq!(s["source"], p["source"]);
        assert_eq!(s["integrated_lufs"], p["integrated_lufs"]);
        assert_eq!(s["track_gain_db"], p["track_gain_db"]);
    }

    // Served RPC also honors workers and returns deterministic order.
    let server = Server::start(&data);
    let rpc = server.call(
        "playback_gain",
        json!({
            "source": folder.display().to_string(),
            "preview_only": true,
            "workers": 4,
        }),
    );
    assert_eq!(rpc["isError"], json!(false), "{rpc}");
    assert_eq!(rpc["structuredContent"]["workers"], json!(4));
    assert_eq!(
        rpc["structuredContent"]["files"].as_array().unwrap().len(),
        5
    );
}