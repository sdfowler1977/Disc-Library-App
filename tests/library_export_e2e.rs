//! End-to-end verification of `library_export`: the offline media library
//! NFO reader/writer, embedded cover-art extraction and embedding, and the
//! configurable Jellyfin/Plex/Kodi export manager. Every surface is driven
//! through the shipped binary - `--library-export` on the command line (both
//! the JSON-object and the action-then-body spellings) and the served MCP
//! `tools/call` envelope - against hand-built MP4/MKV/FLAC containers, PNG
//! and JPEG pictures, and NFO documents that exercise entities, CDATA,
//! comments, BOM and attributes.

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

/// The shipped closed-schema enums, mirrored here so the wire schema and the
/// widget declaration are checked against the same fixed lists.
const ACTIONS: [&str; 5] = ["scan", "read", "export", "extract_art", "embed_art"];
const TARGETS: [&str; 3] = ["kodi", "jellyfin", "plex"];
const COLLISIONS: [&str; 4] = ["rename", "skip", "overwrite", "fail"];
const KINDS: [&str; 3] = ["movie", "episode", "disc"];

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct ScratchDir {
    root: PathBuf,
    library: PathBuf,
}

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!(
                "library-export-harness-{tag}-{}-{seq}-{nanos}",
                std::process::id()
            ));
        let library = dir.join("library");
        fs::create_dir_all(&library).unwrap();
        Self { root: dir, library }
    }

    fn library(&self) -> &Path {
        &self.library
    }

    fn path(&self) -> &Path {
        &self.root
    }
}

impl std::ops::Deref for ScratchDir {
    type Target = Path;
    fn deref(&self) -> &Self::Target {
        &self.root
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn bin_cmd(data_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", data_dir);
    cmd
}

fn parse_stdout(output: &std::process::Output) -> Value {
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str(&stdout).unwrap_or_else(|error| {
        panic!(
            "stdout was not JSON ({error}): {stdout}\nstderr: {}",
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn cli_ok(data_dir: &Path, request: &Value) -> Value {
    let output = bin_cmd(data_dir)
        .args(["--library-export", &request.to_string()])
        .output()
        .expect("run disc-library --library-export");
    assert!(
        output.status.success(),
        "expected success for {request}, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    parse_stdout(&output)
}

fn cli_shorthand_ok(data_dir: &Path, action: &str, request: &Value) -> Value {
    let output = bin_cmd(data_dir)
        .args(["--library-export", action, &request.to_string()])
        .output()
        .expect("run disc-library --library-export with an action body");
    assert!(
        output.status.success(),
        "expected success for {action} {request}, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    parse_stdout(&output)
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let output = bin_cmd(data_dir)
        .args(["--library-export", &request.to_string()])
        .output()
        .expect("run disc-library --library-export");
    assert!(
        !output.status.success(),
        "expected a failure for {request}, stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    )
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

    fn list_tools(&self) -> Value {
        let reply = self.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {},
        }));
        assert!(
            reply.get("error").is_none(),
            "unexpected RPC protocol error: {reply}"
        );
        reply["result"]["tools"].clone()
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn rpc_error_text(result: &Value) -> String {
    result["content"]
        .as_array()
        .and_then(|items| items.first())
        .and_then(|item| item["text"].as_str())
        .unwrap_or_default()
        .to_string()
}

// ---------------------------------------------------------------------------
// Picture fixture builders (PNG and JPEG)
// ---------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for index in 0..256u32 {
        let mut value = index;
        for _ in 0..8 {
            value = if value & 1 != 0 {
                0xEDB8_8320 ^ (value >> 1)
            } else {
                value >> 1
            };
        }
        table[index as usize] = value;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for byte in data {
        crc = table[((crc ^ *byte as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for byte in data {
        a = (a + *byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn write_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let mut crc_input = kind.to_vec();
    crc_input.extend_from_slice(payload);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut offset = 0;
    while offset < raw.len() {
        let take = (raw.len() - offset).min(65535);
        let last = offset + take >= raw.len();
        out.push(if last { 1 } else { 0 });
        out.extend_from_slice(&(take as u16).to_le_bytes());
        out.extend_from_slice(&(!take as u16).to_le_bytes());
        out.extend_from_slice(&raw[offset..offset + take]);
        offset += take;
    }
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

fn png_fixture(width: u32, height: u32) -> Vec<u8> {
    let row = width as usize * 3;
    let mut raw = Vec::with_capacity((row + 1) * height as usize);
    for y in 0..height {
        raw.push(0u8);
        for x in 0..row {
            raw.push(((x + y as usize) % 251) as u8);
        }
    }
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8);
    ihdr.push(2);
    ihdr.extend_from_slice(&[0, 0, 0]);
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    write_png_chunk(&mut out, b"IEND", &[]);
    out
}

fn jpeg_fixture(width: u16, height: u16) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    out.extend_from_slice(&[0xff, 0xdb, 0, 67, 0]);
    out.extend_from_slice(&[1; 64]);
    // SOF0 with one component: marker, length (2 + 1 + 2 + 2 + 1 + 3),
    // precision, height, width, component count and one component record.
    out.push(0xFF);
    out.push(0xC0);
    out.extend_from_slice(&11u16.to_be_bytes());
    out.push(8);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.push(1);
    out.extend_from_slice(&[1, 0x11, 0]);
    // Neutral grayscale. Each block codes DC difference zero and end of
    // block, both using a one-bit Huffman code, then the scan pads with ones.
    for table in [0, 0x10] {
        out.extend_from_slice(&[0xff, 0xc4, 0, 20, table, 1]);
        out.extend_from_slice(&[0; 16]);
    }
    out.extend_from_slice(&[0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0]);
    let bits = 2 * usize::from(width.div_ceil(8)) * usize::from(height.div_ceil(8));
    out.resize(out.len() + bits / 8, 0);
    if bits % 8 != 0 {
        out.push(0xff >> (bits % 8));
    }
    out.push(0xFF);
    out.push(0xD9);
    disc_library::preview_stills::decode_jpeg_bytes(&out, 0).expect("decodable JPEG cover");
    out
}

// ---------------------------------------------------------------------------
// MP4 fixture builders (ISO BMFF boxes)
// ---------------------------------------------------------------------------

fn iso_box(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
    out
}

fn mp4_indicator(mime: &str) -> u32 {
    match mime {
        "image/jpeg" => 13,
        "image/png" => 14,
        "image/gif" => 12,
        _ => 0,
    }
}

fn mp4_data_box(mime: &str, bytes: &[u8]) -> Vec<u8> {
    let mut payload = mp4_indicator(mime).to_be_bytes().to_vec();
    payload.extend_from_slice(&[0; 4]);
    payload.extend_from_slice(bytes);
    iso_box(b"data", &payload)
}

/// Builds an MP4 whose moov carries udta/meta/ilst (optionally holding a
/// covr atom) and a trak whose stco points at the mdat payload that follows
/// the moov, so an embedded cover that grows the moov must shift the chunk
/// offset by exactly the file growth.
fn mp4_fixture(cover: Option<(&str, &[u8])>) -> Vec<u8> {
    let mut ilst_body = Vec::new();
    if let Some((mime, bytes)) = cover {
        ilst_body.extend_from_slice(&iso_box(b"covr", &mp4_data_box(mime, bytes)));
    }
    let ilst = iso_box(b"ilst", &ilst_body);
    let mut meta_body = vec![0u8; 4];
    meta_body.extend_from_slice(&ilst);
    let udta = iso_box(b"udta", &iso_box(b"meta", &meta_body));

    let mut stco_body = vec![0u8; 4];
    stco_body.extend_from_slice(&1u32.to_be_bytes());
    stco_body.extend_from_slice(&0u32.to_be_bytes());
    let stbl = iso_box(b"stbl", &iso_box(b"stco", &stco_body));
    let minf = iso_box(b"minf", &stbl);
    let mdia = iso_box(b"mdia", &minf);
    let trak = iso_box(b"trak", &mdia);

    let ftyp = iso_box(b"ftyp", b"isom\x00\x00\x02\x00isom");
    let mut moov_body = udta;
    moov_body.extend_from_slice(&trak);
    let mut moov = iso_box(b"moov", &moov_body);
    let mdat_offset = (ftyp.len() + moov.len() + 8) as u32;

    let stco_at = moov
        .windows(4)
        .position(|w| w == b"stco")
        .expect("an stco box");
    let entry_at = stco_at + 4 + 4 + 4;
    moov[entry_at..entry_at + 4].copy_from_slice(&mdat_offset.to_be_bytes());

    let mut out = Vec::new();
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&moov);
    out.extend_from_slice(&iso_box(b"mdat", &[0x5A; 48]));
    out
}

fn mp4_stco_offset(data: &[u8]) -> u32 {
    let stco_at = data
        .windows(4)
        .position(|w| w == b"stco")
        .expect("an stco box");
    let entry_at = stco_at + 4 + 4 + 4;
    u32::from_be_bytes([
        data[entry_at],
        data[entry_at + 1],
        data[entry_at + 2],
        data[entry_at + 3],
    ])
}

// ---------------------------------------------------------------------------
// Matroska fixture builders (EBML)
// ---------------------------------------------------------------------------

const EBML_ID: u64 = 0x1A45_DFA3;
const SEGMENT_ID: u64 = 0x1853_8067;
const TAGS_ID: u64 = 0x1254_C367;
const SEEK_HEAD_ID: u64 = 0x114D_9B74;
const SEEK_ID: u64 = 0x4DBB;
const SEEK_ID_FIELD: u64 = 0x53AB;
const SEEK_POSITION_ID: u64 = 0x53AC;
const CUES_ID: u64 = 0x1C53_BB6B;
const CUE_POINT_ID: u64 = 0xBB;
const CUE_TIME_ID: u64 = 0xB3;
const CUE_TRACK_POSITIONS_ID: u64 = 0xB7;
const CUE_TRACK_ID: u64 = 0xF7;
const CUE_CLUSTER_POSITION_ID: u64 = 0xF1;
const ATTACHMENTS_ID: u64 = 0x1941_A469;
const ATTACHED_FILE_ID: u64 = 0x61A7;
const FILE_NAME_ID: u64 = 0x466E;
const FILE_MIME_ID: u64 = 0x4660;
const FILE_DATA_ID: u64 = 0x465C;
const DOC_TYPE_ID: u64 = 0x4484;

fn ebml_write_id(out: &mut Vec<u8>, id: u64) {
    let bytes = id.to_be_bytes();
    let len = if id <= 0xFF {
        1
    } else if id <= 0xFFFF {
        2
    } else if id <= 0xFFFF_FFFF {
        4
    } else {
        8
    };
    out.extend_from_slice(&bytes[8 - len..]);
}

fn ebml_write_size(out: &mut Vec<u8>, size: usize) {
    let size = size as u64;
    let mut length = 1;
    while length < 8 && size >= (1u64 << (7 * length)) {
        length += 1;
    }
    let marker = 1u64 << (8 * (length - 1) + (8 - length));
    let value = size | marker;
    for index in 0..length {
        out.push(((value >> (8 * (length - 1 - index))) & 0xFF) as u8);
    }
}

fn ebml_master(out: &mut Vec<u8>, id: u64, body: &[u8]) {
    ebml_write_id(out, id);
    ebml_write_size(out, body.len());
    out.extend_from_slice(body);
}

fn ebml_uint(out: &mut Vec<u8>, id: u64, value: u64) {
    let raw = value.to_be_bytes();
    let first = raw
        .iter()
        .position(|byte| *byte != 0)
        .unwrap_or(raw.len() - 1);
    ebml_master(out, id, &raw[first..]);
}

fn ebml_string(out: &mut Vec<u8>, id: u64, value: &str) {
    ebml_master(out, id, value.as_bytes());
}

fn ebml_vint(data: &[u8], at: usize, id: bool) -> Option<(u64, usize)> {
    let first = *data.get(at)?;
    let length = if first & 0x80 != 0 {
        1
    } else if first & 0x40 != 0 {
        2
    } else if first & 0x20 != 0 {
        3
    } else if first & 0x10 != 0 {
        4
    } else if first & 0x08 != 0 {
        5
    } else if first & 0x04 != 0 {
        6
    } else if first & 0x02 != 0 {
        7
    } else if first & 0x01 != 0 {
        8
    } else {
        return None;
    };
    if at + length > data.len() {
        return None;
    }
    let mut value = if id {
        first as u64
    } else {
        first as u64 & !(0x80u64 >> (length - 1))
    };
    for index in 1..length {
        value = (value << 8) | data[at + index] as u64;
    }
    Some((value, at + length))
}

fn ebml_element_end(data: &[u8], at: usize) -> Option<(usize, usize, bool)> {
    let (_, id_end) = ebml_vint(data, at, true)?;
    let (size, size_end) = ebml_vint(data, id_end, false)?;
    Some((size_end, (size_end + size as usize).min(data.len()), false))
}

/// EBML master element IDs — only these carry nested children. Leaf elements
/// (strings, integers, binary) hold raw payloads that must not be parsed as
/// further EBML elements.
const EBML_MASTER_IDS: &[u64] = &[
    0x1A45_DFA3, // EBML
    0x1853_8067, // Segment
    0x1941_A469, // Attachments
    0x61A7,      // Attached
    0x114D_9B74, // SeekHead
    0x4DBB,      // Seek
    0x1C53_BB6B, // Cues
    0xBB,        // CuePoint
    0xB7,        // CueTrackPositions
    0x1254_C367, // Tags
];

/// Collects every element with `want` below `[start, end)`, recursing into
/// children, as `(body_start, element_end)` pairs. Only recurses into known
/// master elements; leaf payloads are never re-parsed as EBML.
fn ebml_collect(data: &[u8], start: usize, end: usize, want: u64, out: &mut Vec<(usize, usize)>) {
    let mut cursor = start;
    while cursor + 1 < end {
        let Some((id, _)) = ebml_vint(data, cursor, true) else {
            break;
        };
        let Some((body_start, element_end, _)) = ebml_element_end(data, cursor) else {
            break;
        };
        if element_end <= cursor {
            break;
        }
        if id == want {
            out.push((body_start, element_end));
        }
        if EBML_MASTER_IDS.contains(&id) {
            ebml_collect(data, body_start, element_end, want, out);
        }
        cursor = element_end;
    }
}

fn ebml_find(data: &[u8], want: u64) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    ebml_collect(data, 0, data.len(), want, &mut out);
    out
}

fn ebml_payload_u64(data: &[u8], body_start: usize, element_end: usize) -> u64 {
    let payload = &data[body_start..element_end];
    let mut value = 0u64;
    for byte in payload {
        value = (value << 8) | *byte as u64;
    }
    value
}

fn ebml_header() -> Vec<u8> {
    let mut body = Vec::new();
    ebml_uint(&mut body, 0x4282, 1);
    ebml_uint(&mut body, 0x4287, 1);
    ebml_uint(&mut body, 0x42F2, 4);
    ebml_uint(&mut body, 0x42F3, 8);
    ebml_string(&mut body, DOC_TYPE_ID, "matroska");
    let mut out = Vec::new();
    ebml_master(&mut out, EBML_ID, &body);
    out
}

fn ebml_attachment(file_name: &str, mime: &str, bytes: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    ebml_string(&mut body, FILE_NAME_ID, file_name);
    ebml_string(&mut body, FILE_MIME_ID, mime);
    ebml_master(&mut body, FILE_DATA_ID, bytes);
    let mut out = Vec::new();
    ebml_master(&mut out, ATTACHED_FILE_ID, &body);
    out
}

/// Builds an MKV whose segment carries an optional first attachment, a
/// 96-byte padding master (keeping the segment size VINT at two bytes so
/// embed tests can grow it without hitting the one-byte VINT ceiling), a
/// SeekHead pointing at `seek_position` and a Cues entry pointing at
/// `cue_position`.
fn mkv_fixture(
    attachment: Option<(&str, &str, &[u8])>,
    seek_position: u64,
    cue_position: u64,
) -> Vec<u8> {
    let mut segment = Vec::new();
    if let Some((name, mime, bytes)) = attachment {
        let attached = ebml_attachment(name, mime, bytes);
        ebml_master(&mut segment, ATTACHMENTS_ID, &attached);
    }
    ebml_master(&mut segment, 0x1f43_b675, &[0xe7, 0x81, 0]);
    ebml_master(&mut segment, TAGS_ID, &vec![0x31; 96]);

    let mut seek_body = Vec::new();
    ebml_string(&mut seek_body, SEEK_ID_FIELD, "segment-info");
    ebml_uint(&mut seek_body, SEEK_POSITION_ID, seek_position);
    let mut seek = Vec::new();
    ebml_master(&mut seek, SEEK_ID, &seek_body);
    let mut seek_head = Vec::new();
    ebml_master(&mut seek_head, SEEK_HEAD_ID, &seek);
    segment.extend_from_slice(&seek_head);

    let mut cue_track_positions = Vec::new();
    ebml_uint(&mut cue_track_positions, CUE_TRACK_ID, 1);
    ebml_uint(
        &mut cue_track_positions,
        CUE_CLUSTER_POSITION_ID,
        cue_position,
    );
    let mut cue_point_body = Vec::new();
    ebml_uint(&mut cue_point_body, CUE_TIME_ID, 0);
    let mut cue_tp = Vec::new();
    ebml_master(&mut cue_tp, CUE_TRACK_POSITIONS_ID, &cue_track_positions);
    cue_point_body.extend_from_slice(&cue_tp);
    let mut cue_point = Vec::new();
    ebml_master(&mut cue_point, CUE_POINT_ID, &cue_point_body);
    let mut cues_body = Vec::new();
    cues_body.extend_from_slice(&cue_point);
    let mut cues = Vec::new();
    ebml_master(&mut cues, CUES_ID, &cues_body);
    segment.extend_from_slice(&cues);

    let mut out = ebml_header();
    ebml_master(&mut out, SEGMENT_ID, &segment);
    out
}

fn minimal_mkv() -> Vec<u8> {
    let mut out = ebml_header();
    ebml_master(&mut out, SEGMENT_ID, &[]);
    out
}

fn mkv_segment_size(data: &[u8]) -> usize {
    let found = ebml_find(data, SEGMENT_ID);
    assert!(!found.is_empty(), "the MKV carries no segment");
    let (body_start, element_end) = found[0];
    element_end - body_start
}

// ---------------------------------------------------------------------------
// FLAC fixture builders
// ---------------------------------------------------------------------------

fn flac_fixture(picture: Option<(&str, &[u8])>, audio: &[u8]) -> Vec<u8> {
    let mut out = b"fLaC".to_vec();
    let mut streaminfo = vec![0u8; 34];
    streaminfo[0..4].copy_from_slice(&2u32.to_be_bytes());
    out.push(if picture.is_some() { 0x00 } else { 0x80 });
    out.extend_from_slice(&(34u32).to_be_bytes()[1..]);
    out.extend_from_slice(&streaminfo);
    if let Some((mime, bytes)) = picture {
        let mut body = Vec::new();
        body.extend_from_slice(&3u32.to_be_bytes());
        body.extend_from_slice(&(mime.len() as u32).to_be_bytes());
        body.extend_from_slice(mime.as_bytes());
        body.extend_from_slice(&0u32.to_be_bytes());
        body.extend_from_slice(&24u32.to_be_bytes());
        body.extend_from_slice(&24u32.to_be_bytes());
        body.extend_from_slice(&24u32.to_be_bytes());
        body.extend_from_slice(&0u32.to_be_bytes());
        body.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
        body.extend_from_slice(bytes);
        out.push(0x86);
        out.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
        out.extend_from_slice(&body);
    }
    out.extend_from_slice(audio);
    out
}

fn flac_picture_count(data: &[u8]) -> usize {
    let mut count = 0;
    let mut cursor = 4;
    while cursor + 4 <= data.len() {
        let header = data[cursor];
        let last = header & 0x80 != 0;
        let kind = header & 0x7F;
        let length = ((data[cursor + 1] as usize) << 16)
            | ((data[cursor + 2] as usize) << 8)
            | data[cursor + 3] as usize;
        if kind == 6 {
            count += 1;
        }
        cursor += 4 + length;
        if last {
            break;
        }
    }
    count
}

// ---------------------------------------------------------------------------
// NFO fixtures
// ---------------------------------------------------------------------------

fn rich_nfo() -> String {
    format!(
        "\u{feff}<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!-- generated fixture -->\n<movie>\n  <title>A &amp; B &#67; &quot;Q&quot;</title>\n  <year>2021</year>\n  <plot><![CDATA[Plot <with> & \"tags\"]]></plot>\n  <genre>Action</genre>\n  <genre>Drama</genre>\n  <studio>Studio &#38; Co</studio>\n  <rating>7.5</rating>\n  <uniqueid type=\"imdb\" default=\"true\">tt0123456</uniqueid>\n</movie>\n"
    )
}

fn movie_nfo(title: &str, year: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<movie>\n  <title>{title}</title>\n  <year>{year}</year>\n  <plot>A plot with &amp; entities.</plot>\n  <genre>Drama</genre>\n  <studio>Studio</studio>\n  <director>Some Director</director>\n  <rating>7.5</rating>\n  <mpaa>PG-13</mpaa>\n  <premiered>{year}-01-01</premiered>\n  <actor><name>Some Actor</name><role>Hero</role></actor>\n</movie>\n"
    )
}

fn episode_nfo() -> String {
    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<episodedetails>\n  <title>The Episode</title>\n  <showtitle>Beta Show</showtitle>\n  <season>1</season>\n  <episode>2</episode>\n  <plot>Episode plot.</plot>\n  <year>2022</year>\n</episodedetails>\n"
        .to_string()
}

fn disc_nfo() -> String {
    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<movie>\n  <title>Gamma Disc</title>\n  <plot>Disc plot.</plot>\n</movie>\n"
        .to_string()
}

/// Builds the shared export library: one movie with an NFO and folder art,
/// one episode with an NFO, one disc folder with an in-folder NFO, plus a
/// hidden file and a non-media file the scan must skip.
fn build_export_library(library: &Path) {
    let movie = library.join("movies").join("alpha movie (2020)");
    fs::create_dir_all(&movie).unwrap();
    fs::write(movie.join("alpha movie (2020).mkv"), minimal_mkv()).unwrap();
    fs::write(
        movie.join("alpha movie (2020).nfo"),
        movie_nfo("Alpha Movie", "2020"),
    )
    .unwrap();
    fs::write(movie.join("poster.png"), png_fixture(24, 36)).unwrap();

    let episode = library.join("shows").join("beta show").join("season 01");
    fs::create_dir_all(&episode).unwrap();
    fs::write(episode.join("beta show s01e02.mkv"), minimal_mkv()).unwrap();
    fs::write(episode.join("beta show s01e02.nfo"), episode_nfo()).unwrap();

    let disc = library.join("discs").join("gamma disc");
    fs::create_dir_all(disc.join("BDMV")).unwrap();
    fs::write(disc.join("BDMV").join("index.bdmv"), b"bdmv").unwrap();
    fs::write(disc.join("movie.nfo"), disc_nfo()).unwrap();

    fs::write(library.join("notes.txt"), b"not media").unwrap();
    fs::write(library.join(".DS_Store"), b"hidden").unwrap();
}

fn read_text(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
}

fn find_plan<'a>(report: &'a Value, needle: &str) -> Option<&'a Value> {
    report["plans"]
        .as_array()?
        .iter()
        .find(|plan| plan["path"].as_str().unwrap_or("").contains(needle))
}

fn doc_find<'a>(document: &'a Value, name: &str) -> Option<&'a Value> {
    document["children"]
        .as_array()?
        .iter()
        .find(|child| child["name"].as_str() == Some(name))
}

fn doc_text(document: &Value, name: &str) -> String {
    doc_find(document, name)
        .and_then(|node| node["text"].as_str())
        .unwrap_or_default()
        .to_string()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn scan_classifies_movies_episodes_and_discs() {
    let scratch = ScratchDir::new("scan");
    let library = scratch.library();
    build_export_library(library);

    let report = cli_ok(
        library,
        &json!({"action": "scan", "root": library.to_string_lossy()}),
    );
    assert_eq!(report["operation"], json!("library_export"));
    assert_eq!(report["action"], json!("scan"));
    assert_eq!(report["count"], json!(3));
    assert_eq!(report["errors"], json!([]));

    let items = report["items"].as_array().unwrap();
    let movie = items
        .iter()
        .find(|item| item["kind"] == json!("movie"))
        .expect("a movie item");
    assert_eq!(movie["title"], json!("alpha movie"));
    assert_eq!(movie["year"], json!(2020));
    assert!(movie["nfo"]
        .as_str()
        .unwrap()
        .ends_with("alpha movie (2020).nfo"));
    let art = movie["art"].as_array().expect("folder art");
    assert_eq!(art.len(), 1);
    assert_eq!(art[0]["role"], json!("poster"));

    let episode = items
        .iter()
        .find(|item| item["kind"] == json!("episode"))
        .expect("an episode item");
    assert_eq!(episode["season"], json!(1));
    assert_eq!(episode["episode"], json!(2));
    assert_eq!(episode["showtitle"], json!("beta show"));

    let disc = items
        .iter()
        .find(|item| item["kind"] == json!("disc"))
        .expect("a disc item");
    assert_eq!(disc["disc_structure"], json!("BDMV"));
    assert_eq!(disc["title"], json!("gamma disc"));

    // The hidden file and the non-media file stay out of the catalog.
    for item in items {
        let path = item["path"].as_str().unwrap();
        assert!(!path.ends_with("notes.txt"), "{path} leaked into the scan");
        assert!(!path.ends_with(".DS_Store"), "{path} leaked into the scan");
    }

    // The action-then-body CLI spelling carries the same report.
    let shorthand = cli_shorthand_ok(library, "scan", &json!({"root": library.to_string_lossy()}));
    assert_eq!(shorthand["count"], json!(3));

    // A kind filter narrows the catalog and reports the selection.
    let filtered = cli_ok(
        library,
        &json!({"action": "scan", "root": library.to_string_lossy(), "kinds": ["episode"]}),
    );
    assert_eq!(filtered["kinds"], json!(["episode"]));
    assert_eq!(filtered["count"], json!(1));
    assert_eq!(filtered["items"][0]["kind"], json!("episode"));

    // A single-file source scans only that file.
    let single = cli_ok(
        library,
        &json!({
            "action": "scan",
            "root": library.to_string_lossy(),
            "source": movie["path"].as_str().unwrap()
        }),
    );
    assert_eq!(single["count"], json!(1));
    assert_eq!(single["items"][0]["kind"], json!("movie"));

    // The action defaults to scan when the field is absent.
    let defaulted = cli_ok(library, &json!({"root": library.to_string_lossy()}));
    assert_eq!(defaulted["action"], json!("scan"));
    assert_eq!(defaulted["count"], json!(3));
}

#[test]
fn read_decodes_entities_cdata_comments_and_attributes() {
    let scratch = ScratchDir::new("read");
    let library = scratch.library();
    let folder = library.join("read case");
    fs::create_dir_all(&folder).unwrap();
    fs::write(folder.join("rich.nfo"), rich_nfo()).unwrap();

    let report = cli_ok(
        library,
        &json!({"action": "read", "root": library.to_string_lossy()}),
    );
    assert_eq!(report["action"], json!("read"));
    assert_eq!(report["count"], json!(1));
    let document = &report["documents"][0]["document"];
    assert_eq!(document["name"], json!("movie"));

    // Named entities, numeric references and attribute values decode.
    assert_eq!(doc_text(document, "title"), "A & B C \"Q\"");
    assert_eq!(doc_text(document, "studio"), "Studio & Co");
    assert_eq!(doc_text(document, "year"), "2021");
    assert_eq!(doc_text(document, "rating"), "7.5");

    // CDATA content survives as character data.
    assert_eq!(doc_text(document, "plot"), "Plot <with> & \"tags\"");

    // Repeated elements keep their order.
    let genres: Vec<String> = document["children"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|child| child["name"].as_str() == Some("genre"))
        .map(|child| child["text"].as_str().unwrap_or_default().to_string())
        .collect();
    assert_eq!(genres, vec!["Action".to_string(), "Drama".to_string()]);

    // Attributes ride along as key/value pairs.
    let uniqueid = doc_find(document, "uniqueid").expect("a uniqueid element");
    let attributes = uniqueid["attributes"].as_array().expect("attributes");
    assert!(attributes.iter().any(|attribute| {
        attribute["key"] == json!("type") && attribute["value"] == json!("imdb")
    }));

    // The source spelling reads one file directly.
    let single = cli_ok(
        library,
        &json!({"action": "read", "source": folder.join("rich.nfo").to_string_lossy()}),
    );
    assert_eq!(single["count"], json!(1));
}

#[test]
fn extract_art_writes_sidecars_and_honors_collision_policies() {
    let scratch = ScratchDir::new("extract");
    let library = scratch.library();
    let cover = png_fixture(32, 16);
    let movie_folder = library.join("art case");
    fs::create_dir_all(&movie_folder).unwrap();
    let movie = movie_folder.join("art movie (2022).mkv");
    fs::write(
        &movie,
        mkv_fixture(Some(("cover.png", "image/png", &cover)), 50, 60),
    )
    .unwrap();

    let report = cli_ok(
        library,
        &json!({"action": "extract_art", "root": library.to_string_lossy()}),
    );
    assert_eq!(report["action"], json!("extract_art"));
    assert_eq!(report["written"], json!(1));
    let files = report["files"].as_array().unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(files[0]["format"], json!("image/png"));
    assert_eq!(files[0]["bytes"], json!(cover.len()));
    assert_eq!(files[0]["action"], json!("write"));
    let sidecar = PathBuf::from(files[0]["written"].as_str().unwrap());
    assert!(sidecar.starts_with(&movie_folder));
    assert_eq!(fs::read(&sidecar).unwrap(), cover);

    // A second run collides and renames by default.
    let renamed = cli_ok(
        library,
        &json!({"action": "extract_art", "root": library.to_string_lossy()}),
    );
    assert_eq!(renamed["written"], json!(1));
    let renamed_sidecar = PathBuf::from(renamed["files"][0]["written"].as_str().unwrap());
    assert!(
        renamed_sidecar
            .to_string_lossy()
            .ends_with("art movie (2022)-poster (1).png"),
        "unexpected rename target: {}",
        renamed_sidecar.display()
    );
    assert_eq!(fs::read(&renamed_sidecar).unwrap(), cover);

    // The skip policy leaves the existing file untouched and counts the skip
    // without listing a written file.
    let skipped = cli_ok(
        library,
        &json!({"action": "extract_art", "root": library.to_string_lossy(), "collision": "skip"}),
    );
    assert_eq!(skipped["skipped"], json!(1), "{skipped}");
    assert_eq!(skipped["written"], json!(0), "{skipped}");
    assert_eq!(skipped["files"], json!([]), "{skipped}");

    // The fail policy records the collision in the report and writes nothing.
    let failed = cli_ok(
        library,
        &json!({"action": "extract_art", "root": library.to_string_lossy(), "collision": "fail"}),
    );
    assert!(
        failed["errors"]
            .as_array()
            .unwrap()
            .iter()
            .any(|error| error
                .as_str()
                .unwrap_or("")
                .contains("collision policy is fail")),
        "{failed}"
    );

    // A standalone FLAC file is a music item even though the scan would not
    // classify it as video or disc.
    let flac = library.join("song.flac");
    let flac_cover = jpeg_fixture(64, 32);
    fs::write(
        &flac,
        flac_fixture(Some(("image/jpeg", &flac_cover)), &[0x11; 32]),
    )
    .unwrap();
    let music = cli_ok(
        library,
        &json!({"action": "extract_art", "source": flac.to_string_lossy()}),
    );
    assert_eq!(music["written"], json!(1));
    let music_sidecar = PathBuf::from(music["files"][0]["written"].as_str().unwrap());
    assert_eq!(fs::read(&music_sidecar).unwrap(), flac_cover);
}

#[test]
fn embed_art_round_trips_an_mp4_cover_and_shifts_chunk_offsets() {
    let scratch = ScratchDir::new("embed-mp4");
    let library = scratch.library();
    let source = library.join("movie.mp4");
    let original = mp4_fixture(None);
    fs::write(&source, &original).unwrap();
    let original_offset = mp4_stco_offset(&original);

    let cover = png_fixture(40, 24);
    let art = library.join("cover.png");
    fs::write(&art, &cover).unwrap();

    let report = cli_ok(
        library,
        &json!({"action": "embed_art", "source": source.to_string_lossy(), "art": art.to_string_lossy()}),
    );
    assert_eq!(report["action"], json!("embed_art"));
    assert_eq!(report["format"], json!("image/png"));
    assert_eq!(report["bytes"], json!(cover.len()));
    assert_eq!(report["width"], json!(40));
    assert_eq!(report["height"], json!(24));
    assert_eq!(report["target"], json!(source.to_string_lossy()));

    let rewritten = fs::read(&source).unwrap();
    assert!(rewritten.len() > original.len());
    assert_eq!(
        mp4_stco_offset(&rewritten),
        original_offset + (rewritten.len() - original.len()) as u32,
        "the chunk offset must shift by exactly the file growth"
    );

    // The embedded cover reads back byte-identical.
    let extracted = cli_ok(
        library,
        &json!({"action": "extract_art", "source": source.to_string_lossy()}),
    );
    assert_eq!(extracted["written"], json!(1));
    let sidecar = PathBuf::from(extracted["files"][0]["written"].as_str().unwrap());
    assert_eq!(fs::read(&sidecar).unwrap(), cover);

    // A container without a cover art slot is refused.
    let avi = library.join("movie.avi");
    fs::write(&avi, b"AVI LIST").unwrap();
    let refused = cli_err(
        library,
        &json!({"action": "embed_art", "source": avi.to_string_lossy(), "art": art.to_string_lossy()}),
    );
    assert!(refused.contains("carries no cover art slot"), "{refused}");

    // A non-picture art file is refused.
    let notes = library.join("notes.txt");
    fs::write(&notes, b"plain text").unwrap();
    let refused = cli_err(
        library,
        &json!({"action": "embed_art", "source": source.to_string_lossy(), "art": notes.to_string_lossy()}),
    );
    assert!(refused.contains("is not a picture"), "{refused}");

    // A container with no embedded cover and no art file is refused.
    let bare = library.join("bare.mp4");
    fs::write(&bare, mp4_fixture(None)).unwrap();
    let refused = cli_err(
        library,
        &json!({"action": "embed_art", "source": bare.to_string_lossy()}),
    );
    assert!(refused.contains("holds no embedded cover"), "{refused}");
}

#[test]
fn embed_art_converges_matroska_index_positions() {
    let scratch = ScratchDir::new("embed-mkv");
    let library = scratch.library();

    // Scenario A: no attachment yet. The new Attachments element lands at
    // the end of the segment, so indices pointing inside the original
    // children stay put and the segment size grows by exactly the new
    // attachment element.
    let append = library.join("append.mkv");
    let append_original = mkv_fixture(None, 50, 60);
    fs::write(&append, &append_original).unwrap();
    let cover_a = png_fixture(16, 16);
    let art_a = library.join("cover-a.png");
    fs::write(&art_a, &cover_a).unwrap();
    let report_a = cli_ok(
        library,
        &json!({"action": "embed_art", "source": append.to_string_lossy(), "art": art_a.to_string_lossy()}),
    );
    assert_eq!(report_a["format"], json!("image/png"));
    let append_rewritten = fs::read(&append).unwrap();
    assert_eq!(ebml_find(&append_rewritten, ATTACHED_FILE_ID).len(), 1);
    assert_eq!(
        mkv_segment_size(&append_rewritten),
        mkv_segment_size(&append_original) + (append_rewritten.len() - append_original.len()),
        "the segment size must grow by the inserted attachment"
    );
    let seek_a = ebml_find(&append_rewritten, SEEK_POSITION_ID);
    assert_eq!(
        ebml_payload_u64(&append_rewritten, seek_a[0].0, seek_a[0].1),
        50
    );
    let cue_a = ebml_find(&append_rewritten, CUE_CLUSTER_POSITION_ID);
    assert_eq!(
        ebml_payload_u64(&append_rewritten, cue_a[0].0, cue_a[0].1),
        60
    );
    let extracted_a = cli_ok(
        library,
        &json!({"action": "extract_art", "source": append.to_string_lossy()}),
    );
    assert_eq!(extracted_a["written"], json!(1));
    let sidecar_a = PathBuf::from(extracted_a["files"][0]["written"].as_str().unwrap());
    assert_eq!(fs::read(&sidecar_a).unwrap(), cover_a);

    // Scenario B: an attachment named after the target file already exists
    // first, so the embed replaces it in place and every index after the
    // Attachments element converges to the new position.
    let replace = library.join("cover.mkv");
    let old_cover = jpeg_fixture(8, 8);
    let mut attachment = Vec::new();
    ebml_master(
        &mut attachment,
        ATTACHMENTS_ID,
        &ebml_attachment("cover.mkv", "image/jpeg", &old_cover),
    );
    let replace_original = mkv_fixture(
        Some(("cover.mkv", "image/jpeg", &old_cover)),
        0,
        attachment.len() as u64,
    );
    fs::write(&replace, &replace_original).unwrap();
    let cover_b = png_fixture(20, 20);
    let art_b = library.join("cover-b.png");
    fs::write(&art_b, &cover_b).unwrap();
    cli_ok(
        library,
        &json!({"action": "embed_art", "source": replace.to_string_lossy(), "art": art_b.to_string_lossy()}),
    );
    let replace_rewritten = fs::read(&replace).unwrap();
    assert_eq!(
        ebml_find(&replace_rewritten, ATTACHED_FILE_ID).len(),
        1,
        "the same-named attachment must be replaced, not duplicated"
    );
    let seek_b = ebml_find(&replace_rewritten, SEEK_POSITION_ID);
    assert_eq!(
        ebml_payload_u64(&replace_rewritten, seek_b[0].0, seek_b[0].1),
        0,
        "the attachment starts at the beginning of the segment"
    );
    let cue_b = ebml_find(&replace_rewritten, CUE_CLUSTER_POSITION_ID);
    let position = ebml_payload_u64(&replace_rewritten, cue_b[0].0, cue_b[0].1) as usize;
    let cluster = ebml_find(&replace_rewritten, SEGMENT_ID)[0].0 + position;
    assert_eq!(
        &replace_rewritten[cluster..cluster + 4],
        &0x1f43_b675u32.to_be_bytes(),
        "the widened cue position must point to the actual cluster"
    );
    let extracted_b = cli_ok(
        library,
        &json!({"action": "extract_art", "source": replace.to_string_lossy()}),
    );
    assert_eq!(extracted_b["written"], json!(1));
    let sidecar_b = PathBuf::from(extracted_b["files"][0]["written"].as_str().unwrap());
    assert_eq!(fs::read(&sidecar_b).unwrap(), cover_b);
}

#[test]
fn embed_art_replaces_a_flac_picture_block() {
    let scratch = ScratchDir::new("embed-flac");
    let library = scratch.library();
    let source = library.join("song.flac");
    let audio: Vec<u8> = (0..64u8).collect();
    let old_cover = jpeg_fixture(8, 8);
    fs::write(
        &source,
        flac_fixture(Some(("image/jpeg", &old_cover)), &audio),
    )
    .unwrap();

    let cover = png_fixture(28, 28);
    let art = library.join("cover.png");
    fs::write(&art, &cover).unwrap();
    let report = cli_ok(
        library,
        &json!({"action": "embed_art", "source": source.to_string_lossy(), "art": art.to_string_lossy()}),
    );
    assert_eq!(report["format"], json!("image/png"));
    assert_eq!(report["bytes"], json!(cover.len()));

    let rewritten = fs::read(&source).unwrap();
    assert!(rewritten.starts_with(b"fLaC"));
    assert_eq!(
        &rewritten[rewritten.len() - audio.len()..],
        audio.as_slice(),
        "the audio stream must survive the embed untouched"
    );
    assert_eq!(
        flac_picture_count(&rewritten),
        1,
        "exactly one picture block"
    );

    let extracted = cli_ok(
        library,
        &json!({"action": "extract_art", "source": source.to_string_lossy()}),
    );
    assert_eq!(extracted["written"], json!(1));
    let sidecar = PathBuf::from(extracted["files"][0]["written"].as_str().unwrap());
    assert_eq!(fs::read(&sidecar).unwrap(), cover);
}

#[test]
fn export_renders_kodi_jellyfin_and_plex_layouts() {
    let scratch = ScratchDir::new("export");
    let library = scratch.library();
    build_export_library(library);

    let kodi_root = scratch.join("export-kodi");
    let report = cli_ok(
        library,
        &json!({
            "action": "export",
            "root": library.to_string_lossy(),
            "target": "kodi",
            "output": kodi_root.to_string_lossy()
        }),
    );
    assert_eq!(report["action"], json!("export"));
    assert_eq!(report["target"], json!("kodi"));
    assert_eq!(report["dry_run"], json!(false));
    assert_eq!(report["items"], json!(3));
    assert_eq!(report["errors"], json!([]), "{report}");

    let movie_nfo = kodi_root.join("Alpha Movie (2020)").join("movie.nfo");
    let text = read_text(&movie_nfo);
    assert!(text.contains("<title>Alpha Movie</title>"), "{text}");
    assert!(text.contains("<year>2020</year>"), "{text}");
    assert!(
        text.contains("<plot>A plot with &amp; entities.</plot>"),
        "{text}"
    );
    assert!(text.contains("<genre>Drama</genre>"), "{text}");
    assert!(
        text.contains("<director>Some Director</director>"),
        "{text}"
    );
    assert!(text.contains("<name>Some Actor</name>"), "{text}");
    let movie_plan = find_plan(&report, "alpha movie (2020)").expect("a movie plan");
    assert_eq!(movie_plan["kind"], json!("movie"));
    assert_eq!(movie_plan["title"], json!("Alpha Movie"));
    let writes = movie_plan["writes"].as_array().unwrap();
    assert!(
        writes
            .iter()
            .any(|write| write["kind"] == json!("nfo") && write["action"] == json!("write")),
        "{writes:?}"
    );
    assert!(kodi_root
        .join("Alpha Movie (2020)")
        .join("poster.png")
        .is_file());

    let show_nfo = kodi_root.join("Beta Show").join("tvshow.nfo");
    let text = read_text(&show_nfo);
    assert!(text.contains("<title>Beta Show</title>"), "{text}");
    let episode_nfo = kodi_root
        .join("Beta Show")
        .join("Season 01")
        .join("Beta Show - S01E02.nfo");
    let text = read_text(&episode_nfo);
    assert!(text.contains("<title>The Episode</title>"), "{text}");
    assert!(text.contains("<showtitle>Beta Show</showtitle>"), "{text}");
    assert!(text.contains("<episode>2</episode>"), "{text}");

    let disc_nfo = kodi_root.join("Gamma Disc").join("movie.nfo");
    let text = read_text(&disc_nfo);
    assert!(text.contains("<title>Gamma Disc</title>"), "{text}");
    let disc_plan = find_plan(&report, "gamma disc").expect("a disc plan");
    let writes = disc_plan["writes"].as_array().unwrap();
    assert!(
        writes
            .iter()
            .any(|write| write["note"] == json!("disc metadata")),
        "{writes:?}"
    );

    // Plex and Jellyfin use the {title}.nfo default and their own roots.
    let plex_root = scratch.join("export-plex");
    let plex = cli_ok(
        library,
        &json!({
            "action": "export",
            "root": library.to_string_lossy(),
            "target": "plex",
            "output": plex_root.to_string_lossy()
        }),
    );
    assert_eq!(plex["target"], json!("plex"));
    let plex_nfo = plex_root.join("Alpha Movie (2020)").join("Alpha Movie.nfo");
    let text = read_text(&plex_nfo);
    assert!(text.contains("<Movie>"), "{text}");
    assert!(text.contains("<title>Alpha Movie</title>"), "{text}");
    assert!(
        text.contains("<summary>A plot with &amp; entities.</summary>"),
        "{text}"
    );

    let jellyfin_root = scratch.join("export-jellyfin");
    let jellyfin = cli_ok(
        library,
        &json!({
            "action": "export",
            "root": library.to_string_lossy(),
            "target": "jellyfin",
            "output": jellyfin_root.to_string_lossy()
        }),
    );
    assert_eq!(jellyfin["target"], json!("jellyfin"));
    let jellyfin_nfo = jellyfin_root
        .join("Alpha Movie (2020)")
        .join("Alpha Movie.nfo");
    let text = read_text(&jellyfin_nfo);
    assert!(text.contains("<movie>"), "{text}");
    assert!(
        text.contains("<plot>A plot with &amp; entities.</plot>"),
        "{text}"
    );
}

#[test]
fn export_dry_run_and_collision_policies() {
    let scratch = ScratchDir::new("export-collisions");
    let library = scratch.library();
    build_export_library(library);

    // A dry run plans every write and touches nothing.
    let dry_root = scratch.join("export-dry");
    let dry = cli_ok(
        library,
        &json!({
            "action": "export",
            "root": library.to_string_lossy(),
            "output": dry_root.to_string_lossy(),
            "dry_run": true,
            "embed": true
        }),
    );
    assert_eq!(dry["dry_run"], json!(true));
    assert_eq!(dry["written"], 0, "{dry}");
    assert!(dry["planned"].as_u64().unwrap() > 0, "{dry}");
    assert!(!dry_root.exists(), "dry run created the output root");
    assert!(
        dry_root
            .join("Alpha Movie (2020)")
            .join("movie.nfo")
            .is_file()
            == false,
        "a dry run must not write files"
    );
    let embed_plans: Vec<&Value> = dry["plans"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|plan| plan["writes"].as_array().unwrap())
        .filter(|write| write["kind"] == json!("embed"))
        .collect();
    assert!(!embed_plans.is_empty(), "{dry}");
    assert!(
        embed_plans
            .iter()
            .all(|write| write["action"] == json!("plan")),
        "{embed_plans:?}"
    );

    // Rename keeps the existing file and places the new one beside it.
    let movie_folder = library.join("movies").join("alpha movie (2020)");
    let rename_root = scratch.join("export-rename");
    fs::create_dir_all(rename_root.join("Alpha Movie (2020)")).unwrap();
    fs::write(
        rename_root.join("Alpha Movie (2020)").join("movie.nfo"),
        b"OLD",
    )
    .unwrap();
    let renamed = cli_ok(
        library,
        &json!({
            "action": "export",
            "root": library.to_string_lossy(),
            "output": rename_root.to_string_lossy(),
            "source": movie_folder.join("alpha movie (2020).mkv").to_string_lossy()
        }),
    );
    assert_eq!(
        read_text(&rename_root.join("Alpha Movie (2020)").join("movie.nfo")),
        "OLD"
    );
    let collision_nfo = rename_root.join("Alpha Movie (2020)").join("movie (1).nfo");
    assert!(collision_nfo.is_file(), "{renamed}");
    assert!(read_text(&collision_nfo).contains("<title>Alpha Movie</title>"));

    // Skip leaves the existing file in place and counts the skip.
    let skip_root = scratch.join("export-skip");
    fs::create_dir_all(skip_root.join("Alpha Movie (2020)")).unwrap();
    fs::write(
        skip_root.join("Alpha Movie (2020)").join("movie.nfo"),
        b"OLD",
    )
    .unwrap();
    let skipped = cli_ok(
        library,
        &json!({
            "action": "export",
            "root": library.to_string_lossy(),
            "output": skip_root.to_string_lossy(),
            "source": movie_folder.join("alpha movie (2020).mkv").to_string_lossy(),
            "collision": "skip"
        }),
    );
    assert_eq!(skipped["skipped"], json!(1), "{skipped}");
    assert_eq!(
        read_text(&skip_root.join("Alpha Movie (2020)").join("movie.nfo")),
        "OLD"
    );

    // Overwrite replaces the existing file.
    let overwrite_root = scratch.join("export-overwrite");
    fs::create_dir_all(overwrite_root.join("Alpha Movie (2020)")).unwrap();
    fs::write(
        overwrite_root.join("Alpha Movie (2020)").join("movie.nfo"),
        b"OLD",
    )
    .unwrap();
    let overwritten = cli_ok(
        library,
        &json!({
            "action": "export",
            "root": library.to_string_lossy(),
            "output": overwrite_root.to_string_lossy(),
            "source": movie_folder.join("alpha movie (2020).mkv").to_string_lossy(),
            "collision": "overwrite"
        }),
    );
    assert_eq!(overwritten["skipped"], json!(0), "{overwritten}");
    assert!(
        read_text(&overwrite_root.join("Alpha Movie (2020)").join("movie.nfo"))
            .contains("<title>Alpha Movie</title>")
    );

    // Fail records the collision and leaves the file untouched.
    let fail_root = scratch.join("export-fail");
    fs::create_dir_all(fail_root.join("Alpha Movie (2020)")).unwrap();
    fs::write(
        fail_root.join("Alpha Movie (2020)").join("movie.nfo"),
        b"OLD",
    )
    .unwrap();
    let failed = cli_ok(
        library,
        &json!({
            "action": "export",
            "root": library.to_string_lossy(),
            "output": fail_root.to_string_lossy(),
            "source": movie_folder.join("alpha movie (2020).mkv").to_string_lossy(),
            "collision": "fail"
        }),
    );
    assert!(
        failed["errors"]
            .as_array()
            .unwrap()
            .iter()
            .any(|error| error
                .as_str()
                .unwrap_or("")
                .contains("collision policy is fail")),
        "{failed}"
    );
    assert_eq!(
        read_text(&fail_root.join("Alpha Movie (2020)").join("movie.nfo")),
        "OLD"
    );
    assert!(!fail_root
        .join("Alpha Movie (2020)")
        .join("movie (1).nfo")
        .exists());

    // An embed export writes the cover into the container in place.
    let embed_library = library.join("embed case");
    fs::create_dir_all(&embed_library).unwrap();
    let embed_movie = embed_library.join("embed movie (2023).mkv");
    fs::write(&embed_movie, mkv_fixture(None, 50, 60)).unwrap();
    fs::write(embed_library.join("poster.png"), png_fixture(12, 12)).unwrap();
    let embed_root = scratch.join("export-embed");
    let embedded = cli_ok(
        embed_library.parent().unwrap(),
        &json!({
            "action": "export",
            "root": embed_library.to_string_lossy(),
            "output": embed_root.to_string_lossy(),
            "embed": true
        }),
    );
    assert_eq!(embedded["errors"], json!([]), "{embedded}");
    let embed_writes: Vec<&Value> = embedded["plans"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|plan| plan["writes"].as_array().unwrap())
        .filter(|write| write["kind"] == json!("embed"))
        .collect();
    assert_eq!(embed_writes.len(), 1, "{embedded}");
    assert_eq!(embed_writes[0]["action"], json!("write"));
    let rewritten = fs::read(&embed_movie).unwrap();
    assert_eq!(ebml_find(&rewritten, ATTACHED_FILE_ID).len(), 1);
}

#[test]
fn export_rejects_escaping_templates_and_empty_selections() {
    let scratch = ScratchDir::new("export-traversal");
    let library = scratch.library();
    build_export_library(library);
    let movie = library.join("movies").join("alpha movie (2020)");
    let source = movie
        .join("alpha movie (2020).mkv")
        .to_string_lossy()
        .to_string();

    // A folder template that walks out of the export root is refused.
    let escape_root = scratch.join("export-escape");
    let escaped = cli_ok(
        library,
        &json!({
            "action": "export",
            "root": library.to_string_lossy(),
            "output": escape_root.to_string_lossy(),
            "source": source,
            "movie_folder_template": "../../escape"
        }),
    );
    assert!(
        escaped["errors"]
            .as_array()
            .unwrap()
            .iter()
            .any(|error| error.as_str().unwrap_or("").contains("library path")),
        "{escaped}"
    );
    assert!(!scratch.join("escape").join("movie.nfo").exists());

    // An absolute template path is refused.
    let absolute_root = scratch.join("export-absolute");
    let absolute = cli_ok(
        library,
        &json!({
            "action": "export",
            "root": library.to_string_lossy(),
            "output": absolute_root.to_string_lossy(),
            "source": source,
            "movie_nfo_template": "/absolute.nfo"
        }),
    );
    assert!(
        absolute["errors"]
            .as_array()
            .unwrap()
            .iter()
            .any(|error| error.as_str().unwrap_or("").contains("is absolute")),
        "{absolute}"
    );

    // A source that holds no selected media fails loudly.
    let missing = cli_err(
        library,
        &json!({
            "action": "export",
            "root": library.to_string_lossy(),
            "source": library.join("notes.txt").to_string_lossy()
        }),
    );
    assert!(missing.contains("holds no media"), "{missing}");

    // A library folder holding no selected media exports an empty plan.
    let empty_library = scratch.join("empty-library");
    fs::create_dir_all(&empty_library).unwrap();
    let empty_root = scratch.join("export-empty");
    let empty = cli_ok(
        library,
        &json!({
            "action": "export",
            "root": empty_library.to_string_lossy(),
            "output": empty_root.to_string_lossy(),
            "kinds": ["disc"]
        }),
    );
    assert_eq!(empty["plans"], json!([]), "{empty}");
    assert_eq!(empty["written"], json!(0));

    // A missing root is refused.
    let no_root = cli_err(library, &json!({"action": "export", "target": "kodi"}));
    assert!(no_root.contains("field is required"), "{no_root}");
}

#[test]
fn field_validation_rejects_bad_requests() {
    let scratch = ScratchDir::new("validation");
    let library = scratch.library();
    build_export_library(library);
    let root = library.to_string_lossy().to_string();

    let cases: Vec<(Value, &str)> = vec![
        (
            json!({"action": "bogus", "root": root}),
            "Unknown library export action",
        ),
        (
            json!({"action": "scan", "root": root, "bogus": 1}),
            "Unknown library export field",
        ),
        (json!({"action": "scan", "root": 7}), "must be text"),
        (
            json!({"action": "export", "root": root, "target": "vortex"}),
            "must be one of",
        ),
        (
            json!({"action": "export", "root": root, "collision": "merge"}),
            "must be one of",
        ),
        (
            json!({"action": "export", "root": root, "dry_run": "yes"}),
            "must be a boolean",
        ),
        (
            json!({"action": "export", "root": root, "workers": "four"}),
            "must be a whole number",
        ),
        (
            json!({"action": "export", "root": root, "rating": "eight"}),
            "must be a number",
        ),
        (
            json!({"action": "scan", "root": root, "kinds": ["film"]}),
            "must be listed from",
        ),
        (
            json!({"action": "scan", "root": root, "kinds": 5}),
            "must be listed from",
        ),
        (json!({"action": "extract_art"}), "needs a source or a root"),
        (json!({"action": "embed_art"}), "field is required"),
    ];
    for (request, needle) in cases {
        let message = cli_err(library, &request);
        assert!(
            message.contains(needle),
            "expected {needle:?} for {request}, got: {message}"
        );
    }

    // A non-object request is refused.
    let not_an_object = cli_err(library, &json!(["scan"]));
    assert!(
        not_an_object.contains("must be an object"),
        "{not_an_object}"
    );

    // The kinds field also accepts one comma-separated string.
    let string_kinds = cli_ok(
        library,
        &json!({"action": "scan", "root": root, "kinds": "movie"}),
    );
    assert_eq!(string_kinds["count"], json!(1));
}

#[test]
fn served_rpc_exposes_a_closed_schema_and_runs_operations() {
    let scratch = ScratchDir::new("serve");
    let library = scratch.library();
    build_export_library(library);
    let root = library.to_string_lossy().to_string();
    let harness = ServeHarness::start(scratch.path());

    // The published schema is closed and carries the fixed enums.
    let tools = harness.list_tools();
    let tool = tools
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == json!("library_export"))
        .expect("library_export is served");
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    let properties = &schema["properties"];
    assert_eq!(properties["action"]["enum"], json!(ACTIONS), "{properties}");
    assert_eq!(properties["target"]["enum"], json!(TARGETS));
    assert_eq!(properties["collision"]["enum"], json!(COLLISIONS));
    assert_eq!(properties["kinds"]["items"]["enum"], json!(KINDS));

    // The wrapped input envelope runs a scan.
    let scan = harness.call_tool(
        "library_export",
        json!({"input": {"action": "scan", "root": root}}),
    );
    assert_eq!(scan["isError"], json!(false), "{scan}");
    let result = &scan["structuredContent"];
    assert_eq!(result["operation"], json!("library_export"));
    assert_eq!(result["action"], json!("scan"));
    assert_eq!(result["count"], json!(3));

    // The direct argument spelling is schema-checked and also runs.
    let direct = harness.call_tool("library_export", json!({"action": "scan", "root": root}));
    assert_eq!(direct["isError"], json!(false), "{direct}");

    let missing = harness.call_tool(
        "library_export",
        json!({"action":"read","source":library.join("missing.nfo")}),
    );
    assert_eq!(missing["isError"], true, "{missing}");
    let after = harness.call_tool("library_export",json!({"input":json!({"action":"export","root":root,"output":scratch.join("published")}).to_string()}));
    assert_eq!(after["isError"], false, "{after}");
    assert!(scratch
        .join("published/Alpha Movie (2020)/movie.nfo")
        .is_file());
    let collision = harness.call_tool(
        "library_export",
        json!({"action":"export","root":root,"output":scratch.join("published"),"collision":"fail"}),
    );
    assert_eq!(collision["isError"], true, "{collision}");
    assert_eq!(collision["structuredContent"]["written"], 0);
    assert_eq!(collision["structuredContent"]["success"], false);
    let unrelated = harness.call_tool("settings_get", json!({"key":"library_export"}));
    assert_eq!(unrelated["isError"], false, "{unrelated}");
    // Schema and operation errors are confined to the request.
    let bad_target = harness.call_tool(
        "library_export",
        json!({"input": {"action": "export", "root": root, "target": "vortex"}}),
    );
    assert_eq!(bad_target["isError"], json!(true), "{bad_target}");
    assert!(
        rpc_error_text(&bad_target).contains("must be one of"),
        "{bad_target}"
    );

    // An unknown action is refused by the engine too.
    let bad_action = harness.call_tool(
        "library_export",
        json!({"input": {"action": "bogus", "root": root}}),
    );
    assert_eq!(bad_action["isError"], json!(true), "{bad_action}");
    assert!(
        rpc_error_text(&bad_action).contains("Unknown library export action"),
        "{bad_action}"
    );
}

#[test]
fn operations_widget_declares_the_library_export_controls() {
    let widget = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("design")
        .join("widgets")
        .join("widget.disc-library.operations.dzv3");
    let document: Value =
        serde_json::from_str(&read_text(&widget)).expect("the operations widget is JSON");
    let entry = &document["controls"]["library_export"];
    assert_eq!(entry["label"], json!("Library export"));
    assert_eq!(entry["actions"], json!(ACTIONS), "{entry}");

    let fields: Vec<&str> = entry["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|field| field.as_str().unwrap())
        .collect();
    let required = [
        "root:path",
        "source:path",
        "art:path",
        "output:path",
        "target:choice:kodi|jellyfin|plex",
        "kinds:choice:movie|episode|disc",
        "collision:choice:rename|skip|overwrite|fail",
        "dry_run:bool",
        "embed:bool",
        "xml_indent:bool",
        "movie_folder_template:text",
        "show_folder_template:text",
        "season_folder_template:text",
        "movie_nfo_template:text",
        "show_nfo_template:text",
        "episode_nfo_template:text",
        "poster_name:text",
        "fanart_name:text",
        "banner_name:text",
    ];
    for field in required {
        assert!(
            fields.contains(&field),
            "the widget is missing {field:?}: {fields:?}"
        );
    }
}
#[test]
fn encoded_tracks_and_metadata_survive_embedding_and_folder_extraction() {
    use disc_library::{
        audio_codecs::{alac, flac, PcmTrack},
        media_pipeline::{mkv, mp4, types::MediaTags},
    };
    let scratch = ScratchDir::new("tracks");
    let library = scratch.library();
    let samples: Vec<_> = (0..4800).map(|i| ((i % 153) as f32 - 76.) / 128.).collect();
    let pcm = PcmTrack::new(48000, 1, samples);
    let audio = library.join("Track.flac");
    let original = flac::encode_flac(&pcm).unwrap();
    let decoded = flac::decode_flac(&original).unwrap();
    fs::write(&audio, original).unwrap();

    let mp4_path = library.join("Sound.m4a");
    let tags = MediaTags {
        title: "Preserved title".into(),
        ..Default::default()
    };
    let (cookie, packets) = alac::encode_alac_packets(&pcm).unwrap();
    let mut writer = mp4::Mp4Writer::create(&mp4_path, 0, 0, 1, &tags, &[]).unwrap();
    let track = writer.add_audio(mp4::AudioTrackSpec::alac(
        "Sound",
        *b"und",
        48000,
        1,
        cookie.clone(),
    ));
    for (packet, frames) in &packets {
        writer
            .write_audio_sample_with_duration(track, packet, *frames)
            .unwrap();
    }
    writer.finish().unwrap();

    let mkv_path = library.join("Film.mkv");
    let spec = mkv::MkvTrackSpec {
        track_number: 1,
        codec_id: "A_PCM/INT/LIT".into(),
        codec_private: vec![],
        language: *b"und",
        name: "Audio".into(),
        default_track: true,
        kind: mkv::MkvTrackKind::Audio {
            sample_rate: 48000,
            channels: 1,
        },
    };
    let mut writer = mkv::MkvWriter::create(&mkv_path, "Film", &[spec]).unwrap();
    let block: Vec<_> = pcm
        .samples
        .iter()
        .flat_map(|s| ((*s * 32767.) as i16).to_le_bytes())
        .collect();
    writer.write_block(1, 0, true, &block).unwrap();
    writer.finish(Some(100)).unwrap();

    let art = scratch.join("input.png");
    let png = png_fixture(42, 31);
    fs::write(&art, &png).unwrap();
    for file in [&mp4_path, &audio, &mkv_path] {
        let result = cli_ok(
            library,
            &json!({"action":"embed_art","source":file,"art":art}),
        );
        assert_eq!(result["width"], 42);
    }
    let destination = scratch.join("extract").join("covers");
    let extracted = cli_ok(
        library,
        &json!({"action":"extract_art","root":library,"output":destination}),
    );
    assert_eq!(extracted["written"], 3, "{extracted}");
    for stem in ["Film", "Sound", "Track"] {
        assert_eq!(
            fs::read(destination.join(format!("{stem}-poster.png"))).unwrap(),
            png
        );
    }
    assert_eq!(
        flac::decode_flac(&fs::read(&audio).unwrap()).unwrap(),
        decoded
    );
    assert_eq!(
        mkv::read_mkv_media(&mkv_path).unwrap().blocks[0].data,
        block
    );
    assert_eq!(
        mp4::read_mp4_title(&mp4_path).unwrap().as_deref(),
        Some("Preserved title")
    );
    let tracks = mp4::read_tracks(&mp4_path).unwrap();
    let track = tracks.iter().find(|t| t.is_audio()).unwrap();
    let mut f = fs::File::open(&mp4_path).unwrap();
    let restored: Vec<_> = (0..track.sizes.len())
        .map(|i| mp4::read_sample(&mut f, track, i).unwrap())
        .collect();
    let (expected, durations): (Vec<_>, Vec<_>) = packets.into_iter().unzip();
    assert_eq!(track.sample_durations, durations);
    assert_eq!(
        alac::decode_alac_packets(&track.alac_cookie, &restored)
            .unwrap()
            .samples,
        alac::decode_alac_packets(&cookie, &expected)
            .unwrap()
            .samples
    );
    let bytes = fs::read(mp4_path).unwrap();
    let start = bytes.windows(4).position(|w| w == b"covr").unwrap();
    assert_eq!(&bytes[start + 12..start + 20], &[0, 0, 0, 14, 0, 0, 0, 0]);
}

#[test]
fn library_settings_references_unicode_and_shared_show_metadata() {
    let scratch = ScratchDir::new("preferences");
    let library = scratch.library();
    let art = png_fixture(8, 6);
    let movie = library.join("Caf\u{e9}.2021.1080p.mkv");
    fs::write(
        &movie,
        mkv_fixture(Some(("cover.png", "image/png", &art)), 50, 60),
    )
    .unwrap();
    for episode in ["S01E01", "S01E02"] {
        fs::write(library.join(format!("Show.{episode}.mkv")), minimal_mkv()).unwrap();
    }
    let settings=bin_cmd(scratch.path()).args(["--settings-set",r#"library_export={"dry_run":true,"xml_indent":false,"poster_name":"{title}-art","target":"jellyfin"}"#]).output().unwrap();
    assert!(
        settings.status.success(),
        "{}",
        String::from_utf8_lossy(&settings.stderr)
    );
    let invalid = bin_cmd(scratch.path())
        .args(["--settings-set", r#"library_export={"root":"elsewhere"}"#])
        .output()
        .unwrap();
    assert!(!invalid.status.success());
    let output = scratch.join("out");
    let scan = cli_ok(scratch.path(), &json!({"source":movie}));
    assert_eq!(scan["items"][0]["title"], "Caf\u{e9}");
    assert_eq!(scan["items"][0]["kind"], "movie");
    let mut request = json!({"action":"export","root":library,"output":output,"workers":2});
    let dry = cli_ok(scratch.path(), &request);
    assert_eq!(dry["target"], "jellyfin");
    assert_eq!(dry["written"], 0);
    assert_eq!(dry["planned"], 5, "{dry}");
    assert!(!output.exists());
    let folder = output.join("Caf\u{e9} (2021)");
    fs::create_dir_all(&folder).unwrap();
    fs::write(folder.join("Caf\u{e9}-art.png"), b"keep").unwrap();
    request["dry_run"] = json!(false);
    request["target"] = json!("kodi");
    let report = cli_ok(scratch.path(), &request);
    assert_eq!(report["errors"], json!([]), "{report}");
    assert_eq!(report["written"], 5);
    let doc = read_text(&folder.join("movie.nfo"));
    assert!(doc.contains("Caf\u{e9}-art (1).png"), "{doc}");
    assert_eq!(fs::read(folder.join("Caf\u{e9}-art (1).png")).unwrap(), art);
    assert_eq!(fs::read(folder.join("Caf\u{e9}-art.png")).unwrap(), b"keep");
    assert!(!output.join("Show/tvshow (1).nfo").exists());
    for episode in ["S01E01", "S01E02"] {
        assert!(output
            .join(format!("Show/Season 01/Show - {episode}.nfo"))
            .is_file());
    }
}

#[test]
fn malformed_metadata_and_failed_publication_leave_sources_intact() {
    let scratch = ScratchDir::new("integrity");
    let library = scratch.library();
    let art = scratch.join("art.png");
    fs::write(&art, png_fixture(16, 16)).unwrap();
    for (name, data) in [
        ("broken.mp4", iso_box(b"moov", b"\0\0\0\x40udta")),
        ("broken.mkv", vec![0x18, 0x53, 0x80, 0x67, 0xfe, 0xff]),
        ("broken.flac", b"fLaC\x80\0\0\x22".to_vec()),
    ] {
        let source = library.join(name);
        fs::write(&source, &data).unwrap();
        cli_err(
            library,
            &json!({"action":"embed_art","source":source,"art":art}),
        );
        assert_eq!(fs::read(&source).unwrap(), data);
    }
    let ok = library.join("good.mkv");
    fs::write(&ok, minimal_mkv()).unwrap();
    let scan = cli_ok(library, &json!({"root":library}));
    assert_eq!(scan["count"], 1, "{scan}");
    assert_eq!(scan["errors"].as_array().unwrap().len(), 2, "{scan}");
    assert_eq!(scan["success"], false);
    let output = scratch.join("export");
    let sentinel = output.join("good/movie.nfo.tmp");
    fs::create_dir_all(sentinel.parent().unwrap()).unwrap();
    fs::write(&sentinel, b"user data").unwrap();
    let mut request = json!({"action":"export","root":library,"source":ok,"output":output});
    assert_eq!(cli_ok(library, &request)["written"], 1);
    assert_eq!(fs::read(&sentinel).unwrap(), b"user data");
    request["movie_nfo_template"] = json!("../outside.nfo");
    assert_eq!(cli_ok(library, &request)["success"], false);
    assert!(!output.join("outside.nfo").exists());
}

#[test]
fn deterministic_collisions_and_many_existing_files() {
    let scratch = ScratchDir::new("same-names");
    let root = scratch.library();
    for (folder, width) in [("left", 3), ("right", 7)] {
        fs::create_dir_all(root.join(folder)).unwrap();
        fs::write(
            root.join(folder).join("Title.mp4"),
            mp4_fixture(Some(("image/png", &png_fixture(width, 3)))),
        )
        .unwrap();
    }
    let out = scratch.join("covers");
    fs::create_dir_all(&out).unwrap();
    fs::write(out.join("Title-poster.png"), b"unrelated").unwrap();
    for n in 1..=1000 {
        fs::write(out.join(format!("Title-poster ({n}).png")), b"").unwrap();
    }
    let result = cli_ok(
        root,
        &json!({"action":"extract_art","root":root,"output":out,"workers":2}),
    );
    assert_eq!(result["written"], 2, "{result}");
    assert_eq!(
        fs::read(out.join("Title-poster (1001).png")).unwrap(),
        png_fixture(3, 3)
    );
    assert_eq!(
        fs::read(out.join("Title-poster (1002).png")).unwrap(),
        png_fixture(7, 3)
    );
    assert_eq!(
        fs::read(out.join("Title-poster.png")).unwrap(),
        b"unrelated"
    );
}

#[test]
fn non_cover_attachments_and_back_pictures_survive() {
    let scratch = ScratchDir::new("attachments");
    let root = scratch.library();
    let art = root.join("replacement.png");
    let image = png_fixture(12, 8);
    fs::write(&art, &image).unwrap();
    let mkv = root.join("Movie.mkv");
    let font = b"font data to preserve";
    fs::write(
        &mkv,
        mkv_fixture(Some(("captions.ttf", "font/ttf", font)), 50, 60),
    )
    .unwrap();
    let flac = root.join("Audio.flac");
    let back = png_fixture(8, 12);
    let mut original = flac_fixture(Some(("image/png", &back)), &[1, 2, 3]);
    original[46..50].copy_from_slice(&4u32.to_be_bytes());
    fs::write(&flac, &original).unwrap();
    for path in [&mkv, &flac] {
        cli_ok(root, &json!({"action":"embed_art","source":path,"art":art}));
        let result = cli_ok(root, &json!({"action":"extract_art","source":path}));
        assert_eq!(
            fs::read(result["files"][0]["written"].as_str().unwrap()).unwrap(),
            image
        );
    }
    let bytes = fs::read(&mkv).unwrap();
    assert!(bytes.windows(font.len()).any(|w| w == font));
    assert_eq!(ebml_find(&bytes, ATTACHED_FILE_ID).len(), 2);
    let bytes = fs::read(&flac).unwrap();
    assert!(bytes.windows(back.len()).any(|w| w == back));
    assert_eq!(flac_picture_count(&bytes), 2);
}

#[test]
fn export_embeds_the_poster_without_changing_decoded_video() {
    use disc_library::media_pipeline::{mkv, mpeg2};
    let scratch = ScratchDir::new("video");
    let root = scratch.library();
    let media = root.join("Concert (2025).mkv");
    let track = mkv::MkvTrackSpec {
        track_number: 1,
        codec_id: "V_MPEG2".into(),
        codec_private: vec![],
        language: *b"und",
        name: "Video".into(),
        default_track: true,
        kind: mkv::MkvTrackKind::Video {
            width: 64,
            height: 48,
            default_duration_ns: 33_366_667,
            colour: Default::default(),
            bits_per_channel: 8,
        },
    };
    let mut mux = mkv::MkvWriter::create(&media, "Concert", &[track]).unwrap();
    let mut frames = Vec::new();
    for (ms, luma_level) in [(0, 55), (33, 160), (67, 90)] {
        let packet = mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
            width: 64,
            height: 48,
            frame_count: 1,
            aspect: mpeg2::VideoAspect::Ratio4x3,
            telecined: false,
            letterboxed: false,
            luma_level,
        });
        mux.write_block(1, ms, true, &packet).unwrap();
        frames.push(packet);
    }
    mux.finish(Some(100)).unwrap();
    let poster = png_fixture(30, 44);
    fs::write(root.join("poster.png"), &poster).unwrap();
    let output = scratch.join("metadata");
    let report = cli_ok(
        root,
        &json!({"action":"export","root":root,
        "output":output,"embed":true,"poster_name":"{title}-poster"}),
    );
    assert_eq!(report["written"], 3, "{report}");
    let nfo = read_text(&output.join("Concert (2025)/movie.nfo"));
    assert!(nfo.contains("Concert-poster.png"));
    assert_eq!(
        fs::read(output.join("Concert (2025)/Concert-poster.png")).unwrap(),
        poster
    );
    let restored = mkv::read_mkv_media(&media).unwrap();
    assert_eq!(restored.blocks.len(), frames.len());
    for (block, expected) in restored.blocks.iter().zip(frames) {
        assert_eq!(block.data, expected);
        let decoded = mpeg2::decode_mpeg2(&block.data).unwrap();
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].y, mpeg2::decode_mpeg2(&expected).unwrap()[0].y);
    }
    assert_eq!(
        disc_library::library_export::mkv_cover(&fs::read(media).unwrap())
            .unwrap()
            .unwrap()
            .bytes,
        poster
    );
}

#[test]
fn failed_embedding_releases_names_before_the_next_item() {
    let scratch = ScratchDir::new("reservation");
    let root = scratch.library();
    let output = scratch.join("output");
    let bad = root.join("Bad.mkv");
    let good = root.join("Good.mkv");
    fs::write(&bad, b"invalid").unwrap();
    fs::write(&good, minimal_mkv()).unwrap();
    let image = png_fixture(7, 8);
    fs::write(root.join("poster.png"), &image).unwrap();
    let mut request = json!({"action":"export","root":root,"output":output,
        "title":"Shared","collision":"fail","embed":true,"dry_run":true,"workers":2});
    let preview = cli_ok(root, &request);
    assert_eq!(preview["errors"].as_array().unwrap().len(), 1, "{preview}");
    assert_eq!(preview["plans"][0]["writes"], json!([]));
    assert_eq!(preview["planned"], 3);
    assert!(!output.exists());
    assert_eq!(fs::read(&good).unwrap(), minimal_mkv());
    request["dry_run"] = json!(false);
    let actual = cli_ok(root, &request);
    assert_eq!(actual["success"], false);
    assert_eq!(actual["errors"], preview["errors"]);
    assert_eq!(actual["written"], preview["planned"]);
    assert_eq!(actual["plans"][0]["writes"], json!([]));
    assert_eq!(fs::read(&bad).unwrap(), b"invalid");
    assert!(output.join("Shared/movie.nfo").is_file());
    assert_eq!(fs::read(output.join("Shared/poster.png")).unwrap(), image);
    assert_eq!(
        disc_library::library_export::mkv_cover(&fs::read(good).unwrap())
            .unwrap()
            .unwrap()
            .bytes,
        image
    );
}

#[test]
fn paired_client_reads_full_metadata_and_served_art_respects_settings() {
    use disc_library::audio_codecs::{flac, PcmTrack};
    let scratch = ScratchDir::new("paired-client");
    let root = scratch.library();
    let harness = ServeHarness::start(scratch.path());
    let pair = scratch.join("local.peer");
    fs::write(
        &pair,
        format!("127.0.0.1:{}\n{}", harness.port, harness.key.trim()),
    )
    .unwrap();
    let file = root.join("Live.flac");
    let audio = flac::encode_flac(&PcmTrack::new(48000, 1, vec![0.125; 2048])).unwrap();
    fs::write(&file, &audio).unwrap();
    let jpg = jpeg_fixture(64, 32);
    let picture = scratch.join("cover.jpg");
    fs::write(&picture, &jpg).unwrap();
    let embed = harness.call_tool(
        "library_export",
        json!({"action":"embed_art","source":file,"art":picture}),
    );
    assert_eq!(embed["isError"], false, "{embed}");
    assert_eq!(
        flac::decode_flac(&fs::read(&file).unwrap()).unwrap(),
        flac::decode_flac(&audio).unwrap()
    );
    let saved = harness.call_tool(
        "settings_set",
        json!({"key":"library_export","value":json!({"collision":"fail","workers":2}).to_string()}),
    );
    assert_eq!(saved["isError"], false, "{saved}");
    let request = json!({"action":"extract_art","source":file});
    let extract = harness.call_tool("library_export", request.clone());
    assert_eq!(extract["isError"], false, "{extract}");
    assert_eq!(fs::read(root.join("Live-poster.jpg")).unwrap(), jpg);
    let rejected = harness.call_tool(
        "settings_set",
        json!({"key":"library_export","value":json!({"output":root}).to_string()}),
    );
    assert_eq!(rejected["isError"], true);
    let conflict = harness.call_tool("library_export", request);
    assert_eq!(conflict["isError"], true, "{conflict}");
    assert_eq!(conflict["structuredContent"]["written"], 0);
    // The request and the text + structured result both exceed the previous
    // HTTP transfer limits. The served client must return the entire plot.
    let plot = "Concert ".repeat(800_000);
    fs::write(root.join("Live.mkv"), minimal_mkv()).unwrap();
    let output = scratch.join("catalog");
    let report = harness.call_tool(
        "library_export",
        json!({"action":"export","root":root,
        "output":output,"plot":plot}),
    );
    assert_eq!(report["isError"], false, "{report}");
    let read = json!({"action":"read","source":output.join("Live/movie.nfo")});
    let response = bin_cmd(scratch.path())
        .arg("--studio")
        .arg(&pair)
        .args(["library_export", &read.to_string()])
        .output()
        .unwrap();
    assert!(
        response.status.success(),
        "{}",
        String::from_utf8_lossy(&response.stderr)
    );
    let result = parse_stdout(&response);
    assert_eq!(result["count"], 1);
    let restored = doc_find(&result["documents"][0]["document"], "plot").unwrap()["text"]
        .as_str()
        .unwrap();
    assert_eq!(restored.len(), plot.len());
    assert!(restored == plot);
}

#[test]
fn served_folder_read_keeps_valid_documents_and_accepts_wide_text() {
    let scratch = ScratchDir::new("documents");
    let root = scratch.library();
    let xml = r#"<Movie><title>Concert</title><originalTitle>Été</originalTitle><ratings><rating><value>1</value></rating><rating default="true"><value>8.12345678901</value></rating></ratings></Movie>"#;
    let mut wide = vec![0xff, 0xfe];
    wide.extend(xml.encode_utf16().flat_map(u16::to_le_bytes));
    fs::write(root.join("Concert.nfo"), wide).unwrap();
    fs::write(root.join("Broken.nfo"), b"<movie>").unwrap();
    fs::write(root.join("Concert.mkv"), minimal_mkv()).unwrap();
    let harness = ServeHarness::start(scratch.path());
    let partial = harness.call_tool(
        "library_export",
        json!({"action":"read","root":root,"workers":2}),
    );
    assert_eq!(partial["isError"], true, "{partial}");
    let result = &partial["structuredContent"];
    assert_eq!(result["count"], 1, "{partial}");
    assert_eq!(
        doc_text(&result["documents"][0]["document"], "originalTitle"),
        "Été"
    );
    assert!(result["errors"][0].as_str().unwrap().contains("Broken.nfo"));
    let output = scratch.join("sidecars");
    let published = harness.call_tool(
        "library_export",
        json!({"action":"export","root":root,"output":output}),
    );
    assert_eq!(published["isError"], false, "{published}");
    let nfo = read_text(&output.join("Concert/movie.nfo"));
    assert!(nfo.contains("<originaltitle>Été</originaltitle>"), "{nfo}");
    assert!(nfo.contains("<rating>8.12345678901</rating>"), "{nfo}");
    assert_eq!(
        harness.call_tool("settings_get", json!({"key":"library_export"}))["isError"],
        false
    );
}

#[test]
fn mp4_offset_promotion_includes_table_growth_and_keeps_other_pictures() {
    use disc_library::library_export::{mp4_cover, mp4_embed};
    let mut input = mp4_fixture(Some(("image/png", &png_fixture(2, 2))));
    let second = mp4_data_box("image/jpeg", &jpeg_fixture(8, 8));
    for name in [b"moov", b"udta", b"meta", b"ilst", b"covr"] {
        let at = input.windows(4).position(|w| w == name).unwrap() - 4;
        let end = at + 4;
        let size = u32::from_be_bytes(input[at..end].try_into().unwrap());
        input[at..end].copy_from_slice(&(size + second.len() as u32).to_be_bytes());
        if name == b"covr" {
            let insert = at + size as usize;
            input.splice(insert..insert, second.iter().copied());
        }
    }
    let offset = input.windows(4).position(|w| w == b"stco").unwrap() + 12;
    let old = u32::MAX - 10;
    input[offset..offset + 4].copy_from_slice(&old.to_be_bytes());
    let png = png_fixture(36, 29);
    let cover = mp4_cover(&mp4_fixture(Some(("image/png", &png))))
        .unwrap()
        .unwrap();
    let changed = mp4_embed(&input, &cover).unwrap();
    let offset = changed.windows(4).position(|w| w == b"co64").unwrap() + 12;
    let new = u64::from_be_bytes(changed[offset..offset + 8].try_into().unwrap());
    assert_eq!(new, u64::from(old) + (changed.len() - input.len()) as u64);
    assert!(changed.windows(second.len()).any(|w| w == second));
    assert_eq!(mp4_cover(&changed).unwrap().unwrap().bytes, png);
}

#[test]
fn corrupt_pictures_and_truncated_indexes_do_not_replace_media() {
    let scratch = ScratchDir::new("invalid-metadata");
    let root = scratch.library();
    let art = root.join("picture.png");
    let file = root.join("Movie.mkv");
    let mut png = png_fixture(5, 5);
    png[20] ^= 1;
    fs::write(&art, &png).unwrap();
    fs::write(&file, minimal_mkv()).unwrap();
    let request = json!({"action":"embed_art","source":file,"art":art});
    assert!(cli_err(root, &request).contains("checksum"));
    assert_eq!(fs::read(&file).unwrap(), minimal_mkv());
    fs::write(&art, png_fixture(5, 5)).unwrap();
    for kind in [SEEK_HEAD_ID, CUES_ID] {
        let mut body = Vec::new();
        ebml_master(&mut body, kind, &[0x00]);
        let mut broken = ebml_header();
        ebml_master(&mut broken, SEGMENT_ID, &body);
        fs::write(&file, &broken).unwrap();
        cli_err(root, &request);
        assert_eq!(fs::read(&file).unwrap(), broken);
    }
    let mut attachments = Vec::new();
    ebml_master(&mut attachments, 0xbf, &crc32(&[]).to_le_bytes());
    let mut body = Vec::new();
    ebml_master(&mut body, ATTACHMENTS_ID, &attachments);
    let mut valid = ebml_header();
    ebml_master(&mut valid, SEGMENT_ID, &body);
    fs::write(&file, valid).unwrap();
    cli_ok(root, &request);
    let changed = fs::read(file).unwrap();
    let (start, end) = ebml_find(&changed, ATTACHMENTS_ID)[0];
    assert_eq!(
        &changed[start + 2..start + 6],
        &crc32(&changed[start + 6..end]).to_le_bytes()
    );
}
