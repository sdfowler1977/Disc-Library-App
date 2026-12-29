//! End-to-end verification of `library_search`: the indexed library search
//! driven through the shipped binary - `--library-search` on the command
//! line (both the JSON-object and the action-then-body spellings) and the
//! served MCP `tools/call` envelope - against real in-house encoded H.264 +
//! AAC + timed-text subtitle MP4 files carrying full ISO BMFF metadata atoms,
//! MKV containers carrying real Info, Tracks and Tags elements, and a
//! duplicate copy. The tests cover compound filters over title, people
//! (including unbounded counts and long names), year, genre, collection,
//! audio and subtitle languages, resolution, codec, duration and duplicates;
//! multi-field sorting; bounded multicore workers (default and explicit);
//! saved searches; incremental index updates; scoped failure isolation; and
//! strict field and action refusals on both surfaces.

use disc_library::media_pipeline::aac::AacEncoder;
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{H264EncoderConfig, RateControlMode, RealH264Encoder};
use disc_library::media_pipeline::mp4::{
    encode_ilst_freeform, encode_ilst_text, inspect_tracks_streaming, read_mp4_metadata,
    AudioTrackSpec, Mp4Writer, SubtitleTrackSpec,
};
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};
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

/// The shipped closed-schema action list, mirrored here so the wire schema
/// and the widget declaration are checked against the same fixed list.
const ACTIONS: [&str; 6] = [
    "search",
    "save",
    "list_saved",
    "delete_saved",
    "index",
    "reindex",
];

/// The indexed fields the report must name, in the module's own order.
const INDEXED_FIELDS: [&str; 11] = [
    "title",
    "people",
    "year",
    "genre",
    "collection",
    "audio_languages",
    "subtitle_languages",
    "resolution",
    "codecs",
    "duration_seconds",
    "path",
];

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
                "library-search-harness-{tag}-{}-{seq}-{nanos}",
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

    /// The catalog directory every request names explicitly, so the test
    /// never depends on the configured default.
    fn catalog(&self) -> PathBuf {
        self.root.join("catalog")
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
        .args(["--library-search", &request.to_string()])
        .output()
        .expect("run disc-library --library-search");
    assert!(
        output.status.success(),
        "expected success for {request}, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    parse_stdout(&output)
}

fn cli_shorthand_ok(data_dir: &Path, action: &str, request: &Value) -> Value {
    let output = bin_cmd(data_dir)
        .args(["--library-search", action, &request.to_string()])
        .output()
        .expect("run disc-library --library-search with an action body");
    assert!(
        output.status.success(),
        "expected success for {action} {request}, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    parse_stdout(&output)
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let output = bin_cmd(data_dir)
        .args(["--library-search", &request.to_string()])
        .output()
        .expect("run disc-library --library-search");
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
// Matroska fixture builders (EBML)
// ---------------------------------------------------------------------------

const EBML_ID: u64 = 0x1A45_DFA3;
const SEGMENT_ID: u64 = 0x1853_8067;
const DOC_TYPE_ID: u64 = 0x4484;
const INFO_ID: u64 = 0x1549_A966;
const TIMECODE_SCALE_ID: u64 = 0x2AD7_B1;
const DURATION_ID: u64 = 0x4489;
const MKV_TITLE_ID: u64 = 0x7BA9;
const TRACKS_ID: u64 = 0x1654_AE6B;
const TRACK_ENTRY_ID: u64 = 0xAE;
const TRACK_NUMBER_ID: u64 = 0xD7;
const TRACK_TYPE_ID: u64 = 0x83;
const CODEC_ID: u64 = 0x86;
const LANGUAGE_ID: u64 = 0x22B5_9C;
const VIDEO_TRACK_ID: u64 = 0xE0;
const PIXEL_WIDTH_ID: u64 = 0xB0;
const PIXEL_HEIGHT_ID: u64 = 0xBA;
const AUDIO_TRACK_ID: u64 = 0xE1;
const SAMPLE_RATE_ID: u64 = 0xB5;
const CHANNELS_ID: u64 = 0x9F;
const TAGS_ID: u64 = 0x1254_C367;
const TAG_ID: u64 = 0x7373;
const SIMPLE_TAG_ID: u64 = 0x67C8;
const TAG_NAME_ID: u64 = 0x45A3;
const TAG_STRING_ID: u64 = 0x4487;

fn ebml_write_id(out: &mut Vec<u8>, id: u64) {
    // Minimal big-endian encoding: the reader derives the ID length from the
    // leading zeros of the first byte, so a 3-byte ID (0x22B59C, 0x2AD7B1)
    // must not carry a leading 0x00 byte.
    let bytes = id.to_be_bytes();
    let first = bytes
        .iter()
        .position(|byte| *byte != 0)
        .unwrap_or(bytes.len() - 1);
    out.extend_from_slice(&bytes[first..]);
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

/// Writes one 8-byte big-endian double, the form the Duration element
/// (0x4489) and the SampleRate element (0xB5) carry.
fn ebml_float(out: &mut Vec<u8>, id: u64, value: f64) {
    ebml_master(out, id, &value.to_be_bytes());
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

/// One track of the search fixture: its number, its type (1 video, 2 audio,
/// 17 subtitle), its codec id, its language code and, for video, its picture
/// size.
struct SearchTrack {
    number: u64,
    kind: u64,
    codec: &'static str,
    language: Option<[u8; 3]>,
    width: u64,
    height: u64,
}

fn video_track(number: u64, codec: &'static str, width: u64, height: u64) -> SearchTrack {
    SearchTrack {
        number,
        kind: 1,
        codec,
        language: None,
        width,
        height,
    }
}

fn audio_track(number: u64, codec: &'static str, language: [u8; 3]) -> SearchTrack {
    SearchTrack {
        number,
        kind: 2,
        codec,
        language: Some(language),
        width: 0,
        height: 0,
    }
}

fn subtitle_track(number: u64, codec: &'static str, language: [u8; 3]) -> SearchTrack {
    SearchTrack {
        number,
        kind: 17,
        codec,
        language: Some(language),
        width: 0,
        height: 0,
    }
}

/// Builds one Matroska file the library probe reads end to end: an Info
/// master carrying a 1 ms timecode scale, a float Duration in milliseconds
/// and a Title string; one Tracks master entry per track (picture size for
/// the video track, language for audio and subtitle tracks); and a Tags
/// master whose SimpleTag entries the index folds into genre, collection
/// and people.
fn search_mkv(
    title: &str,
    duration_seconds: f64,
    tracks: &[SearchTrack],
    tags: &[(&str, &str)],
) -> Vec<u8> {
    let mut info = Vec::new();
    ebml_uint(&mut info, TIMECODE_SCALE_ID, 1_000_000);
    ebml_float(&mut info, DURATION_ID, duration_seconds * 1000.0);
    ebml_string(&mut info, MKV_TITLE_ID, title);

    let mut tracks_body = Vec::new();
    for track in tracks {
        let mut entry = Vec::new();
        ebml_uint(&mut entry, TRACK_NUMBER_ID, track.number);
        ebml_uint(&mut entry, TRACK_TYPE_ID, track.kind);
        ebml_string(&mut entry, CODEC_ID, track.codec);
        if let Some(language) = track.language {
            ebml_master(&mut entry, LANGUAGE_ID, &language);
        }
        if track.kind == 1 {
            let mut video = Vec::new();
            ebml_uint(&mut video, PIXEL_WIDTH_ID, track.width);
            ebml_uint(&mut video, PIXEL_HEIGHT_ID, track.height);
            ebml_master(&mut entry, VIDEO_TRACK_ID, &video);
        }
        if track.kind == 2 {
            let mut audio = Vec::new();
            ebml_float(&mut audio, SAMPLE_RATE_ID, 48_000.0);
            ebml_uint(&mut audio, CHANNELS_ID, 2);
            ebml_master(&mut entry, AUDIO_TRACK_ID, &audio);
        }
        ebml_master(&mut tracks_body, TRACK_ENTRY_ID, &entry);
    }

    let mut tags_body = Vec::new();
    for (name, value) in tags {
        let mut simple = Vec::new();
        ebml_string(&mut simple, TAG_NAME_ID, name);
        ebml_string(&mut simple, TAG_STRING_ID, value);
        // Tags > Tag(0x7373) > SimpleTag(0x67C8) > TagName/TagString: the
        // parser only extracts tags found at the SimpleTag level.
        let mut tag = Vec::new();
        ebml_master(&mut tag, SIMPLE_TAG_ID, &simple);
        ebml_master(&mut tags_body, TAG_ID, &tag);
    }

    let mut segment = Vec::new();
    ebml_master(&mut segment, INFO_ID, &info);
    ebml_master(&mut segment, TRACKS_ID, &tracks_body);
    if !tags.is_empty() {
        ebml_master(&mut segment, TAGS_ID, &tags_body);
    }

    let mut out = ebml_header();
    ebml_master(&mut out, SEGMENT_ID, &segment);
    out
}

/// Encodes a real playable H.264 + AAC (+ optional timed-text subtitle) MP4
/// using the product's own pure-Rust encoders and MP4 muxer, embedding full
/// ISO BMFF `udta/meta/ilst` metadata and track language codes in `mdhd`.
#[allow(clippy::too_many_arguments)]
fn encode_real_mp4(
    path: &Path,
    width: usize,
    height: usize,
    fps: u32,
    frames: usize,
    audio_lang: [u8; 3],
    sub_lang: Option<[u8; 3]>,
    ilst_body: Vec<u8>,
) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(width, height, fps, 600);
    cfg.rate_control = RateControlMode::Cqp { qp: 24 };
    cfg.keyframe_interval = 1;
    cfg.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(cfg);
    let frame_us = 1_000_000 / u64::from(fps);

    let mut writer =
        Mp4Writer::create(path, width as u32, height as u32, fps, &MediaTags::default(), &[])
            .expect("create real encoded MP4");
    writer.set_video_config(encoder.avcc_record());
    if !ilst_body.is_empty() {
        writer.set_custom_ilst_body(ilst_body);
    }
    let aac = AacEncoder::new(48_000, 2, 128);
    let audio_id = writer.add_audio(AudioTrackSpec::aac(
        "Main",
        audio_lang,
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));
    let sub_id = sub_lang.map(|lang| {
        writer.add_text_subtitle(SubtitleTrackSpec {
            name: "Subtitles".to_owned(),
            language_iso639_2: lang,
            width: width as u32,
            height: height as u32,
            palette_yuv: [0u8; 64],
            enabled: true,
        })
    });

    let chroma = vec![128u8; (width / 2) * (height / 2)];
    for idx in 0..frames {
        let luma = vec![(20 + (idx * 9) % 210) as u8; width * height];
        let mut batch = encoder.encode_picture(
            &topology,
            &luma,
            &chroma,
            &chroma,
            idx as u64 * frame_us,
            true,
        );
        batch.append(&mut encoder.flush_pictures(&topology));
        assert!(!batch.is_empty(), "frame {idx} must encode");
        for (coded, _) in &batch {
            writer
                .write_video_sample_at(&coded.avcc_sample, coded.keyframe, 0)
                .expect("write encoded H.264 sample");
        }
    }

    let total_samples = ((frames * 48_000) / fps as usize).div_ceil(1024) * 1024;
    let mut pcm = Vec::with_capacity(total_samples * 2);
    for n in 0..total_samples {
        let s = ((2.0 * std::f32::consts::PI * 440.0 * n as f32 / 48_000.0).sin() * 6000.0) as i16;
        pcm.push(s);
        pcm.push(s);
    }
    for coded in aac.encode_pcm(&pcm, 0) {
        writer
            .write_audio_sample(audio_id, &coded.data)
            .expect("write encoded AAC sample");
    }
    if let Some(track_id) = sub_id {
        writer
            .write_subtitle_sample(track_id, 100, 900, b"\x00\x05Hello")
            .expect("write timed-text subtitle sample");
    }
    writer.finish().expect("finish real encoded MP4");
}

/// Writes the four-file fixture library: two byte-identical Dune MKVs (a
/// duplicate pair), one Arrival MKV, and one real encoded H.264 + AAC +
/// timed-text subtitle Interstellar MP4 with full container metadata.
fn build_search_library(library: &Path) {
    let dune = search_mkv(
        "Dune",
        155.0,
        &[
            video_track(1, "V_MPEGH/ISO/HEVC", 3840, 2160),
            audio_track(2, "A_OPUS", *b"eng"),
            subtitle_track(3, "S_TEXT/UTF8", *b"spa"),
        ],
        &[
            ("GENRE", "Science Fiction"),
            ("PART_OF_SET", "Dune Collection"),
            ("DIRECTOR", "Denis Villeneuve"),
            ("ACTOR", "Timothée Chalamet; Zendaya"),
        ],
    );
    fs::write(library.join("dune (2021) [2160p hevc].mkv"), &dune).unwrap();
    fs::write(library.join("dune (2021) copy.mkv"), &dune).unwrap();

    let arrival = search_mkv(
        "Arrival",
        116.0,
        &[
            video_track(1, "V_MPEG4/ISO/AVC", 1920, 1080),
            audio_track(2, "A_AAC", *b"eng"),
        ],
        &[("GENRE", "Drama"), ("DIRECTOR", "Denis Villeneuve")],
    );
    fs::write(library.join("arrival (2016) [1080p x264].mkv"), &arrival).unwrap();

    let mut ilst = Vec::new();
    ilst.extend_from_slice(&encode_ilst_text(b"\xa9nam", "Interstellar"));
    ilst.extend_from_slice(&encode_ilst_text(b"\xa9gen", "Adventure"));
    ilst.extend_from_slice(&encode_ilst_text(b"\xa9grp", "Space Epics"));
    ilst.extend_from_slice(&encode_ilst_text(b"\xa9day", "2014"));
    ilst.extend_from_slice(&encode_ilst_text(
        b"\xa9ART",
        "Matthew McConaughey, Anne Hathaway",
    ));
    ilst.extend_from_slice(&encode_ilst_freeform(
        "com.apple.iTunes",
        "DIRECTOR",
        "Christopher Nolan",
    ));
    encode_real_mp4(
        &library.join("interstellar (2014).mp4"),
        320,
        240,
        10,
        20,
        *b"eng",
        Some(*b"fra"),
        ilst,
    );
}

fn titles_of(results: &Value) -> Vec<String> {
    results
        .as_array()
        .expect("the report carries a results array")
        .iter()
        .map(|row| row["title"].as_str().expect("every row carries a title").to_owned())
        .collect()
}

fn years_of(results: &Value) -> Vec<Value> {
    results
        .as_array()
        .expect("the report carries a results array")
        .iter()
        .map(|row| row["year"].clone())
        .collect()
}

// ---------------------------------------------------------------------------
// The command line over real media
// ---------------------------------------------------------------------------

#[test]
fn cli_search_indexes_real_media_and_answers_compound_questions() {
    let scratch = ScratchDir::new("compound");
    build_search_library(scratch.library());
    let root = scratch.library().to_path_buf();
    let directory = scratch.catalog();

    let first = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
        }),
    );
    assert_eq!(first["action"], "search");
    assert_eq!(first["root"], root.display().to_string());
    assert_eq!(first["catalog_dir"], directory.display().to_string());
    assert!(first["saved"].is_null());
    // The report echoes the query the search ran, default sort included.
    assert_eq!(
        first["query"],
        json!({"sort": [{"field": "title", "direction": "asc"}]})
    );
    assert_eq!(first["offset"], 0);
    assert!(first["limit"].is_null());
    assert_eq!(first["total_indexed"], 4);
    assert_eq!(first["indexed_files"], 4);
    assert_eq!(first["matched"], 4);
    assert_eq!(first["returned"], 4);
    assert_eq!(
        first["sort"],
        json!([{"field": "title", "direction": "asc"}])
    );
    assert_eq!(first["indexed_fields"], json!(INDEXED_FIELDS));
    assert_eq!(first["incremental"]["added"], 4);
    assert_eq!(first["incremental"]["updated"], 0);
    assert_eq!(first["incremental"]["removed"], 0);
    assert_eq!(first["incremental"]["kept"], 0);

    // The default order is the catalog's own: title, then path.
    let results = first["results"].as_array().unwrap();
    assert_eq!(
        titles_of(&first["results"]),
        ["Arrival", "Dune", "Dune", "Interstellar"]
    );
    assert!(results[1]["path"].as_str().unwrap() < results[2]["path"].as_str().unwrap());

    let arrival = &results[0];
    assert_eq!(arrival["format"], "movie");
    assert_eq!(arrival["year"], 2016);
    assert_eq!(arrival["resolution"], "1920x1080");
    assert_eq!(
        arrival["codecs"],
        json!(["h264", "V_MPEG4/ISO/AVC", "A_AAC"])
    );
    assert_eq!(arrival["audio_languages"], json!(["eng"]));
    assert_eq!(arrival["subtitle_languages"], json!([]));
    assert_eq!(arrival["genre"], "Drama");
    assert!(arrival["collection"].is_null());
    assert_eq!(arrival["people"], json!(["Denis Villeneuve"]));
    assert_eq!(arrival["duration_seconds"], 116);
    assert_eq!(arrival["duplicate"], false);
    assert!(arrival["size_bytes"].as_u64().unwrap() > 0);
    assert!(arrival["modified_ns"].as_u64().unwrap() > 0);
    assert!(arrival["digest"].as_str().unwrap().len() >= 32);
    assert!(arrival["fingerprint"].as_str().is_some());

    let dune = &results[1];
    assert_eq!(dune["title"], "Dune");
    assert_eq!(dune["year"], 2021);
    assert_eq!(dune["resolution"], "3840x2160");
    assert_eq!(
        dune["codecs"],
        json!(["hevc", "V_MPEGH/ISO/HEVC", "A_OPUS", "S_TEXT/UTF8"])
    );
    assert_eq!(dune["audio_languages"], json!(["eng"]));
    assert_eq!(dune["subtitle_languages"], json!(["spa"]));
    assert_eq!(dune["genre"], "Science Fiction");
    assert_eq!(dune["collection"], "Dune Collection");
    assert_eq!(
        dune["people"],
        json!(["Denis Villeneuve", "Timothée Chalamet", "Zendaya"])
    );
    assert_eq!(dune["duration_seconds"], 155);
    assert_eq!(dune["duplicate"], true);

    let copy = &results[2];
    assert_eq!(copy["title"], "Dune");
    assert_eq!(copy["duplicate"], true);
    // The copy's file name carries no codec tag, so only the container's
    // own codecs are indexed for it.
    assert_eq!(
        copy["codecs"],
        json!(["V_MPEGH/ISO/HEVC", "A_OPUS", "S_TEXT/UTF8"])
    );

    let interstellar = &results[3];
    assert_eq!(interstellar["title"], "Interstellar");
    assert_eq!(interstellar["year"], 2014);
    assert_eq!(interstellar["resolution"], "320x240");
    assert_eq!(interstellar["duration_seconds"], 2);
    assert_eq!(interstellar["audio_languages"], json!(["eng"]));
    assert_eq!(interstellar["subtitle_languages"], json!(["fra"]));
    assert_eq!(interstellar["genre"], "Adventure");
    assert_eq!(interstellar["collection"], "Space Epics");
    assert_eq!(
        interstellar["people"],
        json!(["Matthew McConaughey", "Anne Hathaway", "Christopher Nolan"])
    );
    assert_eq!(interstellar["codecs"], json!(["avc1", "mp4a", "tx3g"]));
    assert_eq!(interstellar["duplicate"], false);

    // The second identical search keeps every document: the index updates
    // incrementally, it never rebuilds.
    let second = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
        }),
    );
    assert_eq!(second["incremental"]["added"], 0);
    assert_eq!(second["incremental"]["updated"], 0);
    assert_eq!(second["incremental"]["removed"], 0);
    assert_eq!(second["incremental"]["kept"], 4);

    // The action-then-body spelling runs the same search.
    let shorthand = cli_shorthand_ok(
        scratch.path(),
        "search",
        &json!({
            "root": root,
            "directory": directory,
            "query": "villeneuve",
        }),
    );
    assert_eq!(shorthand["matched"], 3);

    // Free text reaches every indexed field, under each of its aliases.
    for alias in ["query", "text", "q"] {
        let found = cli_ok(
            scratch.path(),
            &json!({"action": "search", "root": root, "directory": directory, alias: "dune"}),
        );
        assert_eq!(found["matched"], 2, "the {alias} alias");
        assert_eq!(
            titles_of(&found["results"]),
            ["Dune", "Dune"],
            "the {alias} alias"
        );
    }
    let people_hit = cli_ok(
        scratch.path(),
        &json!({"action": "search", "root": root, "directory": directory, "query": "chalamet"}),
    );
    // Both byte-identical Dune files carry the ACTOR tag, so the people search
    // reaches both rows of the duplicate pair.
    assert_eq!(people_hit["matched"], 2);
    assert_eq!(titles_of(&people_hit["results"]), ["Dune", "Dune"]);

    // Every filter answers its own question over the same index, including
    // real encoded MP4 metadata and track languages.
    let filters: [(&str, Value, usize); 21] = [
        ("genre", json!("science"), 2),
        ("genre", json!("adventure"), 1),
        ("collection", json!("dune collection"), 2),
        ("collection", json!("space epics"), 1),
        ("audio_language", json!("english"), 4),
        ("subtitle_language", json!("spanish"), 2),
        ("subtitle_language", json!("french"), 1),
        ("resolution", json!("2160"), 2),
        ("resolution", json!("1920x1080"), 1),
        ("resolution", json!("1080p"), 1),
        ("resolution", json!("320x240"), 1),
        ("codec", json!("hevc"), 2),
        ("codec", json!("avc"), 2),
        ("codec", json!("mp4a"), 1),
        ("format", json!("movie"), 4),
        ("person", json!("chalamet"), 2),
        ("person", json!("nolan"), 1),
        ("year_min", json!(2020), 2),
        ("year_max", json!(2016), 2),
        ("min_duration_seconds", json!(150), 2),
        ("max_duration_seconds", json!(120), 2),
    ];
    for (key, value, expected) in filters {
        let mut request = json!({
            "action": "search",
            "root": root,
            "directory": directory,
        });
        request[key] = value.clone();
        let found = cli_ok(scratch.path(), &request);
        assert_eq!(found["matched"], expected, "the {key} filter {value}");
    }

    // The duplicate filter separates the byte-identical pair from the rest.
    let duplicated = cli_ok(
        scratch.path(),
        &json!({"action": "search", "root": root, "directory": directory, "has_duplicate": true}),
    );
    assert_eq!(duplicated["matched"], 2);
    let unique = cli_ok(
        scratch.path(),
        &json!({"action": "search", "root": root, "directory": directory, "has_duplicate": false}),
    );
    assert_eq!(unique["matched"], 2);

    // Every filter at once stays a conjunction: only the Dune pair passes.
    let compound = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "query": "dune",
            "genre": "science fiction",
            "resolution": "2160",
            "audio_language": "english",
            "has_duplicate": true,
            "year_min": 2020,
            "year_max": 2022,
            "min_duration_seconds": 150,
        }),
    );
    assert_eq!(compound["matched"], 2);

    // The nested filters object carries the same closed query.
    let nested = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "filters": {"genre": "Drama", "year_min": 2016, "year_max": 2016},
        }),
    );
    assert_eq!(nested["matched"], 1);
    assert_eq!(nested["results"][0]["title"], "Arrival");

    // Sorting: one field, a string instruction, and a multi-field list.
    let year_desc = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "sort": {"field": "year", "direction": "desc"},
        }),
    );
    assert_eq!(
        year_desc["sort"],
        json!([{"field": "year", "direction": "desc"}])
    );
    assert_eq!(
        json!(years_of(&year_desc["results"])),
        json!([2021, 2021, 2016, 2014])
    );

    let duration_desc = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "sort": "duration-desc",
        }),
    );
    let durations: Vec<Value> = duration_desc["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["duration_seconds"].clone())
        .collect();
    assert_eq!(json!(durations), json!([155, 155, 116, 2]));

    let multi = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "sort": ["year-asc", "duration-desc"],
        }),
    );
    assert_eq!(
        multi["sort"],
        json!([
            {"field": "year", "direction": "asc"},
            {"field": "duration", "direction": "desc"},
        ])
    );
    assert_eq!(
        json!(years_of(&multi["results"])),
        json!([2014, 2016, 2021, 2021])
    );

    // Paging keeps the full match count and takes the named page.
    let paged = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "limit": 2,
            "offset": 1,
        }),
    );
    assert_eq!(paged["matched"], 4);
    assert_eq!(paged["returned"], 2);
    assert_eq!(paged["offset"], 1);
    assert_eq!(paged["limit"], 2);
    assert_eq!(titles_of(&paged["results"]), ["Dune", "Dune"]);
}

#[test]
fn cli_saved_searches_round_trip() {
    let scratch = ScratchDir::new("saved");
    build_search_library(scratch.library());
    let root = scratch.library().to_path_buf();
    let directory = scratch.catalog();
    let saved_path = scratch.path().join("library-search.json");

    let saved = cli_ok(
        scratch.path(),
        &json!({
            "action": "save",
            "name": "Sci-fi Dunes",
            "query": "dune",
            "genre": "science fiction",
        }),
    );
    assert_eq!(saved["action"], "save");
    assert_eq!(saved["name"], "Sci-fi Dunes");
    assert_eq!(saved["path"], saved_path.display().to_string());
    assert_eq!(saved["query"], json!({"query": "dune", "genre": "science fiction"}));
    assert_eq!(saved["saved"], 1);

    let listed = cli_ok(scratch.path(), &json!({"action": "list_saved"}));
    assert_eq!(listed["action"], "list_saved");
    assert_eq!(listed["path"], saved_path.display().to_string());
    let searches = listed["searches"].as_array().unwrap();
    assert_eq!(searches.len(), 1);
    assert_eq!(searches[0]["name"], "Sci-fi Dunes");
    assert_eq!(
        searches[0]["query"],
        json!({"query": "dune", "genre": "science fiction"})
    );

    // A saved search runs the stored question over the library.
    let by_saved = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "saved": "Sci-fi Dunes",
            "root": root,
            "directory": directory,
        }),
    );
    assert_eq!(by_saved["saved"], "Sci-fi Dunes");
    assert_eq!(by_saved["matched"], 2);
    assert_eq!(by_saved["returned"], 2);
    assert_eq!(
        titles_of(&by_saved["results"]),
        ["Dune", "Dune"]
    );

    // The request may re-sort and re-page a saved search.
    let paged = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "saved": "Sci-fi Dunes",
            "root": root,
            "directory": directory,
            "sort": "title-desc",
            "limit": 1,
        }),
    );
    assert_eq!(paged["matched"], 2);
    assert_eq!(paged["returned"], 1);
    assert_eq!(
        paged["sort"],
        json!([{"field": "title", "direction": "desc"}])
    );

    // Saving under the same name replaces the stored question.
    let replaced = cli_ok(
        scratch.path(),
        &json!({
            "action": "save",
            "name": "Sci-fi Dunes",
            "query": "arrival",
        }),
    );
    assert_eq!(replaced["saved"], 1);
    let by_saved = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "saved": "Sci-fi Dunes",
            "root": root,
            "directory": directory,
        }),
    );
    assert_eq!(by_saved["matched"], 1);
    assert_eq!(by_saved["results"][0]["title"], "Arrival");

    // Deleting drops it.
    let deleted = cli_ok(
        scratch.path(),
        &json!({"action": "delete_saved", "name": "Sci-fi Dunes"}),
    );
    assert_eq!(deleted["action"], "delete_saved");
    assert_eq!(deleted["name"], "Sci-fi Dunes");
    assert_eq!(deleted["path"], saved_path.display().to_string());
    assert_eq!(deleted["saved"], 0);
    let listed = cli_ok(scratch.path(), &json!({"action": "list_saved"}));
    assert_eq!(listed["searches"].as_array().unwrap().len(), 0);

    // The refusals: a nameless save, the save action's closed field list,
    // and unknown saved names on both the search and the delete.
    let err = cli_err(scratch.path(), &json!({"action": "save", "query": "dune"}));
    assert!(
        err.contains("library_search: A saved search needs a name"),
        "{err}"
    );
    let err = cli_err(
        scratch.path(),
        &json!({"action": "save", "name": "X", "query": "dune", "root": root}),
    );
    assert!(err.contains("library_search: unknown field \"root\""), "{err}");
    let err = cli_err(
        scratch.path(),
        &json!({
            "action": "search",
            "saved": "ghost",
            "root": root,
            "directory": directory,
        }),
    );
    assert!(
        err.contains("library_search: no saved search named \"ghost\""),
        "{err}"
    );
    let err = cli_err(scratch.path(), &json!({"action": "delete_saved", "name": "ghost"}));
    assert!(
        err.contains("library_search: no saved search named \"ghost\""),
        "{err}"
    );
}

#[test]
fn cli_index_reports_incremental_updates() {
    let scratch = ScratchDir::new("index");
    build_search_library(scratch.library());
    let root = scratch.library().to_path_buf();
    let directory = scratch.catalog();

    let indexed = cli_ok(
        scratch.path(),
        &json!({"action": "index", "root": root, "directory": directory}),
    );
    assert_eq!(indexed["action"], "index");
    assert_eq!(indexed["root"], root.display().to_string());
    assert_eq!(indexed["catalog_dir"], directory.display().to_string());
    assert_eq!(indexed["documents"], 4);
    assert!(indexed["generated_ns"].as_u64().unwrap() > 0);
    assert_eq!(indexed["indexed_fields"], json!(INDEXED_FIELDS));
    assert_eq!(indexed["incremental"]["added"], 4);
    assert_eq!(indexed["incremental"]["updated"], 0);
    assert_eq!(indexed["incremental"]["removed"], 0);
    assert_eq!(indexed["incremental"]["kept"], 0);

    // A second index keeps every document.
    let kept = cli_ok(
        scratch.path(),
        &json!({"action": "index", "root": root, "directory": directory}),
    );
    assert_eq!(kept["incremental"]["added"], 0);
    assert_eq!(kept["incremental"]["updated"], 0);
    assert_eq!(kept["incremental"]["removed"], 0);
    assert_eq!(kept["incremental"]["kept"], 4);

    // A new file is added on the next index.
    let wings = search_mkv(
        "Wings",
        141.0,
        &[
            video_track(1, "V_MPEG4/ISO/AVC", 1280, 720),
            audio_track(2, "A_AAC", *b"eng"),
        ],
        &[("GENRE", "Drama")],
    );
    fs::write(scratch.library().join("wings (1927).mkv"), &wings).unwrap();
    let added = cli_ok(
        scratch.path(),
        &json!({"action": "index", "root": root, "directory": directory}),
    );
    assert_eq!(added["documents"], 5);
    assert_eq!(added["incremental"]["added"], 1);
    assert_eq!(added["incremental"]["kept"], 4);

    // A changed file is re-probed, and the search reflects it at once.
    let copy_path = scratch.library().join("dune (2021) copy.mkv");
    let mut bytes = fs::read(&copy_path).unwrap();
    bytes.extend_from_slice(b"padding");
    fs::write(&copy_path, &bytes).unwrap();
    let updated = cli_ok(
        scratch.path(),
        &json!({"action": "index", "root": root, "directory": directory}),
    );
    assert_eq!(updated["documents"], 5);
    assert_eq!(updated["incremental"]["updated"], 1);
    assert_eq!(updated["incremental"]["kept"], 4);

    let searched = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "query": "wings",
        }),
    );
    assert_eq!(searched["matched"], 1);
    assert_eq!(searched["results"][0]["title"], "Wings");

    // The modified copy is no longer a duplicate of the Dune original.
    let duplicated = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "has_duplicate": true,
        }),
    );
    assert_eq!(duplicated["matched"], 0);

    // A removed file drops out of the index.
    fs::remove_file(scratch.library().join("wings (1927).mkv")).unwrap();
    let removed = cli_ok(
        scratch.path(),
        &json!({"action": "index", "root": root, "directory": directory}),
    );
    assert_eq!(removed["documents"], 4);
    assert_eq!(removed["incremental"]["removed"], 1);
    assert_eq!(removed["incremental"]["kept"], 4);

    // A rebuild re-probes every file from an empty index.
    let rebuilt = cli_ok(
        scratch.path(),
        &json!({"action": "reindex", "root": root, "directory": directory}),
    );
    assert_eq!(rebuilt["action"], "reindex");
    assert_eq!(rebuilt["documents"], 4);
    assert_eq!(rebuilt["incremental"]["added"], 4);
    assert_eq!(rebuilt["incremental"]["kept"], 0);
}

#[test]
fn cli_refuses_unknown_fields_and_actions() {
    let scratch = ScratchDir::new("refusals");
    build_search_library(scratch.library());
    let root = scratch.library().to_path_buf();
    let directory = scratch.catalog();

    // Unknown fields are refused against the action's own field list.
    let err = cli_err(
        scratch.path(),
        &json!({"action": "search", "root": root, "bogus": 1}),
    );
    assert!(err.contains("library_search: unknown field \"bogus\""), "{err}");
    let err = cli_err(
        scratch.path(),
        &json!({"action": "index", "root": root, "directory": directory, "query": "dune"}),
    );
    assert!(err.contains("library_search: unknown field \"query\""), "{err}");
    let err = cli_err(scratch.path(), &json!({"action": "list_saved", "root": root}));
    assert!(err.contains("library_search: unknown field \"root\""), "{err}");

    // Unknown actions are refused with the refusal, not the run.
    let err = cli_err(scratch.path(), &json!({"action": "bogus", "root": root}));
    assert!(err.contains("Unknown library_search action bogus"), "{err}");
    let err = cli_err(scratch.path(), &json!({"action": ["search"], "root": root}));
    assert!(
        err.contains("The library search action must be text"),
        "{err}"
    );

    // The digest must be a boolean or null; a null falls back to the
    // configured default and runs.
    let err = cli_err(
        scratch.path(),
        &json!({
            "action": "index",
            "root": root,
            "directory": directory,
            "digest": "yes",
        }),
    );
    assert!(err.contains("Invalid digest"), "{err}");
    let ok = cli_ok(
        scratch.path(),
        &json!({
            "action": "index",
            "root": root,
            "directory": directory,
            "digest": null,
        }),
    );
    assert_eq!(ok["documents"], 4);

    // The root must be a folder, and one must be named.
    let err = cli_err(
        scratch.path(),
        &json!({
            "action": "search",
            "root": scratch.library().join("dune (2021) copy.mkv"),
            "directory": directory,
        }),
    );
    assert!(err.contains("is not a folder"), "{err}");
    let err = cli_err(scratch.path(), &json!({"action": "search"}));
    assert!(
        err.contains("Name a library root first with root or the movie folder setting"),
        "{err}"
    );

    // Numbers must be numbers, on both the flat and the nested field.
    let err = cli_err(
        scratch.path(),
        &json!({"action": "search", "root": root, "year_min": "twenty"}),
    );
    assert!(err.contains("Invalid year_min"), "{err}");
    let err = cli_err(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "filters": {"year_min": "twenty"},
        }),
    );
    assert!(
        err.contains("The library search year_min must be a whole number, not text"),
        "{err}"
    );
    let err = cli_err(
        scratch.path(),
        &json!({"action": "search", "root": root, "limit": -1}),
    );
    assert!(err.contains("Invalid limit"), "{err}");
    let err = cli_err(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "filters": {"has_duplicate": "yes"},
        }),
    );
    assert!(
        err.contains("The library search has_duplicate filter must be true or false"),
        "{err}"
    );

    // Sort fields and directions are checked against the closed lists.
    let err = cli_err(
        scratch.path(),
        &json!({"action": "search", "root": root, "sort": "bogus"}),
    );
    assert!(
        err.contains("Unknown library search sort field \"bogus\""),
        "{err}"
    );
    assert!(
        err.contains(
            "use one of title, year, size, duration, path, modified, format, resolution, genre, collection"
        ),
        "{err}"
    );
    let err = cli_err(
        scratch.path(),
        &json!({"action": "search", "root": root, "sort": "title-sideways"}),
    );
    assert!(
        err.contains("Unknown library search sort direction \"sideways\""),
        "{err}"
    );

    // An inverted range is refused before the search runs.
    let err = cli_err(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "year_min": 2022,
            "year_max": 2020,
        }),
    );
    assert!(
        err.contains("The library search year range is empty: 2022 is after 2020"),
        "{err}"
    );
    let err = cli_err(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "min_duration_seconds": 200,
            "max_duration_seconds": 100,
        }),
    );
    assert!(
        err.contains("The library search duration range is empty: 200s is after 100s"),
        "{err}"
    );
}

// ---------------------------------------------------------------------------
// The served request surface
// ---------------------------------------------------------------------------

#[test]
fn served_rpc_exposes_a_closed_schema_and_runs_the_same_search() {
    let scratch = ScratchDir::new("rpc");
    build_search_library(scratch.library());
    let root = scratch.library().to_path_buf();
    let directory = scratch.catalog();
    let harness = ServeHarness::start(scratch.path());

    // The published tool carries the closed schema.
    let tools = harness.list_tools();
    let tool = tools
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "library_search")
        .expect("the library_search tool is published");
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(schema["properties"]["action"]["enum"], json!(ACTIONS));
    assert_eq!(schema["properties"]["query"]["type"], "string");
    assert_eq!(schema["properties"]["year_min"]["type"], "integer");
    assert_eq!(
        schema["properties"]["min_duration_seconds"],
        json!({"type": "integer", "minimum": 0})
    );
    assert_eq!(
        schema["properties"]["workers"],
        json!({"type": "integer", "minimum": 0})
    );
    assert_eq!(
        schema["properties"]["sort"]["type"],
        json!(["string", "array", "object"])
    );
    assert_eq!(schema["properties"]["input"]["type"], json!(["object", "string"]));
    // The wrapped form: {"input": {...}} or {"input": "<json>"}.
    let one_of = schema["oneOf"].as_array().unwrap();
    assert_eq!(one_of.len(), 2);
    assert_eq!(one_of[0]["not"]["required"], json!(["input"]));
    assert_eq!(one_of[1]["required"], json!(["input"]));
    assert_eq!(one_of[1]["maxProperties"], 1);
    let any_of = one_of[1]["properties"]["input"]["anyOf"].as_array().unwrap();
    assert_eq!(any_of.len(), 2);
    assert_eq!(any_of[1]["type"], "string");
    assert_eq!(any_of[0]["additionalProperties"], false);
    assert_eq!(any_of[0]["properties"]["action"]["enum"], json!(ACTIONS));

    // The wrapped call runs the same search the command line runs.
    let wrapped = harness.call_tool(
        "library_search",
        json!({"input": {"action": "search", "root": root, "directory": directory}}),
    );
    assert_eq!(wrapped["isError"], false, "{}", rpc_error_text(&wrapped));
    let structured = &wrapped["structuredContent"];
    assert_eq!(structured["action"], "search");
    assert_eq!(structured["matched"], 4);
    assert_eq!(structured["total_indexed"], 4);
    assert!(structured.get("operation").is_none());
    assert_eq!(
        titles_of(&structured["results"]),
        ["Arrival", "Dune", "Dune", "Interstellar"]
    );

    // The direct call and the JSON-string input call run it too.
    let direct = harness.call_tool(
        "library_search",
        json!({"action": "search", "root": root, "directory": directory}),
    );
    assert_eq!(direct["isError"], false, "{}", rpc_error_text(&direct));
    assert_eq!(direct["structuredContent"]["matched"], 4);
    let encoded = harness.call_tool(
        "library_search",
        json!({"input": json!({"action": "search", "root": root, "directory": directory}).to_string()}),
    );
    assert_eq!(encoded["isError"], false, "{}", rpc_error_text(&encoded));
    assert_eq!(encoded["structuredContent"]["matched"], 4);

    // Unknown fields and actions are refused on the served surface too,
    // with the schema refusal and the engine refusal together.
    let bad_field = harness.call_tool(
        "library_search",
        json!({"input": {"action": "search", "root": root, "bogus": 1}}),
    );
    assert_eq!(bad_field["isError"], true);
    let text = rpc_error_text(&bad_field);
    assert!(text.contains("Unknown library_search field 'bogus'"), "{text}");
    assert!(text.contains("library_search: unknown field \"bogus\""), "{text}");

    let bad_action = harness.call_tool(
        "library_search",
        json!({"input": {"action": "bogus", "root": root}}),
    );
    assert_eq!(bad_action["isError"], true);
    let text = rpc_error_text(&bad_action);
    assert!(text.contains("Invalid action"), "{text}");
    assert!(text.contains("Unknown library_search action bogus"), "{text}");

    let bad_digest = harness.call_tool(
        "library_search",
        json!({"input": {"action": "index", "root": root, "directory": directory, "digest": "yes"}}),
    );
    assert_eq!(bad_digest["isError"], true);
    assert!(rpc_error_text(&bad_digest).contains("Invalid digest"));

    // The index and the saved searches run over the request surface.
    let indexed = harness.call_tool(
        "library_search",
        json!({"input": {"action": "index", "root": root, "directory": directory}}),
    );
    assert_eq!(indexed["isError"], false, "{}", rpc_error_text(&indexed));
    assert_eq!(indexed["structuredContent"]["action"], "index");
    assert_eq!(indexed["structuredContent"]["documents"], 4);

    let saved = harness.call_tool(
        "library_search",
        json!({"input": {"action": "save", "name": "RPC Dunes", "query": "dune"}}),
    );
    assert_eq!(saved["isError"], false, "{}", rpc_error_text(&saved));
    assert_eq!(saved["structuredContent"]["action"], "save");
    assert_eq!(saved["structuredContent"]["saved"], 1);

    let by_saved = harness.call_tool(
        "library_search",
        json!({"input": {"action": "search", "saved": "RPC Dunes", "root": root, "directory": directory}}),
    );
    assert_eq!(by_saved["isError"], false, "{}", rpc_error_text(&by_saved));
    assert_eq!(by_saved["structuredContent"]["matched"], 2);

    let listed = harness.call_tool("library_search", json!({"input": {"action": "list_saved"}}));
    assert_eq!(listed["isError"], false, "{}", rpc_error_text(&listed));
    assert_eq!(listed["structuredContent"]["searches"].as_array().unwrap().len(), 1);

    let deleted = harness.call_tool(
        "library_search",
        json!({"input": {"action": "delete_saved", "name": "RPC Dunes"}}),
    );
    assert_eq!(deleted["isError"], false, "{}", rpc_error_text(&deleted));
    assert_eq!(deleted["structuredContent"]["action"], "delete_saved");
    assert_eq!(deleted["structuredContent"]["saved"], 0);
}

#[test]
fn cli_and_rpc_verify_real_encoded_mp4_unbounded_people_workers_and_scoped_failure() {
    let scratch = ScratchDir::new("real-mp4-e2e");
    let root = scratch.library().to_path_buf();
    let directory = scratch.catalog();

    // Build a cast list exceeding the old 64-entry and 120-byte caps so any
    // regression in people metadata indexing is caught end to end.
    let long_person = format!("Professor {}", "Alexander-Montgomery-".repeat(8));
    assert!(long_person.len() > 160);
    let mut cast: Vec<String> = (1..=80).map(|i| format!("Cast Member {i:03}")).collect();
    cast.push(long_person.clone());
    let cast_csv = cast.join(", ");

    let mut ilst = Vec::new();
    ilst.extend_from_slice(&encode_ilst_text(b"\xa9nam", "Audit Geometry Sample"));
    ilst.extend_from_slice(&encode_ilst_text(b"\xa9gen", "Drama"));
    ilst.extend_from_slice(&encode_ilst_text(b"\xa9grp", "Festival Archive"));
    ilst.extend_from_slice(&encode_ilst_text(b"\xa9day", "2025"));
    ilst.extend_from_slice(&encode_ilst_text(b"\xa9ART", &cast_csv));
    ilst.extend_from_slice(&encode_ilst_freeform(
        "com.apple.iTunes",
        "DIRECTOR",
        "Sofia Coppola",
    ));
    let mp4_path = root.join("audit_geometry_sample.mp4");
    encode_real_mp4(&mp4_path, 320, 240, 10, 20, *b"eng", Some(*b"spa"), ilst);

    // Independently confirm the encoded MP4 has real tracks, languages, and tags.
    let tracks = inspect_tracks_streaming(&mp4_path).expect("inspect encoded MP4 tracks");
    assert!(tracks.iter().any(|t| t.is_video() && t.width == 320 && t.height == 240 && t.sample_count == 20));
    assert!(tracks.iter().any(|t| t.is_audio() && t.language == *b"eng" && t.sample_count > 0));
    assert!(tracks.iter().any(|t| t.is_subtitle() && t.language == *b"spa" && t.sample_count > 0));
    let meta = read_mp4_metadata(&mp4_path).expect("read encoded MP4 metadata");
    assert_eq!(meta.title.as_deref(), Some("Audit Geometry Sample"));
    assert_eq!(meta.genre.as_deref(), Some("Drama"));
    assert_eq!(meta.collection.as_deref(), Some("Festival Archive"));

    // Add a second real encoded MP4 so parallel probing runs across multiple files.
    let mut ilst2 = Vec::new();
    ilst2.extend_from_slice(&encode_ilst_text(b"\xa9nam", "Quiet Harbor"));
    ilst2.extend_from_slice(&encode_ilst_text(b"\xa9gen", "Documentary"));
    encode_real_mp4(
        &root.join("quiet_harbor.mp4"),
        160,
        120,
        10,
        20,
        *b"fra",
        None,
        ilst2,
    );

    // Compound CLI queries on the real MP4: audio_language=English, subtitle_language=Spanish,
    // genre=Drama, collection=Festival Archive, 75th cast member, and >160-byte person name.
    let hit = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "query": "Audit Geometry Sample",
            "format": "movie",
            "resolution": "320x240",
            "min_duration_seconds": 2,
            "audio_language": "English",
            "subtitle_language": "Spanish",
            "genre": "Drama",
            "collection": "Festival Archive",
            "person": "Cast Member 075",
        }),
    );
    assert_eq!(hit["matched"], 1);
    assert_eq!(hit["results"][0]["title"], "Audit Geometry Sample");
    assert_eq!(hit["results"][0]["audio_languages"], json!(["eng"]));
    assert_eq!(hit["results"][0]["subtitle_languages"], json!(["spa"]));
    assert_eq!(hit["results"][0]["genre"], "Drama");
    assert_eq!(hit["results"][0]["collection"], "Festival Archive");
    assert_eq!(hit["results"][0]["people"].as_array().unwrap().len(), 82);

    let long_hit = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "person": long_person,
        }),
    );
    assert_eq!(long_hit["matched"], 1);
    assert_eq!(long_hit["results"][0]["title"], "Audit Geometry Sample");

    // Explicit positive worker count above host cores is honored verbatim per R16.
    let requested_workers = disc_library::memory_budget::host_cpu_cores() + 5;
    let reindexed = cli_ok(
        scratch.path(),
        &json!({
            "action": "reindex",
            "root": root,
            "directory": directory,
            "workers": requested_workers,
        }),
    );
    assert_eq!(reindexed["workers"], requested_workers);
    assert_eq!(reindexed["documents"], 2);

    // Negative workers is refused strictly.
    let err = cli_err(
        scratch.path(),
        &json!({
            "action": "reindex",
            "root": root,
            "directory": directory,
            "workers": -1,
        }),
    );
    assert!(err.contains("Invalid workers"), "{err}");

    // Scoped failure isolation: a nonexistent root fails cleanly, while an
    // immediately subsequent valid search and an unrelated settings query both succeed.
    let missing_err = cli_err(
        scratch.path(),
        &json!({
            "action": "search",
            "root": scratch.path().join("does-not-exist"),
            "directory": directory,
        }),
    );
    assert!(missing_err.contains("is not a folder"), "{missing_err}");
    let after_err = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "genre": "Drama",
            "audio_language": "English",
        }),
    );
    assert_eq!(after_err["matched"], 1);
    let settings_out = bin_cmd(scratch.path())
        .args(["--settings-get", "library.search.default_sort"])
        .output()
        .expect("run --settings-get after scoped search failure");
    assert!(
        settings_out.status.success(),
        "unrelated settings query must succeed after scoped failure: {}",
        String::from_utf8_lossy(&settings_out.stderr)
    );

    // Served MCP RPC reproduces the exact same real-MP4 metadata & explicit worker behavior.
    let harness = ServeHarness::start(scratch.path());
    let rpc_hit = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "search",
                "root": root,
                "directory": directory,
                "genre": "Drama",
                "audio_language": "English",
                "subtitle_language": "Spanish",
                "person": "Cast Member 080",
                "workers": requested_workers,
            }
        }),
    );
    assert_eq!(rpc_hit["isError"], false, "{}", rpc_error_text(&rpc_hit));
    assert_eq!(rpc_hit["structuredContent"]["matched"], 1);
    assert_eq!(rpc_hit["structuredContent"]["workers"], requested_workers);
    assert_eq!(
        rpc_hit["structuredContent"]["results"][0]["title"],
        "Audit Geometry Sample"
    );
}