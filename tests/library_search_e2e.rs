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

use disc_library::audio_track_splitter::audio_codecs::{
    flac as flac_encoder, mpeg_audio, ogg as ogg_encoder, opus as opus_encoder, PcmTrack,
};
use disc_library::audio_track_splitter::stream::write_wav;
use disc_library::audio_track_splitter::tags::{prepend_id3v2_with_cover, TrackTags};
use disc_library::cover_art::CoverArt;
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
const INDEXED_FIELDS: [&str; 20] = [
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
    "artist",
    "album_artist",
    "album",
    "composer",
    "track_number",
    "disc_number",
    "bitrate_bps",
    "has_chapters",
    "has_cover_art",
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

// ---------------------------------------------------------------------------
// Real audio fixtures: the in-house encoders produce the files and the
// product's own tag stack writes their metadata, so the library search and
// the media_metadata operation are verified over real audio material.
// ---------------------------------------------------------------------------

/// One second of a quiet two-tone stereo signal at the given rate.
fn tone_track(sample_rate: u32, frequency: f64) -> PcmTrack {
    let frames = usize::try_from(sample_rate).expect("sample rate fits usize");
    let mut samples = Vec::with_capacity(frames * 2);
    for n in 0..frames {
        let t = n as f64 / f64::from(sample_rate);
        let left = (0.4 * (2.0 * std::f64::consts::PI * frequency * t).sin()) as f32;
        let right = (0.4 * (2.0 * std::f64::consts::PI * frequency * (t + 0.37)).sin()) as f32;
        samples.push(left);
        samples.push(right);
    }
    PcmTrack::new(sample_rate, 2, samples)
}

/// Encode and decode a real cover with the product's still image codec.
fn cover_jpeg() -> Vec<u8> {
    let rgb = (0..8 * 8 * 3).map(|i| i as u8).collect::<Vec<_>>();
    let jpeg = disc_library::jpeg::encode(&rgb, 8, 8, &Default::default()).unwrap();
    let (width, height, pixels) = disc_library::jpeg::decode_to_rgba16(&jpeg).unwrap();
    assert_eq!((width, height, pixels.len()), (8, 8, 8 * 8 * 4));
    jpeg
}

/// The body of a FLAC PICTURE metadata block around one picture.
fn flac_picture_body(mime: &str, data: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&3u32.to_be_bytes()); // front cover
    body.extend_from_slice(&(mime.len() as u32).to_be_bytes());
    body.extend_from_slice(mime.as_bytes());
    body.extend_from_slice(&0u32.to_be_bytes()); // no description
    body.extend_from_slice(&8u32.to_be_bytes()); // width
    body.extend_from_slice(&8u32.to_be_bytes()); // height
    body.extend_from_slice(&24u32.to_be_bytes()); // depth
    body.extend_from_slice(&0u32.to_be_bytes()); // no palette
    body.extend_from_slice(&(data.len() as u32).to_be_bytes());
    body.extend_from_slice(data);
    body
}

fn write_tagged_mp3(path: &Path) {
    let mut track = tone_track(44_100, 440.0);
    track.language = *b"eng";
    track.name = "Kindness".to_owned();
    let mpeg = mpeg_audio::encode_mp3(&track, 128).expect("encode the mp3");
    let tags = TrackTags {
        title: Some("Kindness".to_owned()),
        artist: Some("Harbor Light".to_owned()),
        album: Some("Quiet Harbor Sessions".to_owned()),
        track_number: Some(3),
        track_total: Some(12),
        year: Some(2023),
        genre: Some("Ambient".to_owned()),
        ..TrackTags::default()
    };
    let cover = CoverArt {
        data: cover_jpeg(),
        mime: "image/jpeg".to_owned(),
    };
    fs::write(path, prepend_id3v2_with_cover(mpeg, &tags, Some(&cover))).expect("write the mp3");
}

fn write_tagged_flac(path: &Path) {
    let mut track = tone_track(44_100, 554.0);
    track.language = *b"eng";
    track.name = "Paper Lanterns".to_owned();
    let comments = vec![
        ("TITLE".to_owned(), "Paper Lanterns".to_owned()),
        ("ARTIST".to_owned(), "Harbor Light".to_owned()),
        ("ALBUM".to_owned(), "Quiet Harbor Sessions".to_owned()),
        ("COMPOSER".to_owned(), "Iris Vale".to_owned()),
        ("TRACKNUMBER".to_owned(), "5".to_owned()),
        ("DATE".to_owned(), "2023-04-02".to_owned()),
        ("GENRE".to_owned(), "Ambient".to_owned()),
    ];
    let picture = flac_picture_body("image/jpeg", &cover_jpeg());
    let bytes = flac_encoder::encode_flac_with_comments_and_picture(
        &track,
        &comments,
        Some(&picture),
    )
    .expect("encode the flac");
    fs::write(path, bytes).expect("write the flac");
}

fn write_tagged_vorbis(path: &Path) {
    let mut track = tone_track(44_100, 330.0);
    track.language = *b"eng";
    track.name = "Night Ferry".to_owned();
    let comments = vec![
        ("TITLE".to_owned(), "Night Ferry".to_owned()),
        ("ARTIST".to_owned(), "Harbor Light".to_owned()),
        ("ALBUM".to_owned(), "Quiet Harbor Sessions".to_owned()),
        ("TRACKNUMBER".to_owned(), "2".to_owned()),
        ("GENRE".to_owned(), "Ambient".to_owned()),
    ];
    let bytes =
        ogg_encoder::encode_ogg_vorbis_with_comments(&[track], 128, &comments)
            .expect("encode the vorbis");
    fs::write(path, bytes).expect("write the ogg");
}

fn write_tagged_opus(path: &Path) {
    let mut track = tone_track(48_000, 220.0);
    track.language = *b"eng";
    track.name = "Voice of the Harbour".to_owned();
    let comments = vec![
        ("TITLE".to_owned(), "Voice of the Harbour".to_owned()),
        ("ARTIST".to_owned(), "Quay Speakers".to_owned()),
        ("ALBUM".to_owned(), "Harbour Broadcasts".to_owned()),
    ];
    let bytes =
        opus_encoder::encode_ogg_opus(&[track], 96, &comments).expect("encode the opus");
    fs::write(path, bytes).expect("write the opus");
}

fn write_untagged_wav(path: &Path) {
    let track = tone_track(44_100, 110.0);
    let bytes = write_wav(&track).expect("encode the wav");
    fs::write(path, bytes).expect("write the wav");
}

fn build_audio_library(library: &Path) {
    fs::create_dir_all(library).unwrap();
    write_tagged_mp3(&library.join("track03.mp3"));
    write_tagged_flac(&library.join("track05.flac"));
    write_tagged_vorbis(&library.join("track02.ogg"));
    write_tagged_opus(&library.join("voice.opus"));
    write_untagged_wav(&library.join("noise.wav"));
}

/// One library row by its file name suffix.
fn row_by_suffix<'a>(report: &'a Value, suffix: &str) -> &'a Value {
    report["results"]
        .as_array()
        .unwrap_or_else(|| panic!("no results in {report}"))
        .iter()
        .find(|row| row["path"].as_str().unwrap_or("").ends_with(suffix))
        .unwrap_or_else(|| panic!("no row for {suffix}"))
}

fn one_file_metadata(path: &Path, request: &Value) -> Value {
    let output = bin_cmd(path.parent().expect("a parent"))
        .arg("--media-metadata")
        .arg(request.to_string())
        .output()
        .expect("run disc-library --media-metadata");
    assert!(
        output.status.success(),
        "expected success for {request}, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    parse_stdout(&output)
}

#[test]
fn cli_real_audio_library_indexes_wider_metadata_and_answers_new_questions() {
    let scratch = ScratchDir::new("audio-index");
    let root = scratch.library().to_path_buf();
    let directory = scratch.catalog();
    build_audio_library(&root);

    let report = cli_ok(
        scratch.path(),
        &json!({"action": "search", "root": root, "directory": directory}),
    );
    assert_eq!(report["action"], "search");
    assert_eq!(report["total_indexed"], 5);
    assert_eq!(report["matched"], 5);
    assert_eq!(report["indexed_fields"], json!(INDEXED_FIELDS));
    assert_eq!(report["refresh"], "incremental");

    // The MP3: its ID3 tags, its frame geometry and its embedded cover.
    let mp3 = row_by_suffix(&report, "track03.mp3").clone();
    assert_eq!(mp3["format"], "audio");
    assert_eq!(mp3["title"], "Kindness"); // the container title outranks the file stem
    assert_eq!(mp3["artist"], "Harbor Light");
    assert_eq!(mp3["album"], "Quiet Harbor Sessions");
    assert_eq!(mp3["track_number"], 3);
    assert_eq!(mp3["track_total"], 12);
    assert_eq!(mp3["year"], 2023);
    assert_eq!(mp3["genre"], "Ambient");
    assert_eq!(mp3["has_cover_art"], true);
    assert_eq!(mp3["has_chapters"], false);
    assert_eq!(mp3["codecs"], json!(["mp3"]));
    assert_eq!(mp3["duration_seconds"], 1);
    let mp3_bitrate = mp3["bitrate_bps"].as_u64().expect("the mp3 carries a bitrate");
    assert!((90_000..200_000).contains(&mp3_bitrate), "{mp3_bitrate}");
    let people = mp3["people"].as_array().expect("the people list");
    assert!(
        people.iter().any(|person| person == "Harbor Light"),
        "{people:?}"
    );

    // The FLAC: its Vorbis comments and its PICTURE block.
    let flac = row_by_suffix(&report, "track05.flac").clone();
    assert_eq!(flac["title"], "Paper Lanterns");
    assert_eq!(flac["artist"], "Harbor Light");
    assert_eq!(flac["album"], "Quiet Harbor Sessions");
    assert_eq!(flac["composer"], "Iris Vale");
    assert_eq!(flac["track_number"], 5);
    assert_eq!(flac["year"], 2023); // DATE 2023-04-02 states the year
    assert_eq!(flac["genre"], "Ambient");
    assert_eq!(flac["has_cover_art"], true);
    assert_eq!(flac["codecs"], json!(["flac"]));
    assert_eq!(flac["duration_seconds"], 1);

    // The Ogg Vorbis and the Ogg Opus: identification plus comments.
    let ogg = row_by_suffix(&report, "track02.ogg").clone();
    assert_eq!(ogg["title"], "Night Ferry");
    assert_eq!(ogg["artist"], "Harbor Light");
    assert_eq!(ogg["album"], "Quiet Harbor Sessions");
    assert_eq!(ogg["track_number"], 2);
    assert_eq!(ogg["has_cover_art"], false);
    assert_eq!(ogg["duration_seconds"], 1);

    let opus = row_by_suffix(&report, "voice.opus").clone();
    assert_eq!(opus["title"], "Voice of the Harbour");
    assert_eq!(opus["artist"], "Quay Speakers");
    assert_eq!(opus["album"], "Harbour Broadcasts");
    assert_eq!(opus["duration_seconds"], 1);

    // The untagged WAV: timing only, no invented people.
    let wav = row_by_suffix(&report, "noise.wav").clone();
    assert_eq!(wav["title"], "noise");
    assert!(wav["artist"].is_null());
    assert!(wav["album"].is_null());
    assert_eq!(wav["duration_seconds"], 1);
    let wav_bitrate = wav["bitrate_bps"].as_u64().expect("the wav carries a bitrate");
    assert!(wav_bitrate > 1_000_000, "{wav_bitrate}"); // 24-bit stereo audio

    // The new filters: artist, album, exact track, cover art, chapters.
    let artist_hits = cli_ok(
        scratch.path(),
        &json!({"action": "search", "root": root, "directory": directory, "artist": "harbor"}),
    );
    assert_eq!(artist_hits["matched"], 3);
    let album_hits = cli_ok(
        scratch.path(),
        &json!({
            "action": "search", "root": root, "directory": directory,
            "album": "quiet harbor sessions"
        }),
    );
    assert_eq!(album_hits["matched"], 3);
    let track_hits = cli_ok(
        scratch.path(),
        &json!({"action": "search", "root": root, "directory": directory, "track_number": 5}),
    );
    assert_eq!(track_hits["matched"], 1);
    assert_eq!(track_hits["results"][0]["title"], "Paper Lanterns");
    let cover_hits = cli_ok(
        scratch.path(),
        &json!({"action": "search", "root": root, "directory": directory, "has_cover_art": true}),
    );
    assert_eq!(cover_hits["matched"], 2);
    let chapter_hits = cli_ok(
        scratch.path(),
        &json!({"action": "search", "root": root, "directory": directory, "has_chapters": true}),
    );
    assert_eq!(chapter_hits["matched"], 0);
    let codec_hits = cli_ok(
        scratch.path(),
        &json!({"action": "search", "root": root, "directory": directory, "codec": "opus"}),
    );
    assert_eq!(codec_hits["matched"], 1);
    assert_eq!(codec_hits["results"][0]["title"], "Voice of the Harbour");

    // The bitrate window: exactly the files above the threshold.
    let bitrates: Vec<u64> = report["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["bitrate_bps"].as_u64().expect("every row carries a bitrate"))
        .collect();
    let mut sorted = bitrates.clone();
    sorted.sort_unstable();
    let window = cli_ok(
        scratch.path(),
        &json!({
            "action": "search", "root": root, "directory": directory,
            "min_bitrate_bps": sorted[1]
        }),
    );
    assert_eq!(window["matched"], 4);
    let ceiling = cli_ok(
        scratch.path(),
        &json!({
            "action": "search", "root": root, "directory": directory,
            "max_bitrate_bps": sorted[3]
        }),
    );
    assert_eq!(ceiling["matched"], 4);

    // The new sorts: artist and album order (untagged files sort first),
    // track order and bitrate order.
    let by_artist = cli_ok(
        scratch.path(),
        &json!({
            "action": "search", "root": root, "directory": directory,
            "sort": [{"field": "artist", "direction": "asc"}]
        }),
    );
    let artists: Vec<&str> = by_artist["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["artist"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(
        artists,
        ["", "Harbor Light", "Harbor Light", "Harbor Light", "Quay Speakers"]
    );
    let by_track = cli_ok(
        scratch.path(),
        &json!({
            "action": "search", "root": root, "directory": directory,
            "sort": [{"field": "track", "direction": "desc"}]
        }),
    );
    let tracks: Vec<u64> = by_track["results"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|row| row["track_number"].as_u64())
        .collect();
    assert_eq!(tracks, [5, 3, 2]); // descending, the untagged files last
    let compound = cli_ok(scratch.path(), &json!({
        "root": root, "directory": directory, "artist": "Harbor Light",
        "sort": [{"field": "album"}, {"field": "track", "direction": "desc"}]
    }));
    let ordered = compound["results"].as_array().unwrap().iter()
        .map(|row| row["track_number"].as_u64().unwrap()).collect::<Vec<_>>();
    assert_eq!(ordered, [5, 3, 2]);

    // A free-text query still finds the music by its container title.
    let text_hits = cli_ok(
        scratch.path(),
        &json!({"action": "search", "root": root, "directory": directory, "query": "night ferry"}),
    );
    assert_eq!(text_hits["matched"], 1);
    assert_eq!(text_hits["results"][0]["title"], "Night Ferry");
}

#[test]
fn cli_audio_library_refresh_and_field_settings_take_effect() {
    let scratch = ScratchDir::new("audio-refresh");
    let root = scratch.library().to_path_buf();
    let directory = scratch.catalog();
    build_audio_library(&root);
    let studio = scratch.path().join("studio.json");

    // The first index adds every file.
    let first = cli_ok(
        scratch.path(),
        &json!({"action": "index", "root": root, "directory": directory}),
    );
    assert_eq!(first["incremental"]["added"], 5);
    assert_eq!(first["refresh"], "incremental");

    // An untouched library keeps every document.
    let second = cli_ok(
        scratch.path(),
        &json!({"action": "search", "root": root, "directory": directory}),
    );
    assert_eq!(second["incremental"]["added"], 0);
    assert_eq!(second["incremental"]["updated"], 0);
    assert_eq!(second["incremental"]["kept"], 5);

    // refresh=always re-probes every document on every search.
    fs::write(
        &studio,
        r#"{"overrides":{"library.search.refresh":"always"}}"#,
    )
    .unwrap();
    let always = cli_ok(
        scratch.path(),
        &json!({"action": "search", "root": root, "directory": directory}),
    );
    assert_eq!(always["refresh"], "always");
    assert_eq!(always["incremental"]["updated"], 5);
    assert_eq!(always["incremental"]["kept"], 0);

    // A request may override the configured refresh mode back.
    let overridden = cli_ok(
        scratch.path(),
        &json!({
            "action": "search", "root": root, "directory": directory,
            "refresh": "incremental"
        }),
    );
    assert_eq!(overridden["incremental"]["kept"], 5);

    // Narrow refreshes preserve cached information from other groups.
    fs::write(
        &studio,
        r#"{"overrides":{"library.search.refresh":"always","library.search.fields":"technical"}}"#,
    )
    .unwrap();
    let technical = cli_ok(
        scratch.path(),
        &json!({"action": "search", "root": root, "directory": directory}),
    );
    let mp3 = row_by_suffix(&technical, "track03.mp3").clone();
    assert_eq!(mp3["title"], "Kindness");
    assert_eq!(mp3["artist"], "Harbor Light");
    assert_eq!(mp3["album"], "Quiet Harbor Sessions");
    assert_eq!(mp3["track_number"], 3);
    assert_eq!(mp3["has_cover_art"], true);
    assert_eq!(mp3["duration_seconds"], 1); // timing survives
    assert!(mp3["bitrate_bps"].as_u64().is_some());

    // A request may override the configured field selection too.
    let descriptive = cli_ok(
        scratch.path(),
        &json!({
            "action": "search", "root": root, "directory": directory,
            "fields": "descriptive"
        }),
    );
    let mp3 = row_by_suffix(&descriptive, "track03.mp3").clone();
    assert_eq!(mp3["title"], "Kindness");
    assert_eq!(mp3["artist"], "Harbor Light");
    assert_eq!(mp3["track_number"], 3);
    assert_eq!(mp3["duration_seconds"], 1);
    assert_eq!(mp3["bitrate_bps"], row_by_suffix(&technical, "track03.mp3")["bitrate_bps"]);
    let fresh = scratch.path().join("partial-index");
    let query = |fields: &str| cli_ok(scratch.path(), &json!({
        "action": "search", "root": root, "directory": fresh,
        "refresh": "incremental", "fields": fields
    }));
    let partial = query("technical");
    assert!(row_by_suffix(&partial, "track03.mp3")["artist"].is_null());
    let expanded = query("descriptive");
    assert_eq!(expanded["incremental"]["updated"], 5);
    let track = row_by_suffix(&expanded, "track03.mp3");
    assert_eq!(track["artist"], "Harbor Light");
    assert_eq!(track["duration_seconds"], 1);
    assert_eq!(query("technical,descriptive")["incremental"]["kept"], 5);
    cli_ok(scratch.path(), &json!({
        "action": "reindex", "root": root, "directory": fresh, "fields": "technical"
    }));
    assert_eq!(row_by_suffix(&query("technical"), "track03.mp3")["artist"], "Harbor Light");
    let cache = fresh.join("search-index.json");
    let mut legacy: Value = serde_json::from_slice(&fs::read(&cache).unwrap()).unwrap();
    legacy["version"] = 1.into();
    for doc in legacy["documents"].as_array_mut().unwrap() {
        doc.as_object_mut().unwrap().remove("probed");
        doc["collection"] = "Archive".into();
    }
    fs::write(&cache, serde_json::to_vec(&legacy).unwrap()).unwrap();
    let migrated = query("all");
    assert_eq!(migrated["incremental"]["updated"], 5);
    assert_eq!(row_by_suffix(&migrated, "track03.mp3")["collection"], "Archive");
}

#[test]
fn cli_partial_refresh_drops_metadata_from_replaced_audio() {
    let scratch = ScratchDir::new("audio-replacement");
    let path = scratch.library().join("song.flac");
    write_tagged_flac(&path);
    let search = |fields: &str| {
        cli_ok(scratch.path(), &json!({
            "action": "search", "root": scratch.library(), "directory": scratch.catalog(),
            "fields": fields
        }))
    };
    let first = search("all");
    let original = row_by_suffix(&first, "song.flac");
    assert_eq!(original["artist"], "Harbor Light");
    assert_eq!(original["has_cover_art"], true);

    let replacement = flac_encoder::encode_flac_with_comments(
        &tone_track(48_000, 330.0),
        &[("ARTIST".into(), "Quay Speakers".into())],
    )
    .unwrap();
    fs::write(&path, replacement).unwrap();
    let partial = search("technical");
    assert_eq!(partial["incremental"]["updated"], 1);
    let row = row_by_suffix(&partial, "song.flac");
    assert_eq!(row["title"], "song");
    assert_eq!(row["duration_seconds"], 1);
    assert_eq!(row["has_cover_art"], false);
    assert_eq!(row["people"], json!([]));
    assert_eq!(row["codecs"], json!([]));
    for field in ["artist", "album", "composer", "track_number", "genre", "year"] {
        assert!(row[field].is_null(), "{field}: {row}");
    }

    let expanded = search("all");
    assert_eq!(expanded["incremental"]["updated"], 1);
    let row = row_by_suffix(&expanded, "song.flac");
    assert_eq!(row["artist"], "Quay Speakers");
    assert_eq!(row["people"], json!(["Quay Speakers"]));
    assert_eq!(row["codecs"], json!(["flac"]));
    assert_eq!(row["has_cover_art"], false);
}

#[test]
fn served_rpc_reindex_drops_search_matches_for_newly_malformed_audio() {
    let scratch = ScratchDir::new("audio-reindex");
    let root = scratch.library();
    let directory = scratch.catalog();
    let path = root.join("song.flac");
    write_tagged_flac(&path);
    write_untagged_wav(&root.join("neighbor.wav"));
    let harness = ServeHarness::start(scratch.path());
    let search = |request: Value| {
        let reply = harness.call_tool("library_search", json!({"input": request}));
        assert_eq!(reply["isError"], false, "{}", rpc_error_text(&reply));
        reply["structuredContent"].clone()
    };
    let by_artist = json!({
        "action": "search", "root": root, "directory": directory, "artist": "Harbor Light"
    });
    assert_eq!(search(by_artist.clone())["matched"], 1);

    fs::write(&path, b"broken").unwrap();
    let rebuilt = search(json!({"action": "reindex", "root": root, "directory": directory}));
    assert_eq!(rebuilt["documents"], 2);
    assert_eq!(search(by_artist)["matched"], 0);
    let all = search(json!({"action": "search", "root": root, "directory": directory}));
    let row = row_by_suffix(&all, "song.flac");
    assert_eq!(row["title"], "song");
    assert!(row["duration_seconds"].is_null());
    assert!(row["bitrate_bps"].is_null());
    assert_eq!(row["has_cover_art"], false);
    assert_eq!(row["codecs"], json!([]));
    assert_eq!(row_by_suffix(&all, "neighbor.wav")["duration_seconds"], 1);
}

#[test]
fn cli_media_metadata_catalogs_playable_video_audio_and_photos_without_mutation() {
    let scratch = ScratchDir::new("media-catalog");
    let root = scratch.library().to_path_buf();
    fs::create_dir_all(&root).unwrap();
    let photo = root.join("picture.jpg");
    let movie = root.join("sample.mp4");
    let audio = root.join("sample.aac");
    fs::write(&photo, cover_jpeg()).unwrap();
    let mut tags = encode_ilst_text(b"\xa9nam", "Lake crossing");
    tags.extend(encode_ilst_text(b"\xa9com", "River Trio"));
    encode_real_mp4(&movie, 320, 240, 10, 10, *b"eng", Some(*b"spa"), tags);
    let samples = tone_track(48_000, 444.0);
    fs::write(&audio, disc_library::media_pipeline::aac::encode_adts_aac(
        &samples.samples, 2, 48_000, 128
    ).unwrap()).unwrap();
    let before = [&photo, &movie, &audio].map(|path| fs::read(path).unwrap());
    let report = one_file_metadata(&root, &json!({"root": root, "workers": 0}));
    assert_eq!(report["files_ok"], 3, "{report}");
    assert!(report["workers"].as_u64().unwrap() > 0);
    let files = report["files"].as_array().unwrap();
    let aac = files.iter().find(|row| row["container"] == "aac").unwrap();
    assert_eq!(aac["technical"]["sample_rate_hz"], 48000);
    assert_eq!(aac["streams"][0]["channels"], 2);
    assert!(aac["technical"]["duration_seconds"].as_f64().unwrap() >= 1.0);
    let mp4 = files.iter().find(|row| row["container"] == "mp4").unwrap();
    assert_eq!(mp4["technical"]["width"], 320);
    assert_eq!(mp4["technical"]["height"], 240);
    assert!(mp4["streams"].as_array().unwrap().iter().any(|s|
        s["kind"] == "subtitle" && s["language"] == "spa"));
    let tags = one_file_metadata(&movie, &json!({"path": movie, "fields": "descriptive"}));
    assert_eq!(tags["files"][0]["descriptive"]["composer"], "River Trio");
    assert!(tags["files"][0]["technical"].is_null());
    let pictures = cli_ok(scratch.path(), &json!({
        "root": root, "directory": scratch.catalog(), "format": "photo", "resolution": "8x8"
    }));
    assert_eq!(pictures["matched"], 1, "{pictures}");
    assert_eq!(pictures["results"][0]["path"], photo.to_str().unwrap());
    assert_eq!(before, [&photo, &movie, &audio].map(|path| fs::read(path).unwrap()));
}

#[test]
fn cli_media_metadata_extracts_real_audio_and_scopes_read_failures() {
    let scratch = ScratchDir::new("audio-media-metadata");
    let root = scratch.library().to_path_buf();
    build_audio_library(&root);

    // A file that cannot be read: its failure stays scoped to that one file.
    let broken = root.join("broken.mp3");
    fs::write(&broken, b"not audio at all").unwrap();


    let report = one_file_metadata(
        &root,
        &json!({"root": root, "workers": 2}),
    );
    assert_eq!(report["operation"], "media_metadata");
    assert_eq!(report["files_total"], 6);
    assert_eq!(report["files_ok"], 5);
    assert_eq!(report["files_failed"], 1);
    assert_eq!(report["workers"], 2);
    assert_eq!(
        report["fields"],
        json!(["descriptive", "technical", "chapters", "cover_art", "streams"])
    );

    let files = report["files"].as_array().expect("the file list");
    let file_row = |suffix: &str| {
        files
            .iter()
            .find(|entry| entry["path"].as_str().unwrap_or("").ends_with(suffix))
            .unwrap_or_else(|| panic!("no entry for {suffix}"))
            .clone()
    };

    let mp3 = file_row("track03.mp3");
    assert_eq!(mp3["container"], "mp3");
    assert_eq!(mp3["ok"], true);
    assert_eq!(mp3["descriptive"]["title"], "Kindness");
    assert_eq!(mp3["descriptive"]["artist"], "Harbor Light");
    assert_eq!(mp3["descriptive"]["album"], "Quiet Harbor Sessions");
    assert_eq!(mp3["descriptive"]["track_number"], 3);
    assert_eq!(mp3["descriptive"]["track_total"], 12);
    assert_eq!(mp3["descriptive"]["year"], 2023);
    assert_eq!(mp3["cover_art"][0]["mime"], "image/jpeg");
    assert_eq!(mp3["cover_art"][0]["size_bytes"], cover_jpeg().len());
    assert_eq!(mp3["cover_art"][0]["width"], 8);
    assert_eq!(mp3["cover_art"][0]["height"], 8);
    let mp3_duration = mp3["technical"]["duration_seconds"]
        .as_f64()
        .expect("the mp3 duration");
    assert!(mp3_duration > 0.9 && mp3_duration < 1.2, "{mp3_duration}");
    let mp3_streams = mp3["streams"].as_array().expect("the mp3 streams");
    assert_eq!(mp3_streams.len(), 1);
    assert_eq!(mp3_streams[0]["kind"], "audio");
    assert_eq!(mp3_streams[0]["codec"], "mp3");
    assert_eq!(mp3_streams[0]["sample_rate_hz"], 44100);
    assert_eq!(mp3_streams[0]["channels"], 2);

    let flac = file_row("track05.flac");
    assert_eq!(flac["container"], "flac");
    assert_eq!(flac["descriptive"]["title"], "Paper Lanterns");
    assert_eq!(flac["descriptive"]["composer"], "Iris Vale");
    assert_eq!(flac["descriptive"]["track_number"], 5);
    assert_eq!(flac["cover_art"][0]["mime"], "image/jpeg");
    assert_eq!(flac["streams"][0]["codec"], "flac");

    let ogg = file_row("track02.ogg");
    assert_eq!(ogg["container"], "ogg_vorbis");
    assert_eq!(ogg["descriptive"]["title"], "Night Ferry");
    assert_eq!(ogg["streams"][0]["codec"], "vorbis");

    let opus = file_row("voice.opus");
    assert_eq!(opus["container"], "ogg_opus");
    assert_eq!(opus["descriptive"]["title"], "Voice of the Harbour");
    assert_eq!(opus["streams"][0]["codec"], "opus");
    let opus_duration = opus["technical"]["duration_seconds"]
        .as_f64()
        .expect("the opus duration");
    assert!((opus_duration - 1.0).abs() < 0.01, "{opus_duration}");

    let wav = file_row("noise.wav");
    assert_eq!(wav["container"], "wav");
    assert!(wav["descriptive"]["title"].is_null());
    let wav_duration = wav["technical"]["duration_seconds"]
        .as_f64()
        .expect("the wav duration");
    assert!((wav_duration - 1.0).abs() < 0.001, "{wav_duration}");
    assert_eq!(wav["streams"][0]["sample_rate_hz"], 44100);
    assert_eq!(wav["streams"][0]["bit_depth"], 24);

    // The unreadable file failed on its own; the run carried on around it.
    let broken_row = file_row("broken.mp3");
    assert_eq!(broken_row["container"], "mp3");
    assert_eq!(broken_row["ok"], false);
    let errors = broken_row["errors"].as_array().expect("the errors");
    assert_eq!(errors.len(), 1);
    assert!(
        errors[0].as_str().unwrap_or("").contains("media_metadata"),
        "{errors:?}"
    );
    let containers = report["containers"].as_object().expect("the containers");
    assert_eq!(containers["mp3"], 2);
    assert_eq!(containers["flac"], 1);
    assert_eq!(containers["ogg_vorbis"], 1);
    assert_eq!(containers["ogg_opus"], 1);
    assert_eq!(containers["wav"], 1);

    // A single named path extracts exactly that file.
    let single = one_file_metadata(
        &root,
        &json!({"path": root.join("track03.mp3")}),
    );
    assert_eq!(single["files_total"], 1);
    assert_eq!(single["files_ok"], 1);
    assert_eq!(single["files"][0]["descriptive"]["title"], "Kindness");
    assert_eq!(single["path"], root.join("track03.mp3").display().to_string());

    // The field selection narrows what every file carries.
    let technical = one_file_metadata(&root, &json!({"root": root, "fields": "technical"}));
    let entry = technical["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["path"].as_str().unwrap_or("").ends_with("track03.mp3"))
        .expect("the mp3 entry")
        .clone();
    assert!(entry["descriptive"].is_null());
    assert!(entry["cover_art"].is_null());
    assert!(entry["technical"]["duration_seconds"].as_f64().is_some());

    // An unknown field group is refused strictly, and the refusal names it.
    let output = bin_cmd(scratch.path())
        .arg("--media-metadata")
        .arg(json!({"root": root, "fields": "nonsense"}).to_string())
        .output()
        .expect("run disc-library --media-metadata");
    assert!(!output.status.success());
    let refusal = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        refusal.contains("Unknown media metadata field \"nonsense\""),
        "{refusal}"
    );

    // No path at all is refused too.
    let output = bin_cmd(scratch.path())
        .arg("--media-metadata")
        .arg("{}")
        .output()
        .expect("run disc-library --media-metadata");
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("provide a path or a root"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn served_rpc_publishes_media_metadata_and_answers_audio_questions() {
    let scratch = ScratchDir::new("audio-rpc");
    let root = scratch.library().to_path_buf();
    let directory = scratch.catalog();
    build_audio_library(&root);
    let harness = ServeHarness::start(scratch.path());

    // The published tool carries the closed media_metadata schema.
    let tools = harness.list_tools();
    let tool = tools
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "media_metadata")
        .expect("the media_metadata tool is published");
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(schema["properties"]["path"]["type"], "string");
    assert_eq!(schema["properties"]["root"]["type"], "string");
    assert_eq!(schema["properties"]["fields"]["type"], "string");
    assert_eq!(
        schema["properties"]["workers"],
        json!({"type": "integer", "minimum": 0})
    );
    assert_eq!(schema["properties"]["input"]["type"], json!(["object", "string"]));

    // The operation runs over the request surface, in both request forms.
    let rpc = harness.call_tool("media_metadata", json!({"input": {"root": root}}));
    assert_eq!(rpc["isError"], false, "{}", rpc_error_text(&rpc));
    let content = &rpc["structuredContent"];
    assert_eq!(content["operation"], "media_metadata");
    assert_eq!(content["files_total"], 5);
    assert_eq!(content["files_ok"], 5);
    assert_eq!(content["files_failed"], 0);
    let titles: Vec<&str> = content["files"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|entry| entry["descriptive"]["title"].as_str())
        .collect();
    assert_eq!(titles.len(), 4); // the untagged WAV states no title

    let direct = harness.call_tool(
        "media_metadata",
        json!({"path": root.join("track05.flac")}),
    );
    assert_eq!(direct["isError"], false, "{}", rpc_error_text(&direct));
    assert_eq!(direct["structuredContent"]["files_total"], 1);
    assert_eq!(
        direct["structuredContent"]["files"][0]["descriptive"]["composer"],
        "Iris Vale"
    );

    let refused = harness.call_tool("media_metadata", json!({"root": root, "fields": "invalid"}));
    assert_eq!(refused["isError"], true);
    fs::write(root.join("broken.mp4"), b"broken movie").unwrap();
    let mixed = harness.call_tool("media_metadata", json!({"root": root, "workers": 513}));
    assert_eq!(mixed["isError"], false, "{}", rpc_error_text(&mixed));
    assert_eq!(mixed["structuredContent"]["files_ok"], 5);
    assert_eq!(mixed["structuredContent"]["files_failed"], 1);
    assert_eq!(mixed["structuredContent"]["workers"], 513);

    // The search surface answers the new audio questions over the RPC too.
    let search = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "search", "root": root, "directory": directory,
                "artist": "quay speakers"
            }
        }),
    );
    assert_eq!(search["isError"], false, "{}", rpc_error_text(&search));
    assert_eq!(search["structuredContent"]["matched"], 1);
    assert_eq!(
        search["structuredContent"]["results"][0]["title"],
        "Voice of the Harbour"
    );
}

#[test]
fn widget_diagnostics_accepts_the_wider_operations_declaration() {
    let scratch = ScratchDir::new("widget-diagnostics");
    let output = bin_cmd(scratch.path())
        .arg("--widget-diagnostics")
        .output()
        .expect("run --widget-diagnostics");
    assert!(
        output.status.success(),
        "--widget-diagnostics failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn library_search_finds_nfo_only_actor_and_director_credits_via_cli_and_served_rpc_with_scoped_malformed_nfo_failure() {
    let scratch = ScratchDir::new("nfo-only-credits-e2e");
    let root = scratch.path().join("library");
    let directory = scratch.path().join("catalog");
    fs::create_dir_all(&root).unwrap();

    // 1. Existing MKV container carrying real DIRECTOR and ACTOR tags (no NFO).
    let container_mkv = root.join("Container Tagged (2021).mkv");
    fs::write(
        &container_mkv,
        search_mkv(
            "Container Tagged",
            120.0,
            &[
                video_track(1, "V_MPEGH/ISO/HEVC", 1920, 1080),
                audio_track(2, "A_AAC", *b"eng"),
            ],
            &[
                ("DIRECTOR", "Hayao Miyazaki"),
                ("ACTOR", "Chieko Baisho"),
            ],
        ),
    )
    .unwrap();

    // 2. NFO-only movie whose actor and director exist solely in its sibling .nfo file.
    let nfo_only = root.join("Aftersun (2022).mkv");
    fs::write(&nfo_only, b"untagged-mkv-payload").unwrap();
    fs::write(
        nfo_only.with_extension("nfo"),
        r#"<?xml version="1.0" encoding="UTF-8"?>
<movie>
  <title>Aftersun</title>
  <year>2022</year>
  <director>Charlotte Wells</director>
  <actor><name>Paul Mescal</name><role>Calum</role></actor>
  <actor><name>Frankie Corio</name><role>Sophie</role></actor>
</movie>"#,
    )
    .unwrap();

    // 3. Single-movie folder with Kodi movie.nfo sidecar.
    let single_folder = root.join("Anatomy of a Fall (2023)");
    fs::create_dir_all(&single_folder).unwrap();
    let folder_movie = single_folder.join("Anatomy of a Fall (2023).mkv");
    fs::write(&folder_movie, b"untagged-folder-mkv").unwrap();
    fs::write(
        single_folder.join("movie.nfo"),
        "<movie><director>Justine Triet</director><actor><name>Sandra Hüller</name></actor></movie>",
    )
    .unwrap();

    // 4. NFO-backed movie that will receive a user edit via actor_director_tag_search.
    let edited_movie = root.join("Edited Sidecar (2020).mkv");
    fs::write(&edited_movie, b"edited-mkv-payload").unwrap();
    fs::write(
        edited_movie.with_extension("nfo"),
        "<movie><director>Old Sidecar Director</director><actor><name>Old Sidecar Actor</name></actor></movie>",
    )
    .unwrap();

    // 5. Movie paired with a malformed NFO sidecar (must remain a scoped failure).
    let broken_movie = root.join("Malformed Sidecar (2024).mkv");
    fs::write(&broken_movie, b"malformed-nfo-mkv").unwrap();
    fs::write(
        broken_movie.with_extension("nfo"),
        "<movie><director>Corrupted Credit</actor></movie>",
    )
    .unwrap();

    // Apply a user edit to `edited_movie` so we prove user edits take precedence over NFO.
    let edit_out = bin_cmd(scratch.path())
        .args([
            "--actor-director-tag-search",
            "edit_credits",
            &json!({
                "root": root,
                "directory": directory,
                "item": edited_movie,
                "actors": ["User Chosen Actor"],
                "directors": ["User Chosen Director"]
            })
            .to_string(),
        ])
        .output()
        .expect("run edit_credits");
    assert!(
        edit_out.status.success(),
        "edit_credits failed: {}",
        String::from_utf8_lossy(&edit_out.stderr)
    );

    // CLI ordinary success: library.credits.include_nfo defaults to true.
    let cli_actor = cli_shorthand_ok(
        scratch.path(),
        "search",
        &json!({
            "root": root,
            "directory": directory,
            "actor": "Paul Mescal",
            "workers": 3
        }),
    );
    assert_eq!(cli_actor["include_nfo"], true);
    assert_eq!(cli_actor["workers"], 3);
    assert_eq!(cli_actor["matched"], 1);
    assert_eq!(cli_actor["results"][0]["path"], nfo_only.display().to_string());
    assert_eq!(cli_actor["results"][0]["directors"], json!(["Charlotte Wells"]));
    let nfo_errors = cli_actor["nfo_errors"].as_array().unwrap();
    assert_eq!(nfo_errors.len(), 1, "{nfo_errors:?}");
    assert_eq!(nfo_errors[0]["path"], broken_movie.display().to_string());
    assert!(
        nfo_errors[0]["nfo_path"]
            .as_str()
            .unwrap_or("")
            .ends_with("Malformed Sidecar (2024).nfo"),
        "{nfo_errors:?}"
    );

    let cli_director = cli_shorthand_ok(
        scratch.path(),
        "search",
        &json!({
            "root": root,
            "directory": directory,
            "director": "Justine Triet"
        }),
    );
    assert_eq!(cli_director["matched"], 1);
    assert_eq!(cli_director["results"][0]["path"], folder_movie.display().to_string());

    // Role separation: director name must not match actor filter, and vice versa.
    let wrong_role = cli_shorthand_ok(
        scratch.path(),
        "search",
        &json!({
            "root": root,
            "directory": directory,
            "actor": "Charlotte Wells"
        }),
    );
    assert_eq!(wrong_role["matched"], 0);
    let wrong_dir = cli_shorthand_ok(
        scratch.path(),
        "search",
        &json!({
            "root": root,
            "directory": directory,
            "director": "Paul Mescal"
        }),
    );
    assert_eq!(wrong_dir["matched"], 0);

    // Existing container-tagged credits and user edits are preserved.
    let container_match = cli_shorthand_ok(
        scratch.path(),
        "search",
        &json!({
            "root": root,
            "directory": directory,
            "director": "Hayao Miyazaki",
            "actor": "Chieko Baisho"
        }),
    );
    assert_eq!(container_match["matched"], 1);
    assert_eq!(
        container_match["results"][0]["path"],
        container_mkv.display().to_string()
    );

    let stale_sidecar = cli_shorthand_ok(
        scratch.path(),
        "search",
        &json!({
            "root": root,
            "directory": directory,
            "actor": "Old Sidecar Actor"
        }),
    );
    assert_eq!(stale_sidecar["matched"], 0);
    let user_edit_match = cli_shorthand_ok(
        scratch.path(),
        "search",
        &json!({
            "root": root,
            "directory": directory,
            "actor": "User Chosen Actor",
            "director": "User Chosen Director"
        }),
    );
    assert_eq!(user_edit_match["matched"], 1);
    assert_eq!(
        user_edit_match["results"][0]["path"],
        edited_movie.display().to_string()
    );

    // Setting library.credits.include_nfo=false via CLI immediately stops NFO-only hits
    // while keeping container credits and user edits intact and emitting zero NFO errors.
    let set_off = bin_cmd(scratch.path())
        .args(["--settings-set", "library.credits.include_nfo=false"])
        .output()
        .expect("disable library.credits.include_nfo");
    assert!(
        set_off.status.success(),
        "settings-set failed: {}",
        String::from_utf8_lossy(&set_off.stderr)
    );

    let cli_off = cli_shorthand_ok(
        scratch.path(),
        "search",
        &json!({
            "root": root,
            "directory": directory,
            "actor": "Paul Mescal"
        }),
    );
    assert_eq!(cli_off["include_nfo"], false);
    assert_eq!(cli_off["matched"], 0);
    assert_eq!(cli_off["nfo_errors"], json!([]));

    // Container-tagged search still succeeds when include_nfo is disabled.
    let container_off = cli_shorthand_ok(
        scratch.path(),
        "search",
        &json!({
            "root": root,
            "directory": directory,
            "director": "Hayao Miyazaki"
        }),
    );
    assert_eq!(container_off["matched"], 1);

    // Credits already applied/edited still take precedence and remain searchable when include_nfo is disabled.
    let edited_off = cli_shorthand_ok(
        scratch.path(),
        "search",
        &json!({
            "root": root,
            "directory": directory,
            "actor": "User Chosen Actor",
            "director": "User Chosen Director"
        }),
    );
    assert_eq!(edited_off["include_nfo"], false);
    assert_eq!(edited_off["matched"], 1);
    assert_eq!(
        edited_off["results"][0]["path"],
        edited_movie.display().to_string()
    );
    assert_eq!(edited_off["nfo_errors"], json!([]));

    // CLI --library-search --help / -h, --help, and --settings-describe clarify include_nfo=false behavior.
    for flag in ["--help", "-h"] {
        let help_out = bin_cmd(scratch.path())
            .args(["--library-search", flag])
            .output()
            .expect("run --library-search help");
        assert!(
            help_out.status.success(),
            "--library-search {flag} failed: {}",
            String::from_utf8_lossy(&help_out.stderr)
        );
        let text = String::from_utf8_lossy(&help_out.stdout);
        assert!(text.contains("include_nfo"), "{text}");
        assert!(text.contains("stops reading NFO files"), "{text}");
        assert!(text.contains("apply_credits"), "{text}");
        assert!(text.contains("edit_credits"), "{text}");
        assert!(
            text.contains("\n  search        ")
                && text.contains("\n  include_nfo          ")
                && text.contains("\n                       Read sibling")
                && text.contains("\n  library.credits.include_nfo    ")
                && text.contains("\n                                 reading NFO files")
                && text.contains("\n  --library-search '"),
            "--library-search {flag} must preserve section indentation:\n{text}"
        );
    }
    let global_help = bin_cmd(scratch.path())
        .arg("--help")
        .output()
        .expect("run --help");
    assert!(global_help.status.success());
    let global_help_text = String::from_utf8_lossy(&global_help.stdout);
    assert!(
        global_help_text.contains("include_nfo=false stops reading NFO files"),
        "global --help must clarify include_nfo=false"
    );
    let settings_desc = bin_cmd(scratch.path())
        .arg("--settings-describe")
        .output()
        .expect("run --settings-describe");
    assert!(settings_desc.status.success());
    let settings_desc_text = String::from_utf8_lossy(&settings_desc.stdout);
    assert!(
        settings_desc_text.contains("library.credits.include_nfo")
            && settings_desc_text.contains("stops reading NFO files"),
        "settings-describe must clarify library.credits.include_nfo"
    );

    // Re-enable library.credits.include_nfo=true for served RPC checks.
    let set_on = bin_cmd(scratch.path())
        .args(["--settings-set", "library.credits.include_nfo=true"])
        .output()
        .expect("re-enable library.credits.include_nfo");
    assert!(set_on.status.success());

    // Served RPC E2E: schema advertises include_nfo, ordinary success + scoped failure pass.
    let harness = ServeHarness::start(scratch.path());
    let tools = harness.list_tools();
    let lib_tool = tools
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "library_search")
        .expect("library_search published");
    assert_eq!(
        lib_tool["inputSchema"]["properties"]["include_nfo"]["type"],
        json!(["boolean", "null"])
    );
    let rpc_include_nfo_desc = lib_tool["inputSchema"]["properties"]["include_nfo"]["description"]
        .as_str()
        .expect("library_search include_nfo RPC schema description");
    assert!(
        rpc_include_nfo_desc.contains("stops reading NFO files")
            && rpc_include_nfo_desc.contains("apply_credits")
            && rpc_include_nfo_desc.contains("edit_credits"),
        "served RPC include_nfo description must clarify applied credits precedence: {rpc_include_nfo_desc}"
    );

    let rpc_director = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "search",
                "root": root,
                "directory": directory,
                "director": "Charlotte Wells",
                "workers": 2
            }
        }),
    );
    assert_eq!(rpc_director["isError"], false, "{}", rpc_error_text(&rpc_director));
    let body = &rpc_director["structuredContent"];
    assert_eq!(body["include_nfo"], true);
    assert_eq!(body["workers"], 2);
    assert_eq!(body["matched"], 1);
    assert_eq!(body["results"][0]["actors"], json!(["Paul Mescal", "Frankie Corio"]));
    assert_eq!(body["nfo_errors"].as_array().unwrap().len(), 1);
    assert_eq!(body["nfo_errors"][0]["path"], broken_movie.display().to_string());

    // Per-request include_nfo: false override works over served RPC too.
    let rpc_override_off = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "search",
                "root": root,
                "directory": directory,
                "director": "Charlotte Wells",
                "include_nfo": false
            }
        }),
    );
    assert_eq!(
        rpc_override_off["isError"],
        false,
        "{}",
        rpc_error_text(&rpc_override_off)
    );
    assert_eq!(rpc_override_off["structuredContent"]["include_nfo"], false);
    assert_eq!(rpc_override_off["structuredContent"]["matched"], 0);
    assert_eq!(rpc_override_off["structuredContent"]["nfo_errors"], json!([]));

    // Over served RPC too, include_nfo: false keeps credits already applied/edited.
    let rpc_edited_when_off = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "search",
                "root": root,
                "directory": directory,
                "actor": "User Chosen Actor",
                "director": "User Chosen Director",
                "include_nfo": false
            }
        }),
    );
    assert_eq!(
        rpc_edited_when_off["isError"],
        false,
        "{}",
        rpc_error_text(&rpc_edited_when_off)
    );
    assert_eq!(rpc_edited_when_off["structuredContent"]["include_nfo"], false);
    assert_eq!(rpc_edited_when_off["structuredContent"]["matched"], 1);
    assert_eq!(
        rpc_edited_when_off["structuredContent"]["results"][0]["path"],
        edited_movie.display().to_string()
    );
    assert_eq!(rpc_edited_when_off["structuredContent"]["nfo_errors"], json!([]));

    // Scoped failure isolation: the malformed-NFO file stays findable by title, and
    // invalid include_nfo type is cleanly refused without breaking subsequent requests.
    let rpc_bad_type = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "search",
                "root": root,
                "directory": directory,
                "include_nfo": "yes"
            }
        }),
    );
    assert_eq!(rpc_bad_type["isError"], true);

    let rpc_still_healthy = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "search",
                "root": root,
                "directory": directory,
                "query": "Malformed Sidecar"
            }
        }),
    );
    assert_eq!(
        rpc_still_healthy["isError"],
        false,
        "{}",
        rpc_error_text(&rpc_still_healthy)
    );
    assert_eq!(rpc_still_healthy["structuredContent"]["matched"], 1);
    assert_eq!(
        rpc_still_healthy["structuredContent"]["results"][0]["path"],
        broken_movie.display().to_string()
    );
}

#[test]
fn library_search_saved_searches_persist_and_restore_include_nfo_via_cli_and_served_rpc() {
    let scratch = ScratchDir::new("nfo-saved-searches-e2e");
    let root = scratch.path().join("library");
    let directory = scratch.path().join("catalog");
    fs::create_dir_all(&root).unwrap();

    // 1. Real MKV carrying embedded DIRECTOR and ACTOR tags (no NFO).
    let container_mkv = root.join("Container Classic (2021).mkv");
    fs::write(
        &container_mkv,
        search_mkv(
            "Container Classic",
            118.0,
            &[
                video_track(1, "V_MPEGH/ISO/HEVC", 1920, 1080),
                audio_track(2, "A_AAC", *b"eng"),
            ],
            &[
                ("DIRECTOR", "Hayao Miyazaki"),
                ("ACTOR", "Chieko Baisho"),
            ],
        ),
    )
    .unwrap();

    // 2. NFO-only movie whose credits exist solely in its sibling .nfo file.
    let nfo_only = root.join("Aftersun (2022).mkv");
    fs::write(&nfo_only, b"untagged-aftersun-mkv").unwrap();
    fs::write(
        nfo_only.with_extension("nfo"),
        r#"<?xml version="1.0" encoding="UTF-8"?>
<movie>
  <title>Aftersun</title>
  <year>2022</year>
  <director>Charlotte Wells</director>
  <actor><name>Paul Mescal</name><role>Calum</role></actor>
</movie>"#,
    )
    .unwrap();

    // 3. Movie with a malformed NFO sidecar (scoped failure).
    let broken_movie = root.join("Corrupt Sidecar (2024).mkv");
    fs::write(&broken_movie, b"corrupt-sidecar-mkv").unwrap();
    fs::write(
        broken_movie.with_extension("nfo"),
        "<movie><director>Bad XML</actor></movie>",
    )
    .unwrap();

    // Save searches via CLI with include_nfo=true, include_nfo=false, and omitted.
    let saved_true = cli_ok(
        scratch.path(),
        &json!({
            "action": "save",
            "name": "NFO Included",
            "actor": "Paul Mescal",
            "include_nfo": true
        }),
    );
    assert_eq!(saved_true["query"]["include_nfo"], true);

    let saved_false = cli_shorthand_ok(
        scratch.path(),
        "save",
        &json!({
            "name": "NFO Excluded",
            "actor": "Paul Mescal",
            "include_nfo": false
        }),
    );
    assert_eq!(saved_false["query"]["include_nfo"], false);

    let saved_container_false = cli_ok(
        scratch.path(),
        &json!({
            "action": "save",
            "name": "Container Only",
            "director": "Hayao Miyazaki",
            "include_nfo": false
        }),
    );
    assert_eq!(saved_container_false["query"]["include_nfo"], false);

    let saved_default = cli_ok(
        scratch.path(),
        &json!({
            "action": "save",
            "name": "Follow Setting",
            "actor": "Paul Mescal"
        }),
    );
    assert!(saved_default["query"].get("include_nfo").is_none());

    // Reload via list_saved and verify persisted include_nfo states.
    let listed = cli_ok(scratch.path(), &json!({"action": "list_saved"}));
    let searches = listed["searches"].as_array().unwrap();
    assert_eq!(searches.len(), 4);
    assert_eq!(searches[0]["query"]["include_nfo"], true);
    assert_eq!(searches[1]["query"]["include_nfo"], false);
    assert_eq!(searches[2]["query"]["include_nfo"], false);
    assert!(searches[3]["query"].get("include_nfo").is_none());

    // With default runtime setting (library.credits.include_nfo=true):
    // - "NFO Excluded" restores false, excludes NFO-only credits, zero NFO errors.
    let run_false = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "saved": "NFO Excluded",
            "root": root,
            "directory": directory,
            "workers": 2
        }),
    );
    assert_eq!(run_false["include_nfo"], false);
    assert_eq!(run_false["query"]["include_nfo"], false);
    assert_eq!(run_false["matched"], 0);
    assert_eq!(run_false["nfo_errors"], json!([]));
    assert_eq!(run_false["workers"], 2);

    // - "Container Only" restores false and still finds container-tagged MKV.
    let run_container = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "saved": "Container Only",
            "root": root,
            "directory": directory
        }),
    );
    assert_eq!(run_container["include_nfo"], false);
    assert_eq!(run_container["matched"], 1);
    assert_eq!(
        run_container["results"][0]["path"],
        container_mkv.display().to_string()
    );

    // Disable library.credits.include_nfo globally via CLI settings.
    let set_off = bin_cmd(scratch.path())
        .args(["--settings-set", "library.credits.include_nfo=false"])
        .output()
        .expect("set library.credits.include_nfo=false");
    assert!(set_off.status.success());

    // - "NFO Included" STILL restores true even when runtime setting is false!
    let run_true_setting_off = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "saved": "NFO Included",
            "root": root,
            "directory": directory,
            "workers": 3
        }),
    );
    assert_eq!(run_true_setting_off["include_nfo"], true);
    assert_eq!(run_true_setting_off["query"]["include_nfo"], true);
    assert_eq!(run_true_setting_off["matched"], 1);
    assert_eq!(
        run_true_setting_off["results"][0]["path"],
        nfo_only.display().to_string()
    );
    assert_eq!(run_true_setting_off["nfo_errors"].as_array().unwrap().len(), 1);
    assert_eq!(run_true_setting_off["workers"], 3);

    // - "Follow Setting" inherits runtime setting=false.
    let run_default_setting_off = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "saved": "Follow Setting",
            "root": root,
            "directory": directory
        }),
    );
    assert_eq!(run_default_setting_off["include_nfo"], false);
    assert_eq!(run_default_setting_off["matched"], 0);

    // - Saving a new search omitting include_nfo while setting=false must NOT bake false into it.
    let saved_no_leak = cli_ok(
        scratch.path(),
        &json!({
            "action": "save",
            "name": "No Setting Leak",
            "director": "Charlotte Wells"
        }),
    );
    assert!(
        saved_no_leak["query"].get("include_nfo").is_none(),
        "omitting include_nfo on save must not leak runtime setting: {saved_no_leak}"
    );

    // Invalid values on CLI save and saved search apply are cleanly rejected.
    for bad in [
        json!({"action": "save", "name": "BadStr", "actor": "Paul", "include_nfo": "yes"}),
        json!({"action": "save", "name": "BadNum", "actor": "Paul", "include_nfo": 1}),
        json!({"action": "save", "name": "BadNested", "filters": {"include_nfo": "false"}}),
        json!({"action": "search", "saved": "NFO Included", "root": root, "directory": directory, "include_nfo": "bad"}),
    ] {
        let err = cli_err(scratch.path(), &bad);
        assert!(
            err.contains("include_nfo"),
            "expected include_nfo rejection for {bad}, got: {err}"
        );
    }

    // Legacy saved search file omitting include_nfo loads and inherits runtime setting cleanly.
    let saved_file = scratch.path().join("library-search.json");
    fs::write(
        &saved_file,
        json!({
            "version": 1,
            "searches": [
                { "name": "Legacy Saved", "query": { "director": "Charlotte Wells" } }
            ]
        })
        .to_string(),
    )
    .unwrap();
    let legacy_off = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "saved": "Legacy Saved",
            "root": root,
            "directory": directory
        }),
    );
    assert_eq!(legacy_off["include_nfo"], false);
    assert_eq!(legacy_off["matched"], 0);

    let set_on = bin_cmd(scratch.path())
        .args(["--settings-set", "library.credits.include_nfo=true"])
        .output()
        .expect("set library.credits.include_nfo=true");
    assert!(set_on.status.success());

    let legacy_on = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "saved": "Legacy Saved",
            "root": root,
            "directory": directory
        }),
    );
    assert_eq!(legacy_on["include_nfo"], true);
    assert_eq!(legacy_on["matched"], 1);
    assert_eq!(
        legacy_on["results"][0]["path"],
        nfo_only.display().to_string()
    );

    // Served RPC E2E: save true & false, reload via list_saved, apply, override, and reject invalid input.
    let harness = ServeHarness::start(scratch.path());
    let rpc_save_off = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "save",
                "name": "RPC NFO Off",
                "director": "Charlotte Wells",
                "include_nfo": false
            }
        }),
    );
    assert_eq!(rpc_save_off["isError"], false, "{}", rpc_error_text(&rpc_save_off));
    assert_eq!(rpc_save_off["structuredContent"]["query"]["include_nfo"], false);

    let rpc_save_on = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "save",
                "name": "RPC NFO On",
                "director": "Charlotte Wells",
                "include_nfo": true
            }
        }),
    );
    assert_eq!(rpc_save_on["isError"], false, "{}", rpc_error_text(&rpc_save_on));
    assert_eq!(rpc_save_on["structuredContent"]["query"]["include_nfo"], true);

    let rpc_list = harness.call_tool("library_search", json!({"input": {"action": "list_saved"}}));
    assert_eq!(rpc_list["isError"], false, "{}", rpc_error_text(&rpc_list));
    let rpc_searches = rpc_list["structuredContent"]["searches"].as_array().unwrap();
    assert!(rpc_searches
        .iter()
        .any(|s| s["name"] == "RPC NFO Off" && s["query"]["include_nfo"] == false));
    assert!(rpc_searches
        .iter()
        .any(|s| s["name"] == "RPC NFO On" && s["query"]["include_nfo"] == true));
    assert!(rpc_searches
        .iter()
        .any(|s| s["name"] == "Legacy Saved" && s["query"].get("include_nfo").is_none()));

    let rpc_apply_off = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "search",
                "saved": "RPC NFO Off",
                "root": root,
                "directory": directory
            }
        }),
    );
    assert_eq!(
        rpc_apply_off["isError"],
        false,
        "{}",
        rpc_error_text(&rpc_apply_off)
    );
    assert_eq!(rpc_apply_off["structuredContent"]["include_nfo"], false);
    assert_eq!(rpc_apply_off["structuredContent"]["matched"], 0);
    assert_eq!(rpc_apply_off["structuredContent"]["nfo_errors"], json!([]));

    let rpc_apply_on = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "search",
                "saved": "RPC NFO On",
                "root": root,
                "directory": directory
            }
        }),
    );
    assert_eq!(
        rpc_apply_on["isError"],
        false,
        "{}",
        rpc_error_text(&rpc_apply_on)
    );
    assert_eq!(rpc_apply_on["structuredContent"]["include_nfo"], true);
    assert_eq!(rpc_apply_on["structuredContent"]["matched"], 1);
    assert_eq!(
        rpc_apply_on["structuredContent"]["nfo_errors"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // Per-request override over RPC beats stored saved value for that request only.
    let rpc_override = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "search",
                "saved": "RPC NFO Off",
                "root": root,
                "directory": directory,
                "include_nfo": true
            }
        }),
    );
    assert_eq!(
        rpc_override["isError"],
        false,
        "{}",
        rpc_error_text(&rpc_override)
    );
    assert_eq!(rpc_override["structuredContent"]["include_nfo"], true);
    assert_eq!(rpc_override["structuredContent"]["matched"], 1);

    // Scoped failure isolation over RPC: invalid include_nfo on save is rejected without
    // disrupting subsequent RPC requests.
    let rpc_bad = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "save",
                "name": "RPC Bad",
                "include_nfo": "yes"
            }
        }),
    );
    assert_eq!(rpc_bad["isError"], true);

    let rpc_after_bad = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "search",
                "saved": "Legacy Saved",
                "root": root,
                "directory": directory
            }
        }),
    );
    assert_eq!(
        rpc_after_bad["isError"],
        false,
        "{}",
        rpc_error_text(&rpc_after_bad)
    );
    assert_eq!(rpc_after_bad["structuredContent"]["matched"], 1);
}

#[test]
fn library_search_streams_over_16_mib_nfo_sidecar_for_direct_and_saved_searches_via_cli_and_served_rpc() {
    use std::io::BufWriter;

    let scratch = ScratchDir::new("nfo-over-16-mib-e2e");
    let root = scratch.path().join("library");
    let directory = scratch.path().join("catalog");
    fs::create_dir_all(&root).unwrap();

    // 1. Real MKV with video/audio tracks and NO embedded actor/director tags,
    // paired with a valid XML NFO sidecar larger than 16 MiB whose credits sit
    // after the 16 MiB mark.
    let large_mkv = root.join("Streaming Epic (2025).mkv");
    fs::write(
        &large_mkv,
        search_mkv(
            "Streaming Epic",
            142.0,
            &[
                video_track(1, "V_MPEGH/ISO/HEVC", 1920, 1080),
                audio_track(2, "A_AAC", *b"eng"),
            ],
            &[],
        ),
    )
    .unwrap();
    let large_nfo = large_mkv.with_extension("nfo");
    {
        let mut w = BufWriter::new(fs::File::create(&large_nfo).unwrap());
        w.write_all(
            b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<movie>\n  <title>Streaming Epic</title>\n  <year>2025</year>\n  <plot>",
        )
        .unwrap();
        let filler = vec![b'S'; 64 * 1024];
        for _ in 0..272 {
            w.write_all(&filler).unwrap();
        }
        w.write_all(
            b"</plot>\n  <director>Chloe Zhao</director>\n  <actor><name>Frances McDormand</name><role>Fern</role></actor>\n</movie>\n",
        )
        .unwrap();
        w.flush().unwrap();
    }
    let nfo_bytes = fs::metadata(&large_nfo).unwrap().len();
    assert!(
        nfo_bytes > 16 * 1024 * 1024,
        "E2E fixture NFO must exceed 16 MiB, got {nfo_bytes} bytes"
    );

    // 2. Real MKV with a malformed NFO sidecar (scoped failure only).
    let broken_mkv = root.join("Malformed Sidecar (2025).mkv");
    fs::write(
        &broken_mkv,
        search_mkv(
            "Malformed Sidecar",
            95.0,
            &[
                video_track(1, "V_MPEGH/ISO/HEVC", 1280, 720),
                audio_track(2, "A_AAC", *b"eng"),
            ],
            &[],
        ),
    )
    .unwrap();
    fs::write(
        broken_mkv.with_extension("nfo"),
        "<movie><director>Malformed</actor></movie>",
    )
    .unwrap();

    // Direct CLI library_search matches the >16 MiB NFO sidecar by actor and director
    // while reporting ONLY the malformed sibling in nfo_errors.
    let cli_actor = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "actor": "Frances McDormand",
            "include_nfo": true,
            "workers": 2
        }),
    );
    assert_eq!(cli_actor["include_nfo"], true);
    assert_eq!(cli_actor["matched"], 1);
    assert_eq!(
        cli_actor["results"][0]["path"],
        large_mkv.display().to_string()
    );
    assert_eq!(cli_actor["results"][0]["directors"], json!(["Chloe Zhao"]));
    let cli_errs = cli_actor["nfo_errors"].as_array().unwrap();
    assert_eq!(cli_errs.len(), 1);
    assert_eq!(cli_errs[0]["path"], broken_mkv.display().to_string());

    let cli_director = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "director": "Chloe Zhao",
            "include_nfo": true
        }),
    );
    assert_eq!(cli_director["matched"], 1);
    assert_eq!(
        cli_director["results"][0]["path"],
        large_mkv.display().to_string()
    );

    // Connected actor_director_tag_search CLI also streams the >16 MiB sidecar.
    let tag_out = bin_cmd(scratch.path())
        .args([
            "--actor-director-tag-search",
            "search",
            &json!({
                "root": root,
                "directory": directory,
                "actor": "Frances McDormand",
                "include_nfo": true
            })
            .to_string(),
        ])
        .output()
        .expect("run actor_director_tag_search");
    assert!(
        tag_out.status.success(),
        "actor_director_tag_search failed: {}",
        String::from_utf8_lossy(&tag_out.stderr)
    );
    let tag_json: Value = serde_json::from_slice(&tag_out.stdout).unwrap();
    assert_eq!(tag_json["matched"], 1);
    assert_eq!(
        tag_json["results"][0]["path"],
        large_mkv.display().to_string()
    );
    assert_eq!(tag_json["nfo_errors"].as_array().unwrap().len(), 1);
    assert_eq!(
        tag_json["nfo_errors"][0]["path"],
        broken_mkv.display().to_string()
    );

    // Saved search with include_nfo: true matches the >16 MiB NFO sidecar even when
    // global library.credits.include_nfo is disabled.
    let saved_on = cli_ok(
        scratch.path(),
        &json!({
            "action": "save",
            "name": "Over 16MiB NFO",
            "director": "Chloe Zhao",
            "include_nfo": true
        }),
    );
    assert_eq!(saved_on["query"]["include_nfo"], true);

    let set_off = bin_cmd(scratch.path())
        .args(["--settings-set", "library.credits.include_nfo=false"])
        .output()
        .expect("disable library.credits.include_nfo");
    assert!(set_off.status.success());

    let cli_saved = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "saved": "Over 16MiB NFO",
            "root": root,
            "directory": directory
        }),
    );
    assert_eq!(cli_saved["include_nfo"], true);
    assert_eq!(cli_saved["matched"], 1);
    assert_eq!(
        cli_saved["results"][0]["path"],
        large_mkv.display().to_string()
    );
    assert_eq!(cli_saved["nfo_errors"].as_array().unwrap().len(), 1);
    assert_eq!(
        cli_saved["nfo_errors"][0]["path"],
        broken_mkv.display().to_string()
    );

    // Served RPC E2E: both direct and saved searches match the >16 MiB NFO sidecar
    // and isolate only the malformed sidecar.
    let harness = ServeHarness::start(scratch.path());
    let rpc_saved = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "search",
                "saved": "Over 16MiB NFO",
                "root": root,
                "directory": directory
            }
        }),
    );
    assert_eq!(
        rpc_saved["isError"],
        false,
        "{}",
        rpc_error_text(&rpc_saved)
    );
    assert_eq!(rpc_saved["structuredContent"]["include_nfo"], true);
    assert_eq!(rpc_saved["structuredContent"]["matched"], 1);
    assert_eq!(
        rpc_saved["structuredContent"]["results"][0]["path"],
        large_mkv.display().to_string()
    );
    let rpc_errs = rpc_saved["structuredContent"]["nfo_errors"]
        .as_array()
        .unwrap();
    assert_eq!(rpc_errs.len(), 1);
    assert_eq!(rpc_errs[0]["path"], broken_mkv.display().to_string());
}

#[test]
fn library_search_reports_scoped_nfo_error_for_malformed_xml_name_via_cli_and_served_rpc() {
    let scratch = ScratchDir::new("nfo-malformed-xml-name-e2e");
    let root = scratch.path().join("library");
    let directory = scratch.path().join("catalog");
    fs::create_dir_all(&root).unwrap();

    // Real MKV paired with an NFO whose element name starts with U+200B (invalid XML 1.0 NameStartChar).
    let bad_name_mkv = root.join("Bad Xml Name (2025).mkv");
    fs::write(
        &bad_name_mkv,
        search_mkv(
            "Bad Xml Name",
            100.0,
            &[
                video_track(1, "V_MPEGH/ISO/HEVC", 1280, 720),
                audio_track(2, "A_AAC", *b"eng"),
            ],
            &[],
        ),
    )
    .unwrap();
    fs::write(
        bad_name_mkv.with_extension("nfo"),
        "<movie><\u{200B}actor><name>Ghost Person</name></\u{200B}actor></movie>",
    )
    .unwrap();

    // Real MKV paired with a valid Unicode-named XML NFO sidecar.
    let valid_mkv = root.join("Valid Unicode Xml (2025).mkv");
    fs::write(
        &valid_mkv,
        search_mkv(
            "Valid Unicode Xml",
            112.0,
            &[
                video_track(1, "V_MPEGH/ISO/HEVC", 1920, 1080),
                audio_track(2, "A_AAC", *b"eng"),
            ],
            &[],
        ),
    )
    .unwrap();
    fs::write(
        valid_mkv.with_extension("nfo"),
        "<movie><\u{00C9}tiquette>ok</\u{00C9}tiquette><director>C\u{00E9}line Sciamma</director><actor><name>No\u{00E9}mie Merlant</name></actor></movie>",
    )
    .unwrap();

    // CLI library_search reports scoped nfo_errors for malformed name without failing the valid sibling.
    let cli_ghost = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "actor": "Ghost Person",
            "include_nfo": true
        }),
    );
    assert_eq!(cli_ghost["include_nfo"], true);
    assert_eq!(cli_ghost["matched"], 0);
    let cli_errs = cli_ghost["nfo_errors"].as_array().unwrap();
    assert_eq!(cli_errs.len(), 1);
    assert_eq!(cli_errs[0]["path"], bad_name_mkv.display().to_string());
    assert!(cli_errs[0]["error"]
        .as_str()
        .unwrap_or("")
        .contains("Invalid XML name"));

    let cli_valid = cli_ok(
        scratch.path(),
        &json!({
            "action": "search",
            "root": root,
            "directory": directory,
            "actor": "No\u{00E9}mie Merlant",
            "include_nfo": true
        }),
    );
    assert_eq!(cli_valid["matched"], 1);
    assert_eq!(
        cli_valid["results"][0]["path"],
        valid_mkv.display().to_string()
    );
    assert_eq!(cli_valid["nfo_errors"].as_array().unwrap().len(), 1);
    assert_eq!(
        cli_valid["nfo_errors"][0]["path"],
        bad_name_mkv.display().to_string()
    );

    // Connected actor_director_tag_search CLI also reports the scoped malformed-name error.
    let tag_out = bin_cmd(scratch.path())
        .args([
            "--actor-director-tag-search",
            "search",
            &json!({
                "root": root,
                "directory": directory,
                "actor": "No\u{00E9}mie Merlant",
                "include_nfo": true
            })
            .to_string(),
        ])
        .output()
        .expect("run actor_director_tag_search");
    assert!(
        tag_out.status.success(),
        "actor_director_tag_search failed: {}",
        String::from_utf8_lossy(&tag_out.stderr)
    );
    let tag_json: Value = serde_json::from_slice(&tag_out.stdout).unwrap();
    assert_eq!(tag_json["matched"], 1);
    assert_eq!(
        tag_json["results"][0]["path"],
        valid_mkv.display().to_string()
    );
    assert_eq!(tag_json["nfo_errors"].as_array().unwrap().len(), 1);
    assert_eq!(
        tag_json["nfo_errors"][0]["path"],
        bad_name_mkv.display().to_string()
    );

    // Served RPC library_search returns the exact same scoped nfo_errors.
    let harness = ServeHarness::start(scratch.path());
    let rpc_resp = harness.call_tool(
        "library_search",
        json!({
            "input": {
                "action": "search",
                "root": root,
                "directory": directory,
                "actor": "Ghost Person",
                "include_nfo": true
            }
        }),
    );
    assert_eq!(rpc_resp["isError"], false, "{}", rpc_error_text(&rpc_resp));
    assert_eq!(rpc_resp["structuredContent"]["include_nfo"], true);
    assert_eq!(rpc_resp["structuredContent"]["matched"], 0);
    let rpc_errs = rpc_resp["structuredContent"]["nfo_errors"]
        .as_array()
        .unwrap();
    assert_eq!(rpc_errs.len(), 1);
    assert_eq!(rpc_errs[0]["path"], bad_name_mkv.display().to_string());
    assert!(rpc_errs[0]["error"]
        .as_str()
        .unwrap_or("")
        .contains("Invalid XML name"));
}
