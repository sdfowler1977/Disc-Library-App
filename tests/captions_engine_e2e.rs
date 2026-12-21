//! End-to-end tests for the captions engine.
//!
//! Every test drives the compiled `disc-library` binary: caption work through
//! the `--captions` command line and the same work over the `--serve` JSON-RPC
//! endpoint, against real SRT, WebVTT and ASS/SSA files and a real MP4 whose
//! H.264 pictures carry CEA-608 and CEA-708 caption data in their supplemental
//! enhancement information. The settings are changed at runtime between runs,
//! and every file the engine writes is read back and parsed with the shipped
//! engine before it is judged.

#[path = "../src/captions_engine.rs"]
mod captions_engine;
#[path = "../src/overrides.rs"]
pub mod overrides;
#[path = "../src/media_pipeline/types.rs"]
mod types;
#[path = "../src/media_pipeline/metadata.rs"]
mod metadata;
#[path = "../src/media_pipeline/compute.rs"]
mod compute;
#[path = "../src/media_pipeline/h264_cabac.rs"]
mod h264_cabac;
#[path = "../src/media_pipeline/h264_deblock.rs"]
mod h264_deblock;
#[path = "../src/media_pipeline/h264.rs"]
mod h264;
#[path = "../src/media_pipeline/mp4.rs"]
mod mp4;
mod media_pipeline {
    pub(crate) use crate::{compute, h264, types};
}

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use compute::ComputeTopology;
use h264::RealH264Encoder;
use mp4::Mp4Writer;
use types::{MediaTags, MemoryPolicy};

// ---------------------------------------------------------------------------
// The caption fixtures.
// ---------------------------------------------------------------------------

/// The four languages every fixture carries, so a conversion is only judged
/// finished when every one of them survives.
const LANGUAGES: [&str; 4] = [
    "Hello there, this is the English track.",
    "Bonjour, ceci est la piste française.",
    "Guten Tag, dies ist die deutsche Spur.",
    "こんにちは、これは日本語のトラックです。",
];

/// A line long enough that the layout pass has to break it, measured against
/// the safe area of the picture.
const LONG_LINE: &str = "The quick brown fox jumps over the lazy dog while the engine \
measures the safe area of the picture and wraps every line of the caption text to the \
width the operator chose for this run.";

/// The timings every fixture uses: the first two cues overlap, and the last cue
/// is the long one.
const BLOCKS: [(&str, &str, &str); 5] = [
    ("00:00:01,000", "00:00:04,000", LANGUAGES[0]),
    ("00:00:03,500", "00:00:06,250", LANGUAGES[1]),
    ("00:00:08,000", "00:00:11,000", LANGUAGES[2]),
    ("00:00:14,000", "00:00:17,000", LANGUAGES[3]),
    ("00:00:20,000", "00:00:24,000", LONG_LINE),
];

/// The same timings written in the WebVTT clock, which counts milliseconds.
const VTT_BLOCKS: [(&str, &str, &str); 5] = [
    ("00:00:01.000", "00:00:04.000", LANGUAGES[0]),
    ("00:00:03.500", "00:00:06.250", LANGUAGES[1]),
    ("00:00:08.000", "00:00:11.000", LANGUAGES[2]),
    ("00:00:14.000", "00:00:17.000", LANGUAGES[3]),
    ("00:00:20.000", "00:00:24.000", LONG_LINE),
];

/// The same timings written in the ASS clock, which counts centiseconds.
const ASS_BLOCKS: [(&str, &str, &str); 5] = [
    ("0:00:01.00", "0:00:04.00", LANGUAGES[0]),
    ("0:00:03.50", "0:00:06.25", LANGUAGES[1]),
    ("0:00:08.00", "0:00:11.00", LANGUAGES[2]),
    ("0:00:14.00", "0:00:17.00", LANGUAGES[3]),
    ("0:00:20.00", "0:00:24.00", LONG_LINE),
];

/// A real SubRip document carrying the five cues.
fn srt_fixture() -> String {
    let mut out = String::new();
    for (index, (start, end, text)) in BLOCKS.iter().enumerate() {
        out.push_str(&format!("{}\n{} --> {}\n{}\n\n", index + 1, start, end, text));
    }
    out
}

/// A real WebVTT document carrying the same five cues.
fn vtt_fixture() -> String {
    let mut out = String::new();
    out.push_str("WEBVTT\n\n");
    for (start, end, text) in VTT_BLOCKS {
        out.push_str(&format!("{start} --> {end}\n{text}\n\n"));
    }
    out
}

/// A real ASS/SSA document carrying the same five cues on two styles, plus a
/// comment record a same-format rewrite has to keep.
fn ass_fixture() -> String {
    let mut out = String::new();
    out.push_str("[Script Info]\n");
    out.push_str("Title: Lane captions\n");
    out.push_str("ScriptType: v4.00+\n");
    out.push_str("PlayResX: 1280\n");
    out.push_str("PlayResY: 720\n");
    out.push_str("WrapStyle: 0\n\n");
    out.push_str("[V4+ Styles]\n");
    out.push_str("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, \
OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, \
Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n");
    out.push_str("Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,1,2,20,20,20,1\n");
    out.push_str("Style: French,Georgia,44,&H00FFFF80,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,20,20,20,1\n\n");
    out.push_str("[Events]\n");
    out.push_str("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n");
    for (index, (start, end, text)) in ASS_BLOCKS.iter().enumerate() {
        let style = if index % 2 == 0 { "Default" } else { "French" };
        out.push_str(&format!("Dialogue: 0,{start},{end},{style},,0,0,0,,{text}\n"));
    }
    out.push_str("Comment: 0,0:00:30.00,0:00:31.00,Default,,0,0,0,,a note the document keeps\n");
    out
}

/// Write the three caption fixtures into `dir` and return their paths.
fn write_caption_fixtures(dir: &Path) -> [PathBuf; 3] {
    let srt = dir.join("captions.srt");
    let vtt = dir.join("captions.vtt");
    let ass = dir.join("captions.ass");
    fs::write(&srt, srt_fixture()).unwrap();
    fs::write(&vtt, vtt_fixture()).unwrap();
    fs::write(&ass, ass_fixture()).unwrap();
    [srt, vtt, ass]
}

/// Read a file the engine wrote back with the shipped engine and prove it is
/// valid for the format its name carries.
fn reparse(path: &Path, format: &str) -> Vec<captions_engine::Cue> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let cues = match format {
        "vtt" => captions_engine::parse_vtt(&text)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display())),
        "ass" => captions_engine::parse_ass(&text)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .to_cues(),
        _ => captions_engine::parse_srt(&text)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display())),
    };
    assert!(!cues.is_empty(), "{} carries no cue:\n{text}", path.display());
    cues
}

/// The longest line any cue of a parsed document carries.
fn widest_line(cues: &[captions_engine::Cue]) -> usize {
    cues.iter()
        .flat_map(|cue| cue.text.lines())
        .map(|line| line.chars().count())
        .max()
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// The CEA media fixture.
// ---------------------------------------------------------------------------

/// The CEA-608 caption data one picture carries: a preamble address code for
/// row 14, the characters "WHAT" and the pop-on flip that puts them on screen.
const CEA608_CAPTION: &[u8] = &[
    0x14, 0x40, // preamble address code: row 14, no indent
    0x57, 0x48, // "WH"
    0x41, 0x54, // "AT"
    0x14, 0x2F, // resume caption loading, then flip the caption on screen
];

/// The CEA-708 service block one picture carries: window zero defined with two
/// rows and twenty columns, selected, displayed and printed with "HI".
const CEA708_BLOCK: &[u8] = &[
    0x98, 0x20, 0x00, 0x00, 0x01, 0x13, 0x00, // define window 0
    0x80, // select window 0
    0x89, 0x01, // display window 0
    0x48, 0x49, // "HI"
];

/// The CEA-708 service the fixture carries.
const CEA708_SERVICE: u8 = 1;

/// The H.264 SEI payload type of a registered ITU-T T.35 user data message.
const SEI_PAYLOAD_T35: u8 = 4;

/// The H.264 NAL unit header of a supplemental enhancement information NAL.
const NAL_SEI: u8 = 0x06;

/// The ITU-T T.35 registered user data message header: the country code 0xB5,
/// the extension byte that follows it, the ATSC and DVB caption service
/// provider and oriented codes and the one byte user data type.
const T35_HEADER: &[u8] = &[0xB5, 0x00, 0x00, 0x1A, 0x00, 0x03, 0x01];

/// One caption packet of the caption service's user data: the number of caption
/// bytes that follow and those bytes.
///
/// A CEA-608 packet's bytes are control and character codes in pairs. A CEA-708
/// packet opens with the announcement byte naming the service it carries and is
/// followed by CEA-708 service blocks, each opening with its own
/// `(service << 5) | length` header.
fn caption_packet(body: &[u8]) -> Vec<u8> {
    let mut packet = Vec::with_capacity(body.len() + 1);
    packet.push(body.len() as u8);
    packet.extend_from_slice(body);
    packet
}

/// The CEA-708 packet of the fixture: the service announcement followed by one
/// service block.
fn cea708_packet() -> Vec<u8> {
    let mut body = vec![0xE0 | CEA708_SERVICE];
    body.push((CEA708_SERVICE << 5) | CEA708_BLOCK.len() as u8);
    body.extend_from_slice(CEA708_BLOCK);
    caption_packet(&body)
}

/// Protect an RBSP against start-code emulation and prefix the NAL header.
fn rbsp_to_ebsp(nal_header: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + 1);
    out.push(nal_header);
    let mut zeros = 0u32;
    for &byte in rbsp {
        if zeros >= 2 && byte <= 3 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(byte);
        zeros = if byte == 0 { zeros + 1 } else { 0 };
    }
    out
}

/// One ITU-T T.35 registered user data SEI NAL unit carrying `packets`, as one
/// AVCC NAL: a four byte length followed by the NAL header and the
/// emulation-protected payload.
fn caption_sei(packets: &[Vec<u8>]) -> Vec<u8> {
    let mut user_data = Vec::new();
    for packet in packets {
        user_data.extend_from_slice(packet);
    }
    let mut rbsp = vec![SEI_PAYLOAD_T35];
    rbsp.push((user_data.len() + T35_HEADER.len()) as u8);
    rbsp.extend_from_slice(T35_HEADER);
    rbsp.extend_from_slice(&user_data);
    rbsp.push(0x80);
    let mut nal = rbsp_to_ebsp(NAL_SEI, &rbsp);
    let mut out = (nal.len() as u32).to_be_bytes().to_vec();
    out.append(&mut nal);
    out
}

/// A real MP4 whose pictures carry CEA caption data.
///
/// The picture is encoded with the product's own H.264 encoder and written with
/// the product's own MP4 writer. The first picture's sample opens with an
/// ITU-T T.35 registered user data SEI message carrying one CEA-608 caption
/// packet and one CEA-708 service packet.
fn media_fixture(dir: &Path) -> PathBuf {
    let path = dir.join("captions.mp4");
    let width = 320usize;
    let height = 180usize;
    let mut writer = Mp4Writer::create(
        &path,
        width as u32,
        height as u32,
        25,
        &MediaTags::default(),
        &[],
    )
    .expect("the caption media opens");
    let mut encoder = RealH264Encoder::new(width, height, 25, 1_000);
    writer.set_video_config(encoder.avcc_record());
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let luma = vec![96u8; width * height];
    let chroma = vec![128u8; (width / 2) * (height / 2)];
    let packets = [caption_packet(CEA608_CAPTION), cea708_packet()];
    let sei = caption_sei(&packets);
    for index in 0..4u64 {
        let (video, _) =
            encoder.encode_yuv420p(&topology, &luma, &chroma, &chroma, index * 40_000, index == 0);
        let mut sample = Vec::with_capacity(sei.len() + video.avcc_sample.len());
        if index == 0 {
            sample.extend_from_slice(&sei);
        }
        sample.extend_from_slice(&video.avcc_sample);
        writer
            .write_video_sample(&sample, video.keyframe)
            .expect("the caption picture is written");
    }
    writer.finish().expect("the caption media closes");
    path
}

// ---------------------------------------------------------------------------
// The harness.
// ---------------------------------------------------------------------------

static SCRATCH_COUNTER: AtomicU64 = AtomicU64::new(0);

struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let unique = SCRATCH_COUNTER.fetch_add(1, Ordering::SeqCst);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis();
        let path = std::env::temp_dir().join(format!(
            "disc-library-{name}-{}-{stamp}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(path.join("settings"), rows.join("\n")).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn cli(&self, args: &[&str]) -> Value {
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .env("DISC_LIBRARY_DATA", &self.path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        assert!(
            output.status.success(),
            "failed: {:?}\nstdout: {stdout}\nstderr: {stderr}",
            args
        );
        serde_json::from_str(&stdout).unwrap_or_else(|e| {
            panic!("non-JSON output {stdout:?}: {e}\nstderr: {stderr}")
        })
    }

    /// Change a saved setting at runtime, in a separate process, the way an
    /// operator changing the panel does.
    fn set(&self, key: &str, value: &str) {
        self.cli(&["--settings-set", &format!("{key}={value}")]);
    }
}

struct LiveServer {
    child: Child,
    port: u16,
    key: String,
}

impl LiveServer {
    fn start(dir: &Path) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .expect("read the server banner");
        assert!(line.contains("/mcp"), "unexpected serve banner: {line:?}");
        let key = fs::read_to_string(dir.join("harness-v2.key"))
            .expect("the serve key is written")
            .trim()
            .to_owned();
        Self { child, port, key }
    }

    fn ok(&self, tool: &str, arguments: Value) -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments}
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key,
            body.len(),
            body
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let (_, json_body) = response.split_once("\r\n\r\n").expect("the HTTP separator");
        let parsed: Value =
            serde_json::from_str(json_body).unwrap_or_else(|e| panic!("bad JSON-RPC reply {response}: {e}"));
        let result = &parsed["result"];
        assert_ne!(result["isError"], json!(true), "{tool} failed: {parsed}");
        let content = result.get("structuredContent").cloned().unwrap_or(Value::Null);
        assert!(!content.is_null(), "no structuredContent for {tool}: {parsed}");
        content
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The tests.
// ---------------------------------------------------------------------------

/// The command line converts between every caption format and keeps every
/// language, and every file it writes parses back as the format it is named for.
#[test]
fn captions_cli_converts_every_format_and_keeps_every_language() {
    let scratch = Scratch::new("captions-convert");
    let [srt, vtt, ass] = write_caption_fixtures(scratch.path());

    for (from, from_path) in [("srt", &srt), ("vtt", &vtt), ("ass", &ass)] {
        for to in ["srt", "vtt", "ass"] {
            if from == to {
                continue;
            }
            let output = scratch.path().join(format!("converted.{to}"));
            let result = scratch.cli(&[
                "--captions",
                &json!({
                    "action": "convert",
                    "source": from_path.display().to_string(),
                    "output": output.display().to_string(),
                    "format": to,
                })
                .to_string(),
            ]);
            assert_eq!(result["action"], json!("convert"), "{from} to {to}");
            assert_eq!(result["format"], json!(to), "{from} to {to}");
            assert_eq!(result["cues"], json!(5), "the {from} to {to} conversion lost a cue");
            let cues = reparse(&output, to);
            assert_eq!(cues.len(), 5, "the {from} to {to} conversion re-parsed wrongly");
            let written = fs::read_to_string(&output).unwrap();
            for language in LANGUAGES {
                assert!(written.contains(language), "the {from} to {to} conversion lost {language:?}");
            }
            assert!(written.contains(LONG_LINE), "the {from} to {to} conversion lost the long line");
        }
    }

    // A same-format rewrite keeps the source document's own header, styles and
    // comment records instead of rebuilding them.
    let kept = scratch.path().join("kept.ass");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "convert",
            "source": ass.display().to_string(),
            "output": kept.display().to_string(),
            "format": "ass",
        })
        .to_string(),
    ]);
    assert_eq!(result["cues"], json!(5));
    let document = fs::read_to_string(&kept).unwrap();
    let rewritten = captions_engine::parse_ass(&document).expect("the rewritten ASS parses");
    assert!(
        rewritten
            .header_sections
            .iter()
            .any(|section| section.name == "Script Info"),
        "the ASS header was dropped:\n{document}"
    );
    assert!(
        rewritten.header_sections.iter().any(|section| section
            .entries
            .iter()
            .any(|(key, value)| key == "PlayResX" && value == " 1280")),
        "the picture resolution was dropped:\n{document}"
    );
    assert!(
        rewritten
            .styles
            .iter()
            .any(|style| style.first().map(String::as_str) == Some("French")),
        "the style record was dropped:\n{document}"
    );
    assert!(
        rewritten.events.iter().any(|event| event.kind == "Comment"
            && event
                .fields
                .last()
                .map(|field| field.contains("a note the document keeps"))
                .unwrap_or(false)),
        "the comment record was dropped:\n{document}"
    );
    assert_eq!(reparse(&kept, "ass").len(), 5);
}

/// The command line conforms, shifts and repairs overlaps, and every file it
/// writes carries the timing the action actually produced.
#[test]
fn captions_cli_conforms_shifts_and_repairs_overlaps() {
    let scratch = Scratch::new("captions-timing");
    let [srt, _, _] = write_caption_fixtures(scratch.path());

    // Conform from 29.97 fps to 25 fps: 1 000 ms of 29.97 timecode is 29.97
    // frames, which at 25 fps run for 1 199 ms.
    let conformed = scratch.path().join("conformed.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "conform",
            "source": srt.display().to_string(),
            "output": conformed.display().to_string(),
            "format": "srt",
            "source_frame_rate": "29.97",
            "target_frame_rate": "25",
        })
        .to_string(),
    ]);
    assert_eq!(result["action"], json!("conform"));
    assert_eq!(result["extra"]["from"]["label"], json!("29.97"));
    assert_eq!(result["extra"]["to"]["label"], json!("25"));
    let text = fs::read_to_string(&conformed).unwrap();
    assert!(
        text.contains("00:00:01,199 --> 00:00:04,795"),
        "the conformed track is not the 29.97 to 25 conform:\n{text}"
    );
    assert_eq!(reparse(&conformed, "srt").len(), 5);

    // Shift the whole track by 250 ms.
    let shifted = scratch.path().join("shifted.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "shift",
            "source": srt.display().to_string(),
            "output": shifted.display().to_string(),
            "format": "srt",
            "timing_offset_ms": 250,
        })
        .to_string(),
    ]);
    assert_eq!(result["action"], json!("shift"));
    assert_eq!(result["extra"]["offset_ms"], json!(250));
    let text = fs::read_to_string(&shifted).unwrap();
    assert!(
        text.contains("00:00:01,250 --> 00:00:04,250"),
        "the shifted track did not move by 250 ms:\n{text}"
    );
    assert_eq!(reparse(&shifted, "srt").len(), 5);

    // Report the overlaps: the first two cues of the fixture overlap once.
    let reported = scratch.cli(&[
        "--captions",
        &json!({ "action": "report", "source": srt.display().to_string() }).to_string(),
    ]);
    assert_eq!(reported["action"], json!("report"));
    assert_eq!(reported["format"], json!("srt"));
    assert_eq!(reported["cues"], json!(5));
    assert_eq!(reported["first_start_ms"], json!(1_000));
    assert_eq!(reported["last_end_ms"], json!(24_000));
    let overlaps = reported["overlaps"].as_array().unwrap();
    assert_eq!(overlaps.len(), 1, "the fixture overlaps exactly once: {reported}");
    assert_eq!(overlaps[0]["earlier"], json!(0));
    assert_eq!(overlaps[0]["later"], json!(1));
    assert_eq!(
        reported["frame_rates"]["standards"].as_array().unwrap().len(),
        5
    );

    // Trim the overlap: the earlier cue ends where the later one starts.
    let trimmed = scratch.path().join("trimmed.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "fix_overlaps",
            "source": srt.display().to_string(),
            "output": trimmed.display().to_string(),
            "format": "srt",
            "overlap_policy": "trim",
        })
        .to_string(),
    ]);
    assert_eq!(result["action"], json!("fix_overlaps"));
    assert_eq!(result["extra"]["policy"], json!("trim"));
    assert_eq!(result["extra"]["resolved_to"], json!(5));
    let text = fs::read_to_string(&trimmed).unwrap();
    assert!(
        text.contains("00:00:01,000 --> 00:00:03,500"),
        "the trimmed cue does not end where the overlap starts:\n{text}"
    );
    assert!(!text.contains("00:00:04,000"), "the overlap survived:\n{text}");

    // Merge the overlap through the saved setting, which the request never names.
    scratch.set("captions.overlap_policy", "merge");
    let merged = scratch.path().join("merged.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "fix_overlaps",
            "source": srt.display().to_string(),
            "output": merged.display().to_string(),
            "format": "srt",
        })
        .to_string(),
    ]);
    assert_eq!(result["action"], json!("fix_overlaps"));
    assert_eq!(result["extra"]["policy"], json!("merge"));
    assert_eq!(
        result["extra"]["resolved_to"],
        json!(4),
        "the saved overlap policy was not read: {result}"
    );
    let cues = reparse(&merged, "srt");
    assert_eq!(cues.len(), 4);
    assert_eq!(cues[0].start_ms, 1_000);
    assert_eq!(cues[0].end_ms, 6_250);
    assert!(
        cues[0].text.contains(LANGUAGES[1]),
        "the merged cue lost the second language:\n{}",
        cues[0].text
    );
}

/// The report and the layout pass read the saved settings, and changing a
/// setting at runtime changes the next run.
#[test]
fn captions_cli_reports_and_lays_out_to_the_saved_setting() {
    let scratch = Scratch::new("captions-layout");
    let [srt, _, _] = write_caption_fixtures(scratch.path());

    let run = |scratch: &Scratch, name: &str| {
        let output = scratch.path().join(format!("{name}.srt"));
        let request = json!({
            "action": "layout",
            "source": srt.display().to_string(),
            "output": output.display().to_string(),
            "format": "srt",
        });
        let result = scratch.cli(&["--captions", &request.to_string()]);
        assert_eq!(result["action"], json!("layout"));
        (output, result)
    };

    let (wide, result) = run(&scratch, "wide");
    assert_eq!(result["extra"]["columns"], json!(42), "the saved default is not read");
    assert_eq!(result["extra"]["max_lines"], json!(2));

    // Change the column setting at runtime and run the same operation again.
    scratch.set("captions.max_chars_per_line", "20");
    let (narrow, result) = run(&scratch, "narrow");
    assert_eq!(result["extra"]["columns"], json!(20), "the changed setting is not read");

    let wide_cues = reparse(&wide, "srt");
    let narrow_cues = reparse(&narrow, "srt");
    assert!(
        widest_line(&wide_cues) <= 42,
        "a line of {} characters survives the 42 column layout",
        widest_line(&wide_cues)
    );
    assert!(
        widest_line(&narrow_cues) <= 20,
        "a line of {} characters survives the 20 column layout",
        widest_line(&narrow_cues)
    );
    assert!(
        narrow_cues.len() > wide_cues.len(),
        "the narrower layout did not split the long cue: {} then {}",
        wide_cues.len(),
        narrow_cues.len()
    );
    for language in LANGUAGES {
        assert!(
            wide_cues.iter().any(|cue| cue.text.contains(language)),
            "the 42 column layout lost {language:?}"
        );
    }

    // Change the line setting at runtime: every cue then carries one line.
    scratch.set("captions.max_lines", "1");
    let (single, result) = run(&scratch, "single");
    assert_eq!(result["extra"]["max_lines"], json!(1));
    let single_cues = reparse(&single, "srt");
    assert!(
        single_cues.iter().all(|cue| cue.text.lines().count() <= 1),
        "a cue carries more than the one line the setting allows"
    );
    assert!(single_cues.len() > narrow_cues.len());
}

/// CEA-608 and CEA-708 caption data carried by real media is decoded from the
/// media's own picture samples.
#[test]
fn captions_cli_decodes_cea_from_real_media() {
    let scratch = Scratch::new("captions-cea");
    let media = media_fixture(scratch.path());

    let cea608 = scratch.path().join("cea608.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "decode_cea",
            "source": media.display().to_string(),
            "output": cea608.display().to_string(),
            "format": "srt",
            "cea_channel": "cc1",
        })
        .to_string(),
    ]);
    assert_eq!(result["action"], json!("decode_cea"));
    assert_eq!(result["extra"]["cea"], json!("608"));
    assert_eq!(result["extra"]["channel"], json!(1));
    assert_eq!(result["extra"]["packets"], json!(1), "the media carries one CEA-608 packet");
    let cues = reparse(&cea608, "srt");
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].text, "WHAT", "the CEA-608 caption did not decode");

    let cea708 = scratch.path().join("cea708.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "decode_cea",
            "source": media.display().to_string(),
            "output": cea708.display().to_string(),
            "format": "srt",
            "cea_channel": "708",
        })
        .to_string(),
    ]);
    assert_eq!(result["action"], json!("decode_cea"));
    assert_eq!(result["extra"]["cea"], json!("708"));
    let cues = reparse(&cea708, "srt");
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].text, "HI", "the CEA-708 caption did not decode");

    // A channel the media does not carry decodes to nothing, which proves the
    // decoder selected a channel rather than echoing every packet.
    let silent = scratch.path().join("silent.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "decode_cea",
            "source": media.display().to_string(),
            "output": silent.display().to_string(),
            "format": "srt",
            "cea_channel": "cc4",
        })
        .to_string(),
    ]);
    assert_eq!(result["cues"], json!(0));
    assert!(
        fs::read_to_string(&silent).unwrap().trim().is_empty(),
        "an empty caption document is not empty"
    );
}

/// The `--serve` RPC reaches the same engine, writes real files and follows a
/// setting changed while the server is running.
#[test]
fn captions_serve_rpc_writes_and_follows_changed_settings() {
    let scratch = Scratch::new("captions-serve");
    let [srt, _, _] = write_caption_fixtures(scratch.path());
    let server = LiveServer::start(scratch.path());

    let converted = scratch.path().join("served.vtt");
    let result = server.ok(
        "captions",
        json!({
            "action": "convert",
            "source": srt.display().to_string(),
            "output": converted.display().to_string(),
            "format": "vtt",
        }),
    );
    assert_eq!(result["action"], json!("convert"));
    assert_eq!(result["format"], json!("vtt"));
    assert_eq!(result["cues"], json!(5));
    let served = fs::read_to_string(&converted).unwrap();
    assert!(served.starts_with("WEBVTT"), "the served conversion is not WebVTT:\n{served}");
    for language in LANGUAGES {
        assert!(served.contains(language), "the served conversion lost {language:?}");
    }
    assert_eq!(reparse(&converted, "vtt").len(), 5);

    // The layout follows the saved setting, and a setting changed while the
    // server is running changes the next call.
    let wide = scratch.path().join("served-wide.srt");
    let request = json!({
        "action": "layout",
        "source": srt.display().to_string(),
        "output": wide.display().to_string(),
        "format": "srt",
    });
    let result = server.ok("captions", request.clone());
    assert_eq!(result["extra"]["columns"], json!(42));

    scratch.set("captions.max_chars_per_line", "20");
    let narrow = scratch.path().join("served-narrow.srt");
    let mut request = request;
    request["output"] = json!(narrow.display().to_string());
    let result = server.ok("captions", request);
    assert_eq!(
        result["extra"]["columns"],
        json!(20),
        "the running server did not follow the changed setting: {result}"
    );
    let wide_cues = reparse(&wide, "srt");
    let narrow_cues = reparse(&narrow, "srt");
    assert!(widest_line(&narrow_cues) <= 20, "a wider line than 20 characters survives");
    assert!(narrow_cues.len() > wide_cues.len());
}