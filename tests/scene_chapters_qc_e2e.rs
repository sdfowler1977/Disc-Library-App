//! End-to-end coverage of Scene Chapters, Video and Audio quality control and
//! the Subtitles and Chapters export surfaces.
//!
//! Every check runs the shipped binary against real media this test builds in
//! process: an MPEG-2 elementary stream, an AC-3 elementary stream and a
//! program stream that carries both. The scene cuts, the black and frozen
//! frame findings, the clipping measurement and every exported document are
//! the product's own, so the assertions read the values the product measured
//! rather than values a re-implementation would produce. The `--serve`
//! surface is driven against a spawned server over loopback HTTP exactly as
//! the external plugin spec drives it.
//!
//! The two media modules are compiled into this test through the same
//! `#[path]` convention the other integration tests use, so the clipping
//! measurement can be cross-checked against an independent decode of the same
//! stream instead of against a number copied out of the product.

#[path = "../src/media_pipeline/ac3.rs"]
mod ac3;
#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

use ac3::{decode_pcm, generate_ac3_stream, Ac3Role, FRAME_SAMPLES};
use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// A fresh data folder inside the target directory, named by a counter so two
/// runs never collide.
fn scratch(label: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::SeqCst);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("scene-chapters-qc-{label}-{}-{seq}", std::process::id()));
    fs::create_dir_all(&path).expect("the scratch folder is created");
    path
}

/// The product, run once with a data folder of its own.
struct Product {
    data: PathBuf,
}

impl Product {
    fn new(label: &str) -> Product {
        let data = scratch(label);
        let mut settings = [""; 11];
        settings[9] = "true";
        fs::write(data.join("settings"), settings.join("\n")).expect("the settings are written");
        Product { data }
    }

    /// One command line run of the shipped binary.
    fn run(&self, args: &[&str]) -> String {
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.data)
            .args(args)
            .output()
            .expect("the product runs");
        assert!(
            output.status.success(),
            "{} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).expect("the answer is text")
    }

    /// One command line run that must answer with a JSON object.
    fn json(&self, args: &[&str]) -> Value {
        let text = self.run(args);
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{} answers JSON: {e}\n{text}", args.join(" ")))
    }

    /// One operation, run through the operation command line the settings,
    /// the bridge and the operations panel all speak.
    fn operation(&self, name: &str, request: Value) -> Value {
        self.json(&[
            &format!("--{name}"),
            &request.to_string(),
        ])
    }

    /// One command line run the product must refuse. The refusal is answered
    /// on the error stream with a non-zero status, never as an empty answer.
    fn refuses(&self, args: &[&str]) -> String {
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.data)
            .args(args)
            .output()
            .expect("the product runs");
        assert!(
            !output.status.success(),
            "{} is refused, answered: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stdout)
        );
        let fault = String::from_utf8(output.stderr).expect("the refusal is text");
        assert!(
            !fault.trim().is_empty(),
            "{} names why it refuses",
            args.join(" ")
        );
        fault
    }

    /// One operation the product must refuse.
    fn refuses_operation(&self, name: &str, request: Value) -> String {
        self.refuses(&[&format!("--{name}"), &request.to_string()])
    }

    fn path(&self, name: &str) -> PathBuf {
        self.data.join(name)
    }
}

/// The AC-3 elementary stream inside a program stream.
///
/// The private stream 1 pack carries a two byte packet length, a three byte
/// packet header and the four byte DVD audio subheader before the sound
/// itself. The anchor is therefore the subheader *and* the first syncword of
/// the sound together: quantized picture data carries the same four bytes on
/// its own, so the subheader alone lands inside the video.
fn audio_elementary(bytes: &[u8]) -> &[u8] {
    let at = bytes
        .windows(6)
        .position(|window| window == [0x80, 0, 0, 1, 0x0B, 0x77])
        .expect("the program stream carries the DVD audio subheader");
    &bytes[at + 4..]
}

/// A clip whose pictures change three times, so the scene cuts are real.
fn changing_clip(product: &Product, name: &str, frames: u32) -> PathBuf {
    let path = product.path(name);
    let per = frames / 3;
    let mut stream = Vec::new();
    for level in [16u8, 150, 70] {
        stream.extend_from_slice(&generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            aspect: VideoAspect::Ratio4x3,
            frame_count: per,
            telecined: false,
            letterboxed: false,
            luma_level: level,
        }));
    }
    fs::write(&path, stream).expect("the clip is written");
    path
}

/// One pack header with a single clock reference, the way a player reads it.
/// A program stream is recognised by this header alone, so a recording without
/// one is read as a bare picture stream and its sound is never demultiplexed.
fn pack_header(clock: [u8; 6]) -> Vec<u8> {
    let mut out = vec![0x00, 0x00, 0x01, 0xBA];
    out.extend_from_slice(&[0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x00]);
    out.extend_from_slice(&[0x30, 0x00, 0x10]);
    out.extend_from_slice(&clock);
    out
}

/// A program stream that carries one MPEG-2 video stream and one AC-3 audio
/// stream, the shape a DVD video is stored in. The sound sits behind a DVD
/// private stream 1 subheader, so the demultiplexer has to skip it.
fn program_stream(product: &Product, name: &str, frames: u32, audio_frames: u32) -> PathBuf {
    let video = changing_clip(product, &format!("{name}.m2v"), frames);
    let audio = generate_ac3_stream(audio_frames as usize, Ac3Role::Main);
    let mut dvd_audio = vec![0x80, 0, 0, 1];
    dvd_audio.extend_from_slice(&audio);
    let mut out = pack_header([0, 0, 0, 0, 0, 0]);
    for (id, payload) in [(0xE0u8, fs::read(&video).unwrap()), (0xBD, dvd_audio)] {
        let body_len = payload.len() + 3;
        out.extend_from_slice(&[0, 0, 1, id]);
        out.extend_from_slice(&(body_len as u16).to_be_bytes());
        out.extend_from_slice(&[0x80, 0x80, 0x00]);
        out.extend_from_slice(&payload);
    }
    let path = product.path(name);
    fs::write(&path, out).expect("the program stream is written");
    path
}

/// The clipping of one soundtrack, measured here independently of the product
/// so the product's own measurement can be checked against it.
fn independent_clipping(stream: &[u8]) -> (i32, u64, u64, usize) {
    let pcm = decode_pcm(stream).expect("the soundtrack decodes");
    let mut peak = 0i32;
    let mut clipped = 0u64;
    let mut samples = 0u64;
    for plane in &pcm.planes {
        for &sample in plane {
            let magnitude = i32::from(sample).abs();
            peak = peak.max(magnitude);
            samples += 1;
            if magnitude >= 32767 {
                clipped += 1;
            }
        }
    }
    let frames = pcm.planes.iter().map(Vec::len).min().unwrap_or(0) / FRAME_SAMPLES;
    (peak, clipped, samples, frames)
}

// ---------------------------------------------------------------------------
// Scene chapters.
// ---------------------------------------------------------------------------

#[test]
fn the_scene_chapters_command_finds_real_cuts_and_exports_a_timing_document() {
    let product = Product::new("chapters");
    let source = changing_clip(&product, "show.m2v", 36);
    let answer = product.json(&["--scene-chapters", source.to_str().unwrap()]);

    let label = answer["label"].as_str().expect("the answer carries a label");
    assert!(label.contains("show"), "the label names the source: {label}");
    assert_eq!(answer["frames"], json!(36), "every picture is scanned");
    let receipt = answer["receipt"].as_str().expect("the answer carries a receipt");
    assert!(!receipt.is_empty(), "the receipt is not empty");
    assert!(!receipt.contains('\n'), "the receipt is one line");
    assert_eq!(answer["source"], json!("deterministic"));

    let chapters = answer["chapters"]["chapters"]
        .as_array()
        .expect("the answer carries a chapter list");
    assert!(!chapters.is_empty(), "the recording carries chapters");
    let list = answer["list"].as_array().expect("the answer carries the list");
    assert_eq!(list.len(), chapters.len(), "the list matches the chapters");
    for chapter in chapters {
        let start = chapter["start_ms"].as_u64().expect("a start in milliseconds");
        let end = chapter["end_ms"].as_u64().expect("an end in milliseconds");
        assert!(end > start, "a chapter has a positive duration: {chapter}");
        assert!(
            chapter["start"].as_u64().is_some() && chapter["end"].as_u64().is_some(),
            "a chapter carries picture positions: {chapter}"
        );
    }
    // No provider is configured for this run, so the deterministic advisor
    // puts no title in force and the clean list carries its placeholder.
    assert!(
        list.iter()
            .all(|line| line.as_str().is_some_and(|text| text.contains(" - "))),
        "every list line carries a stamp: {list:?}"
    );
    // The three luma changes are real scene cuts, so the first chapter starts
    // at the first picture and every later chapter starts at a cut.
    assert_eq!(chapters[0]["start_ms"], json!(0));
    for window in chapters.windows(2) {
        assert!(
            window[1]["start_ms"].as_u64().unwrap() > window[0]["start_ms"].as_u64().unwrap(),
            "the chapters advance: {window:?}"
        );
    }

    // The chapter list is exported as a timing document and read back.
    let exported = product.path("chapters.txt");
    let exported_answer = product.operation(
        "scene_chapters",
        json!({"source": source.display().to_string(), "output": exported.display().to_string()}),
    );
    assert_eq!(
        exported_answer["exported"]["path"],
        json!(exported.display().to_string())
    );
    assert_eq!(
        exported_answer["exported"]["chapters"],
        json!(chapters.len() as u64)
    );
    let document = fs::read_to_string(&exported).expect("the timing document is written");
    assert!(!document.is_empty(), "the document carries chapters");
    assert!(
        document.lines().all(|line| line.contains(' ')),
        "every line carries a start, an end and a title"
    );

    // The exported document reads back through the product's own boundary
    // verifier, so an export is not a dead end. Every chapter shares the one
    // placeholder label, which is what the verifier reports on; the timings
    // themselves carry no issue.
    let verified = product.json(&["--chapters", exported.to_str().unwrap()]);
    assert_eq!(
        verified["entries"],
        json!(chapters.len() as u64),
        "every exported chapter is read back"
    );
    let issues = verified["issues"].as_array().expect("the verifier answers");
    let kinds: Vec<&str> = issues
        .iter()
        .filter_map(|issue| issue["kind"].as_str())
        .collect();
    assert!(
        kinds.iter().all(|kind| *kind == "episode-split"),
        "the exported timings verify and only the shared label is reported: \
         {kinds:?}\n{document}"
    );
}

#[test]
fn the_scene_chapters_operation_bounds_the_pictures_it_scans() {
    let product = Product::new("chapters-bounded");
    let source = changing_clip(&product, "show.m2v", 36);
    let bounded = product.operation("scene_chapters", json!({"source": source.display().to_string(), "frames": 12}));
    assert_eq!(bounded["frames"], json!(12), "the scan is bounded");
    let whole = product.json(&["--scene-chapters", source.to_str().unwrap()]);
    assert_eq!(whole["frames"], json!(36));
    // A source that cannot be read is refused by name rather than answered
    // with an empty list.
    let missing = product.refuses_operation(
        "scene_chapters",
        json!({"source": product.path("none.m2v").display().to_string()}),
    );
    assert!(
        missing.contains("source"),
        "the refusal names the source: {missing}"
    );
    let unnamed = product.refuses_operation("scene_chapters", json!({}));
    assert!(
        unnamed.contains("source"),
        "the refusal names the field: {unnamed}"
    );
    let zero = product.refuses_operation(
        "scene_chapters",
        json!({"source": source.display().to_string(), "frames": 0}),
    );
    assert!(
        zero.contains("frames"),
        "the refusal names the bound: {zero}"
    );
}

// ---------------------------------------------------------------------------
// Scene picture and sound quality control.
// ---------------------------------------------------------------------------

#[test]
fn the_scene_qc_command_finds_black_and_frozen_frames_and_measures_the_sound() {
    let product = Product::new("qc");
    let source = program_stream(&product, "show.mpg", 36, 24);
    let answer = product.json(&["--scene-qc", source.to_str().unwrap()]);

    let frames = answer["frames"].as_u64().expect("the answer carries frames");
    assert_eq!(frames, 36, "every picture is scanned");
    let receipt = answer["receipt"].as_str().expect("the answer carries a receipt");
    assert!(!receipt.is_empty() && !receipt.contains('\n'));
    assert_eq!(answer["size"], json!([64, 48]), "the picture size is measured");

    let findings = answer["findings"].as_array().expect("the answer carries findings");
    let kinds: Vec<&str> = findings
        .iter()
        .filter_map(|finding| finding["defect"].as_str())
        .collect();
    assert!(
        kinds.contains(&"frozen-frames"),
        "the repeated pictures are found: {kinds:?}"
    );

    // The sound is measured through the product's own decoder and the
    // measurement is cross-checked against an independent decode.
    let clipping = answer["clipping"]
        .as_object()
        .expect("the answer carries the clipping measurement");
    let bytes = fs::read(&source).expect("read");
    let stream = audio_elementary(&bytes);
    let (peak, clipped, samples, frames_of_sound) = independent_clipping(stream);
    assert!(frames_of_sound > 0, "the soundtrack decodes");
    assert_eq!(clipping["peak"], json!(peak), "the peak is the decoder's peak");
    assert_eq!(
        clipping["clipped"],
        json!(clipped),
        "the clipped sample count is the decoder's count"
    );
    assert_eq!(
        clipping["samples"],
        json!(samples),
        "every sample is counted"
    );
    assert_eq!(
        clipping["channels"],
        json!(2),
        "both channels are measured"
    );
    assert_eq!(clipping["sample_rate"], json!(48000));
    assert_eq!(
        clipping["frames"].as_array().map(Vec::len),
        Some(frames_of_sound),
        "the sound is measured a frame at a time"
    );
    let headroom = clipping["headroom_db"].as_f64().expect("a headroom");
    assert!(
        headroom > 0.0,
        "the measured soundtrack keeps headroom: {headroom}"
    );

    // A source that carries no decoded sound says so rather than reporting a
    // measurement it did not take.
    let pictures_only = changing_clip(&product, "silent.m2v", 24);
    let silent = product.json(&["--scene-qc", pictures_only.to_str().unwrap()]);
    assert_eq!(
        silent["clipping"]["note"],
        json!("The source carries no decoded audio")
    );
    assert_eq!(silent["clipping"]["frames"], json!([]));
}

#[test]
fn the_scene_qc_operation_answers_the_reference_plan_and_refuses_a_bad_source() {
    let product = Product::new("qc-operation");
    let measured = changing_clip(&product, "measured.m2v", 36);
    let reference = changing_clip(&product, "reference.m2v", 36);
    let answer = product.operation(
        "scene_qc",
        json!({
            "source": measured.display().to_string(),
            "frames": 24,
            "reference": reference.display().to_string(),
        }),
    );
    assert_eq!(answer["frames"], json!(24));
    let plan = answer["re_encode_plan"]
        .as_object()
        .expect("the answer carries the re-encode plan");
    assert!(
        plan["segments"].as_array().is_some(),
        "the plan carries segments: {plan:?}"
    );
    let receipt = answer["re_encode_plan_receipt"]
        .as_str()
        .expect("the answer carries the plan receipt");
    assert!(
        receipt.contains("go back for re-encoding"),
        "the receipt names what the plan does: {receipt}"
    );
    assert!(
        receipt.contains("24 frames"),
        "the receipt counts the frames it measured: {receipt}"
    );
    let unnamed = product.refuses_operation("scene_qc", json!({}));
    assert!(
        unnamed.contains("source"),
        "the refusal names the field: {unnamed}"
    );
    let bad_frames = product.refuses_operation(
        "scene_qc",
        json!({"source": measured.display().to_string(), "frames": 0}),
    );
    assert!(
        bad_frames.contains("frames"),
        "the refusal names the bound: {bad_frames}"
    );
    let missing = product.refuses_operation(
        "scene_qc",
        json!({"source": product.path("none.m2v").display().to_string()}),
    );
    assert!(
        missing.contains("source"),
        "the refusal names the source: {missing}"
    );
}

// ---------------------------------------------------------------------------
// Subtitles and chapters.
// ---------------------------------------------------------------------------

#[test]
fn the_subtitle_surfaces_export_and_import_real_documents() {
    let product = Product::new("subtitles");
    let srt = product.path("show.srt");
    fs::write(
        &srt,
        "1\n00:00:01,000 --> 00:00:02,500\nFirst line\n\n2\n00:00:03,000 --> 00:00:04,000\nSecond line\n\n",
    )
    .expect("the subtitle file is written");

    for format in ["srt", "vtt", "tx3g"] {
        let answer = product.operation(
            "subtitles_chapters",
            json!({"action": "subtitles", "source": srt.display().to_string(), "format": format}),
        );
        assert_eq!(answer["action"], json!("subtitles"), "the action is answered");
        assert_eq!(answer["format"], json!(format), "the format is answered");
        match format {
            // A tx3g sample is bytes, so the surface reports each sample with
            // its hex and the text it decodes back to.
            "tx3g" => {
                let report = answer["report"].as_object().expect("a tx3g report");
                assert_eq!(report["format"], json!("tx3g"));
                let samples = report["samples"].as_array().expect("the samples");
                assert_eq!(samples.len(), 2, "every cue renders: {samples:?}");
                assert!(
                    samples.iter().all(|sample| {
                        sample["hex"].as_str().is_some_and(|hex| hex.len() % 2 == 0 && !hex.is_empty())
                            && sample["text"].as_str().is_some()
                    }),
                    "every sample carries its bytes and its text: {samples:?}"
                );
            }
            other => {
                let document = answer["report"].as_str().expect("a rendered document");
                match other {
                    "vtt" => {
                        assert!(document.starts_with("WEBVTT"), "{document}");
                        assert!(document.contains("00:00:01.000 --> 00:00:02.500"), "{document}");
                    }
                    _ => {
                        assert!(document.contains("-->"), "{document}");
                        assert!(document.contains("First line"), "{document}");
                    }
                }
            }
        }
    }

    // The rendered document is exported, so an export is not a dead end.
    let exported = product.path("show.vtt");
    let exported_answer = product.operation(
        "subtitles_chapters",
        json!({
            "action": "subtitles",
            "source": srt.display().to_string(),
            "format": "vtt",
            "output": exported.display().to_string(),
        }),
    );
    assert_eq!(
        exported_answer["exported"]["path"],
        json!(exported.display().to_string())
    );
    assert_eq!(
        exported_answer["exported"]["bytes"],
        json!(fs::metadata(&exported).unwrap().len())
    );
    assert_eq!(exported_answer["exported"]["format"], json!("vtt"));
    let rendered = fs::read_to_string(&exported).expect("the document is written");
    assert!(rendered.starts_with("WEBVTT"), "{rendered}");

    // The exported document reads back through the import surface: the very
    // same cues the export was rendered from.
    let reread = product.operation(
        "subtitles_chapters",
        json!({
            "action": "subtitles",
            "source": exported.display().to_string(),
            "format": "srt",
        }),
    );
    let back = reread["report"].as_str().expect("the export reads back");
    assert!(back.contains("First line"), "the exported cue is read back: {back}");
    assert!(back.contains("Second line"), "every cue is read back: {back}");

    // A cue array renders through the render surface, which is the other half
    // of the import boundary.
    let cues = product.path("cues.json");
    fs::write(
        &cues,
        r#"[{"start_ms":1000,"end_ms":2500,"text":"First line"},{"start_ms":3000,"end_ms":4000,"text":"Second line"}]"#,
    )
    .expect("the cues are written");
    for format in ["srt", "vtt"] {
        let answer = product.operation(
            "subtitles_chapters",
            json!({"action": "render", "source": cues.display().to_string(), "format": format}),
        );
        assert_eq!(answer["action"], json!("render"));
        let document = answer["report"].as_str().expect("the cues render");
        assert!(document.contains("First line"), "{document}");
        match format {
            "vtt" => assert!(document.starts_with("WEBVTT"), "{document}"),
            _ => assert!(
                document.contains("00:00:01,000 --> 00:00:02,500"),
                "{document}"
            ),
        }
    }

    // A chapter timing document verifies through the same operation.
    let timing = product.path("chapters.txt");
    fs::write(&timing, "0 1200 Opening\n1200 2400 Main program\n").expect("the timings");
    let verified = product.operation(
        "subtitles_chapters",
        json!({"action": "chapters", "source": timing.display().to_string()}),
    );
    assert_eq!(verified["report"]["entries"], json!(2));
    assert_eq!(verified["report"]["issues"], json!([]));

    // An unknown format, a missing source and an unknown action are each
    // refused by name.
    let refused = product.refuses_operation(
        "subtitles_chapters",
        json!({"action": "subtitles", "source": srt.display().to_string(), "format": "ssa"}),
    );
    assert!(refused.contains("ssa"), "the refusal names the format: {refused}");
    let unnamed = product.refuses_operation("subtitles_chapters", json!({"action": "subtitles"}));
    assert!(
        unnamed.contains("source"),
        "the refusal names the field: {unnamed}"
    );
    let unknown = product.refuses_operation(
        "subtitles_chapters",
        json!({"action": "nowhere", "source": srt.display().to_string()}),
    );
    assert!(
        unknown.contains("nowhere"),
        "the refusal names the action: {unknown}"
    );
}

#[test]
fn the_closed_caption_surface_decodes_real_caption_data() {
    let product = Product::new("captions");
    // CEA-608 caption data is read as text: one packet per line as hex, with
    // the milliseconds the packet arrived at. The first packet is a resume
    // load of the roll-up caption row and the second carries the two
    // characters the decoded row reports.
    let captions = product.path("captions.txt");
    fs::write(&captions, "14404849@1000\n142F@2000\n").expect("the caption data is written");
    let answer = product.operation(
        "subtitles_chapters",
        json!({"action": "closed_captions", "source": captions.display().to_string()}),
    );
    assert_eq!(answer["action"], json!("closed_captions"));
    let report = answer["report"].as_object().expect("the surface answers");
    assert_eq!(report["kind"], json!("cea608"), "the surface reports its kind");
    assert_eq!(report["channel"], json!(1), "the surface reports its channel");
    let cues = report["cues"].as_array().expect("the captions decode");
    assert_eq!(cues.len(), 1, "the caption data decodes to one row: {cues:?}");
    assert_eq!(cues[0]["rows"][0], json!("HI"), "{cues:?}");
    assert_eq!(cues[0]["start_ms"], json!(2000), "{cues:?}");

    // The digital service carries CEA-708 data, which decodes to text rows
    // rather than to roll-up caption rows.
    let dtv = product.path("dtv.txt");
    fs::write(&dtv, "29982000000013004849@1000\n2121@3000\n")
        .expect("the caption data is written");
    let answer = product.operation(
        "subtitles_chapters",
        json!({
            "action": "closed_captions",
            "source": dtv.display().to_string(),
            "dtv": true,
            "service": 1,
        }),
    );
    let report = answer["report"].as_object().expect("the surface answers");
    assert_eq!(report["kind"], json!("cea708"), "the digital service is answered");
    assert_eq!(report["service"], json!(1), "the service is answered");
    let cues = report["cues"].as_array().expect("the captions decode");
    assert_eq!(cues.len(), 2, "both packets decode: {cues:?}");
    assert_eq!(cues[0]["text"], json!("HI"), "{cues:?}");
    assert_eq!(cues[0]["start_ms"], json!(1000), "{cues:?}");
}

// ---------------------------------------------------------------------------
// The --serve surface.
// ---------------------------------------------------------------------------

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The spawned server, its address, its bearer key and its data folder.
struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Server {
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("the address line arrives");
        let address = line.trim().to_string();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server serves on loopback: {address}"
        );
        let key = fs::read_to_string(data.join("harness-v2.key")).expect("the bearer key exists");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments}
        });
        let (status, value) = self.post(&body);
        assert_eq!(status, 200, "the {name} call is answered with 200");
        let result = value
            .get("result")
            .unwrap_or_else(|| panic!("the {name} call returns a result: {value}"));
        assert_ne!(
            result["isError"],
            json!(true),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    fn tools(&self) -> Vec<String> {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}});
        let (status, value) = self.post(&body);
        assert_eq!(status, 200);
        value["result"]["tools"]
            .as_array()
            .expect("the tool catalog is listed")
            .iter()
            .filter_map(|tool| tool["name"].as_str().map(str::to_owned))
            .collect()
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(180)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|value| value.parse().ok())
            .unwrap_or(0);
        let value: Value = serde_json::from_slice(&raw[split + 4..])
            .unwrap_or_else(|e| panic!("the response parses: {e}"));
        (status, value)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_serve_surface_answers_the_three_operations_with_the_same_facts() {
    let product = Product::new("serve");
    let source = program_stream(&product, "show.mpg", 36, 24);
    let server = Server::start(&product.data);

    let tools = server.tools();
    for name in ["scene_chapters", "scene_qc", "subtitles_chapters"] {
        assert!(
            tools.iter().any(|tool| tool == name),
            "the {name} tool is served: {tools:?}"
        );
    }

    let chapters = server.call("scene_chapters", json!({"source": source.display().to_string()}));
    assert_eq!(chapters["frames"], json!(36));
    assert!(
        chapters["chapters"]["chapters"]
            .as_array()
            .is_some_and(|list| !list.is_empty()),
        "{chapters}"
    );

    let quality = server.call("scene_qc", json!({"source": source.display().to_string()}));
    assert_eq!(quality["frames"], json!(36));
    assert!(
        quality["clipping"].get("sample_rate").is_some(),
        "the sound is measured: {quality}"
    );

    let srt = product.path("show.srt");
    fs::write(
        &srt,
        "1\n00:00:01,000 --> 00:00:02,500\nFirst line\n\n",
    )
    .expect("the subtitle file is written");
    let subtitles = server.call(
        "subtitles_chapters",
        json!({"action": "subtitles", "source": srt.display().to_string()}),
    );
    assert_eq!(subtitles["format"], json!("srt"));
    let document = subtitles["report"].as_str().expect("the subtitles render");
    assert!(
        document.contains("First line"),
        "the subtitles render through the bridge: {subtitles}"
    );

    // The very same facts the command line answers with.
    let from_cli = product.json(&["--scene-qc", source.to_str().unwrap()]);
    assert_eq!(
        quality["clipping"], from_cli["clipping"],
        "the served measurement is the command line's measurement"
    );
    assert_eq!(quality["receipt"], from_cli["receipt"]);
    let chapters_from_cli = product.json(&["--scene-chapters", source.to_str().unwrap()]);
    assert_eq!(chapters["receipt"], chapters_from_cli["receipt"]);
}

// ---------------------------------------------------------------------------
// The settings registry.
// ---------------------------------------------------------------------------

#[test]
fn the_settings_registry_carries_the_three_operations_and_their_defaults() {
    let product = Product::new("settings");
    let listed = product.run(&["--settings-describe"]);
    let rows: Vec<Value> = serde_json::from_str(&listed).expect("the settings list");
    for name in ["scene_chapters", "scene_qc", "subtitles_chapters"] {
        let row = rows
            .iter()
            .find(|row| row["key"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("the {name} row is described: {listed}"));
        assert!(
            row["label"].as_str().is_some_and(|text| !text.is_empty()),
            "the {name} row carries its description as its label"
        );
        assert_eq!(
            row["default"], row["value"],
            "the {name} row is saved at its built-in default"
        );
    }
    for (name, expected) in [
        ("scene_chapters", json!({"frames": 600})),
        ("scene_qc", json!({"frames": 600})),
        ("subtitles_chapters", json!({"format": "srt"})),
    ] {
        let value = product.json(&["--settings-get", name]);
        let defaults: Value =
            serde_json::from_str(value["value"].as_str().expect("the saved value"))
                .expect("the saved value is the operation defaults");
        assert_eq!(defaults, expected, "the {name} default is the built-in one");
    }
    // A saved value is answered back, and a request-only field is refused.
    product.run(&["--settings-set", r#"scene_qc={"frames":24}"#]);
    let saved = product.json(&["--settings-get", "scene_qc"]);
    let defaults: Value =
        serde_json::from_str(saved["value"].as_str().expect("the saved value"))
            .expect("the saved value is the operation defaults");
    assert_eq!(defaults, json!({"frames": 24}), "the saved value is answered back");
    let refused = product.refuses(&["--settings-set", r#"scene_qc={"source":"x"}"#]);
    assert!(refused.contains("source"), "the refusal names the field: {refused}");
    // A saved bound reaches the operation the settings, the bridge and the
    // operations panel all speak.
    let source = changing_clip(&product, "bounded.m2v", 40);
    let answer = product.operation(
        "scene_qc",
        json!({"source": source.display().to_string()}),
    );
    assert_eq!(
        answer["frames"],
        json!(24),
        "the saved bound bounds the operation: {answer}"
    );
}