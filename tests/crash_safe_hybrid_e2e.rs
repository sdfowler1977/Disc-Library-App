//! End-to-end coverage of the crash-safe hybrid MP4 delivery.
//!
//! The delivery pipeline records through the crash-safe hybrid writer: every
//! group of pictures is flushed as a durable fragment, a run that ends
//! cleanly leaves a standard faststart file, and a run interrupted by a
//! crash leaves fragments that the `crash_safe_recover` operation finishes
//! into a standard file. Every leg here runs the shipped binary over a real
//! MPEG-2 source built by the product's own generator - no mocks, and no
//! program outside the package is started.

use serde_json::{Value, json};
#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;
use std::{
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::SystemTime,
};

/// The pictures a killed run must have delivered before the process dies.
/// The portable profile's group of pictures is one second long, so at any
/// rate the product carries the first fragments are durable well before
/// this count is reached.
const KILL_AFTER_DELIVERIES: u64 = 150;

fn scratch(name: &str) -> PathBuf {
    let root = std::env::current_dir()
        .unwrap()
        .join("bloat/tmp")
        .join(format!(
            "{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{args:?} gave no JSON receipt: {error}"))
}

fn generate_source(dir: &Path, name: &str, frames: u32) -> PathBuf {
    let source = dir.join(name);
    fs::write(
        &source,
        mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
            width: 320,
            height: 240,
            aspect: mpeg2::VideoAspect::Ratio4x3,
            frame_count: frames,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        }),
    )
    .unwrap();
    source
}

/// The boxes of one container level, in file order: kind, body offset, body
/// length. A file that does not end on a box boundary is refused when
/// `strict`; otherwise the bytes a crash left of the final box are reported
/// as that box's surviving body.
fn box_walk(data: &[u8], strict: bool) -> Vec<([u8; 4], usize, usize)> {
    let mut result = Vec::new();
    let mut at = 0;
    while at < data.len() {
        if data.len() - at < 8 {
            assert!(
                strict,
                "the file ends with {} unnamed bytes",
                data.len() - at
            );
            break;
        }
        let size = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        if size >= 8 && size <= data.len() - at {
            result.push((data[at + 4..at + 8].try_into().unwrap(), at + 8, size - 8));
            at += size;
        } else if strict {
            panic!(
                "a box of {size} bytes overruns the {} bytes that remain",
                data.len() - at
            );
        } else {
            result.push((
                data[at + 4..at + 8].try_into().unwrap(),
                at + 8,
                data.len() - at - 8,
            ));
            break;
        }
    }
    result
}

fn top_kinds(data: &[u8], strict: bool) -> Vec<[u8; 4]> {
    box_walk(data, strict)
        .into_iter()
        .map(|(kind, _, _)| kind)
        .collect()
}

fn find<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    box_walk(data, false)
        .into_iter()
        .find(|(box_kind, _, _)| *box_kind == *kind)
        .map(|(_, offset, len)| &data[offset..offset + len])
}

/// The sample count of the first track, read from its sample size table.
fn first_track_samples(data: &[u8]) -> u64 {
    let moov = find(data, b"moov").expect("the file carries a movie header");
    let trak = box_walk(moov, false)
        .into_iter()
        .find(|(kind, _, _)| *kind == *b"trak")
        .map(|(_, offset, len)| &moov[offset..offset + len])
        .expect("the movie header carries a track");
    let mut current = trak;
    for kind in [b"mdia", b"minf", b"stbl"] {
        current = find(current, kind).expect("the track carries its media boxes");
    }
    let stsz = find(current, b"stsz").expect("the track carries a sample size table");
    u64::from(u32::from_be_bytes(stsz[8..12].try_into().unwrap()))
}

/// A delivery that runs to completion is a standard faststart file: the type
/// box first, the movie header ahead of the media data, and no fragments.
#[test]
fn a_finished_delivery_is_a_standard_faststart_file() {
    let dir = scratch("crash-safe-finished");
    let source = generate_source(&dir, "source.m2v", 60);
    let output = dir.join("delivery.mp4");
    let receipt = cli(
        &dir,
        &[
            "--pipeline",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
            "portable",
        ],
    );
    let pictures = receipt["pictures"]
        .as_u64()
        .expect("the receipt counts pictures");
    assert_eq!(pictures, 60, "{receipt}");

    let bytes = fs::read(&output).unwrap();
    let kinds = top_kinds(&bytes, true);
    assert_eq!(kinds[0], *b"ftyp", "the type box leads the file: {kinds:?}");
    let moov_at = kinds
        .iter()
        .position(|kind| *kind == *b"moov")
        .expect("the finished file carries a movie header");
    let mdat_at = kinds
        .iter()
        .position(|kind| *kind == *b"mdat")
        .expect("the finished file carries media data");
    assert!(moov_at < mdat_at, "the movie header precedes the media");
    assert!(
        !kinds.contains(&*b"moof"),
        "a finished delivery holds no fragments: {kinds:?}"
    );
    assert_eq!(first_track_samples(&bytes), pictures);

    let decoded = dir.join("decoded.mp4");
    let verified = cli(
        &dir,
        &[
            "--video-filters",
            &json!({"source": &output, "output": &decoded}).to_string(),
        ],
    );
    assert_eq!(
        verified["frames"]
            .as_u64()
            .expect("the decode leg counts frames"),
        pictures
    );
}

/// A recording interrupted mid-run leaves durable fragments behind; the
/// crash_safe_recover operation finishes them into a standard file, leaves
/// every bystander alone, and is idempotent on a second pass.
#[test]
fn an_interrupted_delivery_is_finished_by_the_operation() {
    let dir = scratch("crash-safe-interrupted");

    // A finished recording stands beside the interrupted one: the directory
    // scan must report it truthfully and leave it exactly as it is.
    let bystander_source = generate_source(&dir, "bystander-source.m2v", 12);
    let bystander = dir.join("bystander.mp4");
    let bystander_receipt = cli(
        &dir,
        &[
            "--pipeline",
            bystander_source.to_str().unwrap(),
            bystander.to_str().unwrap(),
            "portable",
        ],
    );
    assert!(
        bystander_receipt["pictures"].as_u64().unwrap_or(0) > 0,
        "{bystander_receipt}"
    );
    let bystander_before = fs::read(&bystander).unwrap();
    fs::write(dir.join("notes.txt"), "not a recording\n").unwrap();

    // A long run, interrupted by killing the process while it is still
    // delivering pictures.
    let source = generate_source(&dir, "long.m2v", 600);
    let interrupted = dir.join("interrupted.mp4");
    let mut child = process(&dir)
        .args([
            "--pipeline",
            source.to_str().unwrap(),
            interrupted.to_str().unwrap(),
            "portable",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut reader = BufReader::new(child.stderr.take().unwrap());
    let mut line = String::new();
    let mut transcript: Vec<String> = Vec::new();
    let mut deliveries = 0u64;
    let mut killed = false;
    while {
        line.clear();
        reader.read_line(&mut line).unwrap() > 0
    } {
        transcript.push(line.clone());
        if line.contains("Delivering the pictures") {
            deliveries += 1;
            if deliveries >= KILL_AFTER_DELIVERIES {
                killed = true;
                break;
            }
        }
    }
    assert!(
        killed,
        "the run ended after {deliveries} pictures without reaching the kill point; \
         the transcript ends: {:?}",
        transcript.iter().rev().take(5).collect::<Vec<_>>()
    );
    child.kill().unwrap();
    let status = child.wait().unwrap();
    assert!(
        !status.success(),
        "the process was expected to die mid-run, not finish on its own"
    );

    // The interrupted file is a hybrid file: its type box leads, and the
    // flushed groups of pictures sit behind it as fragments.
    let bytes = fs::read(&interrupted).unwrap();
    let kinds = top_kinds(&bytes, false);
    assert_eq!(
        kinds[0], *b"ftyp",
        "the interrupted file keeps its type box"
    );
    let fragments = kinds.iter().filter(|kind| **kind == *b"moof").count();
    assert!(
        fragments >= 1,
        "the interrupted run left no fragments among {} boxes: {kinds:?}",
        kinds.len()
    );

    // The operation finishes the directory's recordings and reports each.
    let receipt = cli(
        &dir,
        &["--crash-safe-recover", &json!({"path": &dir}).to_string()],
    );
    assert_eq!(
        receipt["recovered"]
            .as_u64()
            .expect("the receipt counts recovered files"),
        1,
        "{receipt}"
    );
    let files = receipt["files"]
        .as_array()
        .expect("the receipt lists the recordings");
    assert_eq!(files.len(), 2, "{receipt}");
    assert!(
        files[0]["path"]
            .as_str()
            .unwrap()
            .ends_with("bystander.mp4"),
        "{receipt}"
    );
    assert_eq!(files[0]["recovered"].as_bool(), Some(false));
    assert_eq!(files[0]["fragments"].as_u64(), Some(0));
    assert!(
        files[1]["path"]
            .as_str()
            .unwrap()
            .ends_with("interrupted.mp4"),
        "{receipt}"
    );
    assert_eq!(files[1]["recovered"].as_bool(), Some(true));
    assert!(
        files[1]["fragments"].as_u64().unwrap_or(0) >= 1,
        "{receipt}"
    );
    let samples = files[1]["tracks"][0]["samples"]
        .as_u64()
        .expect("the recovered recording holds pictures");
    assert!(samples >= 1, "{receipt}");
    assert!(
        files[1]["tracks"][0]["keyframes"].as_u64().unwrap_or(0) >= 1,
        "{receipt}"
    );

    // The bystander and the note file were left alone.
    assert_eq!(
        fs::read(&bystander).unwrap(),
        bystander_before,
        "the finished bystander was left exactly as it was"
    );
    assert_eq!(
        fs::read_to_string(dir.join("notes.txt")).unwrap(),
        "not a recording\n"
    );

    // The recovered file is a standard faststart file holding every sample
    // recovery carried forward.
    let recovered = fs::read(&interrupted).unwrap();
    let kinds = top_kinds(&recovered, true);
    assert_eq!(
        kinds[0], *b"ftyp",
        "the recovered file leads with its type box"
    );
    assert!(
        !kinds.contains(&*b"moof"),
        "the recovered file holds no fragments: {kinds:?}"
    );
    let moov_at = kinds
        .iter()
        .position(|kind| *kind == *b"moov")
        .expect("the recovered file carries a movie header");
    let mdat_at = kinds
        .iter()
        .position(|kind| *kind == *b"mdat")
        .expect("the recovered file carries media data");
    assert!(moov_at < mdat_at, "the movie header precedes the media");
    assert_eq!(first_track_samples(&recovered), samples);

    // A second pass finds nothing left to recover and changes no bytes.
    let second = cli(
        &dir,
        &["--crash-safe-recover", &json!({"path": &dir}).to_string()],
    );
    assert_eq!(second["recovered"].as_u64(), Some(0), "{second}");
    let files = second["files"]
        .as_array()
        .expect("the receipt lists the recordings");
    assert_eq!(files.len(), 2, "{second}");
    assert_eq!(files[0]["recovered"].as_bool(), Some(false));
    assert_eq!(files[0]["fragments"].as_u64(), Some(0));
    assert_eq!(files[1]["recovered"].as_bool(), Some(false));
    assert_eq!(files[1]["fragments"].as_u64(), Some(0));
    assert_eq!(
        fs::read(&interrupted).unwrap(),
        recovered,
        "the second pass changed no bytes"
    );

    // The recovered recording decodes through the shipped picture path.
    let decoded = dir.join("recovered-decoded.mp4");
    let verified = cli(
        &dir,
        &[
            "--video-filters",
            &json!({"source": &interrupted, "output": &decoded}).to_string(),
        ],
    );
    assert_eq!(
        verified["frames"]
            .as_u64()
            .expect("the decode leg counts frames"),
        samples
    );
}
