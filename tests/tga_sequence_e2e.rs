//! End-to-end Targa image-sequence export on real media.
//!
//! The fixtures are a real still picture and a real H.264 movie, both written
//! by the product's own encoders. The exports are driven through the command
//! line and the served RPC surface and read back with the product's own
//! readers, so the pictures are proved to survive the trip rather than merely
//! reported.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::Duration;

use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

/// A fresh folder inside the project work tree.
fn scratch(tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat")
        .join("tmp")
        .join(format!(
            "tga-sequence-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(&dir).unwrap();
    dir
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
    serde_json::from_slice(&output.stdout).unwrap()
}

fn cli_error(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
    String::from_utf8_lossy(&output.stderr).trim().to_owned()
}

fn tga(dir: &Path, request: Value) -> Value {
    cli(dir, &["--tga-sequence-export", &request.to_string()])
}

fn tga_error(dir: &Path, request: Value) -> String {
    cli_error(dir, &["--tga-sequence-export", &request.to_string()])
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// A folder inside the scratch directory that holds written pictures.
fn pictures(dir: &Path, tag: &str) -> PathBuf {
    let folder = dir.join(tag);
    fs::create_dir_all(&folder).unwrap();
    folder
}

/// The picture a written file holds, read back through the product reader.
fn read_back(path: &Path) -> disc_library::preview_media_io::FrameData {
    disc_library::preview_media_io::read_source_frame(path, &Default::default(), 0)
        .unwrap_or_else(|error| panic!("{} reads back: {error}", path.display()))
}

/// The written path one receipt entry names.
fn written_path(receipt: &Value, index: usize) -> PathBuf {
    PathBuf::from(receipt["files"][index]["path"].as_str().unwrap())
}

// ---------------------------------------------------------------------------
// Fixtures: real media written by the product's own encoders.
// ---------------------------------------------------------------------------

/// A real still picture with a specific slate timecode.
fn still_at(dir: &Path, name: &str, start_timecode: &str) -> PathBuf {
    let output = dir.join(name);
    cli(
        dir,
        &[
            "--timecode-slate",
            &json!({
                "action": "slate",
                "burn_in": true,
                "start_timecode": start_timecode,
                "width": 64,
                "height": 48,
                "output": path_text(&output)
            })
            .to_string(),
        ],
    );
    assert!(output.is_file(), "the still picture is written");
    output
}

/// A real still picture.
fn still(dir: &Path) -> PathBuf {
    still_at(dir, "slate.png", "01:00:00:00")
}

/// A real H.264 movie.
fn movie(dir: &Path, pictures: &[PathBuf]) -> PathBuf {
    let output = dir.join("reel.mp4");
    let images: Vec<Value> = pictures
        .iter()
        .map(|path| json!({"path": path_text(path), "duration_ms": 1000u64}))
        .collect();
    cli(
        dir,
        &[
            "--photo-slideshow",
            &json!({"images": images, "output": path_text(&output)}).to_string(),
        ],
    );
    assert!(output.is_file(), "the movie is written");
    output
}

/// A real H.264 movie at a chosen frame rate and slide durations.
fn movie_at_rate(
    dir: &Path,
    name: &str,
    slides: &[(&Path, u64)],
    fps: u32,
    denominator: u32,
) -> PathBuf {
    let output = dir.join(name);
    let images: Vec<Value> = slides
        .iter()
        .map(|(path, duration_ms)| json!({"path": path_text(path), "duration_ms": *duration_ms}))
        .collect();
    cli(
        dir,
        &[
            "--photo-slideshow",
            &json!({
                "images": images,
                "width": 64,
                "height": 48,
                "fps": fps,
                "denominator": denominator,
                "transition": "cut",
                "transition_ms": 0,
                "motion": "still",
                "output": path_text(&output)
            })
            .to_string(),
        ],
    );
    assert!(output.is_file(), "the movie is written");
    output
}

/// A real H.264 movie long enough to cancel an export mid-flight: one still
/// picture held for a minute at thirty frames per second.
fn long_reel(dir: &Path, source: &Path) -> PathBuf {
    let output = dir.join("long_reel.mp4");
    cli(
        dir,
        &[
            "--photo-slideshow",
            &json!({
                "images": [{"path": path_text(source), "duration_ms": 60000u64}],
                "width": 256,
                "height": 192,
                "fps": 30,
                "denominator": 1,
                "transition": "cut",
                "transition_ms": 0,
                "motion": "still",
                "output": path_text(&output)
            })
            .to_string(),
        ],
    );
    assert!(output.is_file(), "the long reel is written");
    output
}

// ---------------------------------------------------------------------------
// The command line surface
// ---------------------------------------------------------------------------

#[test]
fn a_still_source_exports_real_targa_pictures() {
    let dir = scratch("still");
    let source = still(&dir);
    let folder = pictures(&dir, "out");

    let receipt = tga(
        &dir,
        json!({
            "source": path_text(&source),
            "output": path_text(&folder.join("shot_%04d.tga")),
            "bit_depth": "32",
            "origin": "top_left"
        }),
    );

    assert_eq!(receipt["operation"], "tga_sequence_export");
    assert_eq!(receipt["width"], 64);
    assert_eq!(receipt["height"], 48);
    assert_eq!(receipt["bit_depth"], 32);
    let files = receipt["files"].as_array().unwrap();
    assert_eq!(files.len(), 1);
    let written = written_path(&receipt, 0);
    assert_eq!(written.file_name().unwrap(), "shot_0000.tga");
    assert!(written.is_file());

    // An uncompressed 32-bit Targa 2.0 picture is a header, the raster and the
    // developer footer, and nothing else.
    let bytes = fs::read(&written).unwrap();
    assert_eq!(bytes.len(), 18 + 64 * 48 * 4 + 26);
    assert_eq!(bytes[2], 2, "the picture is uncompressed");
    assert_eq!(u16::from_le_bytes([bytes[12], bytes[13]]), 64);
    assert_eq!(u16::from_le_bytes([bytes[14], bytes[15]]), 48);
    assert_eq!(bytes[16], 32);
    assert_eq!(bytes[17], 0x28, "eight alpha bits over a top-left origin");
    assert_eq!(
        &bytes[bytes.len() - 18..bytes.len() - 1],
        b"TRUEVISION-XFILE."
    );

    // The picture that reads back is the picture that was written.
    let exported = read_back(&written);
    let original = read_back(&source);
    assert_eq!(exported.width, original.width);
    assert_eq!(exported.height, original.height);
    for pixel in 0..(64 * 48) {
        let base = pixel * 4;
        for channel in 0..3 {
            assert_eq!(
                exported.rgba16[base + channel],
                original.rgba16[base + channel],
                "pixel {pixel} channel {channel} survives the export"
            );
        }
    }
}

#[test]
fn run_length_pictures_carry_the_same_pixels_as_raw_ones() {
    let dir = scratch("rle");
    let source = still(&dir);
    let folder = pictures(&dir, "out");

    let raw = tga(
        &dir,
        json!({
            "source": path_text(&source),
            "output": path_text(&folder.join("raw_%04d.tga")),
            "bit_depth": "24"
        }),
    );
    let run = tga(
        &dir,
        json!({
            "source": path_text(&source),
            "output": path_text(&folder.join("run_%04d.tga")),
            "bit_depth": "24",
            "rle": true
        }),
    );

    let raw_file = written_path(&raw, 0);
    let run_file = written_path(&run, 0);
    assert_eq!(fs::read(&raw_file).unwrap()[2], 2);
    assert_eq!(
        fs::read(&run_file).unwrap()[2],
        10,
        "the picture carries run-length packets"
    );

    let raw_frame = read_back(&raw_file);
    let run_frame = read_back(&run_file);
    assert_eq!(raw_frame.width, run_frame.width);
    assert_eq!(raw_frame.height, run_frame.height);
    assert_eq!(
        raw_frame.rgba16, run_frame.rgba16,
        "compression changes the bytes and not the picture"
    );
}

#[test]
fn the_descriptor_declares_the_requested_depth_origin_and_order() {
    let dir = scratch("descriptor");
    let source = still(&dir);
    let folder = pictures(&dir, "out");

    // The order bit is the fourth one. Bits six and seven belong to the
    // interleaving field, which a picture written here never uses.
    let cases: [(Value, u8); 4] = [
        (
            json!({"bit_depth": "24", "origin": "bottom_left", "order": "left_right"}),
            0x00,
        ),
        (
            json!({"bit_depth": "24", "origin": "top_left", "order": "left_right"}),
            0x20,
        ),
        (
            json!({"bit_depth": "32", "origin": "bottom_left", "order": "right_left"}),
            0x18,
        ),
        (
            json!({"bit_depth": "32", "origin": "top_left", "order": "right_left"}),
            0x38,
        ),
    ];
    for (index, (mut request, expected)) in cases.into_iter().enumerate() {
        request["source"] = json!(path_text(&source));
        request["output"] = json!(path_text(&folder.join(format!("case_{index}_%04d.tga"))));
        let receipt = tga(&dir, request);
        let descriptor = fs::read(written_path(&receipt, 0)).unwrap()[17];
        assert_eq!(
            descriptor, expected,
            "case {index} declares the descriptor it asked for"
        );
        assert_eq!(descriptor & 0xC0, 0, "case {index} claims no interleaving");
    }
}

#[test]
fn a_frame_range_and_numbering_produce_the_requested_files() {
    let dir = scratch("range");
    let source = movie(&dir, &[still(&dir)]);
    let folder = pictures(&dir, "out");

    let receipt = tga(
        &dir,
        json!({
            "source": path_text(&source),
            "output": path_text(&folder.join("frame_%04d.tga")),
            "frame_start": 5,
            "frame_end": 8,
            "start_number": 100,
            "bit_depth": "24"
        }),
    );

    let files = receipt["files"].as_array().unwrap();
    assert_eq!(files.len(), 4);
    let names: Vec<String> = files
        .iter()
        .map(|file| {
            Path::new(file["path"].as_str().unwrap())
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert_eq!(
        names,
        [
            "frame_0100.tga",
            "frame_0101.tga",
            "frame_0102.tga",
            "frame_0103.tga"
        ]
    );
    let source_frames: Vec<u64> = files
        .iter()
        .map(|file| file["source_frame"].as_u64().unwrap())
        .collect();
    assert_eq!(source_frames, [5, 6, 7, 8]);
    for name in &names {
        assert!(folder.join(name).is_file(), "{name} is written");
    }
}

#[test]
fn a_timeline_leg_exports_the_clipped_window_of_a_real_movie() {
    let dir = scratch("timeline");
    let reel = movie(&dir, &[still(&dir)]);
    let folder = pictures(&dir, "out");

    // The interchange format measures a clip in seconds, so ten pictures of a
    // thirty frame per second reel run from nothing to one third of a second.
    let edit = dir.join("cut.xml");
    fs::write(
        &edit,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <timeline format=\"timeline.interchange\" title=\"Targa Test\" frame-rate=\"30/1\">\n\
         <track kind=\"video\" name=\"Picture\" timebase=\"30/1\">\n\
         <clip name=\"Shot\" reel=\"REEL01\" source-in=\"0/1\" source-out=\"10/30\" timeline-in=\"0/1\"/>\n\
         </track>\n\
         </timeline>\n",
    )
    .unwrap();

    let receipt = tga(
        &dir,
        json!({
            "timeline": path_text(&edit),
            "reels": {"REEL01": path_text(&reel)},
            "output": path_text(&folder.join("cut_%04d.tga")),
            "bit_depth": "24"
        }),
    );

    assert_eq!(receipt["timeline"], path_text(&edit));
    assert_eq!(receipt["frames"], 10);
    let files = receipt["files"].as_array().unwrap();
    assert_eq!(files.len(), 10);
    for (index, file) in files.iter().enumerate() {
        let written = written_path(&receipt, index);
        assert!(written.is_file(), "cut_{index:04}.tga is written");
        assert_eq!(
            file["source_frame"].as_u64().unwrap(),
            index as u64,
            "the clip window is honoured"
        );
    }
}

#[test]
fn a_mixed_rate_timeline_exports_at_timeline_rate_and_discloses_source_rate() {
    let dir = scratch("mixed-rate-timeline");
    let first_still = still_at(&dir, "slate_first.png", "01:00:00:00");
    let second_still = still_at(&dir, "slate_second.png", "02:22:22:22");
    let reel = movie_at_rate(
        &dir,
        "reel_24fps.mp4",
        &[(&first_still, 500), (&second_still, 500)],
        24,
        1,
    );
    let probed_first = read_back(&reel);
    assert_eq!(
        probed_first.media.fps,
        (24, 1),
        "the fixture reel runs at 24 fps"
    );
    assert_eq!(
        probed_first.media.frame_count, 24,
        "the 1-second 24 fps reel carries 24 frames"
    );

    let probed_last = disc_library::preview_media_io::read_source_frame(
        &reel,
        &disc_library::preview_media_io::FrameSelector {
            frame: Some(23),
            ..Default::default()
        },
        0,
    )
    .unwrap();
    assert_ne!(
        probed_first.rgba16, probed_last.rgba16,
        "the first and second halves of the reel carry distinct picture content"
    );

    let folder = pictures(&dir, "out");
    let edit = dir.join("mixed.xml");
    fs::write(
        &edit,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <timeline format=\"timeline.interchange\" title=\"Mixed Rate Targa\" frame-rate=\"30/1\">\n\
         <track kind=\"video\" name=\"Picture\" timebase=\"30/1\">\n\
         <clip name=\"Shot\" reel=\"REEL24\" source-in=\"0/1\" source-out=\"1/1\" timeline-in=\"0/1\"/>\n\
         </track>\n\
         </timeline>\n",
    )
    .unwrap();

    let receipt = tga(
        &dir,
        json!({
            "timeline": path_text(&edit),
            "reels": {"REEL24": path_text(&reel)},
            "output": path_text(&folder.join("mixed_%04d.tga")),
            "bit_depth": "24"
        }),
    );

    assert_eq!(receipt["timeline"], path_text(&edit));
    assert_eq!(
        receipt["frames"], 30,
        "a 1-second clip on a 30 fps timeline yields 30 TGA frames"
    );
    assert_eq!(
        receipt["frame_rate"],
        json!([30, 1]),
        "output runs at the 30 fps timeline rate"
    );
    assert_eq!(
        receipt["source_frame_rate"],
        json!([24, 1]),
        "source_frame_rate discloses the reel's actual 24 fps rate"
    );

    let files = receipt["files"].as_array().unwrap();
    assert_eq!(files.len(), 30);
    let source_frames: Vec<u64> = files
        .iter()
        .map(|file| file["source_frame"].as_u64().unwrap())
        .collect();
    assert_eq!(source_frames[0], 0);
    assert_eq!(source_frames[29], 23);
    assert!(
        source_frames.windows(2).all(|pair| pair[0] <= pair[1]),
        "sampled source frames advance monotonically: {source_frames:?}"
    );
    for expected in 0..24u64 {
        assert!(
            source_frames.contains(&expected),
            "source frame {expected} is represented in the 30-frame export: {source_frames:?}"
        );
    }
    for index in 0..30 {
        let written = written_path(&receipt, index);
        assert!(written.is_file(), "mixed_{index:04}.tga is written");
    }

    // Verify real pixel readback at the start and end of the 30-frame sequence.
    let exported_first = read_back(&written_path(&receipt, 0));
    let exported_last = read_back(&written_path(&receipt, 29));
    assert_eq!(exported_first.width, 64);
    assert_eq!(exported_first.height, 48);
    assert_eq!(exported_last.width, 64);
    assert_eq!(exported_last.height, 48);
    for pixel in 0..(64 * 48) {
        let base = pixel * 4;
        for channel in 0..3 {
            assert_eq!(
                exported_first.rgba16[base + channel],
                (probed_first.rgba16[base + channel] >> 8) * 257,
                "first exported frame pixel {pixel} channel {channel} matches reel frame 0"
            );
            assert_eq!(
                exported_last.rgba16[base + channel],
                (probed_last.rgba16[base + channel] >> 8) * 257,
                "last exported frame pixel {pixel} channel {channel} matches reel frame 23"
            );
        }
    }
    assert_ne!(
        exported_first.rgba16, exported_last.rgba16,
        "exported timeline frames transition across the retimed 24 fps reel"
    );
}

#[test]
fn a_saved_setting_reaches_a_later_export() {
    let dir = scratch("settings");
    let source = still(&dir);
    let folder = pictures(&dir, "out");

    cli(
        &dir,
        &["--settings-set", "tga_sequence_export.bit_depth=24"],
    );
    let saved = cli(&dir, &["--settings-get", "tga_sequence_export.bit_depth"]);
    assert_eq!(saved["value"], "24");
    assert_eq!(saved["key"], "tga_sequence_export.bit_depth");

    let receipt = tga(
        &dir,
        json!({
            "source": path_text(&source),
            "output": path_text(&folder.join("carry_%04d.tga"))
        }),
    );
    assert_eq!(receipt["bit_depth"], 24);
    assert_eq!(fs::read(written_path(&receipt, 0)).unwrap()[16], 24);
}

#[test]
fn naming_a_source_and_a_timeline_together_is_refused() {
    let dir = scratch("refused");
    let source = still(&dir);
    let reel = movie(&dir, &[source.clone()]);
    let folder = pictures(&dir, "out");

    let edit = dir.join("cut.xml");
    fs::write(
        &edit,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <timeline format=\"timeline.interchange\" title=\"Targa Test\" frame-rate=\"30/1\">\n\
         <track kind=\"video\" name=\"Picture\" timebase=\"30/1\">\n\
         <clip name=\"Shot\" reel=\"REEL01\" source-in=\"0/1\" source-out=\"10/30\" timeline-in=\"0/1\"/>\n\
         </track>\n\
         </timeline>\n",
    )
    .unwrap();

    let both = tga_error(
        &dir,
        json!({
            "source": path_text(&source),
            "timeline": path_text(&edit),
            "reels": {"REEL01": path_text(&reel)},
            "output": path_text(&folder.join("both_%04d.tga"))
        }),
    );
    assert!(both.contains("not both"), "naming both is refused: {both}");

    // A range that holds no picture is refused by its own scope, not by a
    // generic failure.
    let empty = tga_error(
        &dir,
        json!({
            "source": path_text(&reel),
            "output": path_text(&folder.join("empty_%04d.tga")),
            "frame_start": 50,
            "frame_end": 52
        }),
    );
    assert!(
        empty.contains("holds no picture"),
        "an empty range is refused: {empty}"
    );

    let depth = tga_error(
        &dir,
        json!({
            "source": path_text(&source),
            "output": path_text(&folder.join("depth_%04d.tga")),
            "bit_depth": "16"
        }),
    );
    assert!(
        depth.contains("bit_depth"),
        "an unknown depth is refused: {depth}"
    );
}

#[test]
fn standard_mode_refuses_an_overflowing_export_and_yolo_lifts_the_budget() {
    let dir = scratch("budget");
    let source = still(&dir);

    // A ceiling far too tight for the export's working set: Standard mode
    // refuses with a scoped error and writes nothing at all.
    cli(
        &dir,
        &["--settings-set", "memory_budget.ceiling_bytes=16384"],
    );
    let tight = pictures(&dir, "tight");
    let err = tga_error(
        &dir,
        json!({
            "source": path_text(&source),
            "output": path_text(&tight.join("shot_%04d.tga")),
            "bit_depth": "24",
            "workers": 1
        }),
    );
    assert!(
        err.contains("tga_sequence_export"),
        "the refusal is scoped to the operation: {err}"
    );
    assert!(
        err.contains("exceeding the available memory budget"),
        "the refusal names the budget: {err}"
    );
    assert!(
        err.contains("Standard"),
        "the refusal names the mode: {err}"
    );
    let leftovers: Vec<String> = fs::read_dir(&tight)
        .unwrap()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        leftovers.is_empty(),
        "the refused run leaves no partial or staged output: {leftovers:?}"
    );

    // YOLO lifts the very same ceiling: the export runs uncapped and writes
    // the picture.
    let lifted = pictures(&dir, "lifted");
    let receipt = cli(
        &dir,
        &[
            "--yolo",
            "--tga-sequence-export",
            &json!({
                "source": path_text(&source),
                "output": path_text(&lifted.join("shot_%04d.tga")),
                "bit_depth": "24"
            })
            .to_string(),
        ],
    );
    assert_eq!(receipt["frames"], 1, "the YOLO export runs: {receipt}");
    let written = written_path(&receipt, 0);
    assert!(written.is_file(), "the YOLO export writes the picture");
    let frame = read_back(&written);
    assert_eq!(frame.width, 64);
    assert_eq!(frame.height, 48);

    // The per-operation YOLO switch is user-selectable through the request
    // itself and the receipt discloses the lifted budget.
    let per_op = pictures(&dir, "per-operation");
    let receipt = tga(
        &dir,
        json!({
            "source": path_text(&source),
            "output": path_text(&per_op.join("shot_%04d.tga")),
            "bit_depth": "24",
            "yolo": true
        }),
    );
    assert_eq!(receipt["yolo"], true, "the receipt discloses the lift");
    assert_eq!(receipt["frames"], 1);
    assert!(written_path(&receipt, 0).is_file());

    // Under the default budget the same export runs and discloses Standard
    // accounting by not claiming a lift.
    cli(&dir, &["--settings-set", "memory_budget.ceiling_bytes=0"]);
    let standard = pictures(&dir, "standard");
    let receipt = tga(
        &dir,
        json!({
            "source": path_text(&source),
            "output": path_text(&standard.join("shot_%04d.tga")),
            "bit_depth": "24"
        }),
    );
    assert_eq!(receipt["yolo"], false, "a Standard export claims no lift");
    assert_eq!(receipt["frames"], 1);
    assert!(written_path(&receipt, 0).is_file());
}

// ---------------------------------------------------------------------------
// The served RPC surface
// ---------------------------------------------------------------------------

/// The served product runs until it is killed.
struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Rpc {
    addr: String,
    key: String,
}

impl Rpc {
    fn start(dir: &Path) -> (Server, Rpc) {
        // The MCP door is a saved setting, and it is line nine of sixteen.
        fs::write(
            dir.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut server = Server(
            process(dir)
                .args(["--serve", &port.to_string()])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let mut endpoint = String::new();
        BufReader::new(server.0.stdout.take().unwrap())
            .read_line(&mut endpoint)
            .unwrap();
        let addr = format!("127.0.0.1:{port}");
        assert_eq!(endpoint.trim(), format!("http://{addr}/mcp"));
        let key = fs::read_to_string(dir.join("server.key")).unwrap();
        (
            server,
            Rpc {
                addr,
                key: key.trim().to_owned(),
            },
        )
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        self.rpc_with_id(json!(1), method, params)
    }

    fn rpc_with_id(&self, id: Value, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(300)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key,
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let reply: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert!(reply.get("error").is_none(), "RPC error: {reply}");
        reply["result"].clone()
    }

    /// Send a notification on its own connection and report the status code it
    /// is answered with.
    fn notify(&self, method: &str, params: Value) -> u16 {
        let body = json!({"jsonrpc":"2.0","method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            self.addr,
            self.key,
            body.len()
        )
        .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        String::from_utf8_lossy(&response)
            .lines()
            .next()
            .unwrap_or("")
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or(0)
    }

    fn call(&self, name: &str, args: Value) -> Value {
        self.rpc("tools/call", json!({"name": name, "arguments": args}))
    }
}

#[test]
fn the_operation_is_served_over_rpc() {
    let dir = scratch("serve");
    let source = still(&dir);
    let folder = pictures(&dir, "out");
    let (_server, rpc) = Rpc::start(&dir);

    let listed = rpc.rpc("tools/list", json!({}));
    let tools = listed["tools"].as_array().unwrap();
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == "tga_sequence_export")
        .expect("the export is served");
    assert!(
        tool["inputSchema"].is_object(),
        "the served tool carries a schema: {tool}"
    );

    let result = rpc.call(
        "tga_sequence_export",
        json!({
            "source": path_text(&source),
            "output": path_text(&folder.join("served_%04d.tga")),
            "bit_depth": "32",
            "rle": true
        }),
    );
    assert_eq!(
        result["isError"], false,
        "the served call succeeds: {result}"
    );

    let written = folder.join("served_0000.tga");
    assert!(written.is_file(), "the served call writes the picture");
    let bytes = fs::read(&written).unwrap();
    assert_eq!(bytes[2], 10, "the served picture is run-length encoded");
    assert_eq!(bytes[17] & 0x0F, 8, "the served picture carries alpha");
    let frame = read_back(&written);
    assert_eq!(frame.width, 64);
    assert_eq!(frame.height, 48);
}

/// An in-flight served export is interrupted by a standard MCP
/// `notifications/cancelled` from a second connection: the tool call answers
/// promptly with a scoped cancellation, leaves no partial or staged output
/// behind, and a later export through the same server succeeds.
#[test]
fn a_cancelled_rpc_export_leaves_nothing_behind_and_a_later_export_succeeds() {
    let dir = scratch("rpc-cancel");
    let source = still(&dir);
    let reel = long_reel(&dir, &source);
    let cancelled_folder = pictures(&dir, "cancelled");
    let (_server, rpc) = Rpc::start(&dir);

    // The long export blocks one connection while a second connection cancels
    // it by request id, the way an MCP client cancels an in-flight tool call.
    let request = json!({
        "source": path_text(&reel),
        "output": path_text(&cancelled_folder.join("reel_%04d.tga")),
        "bit_depth": "24"
    });
    thread::scope(|scope| {
        let call = scope.spawn(|| {
            rpc.rpc_with_id(
                json!(9001),
                "tools/call",
                json!({"name": "tga_sequence_export", "arguments": request}),
            )
        });
        // Let the server register the in-flight request before cancelling.
        thread::sleep(Duration::from_millis(750));
        let code = rpc.notify("notifications/cancelled", json!({"requestId": 9001}));
        assert_eq!(
            code, 202,
            "notifications/cancelled must return 202 Accepted"
        );
        let result = call.join().unwrap();
        assert_eq!(
            result["isError"],
            json!(true),
            "the cancelled export answers with an error: {result}"
        );
        let text = result["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            text.contains("cancelled"),
            "the error is scoped to the cancellation: {text}"
        );
    });

    // A cancelled run leaves no partial or staged output at all.
    let leftovers: Vec<String> = fs::read_dir(&cancelled_folder)
        .unwrap()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        leftovers.is_empty(),
        "the cancelled run leaves nothing behind: {leftovers:?}"
    );

    // A later export through the very same server succeeds.
    let later = pictures(&dir, "later");
    let receipt = rpc.call(
        "tga_sequence_export",
        json!({
            "source": path_text(&source),
            "output": path_text(&later.join("shot_%04d.tga")),
            "bit_depth": "24"
        }),
    );
    assert_ne!(
        receipt["isError"],
        json!(true),
        "the later export succeeds: {receipt}"
    );
    let written = later.join("shot_0000.tga");
    assert!(written.is_file(), "the later export writes the picture");
    let frame = read_back(&written);
    assert_eq!(frame.width, 64);
    assert_eq!(frame.height, 48);
}

/// A served RPC export whose `plan_frames` loop spans an enormous frame range
/// responds promptly to `notifications/cancelled`, leaves the output folder
/// empty, and leaves the server healthy for a subsequent export.
#[test]
fn a_cancelled_large_plan_rpc_export_stops_promptly_and_leaves_nothing_behind() {
    let dir = scratch("rpc-cancel-plan");
    let source = still(&dir);
    let cancelled_folder = pictures(&dir, "cancelled-plan");
    let (_server, rpc) = Rpc::start(&dir);

    let request = json!({
        "source": path_text(&source),
        "output": path_text(&cancelled_folder.join("huge_%04d.tga")),
        "frame_count": u32::MAX,
        "bit_depth": "24"
    });
    let started = std::time::Instant::now();
    thread::scope(|scope| {
        let call = scope.spawn(|| {
            rpc.rpc_with_id(
                json!(9002),
                "tools/call",
                json!({"name": "tga_sequence_export", "arguments": request}),
            )
        });
        thread::sleep(Duration::from_millis(250));
        let code = rpc.notify("notifications/cancelled", json!({"requestId": 9002}));
        assert_eq!(
            code, 202,
            "notifications/cancelled must return 202 Accepted"
        );
        let result = call.join().unwrap();
        assert_eq!(
            result["isError"],
            json!(true),
            "the cancelled large-plan export answers with an error: {result}"
        );
        let text = result["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            text.contains("cancelled"),
            "the error is scoped to the cancellation: {text}"
        );
    });
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "large-plan cancellation stopped promptly in {:?}",
        started.elapsed()
    );
    assert_eq!(
        fs::read_dir(&cancelled_folder).unwrap().count(),
        0,
        "the cancelled planning run leaves nothing behind"
    );

    let later = pictures(&dir, "later-after-plan-cancel");
    let receipt = rpc.call(
        "tga_sequence_export",
        json!({
            "source": path_text(&source),
            "output": path_text(&later.join("shot_%04d.tga")),
            "bit_depth": "24"
        }),
    );
    assert_ne!(
        receipt["isError"],
        json!(true),
        "the later export succeeds: {receipt}"
    );
    let frame = read_back(&later.join("shot_0000.tga"));
    assert_eq!((frame.width, frame.height), (64, 48));
}

/// Overlapping per-export YOLO RPC calls on a real movie run concurrently
/// without lifting the process-wide Standard memory ceiling for concurrent or
/// subsequent Standard requests on the same server process.
#[test]
fn concurrent_per_export_yolo_and_standard_rpc_requests_stay_isolated() {
    let dir = scratch("rpc-concurrent-yolo");
    let source = still(&dir);
    let reel = movie_at_rate(&dir, "reel.mp4", &[(&source, 1000)], 30, 1);

    // Configure a tight Standard memory ceiling before starting the server.
    cli(
        &dir,
        &["--settings-set", "memory_budget.ceiling_bytes=16384"],
    );
    let (_server, rpc) = Rpc::start(&dir);

    let yolo_a_dir = pictures(&dir, "yolo-a");
    let yolo_b_dir = pictures(&dir, "yolo-b");
    let std_dir = pictures(&dir, "standard-concurrent");

    let (res_a, res_b, res_std) = thread::scope(|scope| {
        let a = scope.spawn(|| {
            rpc.rpc_with_id(
                json!(7001),
                "tools/call",
                json!({
                    "name": "tga_sequence_export",
                    "arguments": {
                        "source": path_text(&reel),
                        "output": path_text(&yolo_a_dir.join("a_%04d.tga")),
                        "bit_depth": "24",
                        "workers": 2,
                        "yolo": true
                    }
                }),
            )
        });
        let b = scope.spawn(|| {
            rpc.rpc_with_id(
                json!(7002),
                "tools/call",
                json!({
                    "name": "tga_sequence_export",
                    "arguments": {
                        "source": path_text(&reel),
                        "output": path_text(&yolo_b_dir.join("b_%04d.tga")),
                        "bit_depth": "24",
                        "workers": 2,
                        "yolo": true
                    }
                }),
            )
        });
        let s = scope.spawn(|| {
            rpc.rpc_with_id(
                json!(7003),
                "tools/call",
                json!({
                    "name": "tga_sequence_export",
                    "arguments": {
                        "source": path_text(&source),
                        "output": path_text(&std_dir.join("s_%04d.tga")),
                        "bit_depth": "24",
                        "workers": 1,
                        "yolo": false
                    }
                }),
            )
        });
        (a.join().unwrap(), b.join().unwrap(), s.join().unwrap())
    });

    assert_eq!(
        res_a["isError"], false,
        "overlapping YOLO A succeeds: {res_a}"
    );
    assert_eq!(
        res_b["isError"], false,
        "overlapping YOLO B succeeds: {res_b}"
    );
    assert!(yolo_a_dir.join("a_0000.tga").is_file());
    assert!(yolo_a_dir.join("a_0029.tga").is_file());
    assert!(yolo_b_dir.join("b_0000.tga").is_file());
    assert!(yolo_b_dir.join("b_0029.tga").is_file());
    let frame_a = read_back(&yolo_a_dir.join("a_0029.tga"));
    let frame_b = read_back(&yolo_b_dir.join("b_0000.tga"));
    assert_eq!((frame_a.width, frame_a.height), (64, 48));
    assert_eq!((frame_b.width, frame_b.height), (64, 48));

    // The concurrent Standard request must stay capped in Standard mode.
    assert_eq!(
        res_std["isError"],
        json!(true),
        "concurrent Standard RPC request must be refused under tight ceiling: {res_std}"
    );
    let err_text = res_std["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        err_text.contains("exceeding the available memory budget") && err_text.contains("Standard"),
        "concurrent Standard refusal names the Standard budget: {err_text}"
    );
    assert_eq!(
        fs::read_dir(&std_dir).unwrap().count(),
        0,
        "the refused concurrent Standard export writes nothing"
    );

    // A subsequent Standard call after both YOLO exports complete must also
    // remain capped in Standard mode.
    let after_dir = pictures(&dir, "standard-after");
    let res_after = rpc.call(
        "tga_sequence_export",
        json!({
            "source": path_text(&source),
            "output": path_text(&after_dir.join("after_%04d.tga")),
            "bit_depth": "24",
            "workers": 1
        }),
    );
    assert_eq!(
        res_after["isError"],
        json!(true),
        "subsequent Standard RPC request remains capped: {res_after}"
    );
}

// ---------------------------------------------------------------------------
// The native widget declaration
// ---------------------------------------------------------------------------

#[test]
fn the_operations_widget_declares_the_export() {
    let declaration = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design")
        .join("widgets")
        .join("widget.disc-library.operations.dzv3");
    let text = fs::read_to_string(&declaration).unwrap();
    assert!(
        text.contains("\"tga_sequence_export\""),
        "the widget declares the export"
    );
    assert!(
        text.contains("\"content_digest\""),
        "the widget carries a content digest"
    );

    // The product itself verifies the declaration.
    let dir = scratch("widget");
    let output = process(&dir).arg("--widget-diagnostics").output().unwrap();
    assert!(
        output.status.success(),
        "the declaration verifies: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}
