//! End-to-end coverage of the overlay removal, smart crop and content match
//! operations. Every test writes a real media file, runs the real product
//! binary, and checks the answer against the engine the product itself
//! ships; the serve test runs the real RPC surface over a real port. No mock
//! and no external program.

use disc_library::content_match::{build_recording, copy_grouping, Frame, MatchSettings, Sound};
use disc_library::overlay_removal::{detect, LumaFrame, Settings as OverlaySettings};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, Mpeg2Reader, VideoAspect};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// A scratch directory inside the project's own work tree.
fn scratch_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!("overlay-crop-match-e2e-{tag}"));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn bin() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_disc-library"))
}

/// Write one MPEG-2 fixture clip and answer its path.
fn write_clip(dir: &Path, name: &str, spec: &Mpeg2ClipSpec) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, generate_mpeg2_clip(spec)).unwrap();
    path
}

fn spec(width: u16, height: u16, frames: u32, luma_level: u8, letterboxed: bool) -> Mpeg2ClipSpec {
    Mpeg2ClipSpec {
        width,
        height,
        aspect: VideoAspect::Ratio4x3,
        frame_count: frames,
        telecined: false,
        letterboxed,
        luma_level,
    }
}

/// Run one operation and parse the JSON answer.
fn run_operation(data_dir: &Path, args: &[&str]) -> Value {
    let output = std::process::Command::new(bin())
        .env("DISC_LIBRARY_DATA", data_dir)
        .args(args)
        .output()
        .expect("run the product binary");
    assert!(
        output.status.success(),
        "the operation failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|e| panic!("the operation answered no JSON: {e}: {}", String::from_utf8_lossy(&output.stdout)))
}

/// The pictures of a fixture clip, decoded with the product's own reader.
fn decode_frames(path: &Path) -> Vec<mpeg2::DecodedFrame> {
    let stream = std::fs::read(path).unwrap();
    let mut reader = Mpeg2Reader::new();
    reader.push(&stream);
    reader.finish();
    let mut frames = Vec::new();
    loop {
        let next = reader.next_pictures().unwrap();
        if next.is_empty() {
            return frames;
        }
        frames.extend(next);
    }
}

/// The size a PNG header carries.
fn png_size(path: &Path) -> (u32, u32) {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "{} is not a PNG", path.display());
    assert_eq!(&bytes[12..16], b"IHDR", "{} carries no header", path.display());
    (u32::from_be_bytes(bytes[16..20].try_into().unwrap()), u32::from_be_bytes(bytes[20..24].try_into().unwrap()))
}

// ---------------------------------------------------------------------------
// Overlay removal
// ---------------------------------------------------------------------------

/// The letterbox bars of a captured frame stay put while the content behind
/// them moves, so the removal engine claims them and the operation writes the
/// cleaned pictures.
#[test]
fn overlay_removal_cleans_the_letterbox_and_writes_a_picture() {
    let dir = scratch_dir("overlay");
    let source = write_clip(&dir, "letterbox.m2v", &spec(64, 144, 24, 60, true));
    let output = dir.join("cleaned.png");

    let result = run_operation(
        &dir,
        &[
            "--overlay-removal",
            &json!({"source": source, "output": output}).to_string(),
        ],
    );

    assert_eq!(result["source"], "letterbox.m2v", "{result}");
    assert_eq!(result["frames"], 24, "{result}");
    assert_eq!(result["width"], 64, "{result}");
    assert_eq!(result["height"], 144, "{result}");
    let regions = result["regions"].as_array().expect("regions array");
    assert!(
        !regions.is_empty(),
        "the letterbox bars are overlays the engine must claim: {result}"
    );
    assert!(
        result["coverage_percent"].as_f64().unwrap_or(0.0) > 0.0,
        "the claimed regions cover part of the picture: {result}"
    );
    for region in regions {
        let kind = region["kind"].as_str().expect("region kind");
        assert!(
            matches!(kind, "bug" | "ticker" | "hud"),
            "an unexpected region kind: {region}"
        );
        assert!(region["pixels"].as_u64().unwrap_or(0) >= 48, "{region}");
    }
    assert_eq!(result["written"], 1, "{result}");
    assert_eq!(result["output"], output.to_string_lossy().as_ref(), "{result}");
    assert_eq!(png_size(&output), (64, 144), "the cleaned picture keeps the source size");
}

/// The operation's answer is the engine's own answer: the same detector run
/// over the same decoded pictures claims the same regions.
#[test]
fn overlay_removal_result_matches_the_engine() {
    let dir = scratch_dir("overlay-engine");
    let source = write_clip(&dir, "letterbox.m2v", &spec(64, 144, 24, 60, true));

    let result = run_operation(&dir, &["--overlay-removal", &json!({"source": source}).to_string()]);

    let frames: Vec<LumaFrame> = decode_frames(&source)
        .iter()
        .map(|frame| LumaFrame {
            width: frame.width,
            height: frame.height,
            samples: frame.y.clone(),
        })
        .collect();
    let clip = detect(&frames, &OverlaySettings::default()).unwrap();

    assert_eq!(
        result["regions"].as_array().unwrap().len(),
        clip.regions.len(),
        "the operation and the engine disagree on the region count: {result}"
    );
    for (region, claimed) in result["regions"].as_array().unwrap().iter().zip(&clip.regions) {
        assert_eq!(region["kind"].as_str().unwrap(), region_kind_label(claimed.kind));
        assert_eq!(region["pixels"].as_u64().unwrap(), claimed.pixel_count as u64);
    }
}

fn region_kind_label(kind: disc_library::overlay_removal::RegionKind) -> &'static str {
    match kind {
        disc_library::overlay_removal::RegionKind::None => "none",
        disc_library::overlay_removal::RegionKind::Bug => "bug",
        disc_library::overlay_removal::RegionKind::Ticker => "ticker",
        disc_library::overlay_removal::RegionKind::Hud => "hud",
    }
}

// ---------------------------------------------------------------------------
// Smart crop
// ---------------------------------------------------------------------------

/// The framing pass measures the letterbox of a real clip, cuts it, and the
/// result is a movie the product's own reader decodes back.
#[test]
fn smart_crop_cuts_the_letterbox_and_writes_a_decodable_movie() {
    let dir = scratch_dir("crop");
    let source = write_clip(&dir, "letterbox.m2v", &spec(64, 144, 24, 60, true));
    let output = dir.join("cropped.mp4");

    let result = run_operation(
        &dir,
        &["--smart-crop", &json!({"source": source, "output": output}).to_string()],
    );

    assert_eq!(result["label"], "letterbox.m2v", "{result}");
    let crop = &result["crop"];
    assert_eq!(crop["borders"]["top"], 64, "the top bar is measured: {result}");
    assert_eq!(crop["borders"]["bottom"], 64, "the bottom bar is measured: {result}");
    assert_eq!(crop["borders"]["left"], 0, "{result}");
    assert_eq!(crop["borders"]["right"], 0, "{result}");
    assert_eq!(crop["content"]["x"], 0, "{result}");
    assert_eq!(crop["content"]["y"], 64, "{result}");
    assert_eq!(crop["content"]["width"], 64, "{result}");
    assert_eq!(crop["content"]["height"], 16, "{result}");
    assert_eq!(result["written"], 24, "{result}");

    // The written movie decodes back through the product's own reader, which
    // proves the output is a real H.264 picture track and not a stub.
    let again = run_operation(
        &dir,
        &["--smart-crop", &json!({"source": output}).to_string()],
    );
    assert_eq!(again["label"], "cropped.mp4", "{again}");
    assert_eq!(again["size"], json!([64, 16]), "{again}");
    assert_eq!(again["crop"]["borders"]["top"], 0, "the cropped picture carries no bar: {again}");

    // The bare-source command line entry keeps its own shape, including its
    // own stem-only label.
    let legacy = run_operation(&dir, &["--smart-crop", source.to_str().unwrap()]);
    assert_eq!(legacy["label"], "letterbox", "{legacy}");
    assert_eq!(legacy["crop"]["borders"]["top"], 64, "{legacy}");
}

// ---------------------------------------------------------------------------
// Content match
// ---------------------------------------------------------------------------

/// Two copies of one recording group together and a different recording stays
/// out, through the JSON operation form and through the positional command
/// line form alike.
#[test]
fn content_match_groups_copies_in_both_cli_forms() {
    let dir = scratch_dir("match");
    let first = write_clip(&dir, "first.m2v", &spec(64, 96, 24, 60, false));
    let copy = dir.join("copy.m2v");
    std::fs::copy(&first, &copy).unwrap();
    let other = write_clip(&dir, "other.m2v", &spec(64, 144, 24, 200, false));

    let result = run_operation(
        &dir,
        &[
            "--content-match",
            &json!({"paths": [first, &copy, &other]}).to_string(),
        ],
    );

    assert_eq!(
        result["sources"],
        json!(["first.m2v", "copy.m2v", "other.m2v"]),
        "{result}"
    );
    let groups = result["copies"]["groups"].as_array().expect("copy groups");
    let grouped: Vec<Vec<String>> = groups
        .iter()
        .map(|group| {
            group
                .as_array()
                .unwrap()
                .iter()
                .map(|name| name.as_str().unwrap().to_owned())
                .collect()
        })
        .collect();
    assert!(
        grouped.iter().any(|group| {
            group.len() == 2
                && group.iter().any(|name| name == "first.m2v")
                && group.iter().any(|name| name == "copy.m2v")
        }),
        "the two copies of one recording group together: {result}"
    );
    assert!(
        !grouped.iter().any(|group| {
            group.iter().any(|name| name == "other.m2v")
                && group.len() > 1
        }),
        "the different recording stays out of the group: {result}"
    );
    assert!(result["series"].is_object(), "{result}");

    // The positional command line form answers the same grouping.
    let positional = run_operation(
        &dir,
        &[
            "--content-match",
            first.to_str().unwrap(),
            copy.to_str().unwrap(),
            other.to_str().unwrap(),
        ],
    );
    assert_eq!(positional["copies"], result["copies"], "both command line forms agree");
}

/// The grouping the operation answers is the engine's own grouping over the
/// same recordings.
#[test]
fn content_match_result_matches_the_engine() {
    let dir = scratch_dir("match-engine");
    let first = write_clip(&dir, "first.m2v", &spec(64, 96, 24, 60, false));
    let copy = dir.join("copy.m2v");
    std::fs::copy(&first, &copy).unwrap();
    let other = write_clip(&dir, "other.m2v", &spec(64, 144, 24, 200, false));

    let result = run_operation(
        &dir,
        &[
            "--content-match",
            &json!({"paths": [first, &copy, &other]}).to_string(),
        ],
    );

    let settings = MatchSettings::default();
    let sound = Sound {
        samples: Vec::new(),
        sample_rate: 0,
    };
    let recordings: Vec<_> = [first, copy, other]
        .iter()
        .map(|path| {
            let frames: Vec<Frame> = decode_frames(path)
                .iter()
                .map(|frame| Frame {
                    luma: frame.y.clone(),
                    width: frame.width as u32,
                    height: frame.height as u32,
                })
                .collect();
            build_recording(&frames, &sound, &settings)
        })
        .collect();
    let grouping = copy_grouping(&recordings, &settings);
    let names = ["first.m2v", "copy.m2v", "other.m2v"];
    let expected_groups: Vec<Vec<String>> = grouping
        .groups
        .iter()
        .map(|group| group.members.iter().map(|member| names[*member].to_owned()).collect())
        .collect();

    let actual_groups: Vec<Vec<String>> = result["copies"]["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|group| {
            group
                .as_array()
                .unwrap()
                .iter()
                .map(|name| name.as_str().unwrap().to_owned())
                .collect()
        })
        .collect();
    assert_eq!(
        actual_groups, expected_groups,
        "the operation and the engine disagree on the grouping: {result}"
    );
}

// ---------------------------------------------------------------------------
// The widget declaration and the serve surface
// ---------------------------------------------------------------------------

/// The operations widget declares every operation the registry carries, and
/// its digest still matches the declaration it ships with.
#[test]
fn the_operations_widget_declares_the_three_operations() {
    let source = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let widget: Value = serde_json::from_str(source).expect("the operations widget parses");
    for name in ["overlay_removal", "smart_crop", "content_match"] {
        let control = widget["controls"][name]
            .as_object()
            .unwrap_or_else(|| panic!("the operations widget must declare {name}"));
        assert!(
            control["label"].as_str().is_some_and(|label| !label.is_empty()),
            "{name} carries no label"
        );
        let fields = control["fields"].as_array().expect("fields");
        assert!(fields.iter().any(|field| field.as_str() == Some("source:path")), "{name}");
    }
    let digest = disc_library::dazzle_capture_studio_widgets::canonical_digest(source);
    assert_eq!(widget["content_digest"].as_str().unwrap(), digest);
}

struct ChildGuard(std::process::Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Start --serve over a real port and answer its advertised endpoint.
fn start_serve(data_dir: &Path) -> (ChildGuard, u16, String) {
    use std::io::{BufRead, BufReader};
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut settings = [""; 11];
    settings[9] = "true";
    std::fs::write(data_dir.join("settings"), settings.join("\n")).unwrap();
    let mut child = ChildGuard(
        std::process::Command::new(bin())
            .env("DISC_LIBRARY_DATA", data_dir)
            .args(["--serve", &port.to_string()])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn --serve"),
    );
    let mut line = String::new();
    BufReader::new(child.0.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert!(line.contains("/mcp"), "--serve failed to advertise /mcp (got {line:?})");
    let key = std::fs::read_to_string(data_dir.join("harness-v2.key")).unwrap();
    (child, port, key.trim().to_owned())
}

fn rpc(port: u16, key: &str, method: &str, params: Value) -> Value {
    use std::io::{Read, Write};
    let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(60)))
        .unwrap();
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1)
        .unwrap_or_else(|e| panic!("bad RPC reply: {e}: {response}"));
    reply["result"].clone()
}

/// The three operations answer over the real RPC surface: they are in the
/// tool list and they run against real media.
#[test]
fn serve_exposes_and_runs_the_three_operations() {
    let dir = scratch_dir("serve");
    let letterbox = write_clip(&dir, "letterbox.m2v", &spec(64, 144, 24, 60, true));
    let first = write_clip(&dir, "first.m2v", &spec(64, 96, 24, 60, false));
    let other = write_clip(&dir, "other.m2v", &spec(64, 144, 24, 200, false));

    let (_server, port, key) = start_serve(&dir);
    let listed = rpc(port, &key, "tools/list", json!({}));
    let names: Vec<&str> = listed["tools"]
        .as_array()
        .expect("the tool list")
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    for name in ["overlay_removal", "smart_crop", "content_match"] {
        assert!(names.contains(&name), "the tool list must carry {name}: {names:?}");
    }

    let call = |name: &str, args: Value| rpc(port, &key, "tools/call", json!({"name": name, "arguments": args}));

    let overlay = call("overlay_removal", json!({"source": letterbox}));
    assert_eq!(overlay["isError"], false, "{overlay}");
    assert!(
        overlay["structuredContent"]["regions"]
            .as_array()
            .is_some_and(|regions| !regions.is_empty()),
        "the RPC answer carries the claimed regions: {overlay}"
    );

    let crop = call("smart_crop", json!({"source": letterbox}));
    assert_eq!(crop["isError"], false, "{crop}");
    assert_eq!(crop["structuredContent"]["crop"]["borders"]["top"], 64, "{crop}");

    let matched = call(
        "content_match",
        json!({"paths": [first, other]}),
    );
    assert_eq!(matched["isError"], false, "{matched}");
    assert_eq!(
        matched["structuredContent"]["sources"],
        json!(["first.m2v", "other.m2v"]),
        "{matched}"
    );
    assert!(matched["structuredContent"]["copies"].is_object(), "{matched}");
}