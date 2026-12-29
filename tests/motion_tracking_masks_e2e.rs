//! End-to-end verification of the `motion_tracking_masks` operation on real
//! media. A bright square slides three pixels per frame across a grainy
//! checkerboard; the fixture ships as both an uncompressed DIB AVI and an
//! H.264 MP4. The suite drives the shipping CLI and the `--serve` MCP RPC
//! surface through every action - status, track, save_masks, load_masks and
//! apply - then decodes the rendered output to prove the tracked mask really
//! follows the square, frame after frame, and leaves the rest of the picture
//! alone.

use disc_library::media_pipeline::{
    color,
    h264::BaselineH264Decoder,
    mp4::{self, Mp4Brand, Mp4Writer},
    MediaTags,
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::Duration,
};

// ---------------------------------------------------------------------------
// The fixture geometry
// ---------------------------------------------------------------------------

const WIDTH: usize = 96;
const HEIGHT: usize = 64;
const FRAME_COUNT: usize = 8;
const ANCHOR_FRAME: u64 = 4;
const SQUARE: i32 = 10;
const SQUARE_X0: i32 = 16;
const SQUARE_Y0: i32 = 24;
const SPEED: i32 = 3;
/// The tracked point: the centre of the square's top-left corner pixel at the
/// anchor frame.
const ANCHOR_X: f64 = 28.5;
const ANCHOR_Y: f64 = 24.5;
/// The four corners of the square at the anchor frame, as a planar region.
const REGION_CORNERS: [[f64; 2]; 4] = [[28.5, 24.5], [37.5, 24.5], [37.5, 33.5], [28.5, 33.5]];
/// How far a tracked sample may sit from its known truth, in pixels. The
/// motion is three pixels per frame, so this still pins the trajectory.
const TRACK_TOLERANCE: f64 = 3.0;

fn square_x(frame: usize) -> i32 {
    SQUARE_X0 + SPEED * frame as i32
}

/// Where the tracker should place the anchor point on frame `frame`.
fn expected_x(frame: u64) -> f64 {
    (SQUARE_X0 + SPEED * frame as i32) as f64 + 0.5
}

/// One picture of the fixture: a grainy checkerboard with a bright square
/// sliding right. The grain is identical on every frame, so the only picture
/// change between frames is the square's motion.
fn fixture_frame(frame: usize) -> Vec<u8> {
    let mut out = vec![0u8; WIDTH * HEIGHT * 3];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let at = (y * WIDTH + x) * 3;
            let light = (x / 4 + y / 4) % 2 == 0;
            let noise = ((x * 31 + y * 17) % 23) as i32 - 11;
            let (r, g, b) = if light { (96, 100, 108) } else { (40, 44, 52) };
            out[at] = (r + noise).clamp(0, 255) as u8;
            out[at + 1] = (g + noise).clamp(0, 255) as u8;
            out[at + 2] = (b + noise).clamp(0, 255) as u8;
        }
    }
    let ox = square_x(frame);
    for y in SQUARE_Y0..SQUARE_Y0 + SQUARE {
        for x in ox..ox + SQUARE {
            let at = (y as usize * WIDTH + x as usize) * 3;
            out[at] = 235;
            out[at + 1] = 240;
            out[at + 2] = 245;
        }
    }
    out
}

fn fixture_frames() -> Vec<Vec<u8>> {
    (0..FRAME_COUNT).map(fixture_frame).collect()
}

/// The fixture as an uncompressed 24-bit DIB AVI. The bitmap height is
/// written negative so the DIB rows are top-down and the picture survives the
/// round trip in the order it was drawn.
fn build_avi(dir: &Path, frames: &[Vec<u8>]) -> PathBuf {
    fn avi_chunk(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len() + 1);
        out.extend_from_slice(tag);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        if body.len() % 2 != 0 {
            out.push(0);
        }
        out
    }
    fn avi_list(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut c = kind.to_vec();
        c.extend_from_slice(body);
        avi_chunk(b"LIST", &c)
    }

    let mut strh = vec![0u8; 56];
    strh[0..4].copy_from_slice(b"vids");
    strh[4..8].copy_from_slice(b"DIB ");
    strh[20..24].copy_from_slice(&1u32.to_le_bytes());
    strh[24..28].copy_from_slice(&25u32.to_le_bytes()); // 25 fps
    let mut strf = vec![0u8; 40];
    strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    strf[4..8].copy_from_slice(&(WIDTH as u32).to_le_bytes());
    // A negative height declares the DIB rows top-down.
    strf[8..12].copy_from_slice(&(-(HEIGHT as i32)).to_le_bytes());
    strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    strf[14..16].copy_from_slice(&24u16.to_le_bytes());

    let hdrl = avi_list(
        b"hdrl",
        &avi_list(
            b"strl",
            &[avi_chunk(b"strh", &strh), avi_chunk(b"strf", &strf)].concat(),
        ),
    );
    let stride = (WIDTH * 3 + 3) & !3;
    let mut movi_frames = Vec::new();
    for frame in frames {
        let mut dib = vec![0u8; stride * HEIGHT];
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let at = (y * WIDTH + x) * 3;
                let off = y * stride + x * 3;
                dib[off] = frame[at + 2];
                dib[off + 1] = frame[at + 1];
                dib[off + 2] = frame[at];
            }
        }
        movi_frames.extend(avi_chunk(b"00db", &dib));
    }
    let movi = avi_list(b"movi", &movi_frames);

    let mut avi = b"RIFF".to_vec();
    let riff_body_len = (4 + hdrl.len() + movi.len()) as u32;
    avi.extend_from_slice(&riff_body_len.to_le_bytes());
    avi.extend_from_slice(b"AVI ");
    avi.extend_from_slice(&hdrl);
    avi.extend_from_slice(&movi);

    let avi_path = dir.join("fixture.avi");
    fs::write(&avi_path, avi).unwrap();
    avi_path
}

/// Encodes the fixture AVI into an H.264 MP4 through the shipping pipeline,
/// so the tracking tests also run against decoded, compressed media.
fn encode_mp4(dir: &Path, avi: &Path) -> PathBuf {
    let mp4_path = dir.join("fixture.mp4");
    let out = bin_cmd(dir)
        .args([
            "--video-filters",
            &json!({
                "source": avi.to_str().unwrap(),
                "output": mp4_path.to_str().unwrap(),
                "effect": "color_correction",
                "bitrate_kbps": 8000,
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "the fixture encode failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(mp4_path.is_file(), "the encoder left no MP4 behind");
    mp4_path
}

/// Decodes an MP4 into RGB24 pictures through the library's own demuxer and
/// H.264 decoder, the way the product reads its own output.
fn decode_mp4(path: &Path) -> Vec<Vec<u8>> {
    let tracks = mp4::read_tracks(path).unwrap();
    let mut file = fs::File::open(path).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).expect("a video track");
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    let mut frames = Vec::new();
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, index).unwrap();
        let frame = decoder.decode_avcc_sample(&sample).unwrap();
        frames.push(
            color::yuv420p_to_rgb24(
                &frame.y,
                &frame.u,
                &frame.v,
                video.width as usize,
                video.height as usize,
            )
            .unwrap(),
        );
    }
    frames
}

struct Fixture {
    avi: PathBuf,
    mp4: PathBuf,
}

fn fixture(dir: &Path) -> Fixture {
    let frames = fixture_frames();
    let avi = build_avi(dir, &frames);
    let mp4 = encode_mp4(dir, &avi);
    Fixture { avi, mp4 }
}

// ---------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "disc-motion-tracking-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin_cmd(data_dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", data_dir);
    command
}

fn cli_ok(data_dir: &Path, request: &Value) -> Value {
    let output = bin_cmd(data_dir)
        .arg("--motion-tracking-masks")
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "the motion tracking masks call failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "the response is not JSON ({e}): {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn cli_shorthand_ok(data_dir: &Path, action: &str, request: &Value) -> Value {
    let output = bin_cmd(data_dir)
        .args(["--motion-tracking-masks", action, &request.to_string()])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "the shorthand motion tracking masks call failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "the shorthand response is not JSON ({e}): {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let output = bin_cmd(data_dir)
        .arg("--motion-tracking-masks")
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "the rejected call succeeded: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).trim().to_owned()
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

    fn call_ok(&self, arguments: Value) -> Value {
        let res = self.call_tool("motion_tracking_masks", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC motion_tracking_masks success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("motion_tracking_masks", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC motion_tracking_masks error for {arguments}, got {res}"
        );
        res.to_string()
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// 1. The status surface
// ---------------------------------------------------------------------------

#[test]
fn status_answers_with_the_full_operation_surface_on_cli_and_rpc() {
    let dir = ScratchDir::new("status");
    let out = cli_ok(dir.path(), &json!({"action": "status"}));
    assert_eq!(out["action"], "status");
    assert_eq!(
        out["actions"],
        json!(["status", "track", "save_masks", "load_masks", "apply"])
    );
    assert_eq!(
        out["shapes"],
        json!(["bezier", "polygon", "rectangle", "ellipse"])
    );
    assert_eq!(
        out["effects"],
        json!(["blur", "color_correction", "composite", "sharpen"])
    );
    assert_eq!(out["directions"], json!(["forward", "backward", "both"]));
    assert_eq!(
        out["easings"],
        json!(["hold", "linear", "ease_in", "ease_out", "ease_in_out"])
    );
    let defaults = &out["defaults"];
    assert_eq!(defaults["confidence_floor"], 0.05);
    assert_eq!(defaults["bitrate_kbps"], 8000);
    assert_eq!(defaults["pyramid_levels"], 3);
    assert_eq!(defaults["window"], 7);
    assert_eq!(defaults["search_radius"], 48);
    assert_eq!(defaults["workers"], 0);
    assert_eq!(
        out["tracker"],
        "coarse-to-fine pyramid block matching with sub-pixel refinement"
    );
    assert_eq!(out["engine"], "in-house");

    // The action-then-body shorthand answers the same status.
    let shorthand = cli_shorthand_ok(dir.path(), "status", &json!({}));
    assert_eq!(shorthand["action"], "status");
    assert_eq!(shorthand["actions"], out["actions"]);
}

// ---------------------------------------------------------------------------
// 2. Point tracking on both media
// ---------------------------------------------------------------------------

#[test]
fn the_cli_tracks_a_moving_square_through_avi_and_mp4() {
    let dir = ScratchDir::new("track-points");
    let fixture = fixture(dir.path());

    for (label, source) in [("avi", &fixture.avi), ("mp4", &fixture.mp4)] {
        let out = cli_ok(
            dir.path(),
            &json!({
                "action": "track",
                "source": source.to_str().unwrap(),
                "points": [{"id": "corner", "x": ANCHOR_X, "y": ANCHOR_Y}],
                "frame": ANCHOR_FRAME,
                "direction": "both",
                "step": 1,
                "workers": 1,
            }),
        );
        assert_eq!(out["action"], "track");
        assert_eq!(out["width"], WIDTH);
        assert_eq!(out["height"], HEIGHT);
        assert_eq!(out["frames"], FRAME_COUNT);

        let points = out["points"].as_array().unwrap();
        assert_eq!(points.len(), 1, "{label}: one point track expected");
        assert_eq!(points[0]["id"], "corner");
        assert_eq!(points[0]["anchor_x"], ANCHOR_X);
        assert_eq!(points[0]["anchor_y"], ANCHOR_Y);

        let samples = points[0]["samples"].as_array().unwrap();
        assert_eq!(
            samples.len(),
            FRAME_COUNT,
            "{label}: every frame must carry a sample: {samples:?}"
        );
        for (index, sample) in samples.iter().enumerate() {
            let frame = sample["frame"].as_u64().unwrap();
            assert_eq!(frame, index as u64, "{label}: sample order drifted");
            let x = sample["x"].as_f64().unwrap();
            let y = sample["y"].as_f64().unwrap();
            let confidence = sample["confidence"].as_f64().unwrap();
            assert!(
                (x - expected_x(index as u64)).abs() <= TRACK_TOLERANCE,
                "{label}: frame {frame} tracked to x={x}, expected about {}",
                expected_x(index as u64)
            );
            assert!(
                (y - ANCHOR_Y).abs() <= TRACK_TOLERANCE,
                "{label}: frame {frame} tracked to y={y}"
            );
            assert!(
                confidence >= 0.05,
                "{label}: frame {frame} carries confidence {confidence}"
            );
        }
        // The square moves three pixels right per frame, so the trajectory
        // must advance by roughly that much on every step.
        for pair in samples.windows(2) {
            let dx = pair[1]["x"].as_f64().unwrap() - pair[0]["x"].as_f64().unwrap();
            assert!(
                (2.0..=4.0).contains(&dx),
                "{label}: the trajectory advanced {dx} in one frame"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Planar region tracking
// ---------------------------------------------------------------------------

#[test]
fn the_cli_tracks_a_planar_region_and_fits_a_similarity() {
    let dir = ScratchDir::new("track-region");
    let fixture = fixture(dir.path());

    let corners: Vec<Value> = REGION_CORNERS
        .iter()
        .map(|corner| json!([corner[0], corner[1]]))
        .collect();
    let out = cli_ok(
        dir.path(),
        &json!({
            "action": "track",
            "source": fixture.mp4.to_str().unwrap(),
            "regions": [{"id": "plate", "points": corners}],
            "frame": ANCHOR_FRAME,
            "direction": "both",
            "step": 1,
            "workers": 1,
        }),
    );
    assert_eq!(out["action"], "track");

    let regions = out["regions"].as_array().unwrap();
    assert_eq!(regions.len(), 1, "one region track expected");
    assert_eq!(regions[0]["id"], "plate");
    let base = regions[0]["base"].as_array().unwrap();
    assert_eq!(base.len(), 4);

    let samples = regions[0]["samples"].as_array().unwrap();
    assert_eq!(
        samples.len(),
        FRAME_COUNT,
        "every frame must carry a region sample: {samples:?}"
    );
    for (index, sample) in samples.iter().enumerate() {
        let frame = sample["frame"].as_u64().unwrap();
        assert_eq!(frame, index as u64, "the region sample order drifted");
        let tracked = sample["corners"].as_array().unwrap();
        assert_eq!(tracked.len(), 4);
        let shift = SPEED as f64 * (frame as f64 - ANCHOR_FRAME as f64);
        for (corner_index, corner) in tracked.iter().enumerate() {
            let x = corner[0].as_f64().unwrap();
            let y = corner[1].as_f64().unwrap();
            assert!(
                (x - (REGION_CORNERS[corner_index][0] + shift)).abs() <= TRACK_TOLERANCE,
                "region frame {frame} corner {corner_index} tracked to x={x}"
            );
            assert!(
                (y - REGION_CORNERS[corner_index][1]).abs() <= TRACK_TOLERANCE,
                "region frame {frame} corner {corner_index} tracked to y={y}"
            );
        }
        let fit_error = sample["fit_error"].as_f64().unwrap();
        assert!(
            fit_error.is_finite(),
            "region frame {frame}: a non-finite fit"
        );
        assert!(
            fit_error < TRACK_TOLERANCE,
            "region frame {frame}: the similarity fit drifted {fit_error}"
        );
        let confidence = sample["confidence"].as_f64().unwrap();
        assert!(
            confidence >= 0.05,
            "region frame {frame} carries confidence {confidence}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Track reports and mask documents round trip
// ---------------------------------------------------------------------------

#[test]
fn track_reports_and_mask_documents_round_trip_through_disk() {
    let dir = ScratchDir::new("round-trip");
    let fixture = fixture(dir.path());

    let report_path = dir.join("track.json");
    let out = cli_ok(
        dir.path(),
        &json!({
            "action": "track",
            "source": fixture.avi.to_str().unwrap(),
            "points": [{"id": "corner", "x": ANCHOR_X, "y": ANCHOR_Y}],
            "frame": ANCHOR_FRAME,
            "direction": "both",
            "workers": 1,
            "report": report_path.to_str().unwrap(),
        }),
    );
    assert_eq!(out["track_file"], report_path.to_str().unwrap());
    assert!(report_path.is_file(), "the track report was never written");
    let report: Value = serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(report["width"], WIDTH);
    assert_eq!(report["height"], HEIGHT);
    assert_eq!(report["points"][0]["id"], "corner");
    assert_eq!(report["points"][0]["anchor_x"], ANCHOR_X);
    assert_eq!(
        report["points"][0]["samples"].as_array().unwrap().len(),
        FRAME_COUNT
    );

    let masks_path = dir.join("masks.json");
    let out = cli_ok(
        dir.path(),
        &json!({
            "action": "save_masks",
            "path": masks_path.to_str().unwrap(),
            "masks": [
                {
                    "id": "spot",
                    "shape": "rectangle",
                    "rect": {"x": 28, "y": 24, "width": 10, "height": 10},
                    "track": "corner",
                    "keyframes": [
                        {"frame": 0, "offset": {"x": 0, "y": 0}, "easing": "linear"},
                        {"frame": 7, "offset": {"x": 21, "y": 0}, "easing": "ease_in_out"}
                    ],
                    "effect": {"kind": "blur", "region": "inside", "radius": 3}
                },
                {
                    "id": "banner",
                    "shape": "bezier",
                    "closed": true,
                    "points": [
                        {"x": 10, "y": 44},
                        {"x": 86, "y": 44},
                        {"x": 86, "y": 58},
                        {"x": 10, "y": 58}
                    ],
                    "invert": true,
                    "keyframes": [
                        {"frame": 0, "offset": {"x": 0, "y": 0}, "feather": 2.0, "opacity": 0.8}
                    ]
                }
            ],
        }),
    );
    assert_eq!(out["action"], "save_masks");
    assert_eq!(out["masks"], 2);
    assert_eq!(out["path"], masks_path.to_str().unwrap());

    // The document on disk carries the tracked mask verbatim.
    let document: Value = serde_json::from_str(&fs::read_to_string(&masks_path).unwrap()).unwrap();
    let list = document["masks"].as_array().unwrap();
    assert_eq!(list.len(), 2);
    let spot = &list[0];
    assert_eq!(spot["id"], "spot");
    assert_eq!(spot["shape"], "rectangle");
    assert_eq!(spot["track"]["point"], "corner");
    assert_eq!(spot["rect"]["x"].as_f64().unwrap(), 28.0);
    assert_eq!(spot["rect"]["width"].as_f64().unwrap(), 10.0);
    assert_eq!(spot["keyframes"].as_array().unwrap().len(), 2);
    assert_eq!(spot["effect"]["kind"], "blur");
    let banner = &list[1];
    assert_eq!(banner["id"], "banner");
    assert_eq!(banner["shape"], "bezier");
    assert_eq!(banner["invert"], true);
    assert_eq!(banner["points"].as_array().unwrap().len(), 4);
    assert_eq!(banner["keyframes"][0]["feather"], 2.0);
    assert_eq!(banner["keyframes"][0]["opacity"], 0.8);

    // load_masks reads the document back with its identity intact.
    let out = cli_ok(
        dir.path(),
        &json!({"action": "load_masks", "path": masks_path.to_str().unwrap()}),
    );
    assert_eq!(out["action"], "load_masks");
    let loaded = out["masks"].as_array().unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0]["id"], "spot");
    assert_eq!(loaded[0]["shape"], "rectangle");
    assert_eq!(loaded[0]["track"]["point"], "corner");
    assert_eq!(loaded[1]["id"], "banner");
    assert_eq!(loaded[1]["shape"], "bezier");

    // apply consumes the saved document and the track file together.
    let rendered = dir.join("from-document.mp4");
    let out = cli_ok(
        dir.path(),
        &json!({
            "action": "apply",
            "source": fixture.avi.to_str().unwrap(),
            "output": rendered.to_str().unwrap(),
            "masks_file": masks_path.to_str().unwrap(),
            "track_file": report_path.to_str().unwrap(),
            "bitrate_kbps": 8000,
        }),
    );
    assert_eq!(out["action"], "apply");
    assert_eq!(out["frames"], FRAME_COUNT);
    let masks = out["masks"].as_array().unwrap();
    assert_eq!(masks.len(), 2);
    // The tracked rectangle covers roughly its own area on every frame; the
    // banner carries no effect and renders nothing.
    assert!(
        masks[0]["covered_mean"].as_f64().unwrap() > 60.0,
        "the tracked mask covered too little: {masks:?}"
    );
    assert_eq!(masks[1]["covered_mean"], 0.0);
    assert!(rendered.is_file());
    assert!(fs::metadata(&rendered).unwrap().len() > 1024);
}

// ---------------------------------------------------------------------------
// 5. The tracked mask follows the square through the render
// ---------------------------------------------------------------------------

#[test]
fn apply_renders_a_tracked_mask_that_follows_the_square() {
    let dir = ScratchDir::new("follow");
    let fixture = fixture(dir.path());

    let track_path = dir.join("track.json");
    cli_ok(
        dir.path(),
        &json!({
            "action": "track",
            "source": fixture.mp4.to_str().unwrap(),
            "points": [{"id": "corner", "x": ANCHOR_X, "y": ANCHOR_Y}],
            "frame": ANCHOR_FRAME,
            "direction": "both",
            "workers": 1,
            "report": track_path.to_str().unwrap(),
        }),
    );

    let rendered = dir.join("rendered.mp4");
    let out = cli_ok(
        dir.path(),
        &json!({
            "action": "apply",
            "source": fixture.mp4.to_str().unwrap(),
            "output": rendered.to_str().unwrap(),
            "masks": [{
                "id": "spot",
                "shape": "rectangle",
                "rect": {"x": 28, "y": 24, "width": 10, "height": 10},
                "track": "corner",
                "effect": {"kind": "composite", "color": {"red": 255, "green": 0, "blue": 0}}
            }],
            "track_file": track_path.to_str().unwrap(),
            "bitrate_kbps": 8000,
        }),
    );
    assert_eq!(out["action"], "apply");
    assert_eq!(out["width"], WIDTH);
    assert_eq!(out["height"], HEIGHT);
    assert_eq!(out["frames"], FRAME_COUNT);
    assert_eq!(out["masks"][0]["id"], "spot");
    assert!(
        out["masks"][0]["covered_mean"].as_f64().unwrap() > 60.0,
        "the mask covered too little of the picture: {out}"
    );
    assert!(
        out["masks"][0]["inside_delta"].as_f64().unwrap() > 100.0,
        "the composite left the mask interior untouched: {out}"
    );
    assert!(rendered.is_file());

    // Decode the render and prove the red mask sits on the square on every
    // frame, and nowhere else.
    let frames = decode_mp4(&rendered);
    assert_eq!(frames.len(), FRAME_COUNT);
    for (frame_index, frame) in frames.iter().enumerate() {
        assert_eq!(frame.len(), WIDTH * HEIGHT * 3);
        // The centre 4x4 of the square must be red: the composite mask is
        // still on the square even with the tracker's slack.
        let mut red = 0u64;
        let mut green = 0u64;
        let mut blue = 0u64;
        for y in 26..30 {
            for x in (square_x(frame_index) + 2)..(square_x(frame_index) + 6) {
                let at = (y * WIDTH + x as usize) * 3;
                red += frame[at] as u64;
                green += frame[at + 1] as u64;
                blue += frame[at + 2] as u64;
            }
        }
        assert!(
            red > 180 * 16 && green < 120 * 16 && blue < 120 * 16,
            "frame {frame_index}: the tracked mask left the square (r={} g={} b={})",
            red / 16,
            green / 16,
            blue / 16
        );
        // The control region stays clear of the square's whole trajectory, so
        // the mask must never tint it.
        let mut control_red = 0u64;
        for y in 40..52 {
            for x in 60..72 {
                control_red += frame[(y * WIDTH + x) * 3] as u64;
            }
        }
        assert!(
            control_red < 150 * 144,
            "frame {frame_index}: the mask leaked into the control region"
        );
    }
}

// ---------------------------------------------------------------------------
// 6. The served MCP surface
// ---------------------------------------------------------------------------

#[test]
fn the_serve_surface_tracks_masks_and_rejects_bad_requests() {
    let dir = ScratchDir::new("serve");
    let fixture = fixture(dir.path());
    let server = ServeHarness::start(dir.path());

    let status = server.call_ok(json!({"action": "status"}));
    assert_eq!(status["action"], "status");
    assert_eq!(
        status["actions"],
        json!(["status", "track", "save_masks", "load_masks", "apply"])
    );

    let tracked = server.call_ok(json!({
        "action": "track",
        "source": fixture.mp4.to_str().unwrap(),
        "points": [{"id": "corner", "x": ANCHOR_X, "y": ANCHOR_Y}],
        "frame": ANCHOR_FRAME,
        "direction": "both",
        "workers": 1,
    }));
    let points = tracked["points"].as_array().unwrap();
    assert_eq!(points.len(), 1);
    let samples = points[0]["samples"].as_array().unwrap();
    assert_eq!(
        samples.len(),
        FRAME_COUNT,
        "the served track lost frames: {samples:?}"
    );
    for (index, sample) in samples.iter().enumerate() {
        let x = sample["x"].as_f64().unwrap();
        assert!(
            (x - expected_x(index as u64)).abs() <= TRACK_TOLERANCE,
            "served track frame {index} drifted to x={x}"
        );
    }

    let masks_path = dir.join("serve-masks.json");
    let saved = server.call_ok(json!({
        "action": "save_masks",
        "path": masks_path.to_str().unwrap(),
        "masks": [{
            "id": "spot",
            "shape": "rectangle",
            "rect": {"x": 28, "y": 24, "width": 10, "height": 10},
            "track": "corner",
            "effect": {"kind": "blur", "radius": 3}
        }],
    }));
    assert_eq!(saved["masks"], 1);
    let loaded = server.call_ok(json!({
        "action": "load_masks",
        "path": masks_path.to_str().unwrap(),
    }));
    assert_eq!(loaded["masks"][0]["id"], "spot");
    assert_eq!(loaded["masks"][0]["track"]["point"], "corner");

    let track_path = dir.join("serve-track.json");
    server.call_ok(json!({
        "action": "track",
        "source": fixture.mp4.to_str().unwrap(),
        "points": [{"id": "corner", "x": ANCHOR_X, "y": ANCHOR_Y}],
        "frame": ANCHOR_FRAME,
        "direction": "both",
        "workers": 1,
        "report": track_path.to_str().unwrap(),
    }));
    let rendered = dir.join("serve-render.mp4");
    let applied = server.call_ok(json!({
        "action": "apply",
        "source": fixture.mp4.to_str().unwrap(),
        "output": rendered.to_str().unwrap(),
        "masks": [{
            "id": "spot",
            "shape": "rectangle",
            "rect": {"x": 28, "y": 24, "width": 10, "height": 10},
            "track": "corner",
            "effect": {"kind": "composite", "color": {"red": 255, "green": 0, "blue": 0}}
        }],
        "track_file": track_path.to_str().unwrap(),
    }));
    assert_eq!(applied["action"], "apply");
    assert_eq!(applied["frames"], FRAME_COUNT);
    assert!(rendered.is_file());

    // The served contract rejects an unknown field.
    let err = server.call_err(json!({
        "action": "track",
        "source": fixture.mp4.to_str().unwrap(),
        "points": [{"id": "corner", "x": ANCHOR_X, "y": ANCHOR_Y}],
        "frame": ANCHOR_FRAME,
        "nonsense": 1,
    }));
    assert!(err.contains("nonsense"), "{err}");

    // The served contract rejects an unknown action.
    let err = server.call_err(json!({"action": "nonsense"}));
    assert!(err.contains("nonsense"), "{err}");
}

// ---------------------------------------------------------------------------
// 7. Refusals
// ---------------------------------------------------------------------------

#[test]
fn the_cli_refuses_bad_actions_fields_and_missing_inputs() {
    let dir = ScratchDir::new("errors");
    let fixture = fixture(dir.path());

    let err = cli_err(dir.path(), &json!({"action": "nonsense"}));
    assert!(err.contains("nonsense"), "{err}");

    let err = cli_err(
        dir.path(),
        &json!({
            "action": "track",
            "source": fixture.avi.to_str().unwrap(),
            "points": [{"id": "corner", "x": ANCHOR_X, "y": ANCHOR_Y}],
            "nonsense": 1,
        }),
    );
    assert!(err.contains("nonsense"), "{err}");

    let err = cli_err(
        dir.path(),
        &json!({
            "action": "track",
            "points": [{"id": "corner", "x": ANCHOR_X, "y": ANCHOR_Y}],
        }),
    );
    assert!(err.contains("source"), "{err}");

    let err = cli_err(
        dir.path(),
        &json!({"action": "track", "source": fixture.avi.to_str().unwrap()}),
    );
    assert!(err.contains("points"), "{err}");

    let err = cli_err(
        dir.path(),
        &json!({
            "action": "track",
            "source": fixture.avi.to_str().unwrap(),
            "points": [{"id": "corner", "x": ANCHOR_X, "y": ANCHOR_Y}],
            "frame": 100,
        }),
    );
    assert!(err.contains("anchor"), "{err}");

    let err = cli_err(
        dir.path(),
        &json!({
            "action": "apply",
            "source": fixture.avi.to_str().unwrap(),
            "output": dir.join("never.mp4").to_str().unwrap(),
            "masks": [{
                "id": "spot",
                "shape": "rectangle",
                "rect": {"x": 28, "y": 24, "width": 10, "height": 10}
            }],
            "masks_file": dir.join("never.json").to_str().unwrap(),
        }),
    );
    assert!(err.contains("both"), "{err}");

    let err = cli_err(
        dir.path(),
        &json!({"action": "load_masks", "path": dir.join("missing.json").to_str().unwrap()}),
    );
    assert!(err.contains("could not be read"), "{err}");
}

// ---------------------------------------------------------------------------
// 8. High-precision (10-bit v210 and 16-bit RGBA b64a) preservation
// ---------------------------------------------------------------------------

fn pack_v210_frame(width: usize, height: usize, y: &[u16], cb: &[u16], cr: &[u16]) -> Vec<u8> {
    let cw = width / 2;
    let row_bytes = width.div_ceil(48) * 128;
    let groups = width.div_ceil(6);
    let mut out = vec![0u8; row_bytes * height];
    for row in 0..height {
        let y_row = &y[row * width..(row + 1) * width];
        let cb_row = &cb[row * cw..(row + 1) * cw];
        let cr_row = &cr[row * cw..(row + 1) * cw];
        let dst = &mut out[row * row_bytes..(row + 1) * row_bytes];
        for g in 0..groups {
            let x = g * 6;
            let cx = g * 3;
            let y_at = |i: usize| u32::from(y_row[i.min(width - 1)] & 0x3FF);
            let cb_at = |i: usize| u32::from(cb_row[i.min(cw - 1)] & 0x3FF);
            let cr_at = |i: usize| u32::from(cr_row[i.min(cw - 1)] & 0x3FF);
            let w0 = cb_at(cx) | (y_at(x) << 10) | (cr_at(cx) << 20);
            let w1 = y_at(x + 1) | (cb_at(cx + 1) << 10) | (y_at(x + 2) << 20);
            let w2 = cr_at(cx + 1) | (y_at(x + 3) << 10) | (cb_at(cx + 2) << 20);
            let w3 = y_at(x + 4) | (cr_at(cx + 2) << 10) | (y_at(x + 5) << 20);
            let off = g * 16;
            dst[off..off + 4].copy_from_slice(&w0.to_le_bytes());
            dst[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
            dst[off + 8..off + 12].copy_from_slice(&w2.to_le_bytes());
            dst[off + 12..off + 16].copy_from_slice(&w3.to_le_bytes());
        }
    }
    out
}

fn unpack_v210_y(sample: &[u8], width: usize, height: usize) -> Vec<u16> {
    let row_bytes = width.div_ceil(48) * 128;
    let groups = width.div_ceil(6);
    let mut y = vec![0u16; width * height];
    for row in 0..height {
        let src = &sample[row * row_bytes..(row + 1) * row_bytes];
        let y_row = &mut y[row * width..(row + 1) * width];
        for g in 0..groups {
            let off = g * 16;
            let w0 = u32::from_le_bytes(src[off..off + 4].try_into().unwrap());
            let w1 = u32::from_le_bytes(src[off + 4..off + 8].try_into().unwrap());
            let w2 = u32::from_le_bytes(src[off + 8..off + 12].try_into().unwrap());
            let w3 = u32::from_le_bytes(src[off + 12..off + 16].try_into().unwrap());
            let x = g * 6;
            let vals = [
                ((w0 >> 10) & 0x3FF) as u16,
                (w1 & 0x3FF) as u16,
                ((w1 >> 20) & 0x3FF) as u16,
                ((w2 >> 10) & 0x3FF) as u16,
                (w3 & 0x3FF) as u16,
                ((w3 >> 20) & 0x3FF) as u16,
            ];
            for (k, &v) in vals.iter().enumerate() {
                if x + k < width {
                    y_row[x + k] = v;
                }
            }
        }
    }
    y
}

fn pack_b64a_frame(pixels: &[[u16; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 8);
    for &[a, r, g, b] in pixels {
        out.extend_from_slice(&a.to_be_bytes());
        out.extend_from_slice(&r.to_be_bytes());
        out.extend_from_slice(&g.to_be_bytes());
        out.extend_from_slice(&b.to_be_bytes());
    }
    out
}

fn unpack_b64a_frame(sample: &[u8]) -> Vec<[u16; 4]> {
    sample
        .chunks_exact(8)
        .map(|c| {
            [
                u16::from_be_bytes([c[0], c[1]]),
                u16::from_be_bytes([c[2], c[3]]),
                u16::from_be_bytes([c[4], c[5]]),
                u16::from_be_bytes([c[6], c[7]]),
            ]
        })
        .collect()
}

/// Builds a real 10-bit 4:2:2 `v210` QuickTime MOV carrying fine 10-bit luma
/// codes (non-multiples of 4) that 8-bit RGB24/H.264 quantization would erase,
/// plus a moving textured bright square.
fn build_v210_mov(dir: &Path) -> PathBuf {
    let path = dir.join("fixture-10bit-v210.mov");
    let mut writer = Mp4Writer::create(
        &path,
        WIDTH as u32,
        HEIGHT as u32,
        25,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_picture_rate(25, 1).unwrap();
    writer.set_color_info(1, 1, 1, false);
    writer.set_video_codec(*b"v210", [0; 4], Vec::new());

    for frame in 0..FRAME_COUNT {
        let mut y = vec![0u16; WIDTH * HEIGHT];
        let mut cb = vec![512u16; (WIDTH / 2) * HEIGHT];
        let mut cr = vec![512u16; (WIDTH / 2) * HEIGHT];
        for py in 0..HEIGHT {
            for px in 0..WIDTH {
                let light = (px / 4 + py / 4) % 2 == 0;
                // Distinct 10-bit values (301, 303, 417, 419) that are NOT
                // multiples of 4 and survive only in >=10-bit precision.
                let base = if light { 417u16 } else { 221u16 };
                let fine = ((px + py * 3) % 4) as u16;
                y[py * WIDTH + px] = base + fine;
            }
        }
        // Plant exact fine 10-bit luma codes in the untouched control corner.
        y[48 * WIDTH + 72] = 301;
        y[48 * WIDTH + 73] = 302;
        y[48 * WIDTH + 74] = 303;
        cb[48 * (WIDTH / 2) + 36] = 515;
        cr[48 * (WIDTH / 2) + 36] = 509;

        let ox = square_x(frame);
        for py in SQUARE_Y0..SQUARE_Y0 + SQUARE {
            for px in ox..ox + SQUARE {
                y[py as usize * WIDTH + px as usize] = 921;
            }
        }
        let sample = pack_v210_frame(WIDTH, HEIGHT, &y, &cb, &cr);
        writer.write_video_sample(&sample, true).unwrap();
    }
    writer.finish().unwrap();
    path
}

/// Builds a real 16-bit RGBA `b64a` QuickTime MOV carrying non-8-bit 16-bit
/// RGB values and a 16-bit semi-transparent alpha channel.
fn build_b64a_mov(dir: &Path) -> PathBuf {
    let path = dir.join("fixture-16bit-b64a.mov");
    let mut writer = Mp4Writer::create(
        &path,
        WIDTH as u32,
        HEIGHT as u32,
        25,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_picture_rate(25, 1).unwrap();
    writer.set_color_info(1, 1, 1, true);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());

    for frame in 0..4 {
        let mut pixels = vec![[41_234u16, 12_345u16, 23_456u16, 34_567u16]; WIDTH * HEIGHT];
        let ox = square_x(frame);
        for py in SQUARE_Y0..SQUARE_Y0 + SQUARE {
            for px in ox..ox + SQUARE {
                pixels[py as usize * WIDTH + px as usize] = [54_321, 60_111, 60_222, 60_333];
            }
        }
        let sample = pack_b64a_frame(&pixels);
        writer.write_video_sample(&sample, true).unwrap();
    }
    writer.finish().unwrap();
    path
}

#[test]
fn high_precision_v210_and_b64a_media_preserve_bit_depth_and_alpha() {
    let dir = ScratchDir::new("precision");

    // --- 1. 10-bit 4:2:2 v210 MOV -> track + apply -> 10-bit v210 MOV & 10-bit HEVC MP4 ---
    let v210_src = build_v210_mov(dir.path());
    let track_path = dir.join("v210-track.json");
    let tracked = cli_ok(
        dir.path(),
        &json!({
            "action": "track",
            "source": v210_src.to_str().unwrap(),
            "points": [{"id": "corner", "x": ANCHOR_X, "y": ANCHOR_Y}],
            "frame": ANCHOR_FRAME,
            "direction": "both",
            "workers": 1,
            "report": track_path.to_str().unwrap(),
        }),
    );
    assert_eq!(tracked["bit_depth"], 10);
    assert_eq!(tracked["streaming"], true);
    let samples = tracked["points"][0]["samples"].as_array().unwrap();
    assert_eq!(samples.len(), FRAME_COUNT);

    let out_v210 = dir.join("out-10bit.mov");
    let applied = cli_ok(
        dir.path(),
        &json!({
            "action": "apply",
            "source": v210_src.to_str().unwrap(),
            "output": out_v210.to_str().unwrap(),
            "masks": [{
                "id": "spot",
                "shape": "rectangle",
                "rect": {"x": 28, "y": 24, "width": 10, "height": 10},
                "track": "corner",
                "effect": {"kind": "composite", "color": {"red": 255, "green": 0, "blue": 0}}
            }],
            "track_file": track_path.to_str().unwrap(),
        }),
    );
    assert_eq!(applied["source_bit_depth"], 10);
    assert_eq!(applied["bit_depth"], 10);
    assert_eq!(applied["codec"], "v210");
    assert_eq!(applied["chroma"], "422");

    // Inspect the written MOV directly from disk: codec must be v210 and
    // untouched 10-bit luma codes (301, 302, 303) must survive bit-exactly!
    let tracks = mp4::read_tracks(&out_v210).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(
        video.codec, "v210",
        "output must stay 10-bit v210, not H.264"
    );
    assert_eq!(video.sizes.len(), FRAME_COUNT);
    let mut file = fs::File::open(&out_v210).unwrap();
    let raw0 = mp4::read_sample(&mut file, video, 0).unwrap();
    let y0 = unpack_v210_y(&raw0, WIDTH, HEIGHT);
    assert_eq!(
        [
            y0[48 * WIDTH + 72],
            y0[48 * WIDTH + 73],
            y0[48 * WIDTH + 74]
        ],
        [301, 302, 303],
        "fine 10-bit luma values outside mask must not be quantized to 8-bit"
    );
    // Inside the red composite mask on frame 0 (around x=20, y=28), luma drops
    // far below the bright 921 square.
    assert!(
        y0[28 * WIDTH + 20] < 400,
        "tracked composite mask must modify the moving square in 10-bit v210 (got Y={})",
        y0[28 * WIDTH + 20]
    );

    // 10-bit v210 into .mp4 must choose lossless 10-bit HEVC (hvc1), NOT 8-bit H.264!
    let out_hevc = dir.join("out-10bit.mp4");
    let applied_hevc = cli_ok(
        dir.path(),
        &json!({
            "action": "apply",
            "source": v210_src.to_str().unwrap(),
            "output": out_hevc.to_str().unwrap(),
            "masks": [{
                "id": "spot",
                "shape": "rectangle",
                "rect": {"x": 28, "y": 24, "width": 10, "height": 10},
                "effect": {"kind": "composite", "color": {"red": 255, "green": 0, "blue": 0}}
            }],
        }),
    );
    assert_eq!(applied_hevc["bit_depth"], 10);
    assert_eq!(applied_hevc["codec"], "hevc_intra");
    let hevc_tracks = mp4::read_tracks(&out_hevc).unwrap();
    let hevc_video = hevc_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(
        hevc_video.codec, "hvc1",
        "10-bit MP4 output must encode 10-bit HEVC, not H.264"
    );

    // --- 2. 16-bit RGBA b64a MOV -> apply -> 16-bit RGBA b64a MOV preserving 16-bit RGB + alpha ---
    let b64a_src = build_b64a_mov(dir.path());
    let out_b64a = dir.join("out-16bit.mov");
    let applied_16 = cli_ok(
        dir.path(),
        &json!({
            "action": "apply",
            "source": b64a_src.to_str().unwrap(),
            "output": out_b64a.to_str().unwrap(),
            "masks": [{
                "id": "box16",
                "shape": "rectangle",
                "rect": {"x": 16, "y": 24, "width": 12, "height": 12},
                "effect": {"kind": "composite", "color": {"red": 200, "green": 100, "blue": 50}}
            }],
        }),
    );
    assert_eq!(applied_16["source_bit_depth"], 16);
    assert_eq!(applied_16["bit_depth"], 16);
    assert_eq!(applied_16["codec"], "b64a");
    assert_eq!(applied_16["has_alpha"], true);

    let b64a_tracks = mp4::read_tracks(&out_b64a).unwrap();
    let b64a_video = b64a_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(b64a_video.codec, "b64a");
    let mut b64a_file = fs::File::open(&out_b64a).unwrap();
    let raw_b64a = mp4::read_sample(&mut b64a_file, b64a_video, 0).unwrap();
    let decoded = unpack_b64a_frame(&raw_b64a);
    // Untouched background pixel retains exact 16-bit RGB AND 16-bit alpha.
    assert_eq!(
        decoded[2 * WIDTH + 2],
        [41_234, 12_345, 23_456, 34_567],
        "16-bit RGB and alpha outside mask must remain bit-exact"
    );
    // Masked pixel is composited at 16-bit precision while preserving its 16-bit alpha.
    assert_eq!(
        decoded[28 * WIDTH + 20],
        [54_321, 200 * 257, 100 * 257, 50 * 257],
        "masked pixel must composite at 16-bit precision and keep source 16-bit alpha"
    );

    // Writing a 16-bit alpha source to .mp4 must refuse cleanly rather than silently downgrading.
    let bad_mp4 = dir.join("refused-downgrade.mp4");
    let err = cli_err(
        dir.path(),
        &json!({
            "action": "apply",
            "source": b64a_src.to_str().unwrap(),
            "output": bad_mp4.to_str().unwrap(),
            "masks": [{
                "id": "box16",
                "shape": "rectangle",
                "rect": {"x": 16, "y": 24, "width": 12, "height": 12},
                "effect": {"kind": "composite", "color": {"red": 255, "green": 0, "blue": 0}}
            }],
        }),
    );
    assert!(
        err.contains("alpha") || err.contains(".mov"),
        "expected precision/alpha refusal for .mp4, got: {err}"
    );
    assert!(!bad_mp4.exists(), "refused output must not be created");
}

// ---------------------------------------------------------------------------
// 9. Rotated rectangle & ellipse masks through tracking, generation, and export
// ---------------------------------------------------------------------------

/// Builds a 6-frame 16-bit MOV where a textured bright 20x20 square centered at
/// (48, 32) rotates from 0 deg to 45 deg in 9-degree increments.
fn build_rotating_square_mov(dir: &Path) -> PathBuf {
    let path = dir.join("rotating-square.mov");
    let mut writer = Mp4Writer::create(
        &path,
        WIDTH as u32,
        HEIGHT as u32,
        25,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_picture_rate(25, 1).unwrap();
    writer.set_color_info(1, 1, 1, true);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());

    let cx = 48.0f64;
    let cy = 32.0f64;
    let half = 10.0f64;

    for frame in 0..6 {
        let angle = (frame as f64 * 9.0).to_radians();
        let (cos_a, sin_a) = (angle.cos(), angle.sin());
        let mut pixels = vec![[65535u16, 0, 0, 0]; WIDTH * HEIGHT];
        for py in 0..HEIGHT {
            for px in 0..WIDTH {
                let dx = px as f64 + 0.5 - cx;
                let dy = py as f64 + 0.5 - cy;
                // Inverse-rotate into the square's local frame
                let lx = dx * cos_a + dy * sin_a;
                let ly = -dx * sin_a + dy * cos_a;
                let inside = lx.abs() <= half && ly.abs() <= half;
                let bg = 24u16 * 257;
                if inside {
                    // Four distinct quadrant luminances plus crisp corner fiducial dots
                    // so every corner of the rotating card is uniquely identifiable.
                    let quad_base: u16 = match (lx >= 0.0, ly >= 0.0) {
                        (false, false) => 245,
                        (true, false) => 190,
                        (true, true) => 140,
                        (false, true) => 215,
                    };
                    let near_corner =
                        (lx.abs() - 7.0).abs() <= 1.5 && (ly.abs() - 7.0).abs() <= 1.5;
                    let fg = if near_corner {
                        35u16 * 257
                    } else {
                        quad_base * 257
                    };
                    pixels[py * WIDTH + px] = [65535, fg, fg, fg];
                } else {
                    pixels[py * WIDTH + px] = [65535, bg, bg, bg];
                }
            }
        }
        writer
            .write_video_sample(&pack_b64a_frame(&pixels), true)
            .unwrap();
    }
    writer.finish().unwrap();
    path
}

#[test]
fn rotated_rectangle_and_ellipse_masks_survive_tracking_generation_and_export() {
    let dir = ScratchDir::new("rotation");
    let src = build_rotating_square_mov(dir.path());

    // Track the 4 corners of the rotating square at frame 0 (center 48, 32; half=10).
    let track_path = dir.join("rot-track.json");
    let tracked = cli_ok(
        dir.path(),
        &json!({
            "action": "track",
            "source": src.to_str().unwrap(),
            "regions": [{
                "id": "rot_plate",
                "points": [[41.0, 25.0], [55.0, 25.0], [55.0, 39.0], [41.0, 39.0]]
            }],
            "frame": 0,
            "direction": "forward",
            "window": 7,
            "search_radius": 8,
            "workers": 1,
            "report": track_path.to_str().unwrap(),
        }),
    );
    let region_samples = tracked["regions"][0]["samples"].as_array().unwrap();
    assert_eq!(
        region_samples.len(),
        6,
        "all 6 rotating frames should be tracked"
    );
    let final_rot = region_samples[5]["rotation_deg"].as_f64().unwrap();
    assert!(
        (final_rot - 45.0).abs() < 12.0,
        "tracked region should recover ~45 deg rotation on frame 5, got {final_rot:.2}; samples={region_samples:?}"
    );

    // Export and reload rotated rectangle + rotated ellipse mask definitions.
    let masks_path = dir.join("rotated-masks.json");
    let masks_def = json!([
        {
            "id": "tracked_rect",
            "shape": "rectangle",
            "rect": {"x": 38.0, "y": 22.0, "width": 20.0, "height": 20.0},
            "track": {"region": "rot_plate"},
            "effect": {"kind": "composite", "color": {"red": 255, "green": 0, "blue": 0}}
        },
        {
            "id": "rotated_ellipse",
            "shape": "ellipse",
            "ellipse": {"cx": 16.0, "cy": 32.0, "rx": 14.0, "ry": 4.0, "rotation": 90.0},
            "effect": {"kind": "composite", "color": {"red": 0, "green": 0, "blue": 255}}
        }
    ]);
    cli_ok(
        dir.path(),
        &json!({
            "action": "save_masks",
            "path": masks_path.to_str().unwrap(),
            "masks": masks_def,
        }),
    );
    let loaded = cli_ok(
        dir.path(),
        &json!({"action": "load_masks", "path": masks_path.to_str().unwrap()}),
    );
    let loaded_masks = loaded["masks"].as_array().unwrap();
    assert_eq!(loaded_masks.len(), 2);
    assert_eq!(loaded_masks[1]["rotation"], 90.0);
    assert_eq!(loaded_masks[1]["ellipse"]["rotation"], 90.0);

    // Apply the reloaded rotated masks onto the real rotating clip.
    let rendered = dir.join("rotated-out.mov");
    let applied = cli_ok(
        dir.path(),
        &json!({
            "action": "apply",
            "source": src.to_str().unwrap(),
            "output": rendered.to_str().unwrap(),
            "masks_file": masks_path.to_str().unwrap(),
            "track_file": track_path.to_str().unwrap(),
        }),
    );
    let rect_report = &applied["masks"][0];
    // A 20x20 square covers ~400 px on every frame; if it had collapsed to zero
    // width at 45 deg its area would plummet.
    assert!(
        rect_report["covered_mean"].as_f64().unwrap() > 300.0,
        "rotated tracked rectangle must keep full area across rotation: {rect_report}"
    );
    let ell_report = &applied["masks"][1];
    assert!(
        (ell_report["rotation_deg"].as_f64().unwrap() - 90.0).abs() < 1e-6,
        "rotated ellipse must report 90 deg rotation: {ell_report}"
    );

    // Decode frame 5 (45-degree rotated square + 90-degree rotated ellipse) directly!
    let tracks = mp4::read_tracks(&rendered).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let mut file = fs::File::open(&rendered).unwrap();
    let raw5 = mp4::read_sample(&mut file, video, 5).unwrap();
    let px5 = unpack_b64a_frame(&raw5);

    // 1. Tracked rectangle rotated ~45 deg around (48, 32):
    //    - Top diamond tip at (48, 20) (distance 12 from center, outside axis-aligned
    //      [38..58]x[22..42]!) MUST be red!
    //    - Old axis-aligned corner at (39, 23) (outside rotated diamond) MUST NOT be red!
    let tip = px5[20 * WIDTH + 48];
    assert!(
        tip[1] > 50_000 && tip[2] < 10_000 && tip[3] < 10_000,
        "45-deg rotated rectangle tip (48,20) must be composited red, got {tip:?}"
    );
    let old_corner = px5[23 * WIDTH + 39];
    assert!(
        old_corner[1] < 35_000,
        "old axis-aligned corner (39,23) should be outside 45-deg diamond, got {old_corner:?}"
    );

    // 2. Elongated ellipse (cx=16, cy=32, rx=14, ry=4) rotated 90 deg:
    //    - Vertical major tip at (16, 43) MUST be blue!
    //    - Old horizontal tip at (27, 32) MUST NOT be blue!
    let v_tip = px5[43 * WIDTH + 16];
    assert!(
        v_tip[3] > 50_000 && v_tip[1] < 10_000 && v_tip[2] < 10_000,
        "90-deg rotated ellipse vertical tip (16,43) must be blue, got {v_tip:?}"
    );
    let old_h_tip = px5[32 * WIDTH + 27];
    assert!(
        old_h_tip[3] < 35_000,
        "90-deg rotated ellipse old horizontal tip (27,32) must stay unmasked, got {old_h_tip:?}"
    );
}

// ---------------------------------------------------------------------------
// 10. Memory budget accounting, checked worker allocation, and YOLO mode
// ---------------------------------------------------------------------------

fn set_setting(data_dir: &Path, key: &str, value: &str) {
    let out = bin_cmd(data_dir)
        .args(["--settings-set", &format!("{key}={value}")])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "failed to set {key}={value}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn memory_budget_is_enforced_in_standard_mode_and_lifted_in_yolo_mode() {
    let dir = ScratchDir::new("budget");
    let fixture = fixture(dir.path());

    // 1. An absurd worker request (1B workers) in Standard mode must be cleanly
    //    refused by the memory budget before allocating or spawning threads.
    let err = cli_err(
        dir.path(),
        &json!({
            "action": "track",
            "source": fixture.avi.to_str().unwrap(),
            "points": [{"id": "corner", "x": ANCHOR_X, "y": ANCHOR_Y}],
            "workers": 1_000_000_000u64,
        }),
    );
    assert!(
        err.contains("memory") || err.contains("budget") || err.contains("overflow"),
        "expected memory budget refusal for 1B workers, got: {err}"
    );

    // 2. Configure a tight runtime ceiling (64 KiB) in Standard mode: both
    //    track and apply must refuse truthfully and leave no partial output.
    set_setting(dir.path(), "memory_budget.mode", "standard");
    set_setting(dir.path(), "memory_budget.ceiling_bytes", "65536");

    let track_err = cli_err(
        dir.path(),
        &json!({
            "action": "track",
            "source": fixture.avi.to_str().unwrap(),
            "points": [{"id": "corner", "x": ANCHOR_X, "y": ANCHOR_Y}],
            "workers": 1,
        }),
    );
    assert!(
        track_err.contains("memory") || track_err.contains("budget"),
        "tight ceiling must refuse track truthfully: {track_err}"
    );

    let blocked_out = dir.join("blocked-by-budget.mp4");
    let apply_err = cli_err(
        dir.path(),
        &json!({
            "action": "apply",
            "source": fixture.avi.to_str().unwrap(),
            "output": blocked_out.to_str().unwrap(),
            "masks": [{
                "id": "spot",
                "shape": "rectangle",
                "rect": {"x": 28, "y": 24, "width": 10, "height": 10},
                "effect": {"kind": "composite", "color": {"red": 255, "green": 0, "blue": 0}}
            }],
            "workers": 1,
        }),
    );
    assert!(
        apply_err.contains("memory") || apply_err.contains("budget"),
        "tight ceiling must refuse apply truthfully: {apply_err}"
    );
    assert!(
        !blocked_out.exists(),
        "budget-refused apply must not create a partial output file"
    );

    // 3. Switching to YOLO mode lifts software memory budget ceilings while
    //    honoring an explicitly requested worker count (no arbitrary hard cap).
    set_setting(dir.path(), "memory_budget.mode", "yolo");
    let yolo_out = dir.join("yolo-ok.mp4");
    let applied = cli_ok(
        dir.path(),
        &json!({
            "action": "apply",
            "source": fixture.avi.to_str().unwrap(),
            "output": yolo_out.to_str().unwrap(),
            "masks": [{
                "id": "spot",
                "shape": "rectangle",
                "rect": {"x": 28, "y": 24, "width": 10, "height": 10},
                "effect": {"kind": "composite", "color": {"red": 255, "green": 0, "blue": 0}}
            }],
            "workers": 4,
        }),
    );
    assert_eq!(applied["resource_mode"], "yolo");
    assert_eq!(applied["workers"], 4);
    assert_eq!(applied["streaming"], true);
    assert!(applied["reserved_bytes"].as_u64().unwrap() > 0);
    assert!(yolo_out.is_file());
}
