//! End-to-end verification of the `motion_tracking_masks` operation on real
//! media. A bright square slides three pixels per frame across a grainy
//! checkerboard; the fixture ships as both an uncompressed DIB AVI and an
//! H.264 MP4. The suite drives the shipping CLI and the `--serve` MCP RPC
//! surface through every action - status, track, save_masks, load_masks and
//! apply - then decodes the rendered output to prove the tracked mask really
//! follows the square, frame after frame, and leaves the rest of the picture
//! alone.

use disc_library::media_pipeline::{color, h264::BaselineH264Decoder, mp4};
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
const REGION_CORNERS: [[f64; 2]; 4] = [
    [28.5, 24.5],
    [37.5, 24.5],
    [37.5, 33.5],
    [28.5, 33.5],
];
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
            let (r, g, b) = if light {
                (96, 100, 108)
            } else {
                (40, 44, 52)
            };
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
        &avi_list(b"strl", &[avi_chunk(b"strh", &strh), avi_chunk(b"strf", &strf)].concat()),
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
            color::yuv420p_to_rgb24(&frame.y, &frame.u, &frame.v, video.width as usize, video.height as usize)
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
    assert_eq!(out["tracker"], "coarse-to-fine pyramid block matching with sub-pixel refinement");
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
        assert!(fit_error.is_finite(), "region frame {frame}: a non-finite fit");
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
    let report: Value =
        serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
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
    let document: Value =
        serde_json::from_str(&fs::read_to_string(&masks_path).unwrap()).unwrap();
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
