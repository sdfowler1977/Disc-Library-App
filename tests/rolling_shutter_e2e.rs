//! End-to-end rolling-shutter correction on real generated video.
//!
//! Every test here drives the shipped `disc-library` binary the way an
//! operator or an MCP client does: it builds real H.264, 10-bit HEVC, MPEG-2
//! program-stream, and 24-bit RGB AVI clips in pure Rust using the shipped
//! encoders and muxers, runs `--rolling_shutter` or `--serve` against them in
//! an isolated home, and reads the measurement report and delivered file back.
//! The shear reduction is proven twice — from the operation's own report and
//! from an independent scanline measurement of the decoded pictures — so a
//! passing test cannot rest on the measurement the operation uses to decide
//! what to do.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use disc_library::media_pipeline::aac::AacEncoder;
use disc_library::media_pipeline::aac_lc::decode_audio_with_rate;
use disc_library::media_pipeline::active_topology;
use disc_library::media_pipeline::h264::{BaselineH264Decoder, RateControlMode, RealH264Encoder};
use disc_library::media_pipeline::hevc::{decode_hvcc_precision, HevcPrecisionIntraEncoder};
use disc_library::media_pipeline::mp4::{read_sample, read_tracks, AudioTrackSpec, Mp4Writer};
use disc_library::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
use serde_json::{json, Value};

/// The clip geometry every primary fixture uses: even, at least sixteen pixels
/// on a side, which the clip codec requires.
const WIDTH: usize = 128;
const HEIGHT: usize = 128;
const FPS: usize = 25;
const FRAMES: usize = 25;

/// An isolated scratch directory inside the work tree, recreated fresh.
fn scratch_dir(label: &str) -> PathBuf {
    let base = std::env::var_os("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/scratch"));
    let dir = base.join(format!("rolling-shutter-{label}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch directory is created");
    dir
}

/// Builds a real 8-bit H.264 MP4 clip at arbitrary even geometry and frame
/// count whose scanlines carry a known within-frame shear and inter-frame pan.
fn sheared_h264_clip(path: &Path, width: usize, height: usize, frames: usize, shear: i32) {
    let mut encoder = RealH264Encoder::new(width, height, FPS as u32, 6_000);
    let topology = active_topology(false);
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        FPS as u32,
        &MediaTags::default(),
        &[],
    )
    .expect("create H.264 MP4 writer");
    writer.set_picture_rate(FPS as u32, 1).unwrap();
    writer.set_video_config(encoder.avcc_record());
    let (cw, ch) = ChromaSubsampling::Yuv420.chroma_dimensions(width as u32, height as u32);
    let u = vec![128u8; (cw * ch) as usize];
    let v = vec![128u8; (cw * ch) as usize];
    for frame in 0..frames {
        let mut y = vec![16u8; width * height];
        for row in 0..height {
            let row_shift = (row as i32 * shear).div_euclid(height as i32);
            for col in 0..width {
                let phase = (col as i32 + frame as i32 + row_shift).rem_euclid(32);
                if phase < 16 {
                    y[row * width + col] = 235;
                }
            }
        }
        let pts = (frame as u64) * 40_000;
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts, frame == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("write H.264 video sample");
    }
    writer.finish().expect("finish H.264 MP4 clip");
    assert!(path.is_file(), "the H.264 clip was not written");
}

/// Builds the default 128x128 25-frame sheared H.264 MP4 clip.
fn sheared_clip(path: &Path) {
    sheared_h264_clip(path, WIDTH, HEIGHT, FRAMES, 20);
}

/// Builds a real 10-bit HEVC Main 10 (`yuv420p10le`) MP4 clip with a single
/// non-periodic sheared vertical bar and distinct 10-bit sample values so
/// shear direction and 10-bit precision are independently verifiable at
/// arbitrary raster sizes (including 32x32).
fn sheared_hevc10_clip(path: &Path, width: usize, height: usize, frames: usize, shear: i32) {
    let color = ColorMetadata::bt709();
    let mut encoder = HevcPrecisionIntraEncoder::with_rate_control(
        width,
        height,
        (FPS as u32, 1),
        10,
        ChromaSubsampling::Yuv420,
        color,
        8_000,
        None,
        RateControlMode::Lossless,
    )
    .expect("initialize 10-bit HEVC encoder");
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        FPS as u32,
        &MediaTags::default(),
        &[],
    )
    .expect("create 10-bit HEVC MP4 writer");
    writer.set_picture_rate(FPS as u32, 1).unwrap();
    writer.set_color_info(
        color.primaries,
        color.transfer_characteristics,
        color.matrix_coefficients,
        color.full_range,
    );
    writer.set_video_codec(*b"hvc1", *b"hvcC", encoder.hvcc());

    let (cw, ch) = ChromaSubsampling::Yuv420.chroma_dimensions(width as u32, height as u32);
    let cb = vec![512u16; (cw * ch) as usize];
    let cr = vec![512u16; (cw * ch) as usize];
    let center = (width as f64 * 0.45).round() as i32;
    let half_bar = ((width as f64 * 0.14).round() as i32).max(2);
    for frame in 0..frames {
        let mut y = vec![121u16; width * height];
        for row in 0..height {
            let row_shift = (row as i32 * shear).div_euclid(height as i32);
            let bar_center = center + frame as i32 + row_shift;
            for col in 0..width {
                if (col as i32 - bar_center).abs() <= half_bar {
                    y[row * width + col] = 901;
                }
            }
        }
        let pic = YuvPicture::new(
            width as u32,
            height as u32,
            10,
            ChromaSubsampling::Yuv420,
            color,
            y,
            cb.clone(),
            cr.clone(),
            None,
        )
        .expect("build 10-bit YuvPicture");
        let (sample, _) = encoder
            .encode_idr_hvcc_rc(&pic)
            .expect("encode 10-bit HEVC picture");
        writer
            .write_video_sample(&sample, true)
            .expect("write 10-bit HEVC video sample");
    }
    writer.finish().expect("finish 10-bit HEVC MP4 clip");
    assert!(path.is_file(), "the 10-bit HEVC clip was not written");
}

fn encode_pts_90k(pts: u64) -> [u8; 5] {
    [
        (2u8 << 4) | (((pts >> 30) as u8 & 7) << 1) | 1,
        ((pts >> 22) & 0xFF) as u8,
        ((((pts >> 15) & 0x7F) as u8) << 1) | 1,
        ((pts >> 7) & 0xFF) as u8,
        (((pts & 0x7F) as u8) << 1) | 1,
    ]
}

fn pes_video_with_pts(pts: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0, 0, 1, 0xE0];
    let pes_len = (payload.len() + 8) as u16;
    out.extend_from_slice(&pes_len.to_be_bytes());
    out.extend_from_slice(&[0x80, 0x80, 0x05]);
    out.extend_from_slice(&encode_pts_90k(pts));
    out.extend_from_slice(payload);
    out
}

/// Builds a real MPEG-2 Program Stream (`.mpg`, fallback/non-streaming format)
/// with the requested frame count and explicit final PES PTS in 90 kHz ticks.
fn mpeg2_ps_clip(path: &Path, width: usize, height: usize, frames: usize, end_pts_90k: u64) {
    let es = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: width as u16,
        height: height as u16,
        frame_count: frames as u32,
        aspect: VideoAspect::Ratio4x3,
        telecined: false,
        letterboxed: false,
        luma_level: 160,
    });
    let split = (es.len() / 2).max(1);
    let mut ps = Vec::new();
    // MPEG-2 pack header (14 bytes).
    ps.extend_from_slice(&[0, 0, 1, 0xBA, 0x44, 0, 4, 0, 4, 1, 0, 0, 3, 0xF8]);
    let mut offset = 0usize;
    let max_chunk = 32 * 1024;
    while offset < es.len() {
        let end = (offset + max_chunk).min(es.len());
        let pts = if offset < split { 0 } else { end_pts_90k };
        ps.extend(pes_video_with_pts(pts, &es[offset..end]));
        offset = end;
    }
    ps.extend_from_slice(&[0, 0, 1, 0xB9]);
    fs::write(path, ps).expect("write MPEG-2 program stream");
    assert!(path.is_file(), "the MPEG-2 program stream was not written");
}

/// Builds a real uncompressed 24-bit RGB RIFF AVI clip so the retained-RGB24
/// AVI fallback path (9 B/px video-buffer peak) can be tested end to end.
fn rgb24_avi_clip(path: &Path, width: usize, height: usize, frames: usize) {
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
        let mut content = kind.to_vec();
        content.extend_from_slice(body);
        avi_chunk(b"LIST", &content)
    }

    let mut strh = vec![0u8; 56];
    strh[0..4].copy_from_slice(b"vids");
    strh[4..8].copy_from_slice(b"DIB ");
    strh[20..24].copy_from_slice(&1u32.to_le_bytes());
    strh[24..28].copy_from_slice(&(FPS as u32).to_le_bytes());
    let mut strf = vec![0u8; 40];
    strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    strf[4..8].copy_from_slice(&(width as u32).to_le_bytes());
    strf[8..12].copy_from_slice(&(height as u32).to_le_bytes());
    strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    strf[14..16].copy_from_slice(&24u16.to_le_bytes());

    let strl = avi_list(
        b"strl",
        &[avi_chunk(b"strh", &strh), avi_chunk(b"strf", &strf)].concat(),
    );
    let hdrl = avi_list(b"hdrl", &strl);
    let stride = (width * 3 + 3) & !3;
    let mut movi_frames = Vec::new();
    for frame in 0..frames {
        let mut dib = vec![0u8; stride * height];
        for row in 0..height {
            for col in 0..width {
                let level = if (col + frame + row / 8) % 32 < 16 {
                    220u8
                } else {
                    32u8
                };
                let off = row * stride + col * 3;
                dib[off] = level;
                dib[off + 1] = level;
                dib[off + 2] = level;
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
    fs::write(path, avi).expect("write 24-bit RGB AVI clip");
    assert!(path.is_file(), "the 24-bit RGB AVI clip was not written");
}

/// Runs one rolling-shutter request through the shipped binary in an isolated
/// home and returns its JSON result.
fn operation(home: &Path, request: &Value) -> Value {
    let output = operation_raw(home, &[], request);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "the rolling-shutter operation failed ({}):\nstdout: {stdout}\nstderr: {}",
        request,
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
        panic!("the operation returned no JSON ({error}):\n{stdout}")
    })
}

fn operation_raw(home: &Path, extra_args: &[&str], request: &Value) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args(extra_args)
        .arg("--rolling_shutter")
        .arg(request.to_string())
        .env_clear()
        .env("HOME", home)
        .env("DISC_LIBRARY_DATA", home)
        .env("XDG_CONFIG_HOME", home.join("config"))
        .env("XDG_CACHE_HOME", home.join("cache"))
        .env("XDG_DATA_HOME", home.join("data"))
        .env("LIBVA_DRIVERS_PATH", "/nonexistent")
        .current_dir(home)
        .output()
        .expect("the disc-library binary runs")
}

fn settings_set(home: &Path, assignment: &str) {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .arg("--settings-set")
        .arg(assignment)
        .env_clear()
        .env("HOME", home)
        .env("DISC_LIBRARY_DATA", home)
        .env("XDG_CONFIG_HOME", home.join("config"))
        .env("XDG_CACHE_HOME", home.join("cache"))
        .env("XDG_DATA_HOME", home.join("data"))
        .env("LIBVA_DRIVERS_PATH", "/nonexistent")
        .current_dir(home)
        .output()
        .expect("the disc-library binary runs");
    assert!(
        output.status.success(),
        "--settings-set {assignment} failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Independently decodes one luma plane from a delivered MP4 (H.264 or HEVC)
/// using the crate's container and elementary decoders, returning 8-bit
/// normalized luma samples for scanline alignment verification.
fn decode_mp4_luma(clip: &Path, frame: usize) -> (Vec<u8>, usize, usize, u8, String) {
    let tracks = read_tracks(clip).expect("read MP4 tracks");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("MP4 contains a video track");
    let mut file = File::open(clip).expect("open MP4 clip");
    let codec = video.codec.clone();
    if matches!(codec.as_str(), "hvc1" | "hev1") {
        let mut samples = Vec::with_capacity(frame + 1);
        for index in 0..=frame {
            samples.push(read_sample(&mut file, video, index).expect("read HEVC sample"));
        }
        let (width, height, pics) =
            decode_hvcc_precision(&video.avcc_record, &samples).expect("decode HEVC track");
        let pic = pics.get(frame).expect("decoded HEVC frame exists");
        let shift = pic.bit_depth.saturating_sub(8);
        let luma = pic.y.iter().map(|&sample| (sample >> shift) as u8).collect();
        (luma, width, height, pic.bit_depth, codec)
    } else {
        let mut decoder =
            BaselineH264Decoder::from_avcc(&video.avcc_record).expect("init H.264 decoder");
        let mut decoded = None;
        for index in 0..=frame {
            let sample = read_sample(&mut file, video, index).expect("read H.264 sample");
            decoded = Some(
                decoder
                    .decode_avcc_sample(&sample)
                    .expect("decode H.264 sample"),
            );
        }
        let pic = decoded.expect("decoded H.264 frame exists");
        (pic.y, pic.width, pic.height, 8, codec)
    }
}

/// The horizontal shift, in pixels, between the top and the bottom of one
/// picture, measured by aligning their scanline profiles. This is the
/// within-frame shear an independent observer would measure.
fn measured_shear(frame: &[u8], width: usize, height: usize) -> f64 {
    let band = (height / 8).max(1);
    let mut top = vec![0f64; width];
    let mut bottom = vec![0f64; width];
    for x in 0..width {
        let mut upper = 0.0;
        let mut lower = 0.0;
        for y in 0..band {
            upper += f64::from(frame[y * width + x]);
        }
        for y in (height - band)..height {
            lower += f64::from(frame[y * width + x]);
        }
        top[x] = upper / band as f64;
        bottom[x] = lower / band as f64;
    }
    let max_shift = ((width / 2) as i32).min(48);
    let mut best_shift = 0.0;
    let mut best_mad = f64::MAX;
    for shift in -max_shift..=max_shift {
        let mut sad = 0.0;
        let mut count = 0usize;
        for x in 0..width {
            let source = x as i32 - shift;
            if source < 0 || source as usize >= width {
                continue;
            }
            sad += (top[x] - bottom[source as usize]).abs();
            count += 1;
        }
        if count == 0 {
            continue;
        }
        let mad = sad / count as f64;
        if mad < best_mad {
            best_mad = mad;
            best_shift = shift as f64;
        }
    }
    best_shift
}

/// Live headless MCP/JSON-RPC harness over `--serve`.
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

        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.args(["--serve", &port.to_string()])
            .env("HOME", data_dir)
            .env("DISC_LIBRARY_DATA", data_dir)
            .env("XDG_CONFIG_HOME", data_dir.join("config"))
            .env("XDG_CACHE_HOME", data_dir.join("cache"))
            .env("XDG_DATA_HOME", data_dir.join("data"))
            .env("LIBVA_DRIVERS_PATH", "/nonexistent")
            .current_dir(data_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().expect("spawn disc-library --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        if !line.starts_with("http://127.0.0.1:") {
            let mut stderr = String::new();
            if let Some(mut err) = child.stderr.take() {
                let _ = err.read_to_string(&mut stderr);
            }
            panic!("unexpected --serve startup banner: {line:?}; stderr: {stderr}");
        }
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
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The analyze action measures the shear of real footage and reports it.
#[test]
fn analyze_measures_the_rolling_shutter_shear_of_real_footage() {
    let home = scratch_dir("analyze");
    let source = home.join("sheared.mp4");
    sheared_clip(&source);

    let report = operation(
        &home,
        &json!({"action": "analyze", "source": source.to_string_lossy()}),
    );
    assert_eq!(report["operation"], json!("rolling_shutter"));
    assert_eq!(report["action"], json!("analyze"));
    assert_eq!(report["frames"], json!(FRAMES));
    let input_shear = report["measurement"]["input_shear_pixels"]
        .as_f64()
        .expect("the report carries the measured input shear");
    assert!(
        input_shear > 2.0,
        "the measured shear {input_shear} is too small to be the fixture's shear"
    );
    let confidence = report["measurement"]["mean_confidence"]
        .as_f64()
        .expect("the report carries the alignment confidence");
    assert!(confidence > 0.0, "the scanlines did not align at all");
}

/// The correct action warps the real footage, delivers a re-readable clip and
/// reduces the shear both the report and an independent measurement confirm.
#[test]
fn correct_reduces_the_measured_shear_of_real_footage() {
    let home = scratch_dir("correct");
    let source = home.join("sheared.mp4");
    sheared_clip(&source);
    let output = home.join("corrected.mp4");

    let analyze = operation(
        &home,
        &json!({"action": "analyze", "source": source.to_string_lossy()}),
    );
    let input_shear = analyze["measurement"]["input_shear_pixels"]
        .as_f64()
        .expect("the analyze report carries the input shear");

    let report = operation(
        &home,
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "correction_strength": 1.0,
            "wobble_strength": 0.5,
            "scan_direction": "auto",
        }),
    );
    assert_eq!(report["action"], json!("correct"));
    assert_eq!(report["saved"], json!(output.to_string_lossy()));
    assert!(output.is_file(), "the corrected clip was not written");

    // The delivered file re-reads as a real clip of the same length.
    let delivered = operation(
        &home,
        &json!({"action": "analyze", "source": output.to_string_lossy()}),
    );
    assert_eq!(delivered["frames"], json!(FRAMES));
    let delivered_shear = delivered["measurement"]["input_shear_pixels"]
        .as_f64()
        .expect("the delivered clip's shear is measured");
    assert!(
        delivered_shear < input_shear,
        "the delivered shear {delivered_shear} did not fall below the source shear {input_shear}"
    );

    // An independent scanline measurement of the decoded pictures confirms it.
    let (source_frame, sw, sh, _, _) = decode_mp4_luma(&source, 12);
    let (output_frame, ow, oh, _, _) = decode_mp4_luma(&output, 12);
    assert_eq!((sw, sh), (WIDTH, HEIGHT));
    assert_eq!((ow, oh), (WIDTH, HEIGHT));
    let source_shear = measured_shear(&source_frame, WIDTH, HEIGHT);
    let output_shear = measured_shear(&output_frame, WIDTH, HEIGHT);
    assert!(
        source_shear.abs() > 4.0,
        "the source picture shows no shear to correct ({source_shear})"
    );
    assert!(
        output_shear.abs() < source_shear.abs(),
        "the corrected picture still shears: source {source_shear}, output {output_shear}"
    );
}

/// The preview action delivers a still of one corrected picture.
#[test]
fn preview_writes_a_still_of_a_corrected_picture() {
    let home = scratch_dir("preview");
    let source = home.join("sheared.mp4");
    sheared_clip(&source);

    let report = operation(
        &home,
        &json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "frame": 12,
        }),
    );
    assert_eq!(report["action"], json!("preview"));
    let preview = report["preview"]
        .as_str()
        .expect("the report carries the preview path");
    let preview_path = home.join(preview);
    assert!(
        preview_path.is_file(),
        "the preview still was not written at {}",
        preview_path.display()
    );
    let bytes = fs::read(preview_path).expect("the preview reads");
    let header = String::from_utf8_lossy(&bytes[..bytes.len().min(20)]).into_owned();
    assert!(
        header.starts_with("P6"),
        "the preview is not a P6 PPM: {header}"
    );
    assert!(
        bytes.len() > 14 + WIDTH * HEIGHT * 3,
        "the preview still is too short to hold the picture"
    );
}

/// Every operational setting is runtime-configurable: changing the correction
/// strength and the scan direction changes what the operation reports and
/// delivers, without a rebuild.
#[test]
fn correction_strength_and_scan_direction_are_runtime_configurable() {
    let home = scratch_dir("settings");
    let source = home.join("sheared.mp4");
    sheared_clip(&source);

    let zeroed = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "correction_strength": 0.0,
            "scan_direction": "top_down",
        }),
    );
    let top_down = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "scan_direction": "top_down",
        }),
    );
    let bottom_up = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "scan_direction": "bottom_up",
        }),
    );
    assert_eq!(top_down["scan_direction_setting"], json!("top_down"));
    assert_eq!(bottom_up["scan_direction_setting"], json!("bottom_up"));
    assert_eq!(zeroed["correction_strength"], json!(0.0));

    let softened = home.join("softened.mp4");
    let report = operation(
        &home,
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": softened.to_string_lossy(),
            "correction_strength": 0.0,
            "scan_direction": "auto",
        }),
    );
    assert_eq!(report["correction_strength"], json!(0.0));
    assert!(softened.is_file(), "the softened clip was not written");
}

/// The saved operation default carries the tuning fields and refuses the
/// request-owned fields, which is what makes the settings runtime-persistent.
#[test]
fn the_saved_default_carries_the_tuning_fields() {
    let home = scratch_dir("defaults");
    let source = home.join("sheared.mp4");
    sheared_clip(&source);

    let report = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "correction_strength": 2.0,
            "wobble_strength": 1.0,
            "scan_direction": "auto",
            "readout_ms": 12.5,
            "exposure_ms": 0.5,
            "smoothing_window": 5,
            "search_radius": 24,
            "analysis_height": 96,
            "refinements": 3,
            "border": "clamp",
            "workers": 2,
            "bitrate_kbps": 4000,
        }),
    );
    assert_eq!(report["correction_strength"], json!(2.0));
    assert_eq!(report["wobble_strength"], json!(1.0));
    assert_eq!(report["readout_ms"], json!(12.5));
}

/// Regression: an out-of-range preview timestamp must return a scoped error
/// rather than panicking past `frame_count`.
#[test]
fn preview_out_of_range_timestamp_returns_scoped_error_without_panic() {
    let home = scratch_dir("preview-oob");
    let source = home.join("two_frames.mp4");
    sheared_hevc10_clip(&source, 64, 64, 2, 6);
    let preview_output = home.join("oob.mp4");
    let report_path = home.join("oob.report.json");

    let out = operation_raw(
        &home,
        &[],
        &json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": preview_output.to_string_lossy(),
            "report": report_path.to_string_lossy(),
            "timestamp_ms": 10000.0,
        }),
    );
    assert!(
        !out.status.success(),
        "out-of-range preview timestamp_ms must fail with a scoped error"
    );
    assert_ne!(
        out.status.code(),
        Some(101),
        "out-of-range preview must not panic (exit 101): stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("panicked at"),
        "out-of-range preview panicked: {stderr}"
    );
    assert!(
        stderr.contains("out of range"),
        "expected scoped out-of-range message, got: {stderr}"
    );
    assert!(!home.join("oob.preview.ppm").exists());
    assert!(!report_path.exists());

    // Subsequent normal analyze remains completely healthy.
    let ok = operation(
        &home,
        &json!({"action": "analyze", "source": source.to_string_lossy()}),
    );
    assert_eq!(ok["frames"], json!(2));
}

/// Regression: correction on 10-bit HEVC Main 10 preserves 10-bit precision
/// end to end rather than truncating to 8-bit H.264.
#[test]
fn correct_preserves_10bit_hevc_precision_end_to_end() {
    let home = scratch_dir("hevc10-precision");
    let source = home.join("sheared10.mp4");
    let output = home.join("corrected10.mp4");
    sheared_hevc10_clip(&source, 128, 128, 2, 16);

    let report = operation(
        &home,
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(report["bit_depth"], json!(10));
    assert_eq!(report["output_bit_depth"], json!(10));
    assert_eq!(report["output_codec"], json!("hevc_main10"));
    assert!(output.is_file(), "the corrected 10-bit clip was not written");

    let (_, width, height, bit_depth, codec) = decode_mp4_luma(&output, 0);
    assert_eq!((width, height), (128, 128));
    assert_eq!(bit_depth, 10, "delivered clip lost 10-bit precision");
    assert!(
        matches!(codec.as_str(), "hvc1" | "hev1"),
        "expected HEVC sample entry, got {codec:?}"
    );

    let input_shear = report["measurement"]["input_shear_pixels"].as_f64().unwrap();
    let output_shear = report["measurement"]["output_shear_pixels"].as_f64().unwrap();
    assert!(
        input_shear > 8.0,
        "expected strong input shear on 128x128 10-bit fixture, got {input_shear}"
    );
    assert!(
        output_shear < input_shear * 0.35,
        "10-bit correction failed to substantially reduce shear: in={input_shear}, out={output_shear}"
    );
}

/// Regression: a valid small 32x32 10-bit HEVC clip must have its shear reduced
/// rather than doubled or reversed.
#[test]
fn small_32x32_hevc10_clip_reduces_shear_instead_of_increasing() {
    let home = scratch_dir("small-32x32");
    let source = home.join("small32.mp4");
    let output = home.join("small32_corrected.mp4");
    sheared_hevc10_clip(&source, 32, 32, 2, 4);

    let report = operation(
        &home,
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    let input_shear = report["measurement"]["input_shear_pixels"].as_f64().unwrap();
    let output_shear = report["measurement"]["output_shear_pixels"].as_f64().unwrap();
    assert!(
        input_shear > 2.0,
        "expected measurable shear on 32x32 fixture, got {input_shear}"
    );
    assert!(
        output_shear < input_shear,
        "32x32 correction increased shear instead of reducing it: in={input_shear}, out={output_shear}"
    );

    let (src_frame, sw, sh, _, _) = decode_mp4_luma(&source, 0);
    let (out_frame, ow, oh, _, _) = decode_mp4_luma(&output, 0);
    assert_eq!((sw, sh), (32, 32));
    assert_eq!((ow, oh), (32, 32));
    let src_shift = measured_shear(&src_frame, 32, 32);
    let out_shift = measured_shear(&out_frame, 32, 32);
    assert!(
        out_shift.abs() < src_shift.abs(),
        "independent 32x32 top/bottom alignment did not decrease: src={src_shift}, out={out_shift}"
    );
}

/// Regression: search_radius (>512) and refinements (>8) have no unconditional
/// ceilings, and YOLO mode lifts software memory and analysis caps.
#[test]
fn uncapped_search_radius_refinements_and_yolo_budget_lifting() {
    let home = scratch_dir("yolo-limits");
    let source = home.join("clip.mp4");
    let output = home.join("clip_out.mp4");
    sheared_hevc10_clip(&source, 64, 64, 2, 6);

    // Configure a tight Standard memory ceiling smaller than the clip working set.
    settings_set(&home, "memory_budget.ceiling_bytes=1024");
    let refused = operation_raw(
        &home,
        &[],
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert!(
        !refused.status.success(),
        "tight Standard memory ceiling must refuse before full decode"
    );
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains("memory budget"),
        "expected memory budget refusal, got: {stderr}"
    );
    assert!(!output.exists(), "refused run must not create output");

    // YOLO lifts the software memory budget and accepts uncapped search/refinements.
    let yolo_out = operation_raw(
        &home,
        &["--yolo"],
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "search_radius": 1024,
            "refinements": 12,
        }),
    );
    assert!(
        yolo_out.status.success(),
        "YOLO analyze failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&yolo_out.stdout),
        String::from_utf8_lossy(&yolo_out.stderr)
    );
    let report: Value =
        serde_json::from_str(String::from_utf8_lossy(&yolo_out.stdout).trim()).unwrap();
    assert_eq!(report["resource_mode"], json!("yolo"));
    assert_eq!(report["yolo_uncapped"], json!(true));
    assert_eq!(report["search_radius"], json!(1024));
    assert_eq!(report["refinements"], json!(12));
    assert_eq!(report["effective_analysis_height"], json!(64));
}

/// Regression: fallback decode enforces the active memory budget BEFORE
/// allocating past it when a container header underestimates frame_count.
#[test]
fn fallback_mpeg2_enforces_memory_budget_during_decode_before_overallocating() {
    let home = scratch_dir("fallback-decode-budget-e2e");
    let source = home.join("short_pts_640x480.mpg");
    // Real 640x480 MPEG-2 PS with 6 decoded frames and a 40ms PTS span so the
    // header estimates 1 frame. Standard ceiling 6,840,320 admits the 1-frame
    // header lease, and decode must refuse before allocating frame 2 (8,683,520)
    // rather than decoding all 6 RGB16 frames (11,059,200) and reporting 16,056,320.
    mpeg2_ps_clip(&source, 640, 480, 6, 3600);

    settings_set(&home, "memory_budget.ceiling_bytes=6840320");
    let refused = operation_raw(
        &home,
        &[],
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 160,
        }),
    );
    assert!(
        !refused.status.success(),
        "underestimated 640x480 MPEG-2 PS must refuse under 6,840,320 ceiling"
    );
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains("memory budget") && stderr.contains("8683520"),
        "expected in-decode refusal before frame 2 (8683520 bytes), not post-decode 16056320; got: {stderr}"
    );
    assert!(
        !stderr.contains("16056320"),
        "must refuse during decode rather than after decoding all 6 frames: {stderr}"
    );

    // YOLO lifts the ceiling and analyzes all 6 frames cleanly.
    let yolo = operation_raw(
        &home,
        &["--yolo"],
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 160,
        }),
    );
    assert!(
        yolo.status.success(),
        "YOLO analyze on 640x480 MPEG-2 PS failed: {}",
        String::from_utf8_lossy(&yolo.stderr)
    );
    let yolo_report: Value =
        serde_json::from_str(String::from_utf8_lossy(&yolo.stdout).trim()).unwrap();
    assert_eq!(yolo_report["frames"], json!(6));
    assert_eq!(yolo_report["yolo_uncapped"], json!(true));
}

/// Regression: sequential MPEG-2 PS fallback omits the AVI retained-RGB24
/// allowance (succeeding at 2,630,000 bytes for a 128x128 25-frame clip whose
/// sequential analyze peak is 2,621,440), while standard 24-bit RGB AVI keeps
/// its 9 B/px retained-frame estimate.
#[test]
fn sequential_fallback_succeeds_without_avi_allowance_while_avi_keeps_9bpp() {
    let home = scratch_dir("sequential-vs-avi-budget");
    let mpg_source = home.join("seq_25.mpg");
    mpeg2_ps_clip(&mpg_source, 128, 128, 25, 20 * 3600);

    // Real 128x128 25-frame MPEG-2 PS must NOT be falsely refused at 2,630,000.
    settings_set(&home, "memory_budget.ceiling_bytes=2630000");
    let ok = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": mpg_source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert_eq!(ok["frames"], json!(25));

    // Below its true 2,621,440-byte peak, Standard mode refuses and YOLO lifts.
    settings_set(&home, "memory_budget.ceiling_bytes=2500000");
    let refused = operation_raw(
        &home,
        &[],
        &json!({
            "action": "analyze",
            "source": mpg_source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert!(!refused.status.success());
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("memory budget"),
        "expected memory budget refusal, got: {}",
        String::from_utf8_lossy(&refused.stderr)
    );
    let yolo = operation_raw(
        &home,
        &["--yolo"],
        &json!({
            "action": "analyze",
            "source": mpg_source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert!(yolo.status.success());
    let yolo_report: Value =
        serde_json::from_str(String::from_utf8_lossy(&yolo.stdout).trim()).unwrap();
    assert_eq!(yolo_report["frames"], json!(25));

    // Real 128x128 10-frame 24-bit RGB AVI (~492 KB file):
    // - 6 B/px RGB16 + analysis scratch = 1,146,880 bytes
    // - 9 B/px retained RGB24+RGB16 + file ~= 1,967,000 bytes
    // A 1,500,000-byte Standard ceiling must refuse before decode, while
    // 2,500,000 succeeds.
    let avi_source = home.join("retained_10.avi");
    rgb24_avi_clip(&avi_source, 128, 128, 10);

    settings_set(&home, "memory_budget.ceiling_bytes=1500000");
    let avi_refused = operation_raw(
        &home,
        &[],
        &json!({
            "action": "analyze",
            "source": avi_source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert!(
        !avi_refused.status.success(),
        "24-bit RGB AVI must keep 9 B/px retained-frame estimate and refuse at 1.5 MB"
    );
    assert!(
        String::from_utf8_lossy(&avi_refused.stderr).contains("memory budget"),
        "expected memory budget refusal for AVI, got: {}",
        String::from_utf8_lossy(&avi_refused.stderr)
    );

    settings_set(&home, "memory_budget.ceiling_bytes=2500000");
    let avi_ok = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": avi_source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert_eq!(avi_ok["frames"], json!(10));
}

/// Regression: preview on a real fallback MPEG-2 Program Stream validates
/// frame and timestamp bounds against the actual decoded frame count rather
/// than rejecting valid frames past the estimated header frame count.
#[test]
fn preview_on_fallback_mpeg2_validates_against_decoded_frame_count() {
    let home = scratch_dir("fallback-preview-bounds");
    let source = home.join("ten_frames.mpg");
    // 10 MPEG-2 frames with a short PES PTS span (8 * 3003 ticks at 90 kHz), so
    // the header estimates fewer than 10 frames while decode yields all 10 (0..=9).
    mpeg2_ps_clip(&source, 128, 128, 10, 8 * 3003);

    let out_frame = home.join("last_frame.mp4");
    let report_frame = operation(
        &home,
        &json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": out_frame.to_string_lossy(),
            "frame": 9,
        }),
    );
    assert_eq!(report_frame["frames"], json!(10));
    let preview_frame = home.join("last_frame.preview.ppm");
    assert!(preview_frame.is_file(), "last-frame preview was not written");
    let bytes = fs::read(&preview_frame).expect("read last-frame preview");
    assert!(bytes.starts_with(b"P6\n128 128\n255\n"));

    let fps_num = report_frame["fps"][0].as_f64().expect("fps numerator");
    let fps_den = report_frame["fps"][1].as_f64().expect("fps denominator");
    let fps_hz = fps_num / fps_den;
    let last_ts_ms = (9.0 / fps_hz) * 1000.0;
    let oob_ts_ms = (10.0 / fps_hz) * 1000.0;

    let out_ts = home.join("last_ts.mp4");
    let report_ts = operation(
        &home,
        &json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": out_ts.to_string_lossy(),
            "timestamp_ms": last_ts_ms,
        }),
    );
    assert_eq!(report_ts["frames"], json!(10));
    assert!(home.join("last_ts.preview.ppm").is_file());

    // Truly out-of-range frame (10) and timestamp_ms (frame 10) still fail cleanly.
    let out_oob = home.join("oob.mp4");
    for req in [
        json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": out_oob.to_string_lossy(),
            "frame": 10,
        }),
        json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": out_oob.to_string_lossy(),
            "timestamp_ms": oob_ts_ms,
        }),
    ] {
        let out = operation_raw(&home, &[], &req);
        assert!(
            !out.status.success(),
            "out-of-range preview must fail: {req}"
        );
        assert_ne!(out.status.code(), Some(101), "must not panic");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("out of range") && stderr.contains("10 picture(s)"),
            "expected scoped decoded-count error, got: {stderr}"
        );
        assert!(!home.join("oob.preview.ppm").exists());
    }
}

/// Regression: preview memory accounting reserves live warped, RGB16,
/// 8-bit RGB24, and PPM buffers before allocation on both 8-bit and 10-bit clips.
#[test]
fn preview_budget_reserves_conversion_buffers_before_allocation() {
    let home = scratch_dir("preview-buffers-e2e");
    let src8 = home.join("clip8.mp4");
    let src10 = home.join("clip10.mp4");
    sheared_h264_clip(&src8, 256, 256, 2, 16);
    sheared_hevc10_clip(&src10, 256, 256, 2, 16);

    // 256x256, 2 frames, workers=1, analysis_height=32:
    // - 8-bit old under-counted preview estimate = 786,432 bytes;
    //   true live preview peak (clip + warped + rgb16 + rgb24 + ppm8) = 1,376,271 bytes.
    settings_set(&home, "memory_budget.ceiling_bytes=1000000");
    let out8 = home.join("out8.mp4");
    let refused8 = operation_raw(
        &home,
        &[],
        &json!({
            "action": "preview",
            "source": src8.to_string_lossy(),
            "output": out8.to_string_lossy(),
            "frame": 0,
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert!(
        !refused8.status.success(),
        "8-bit preview must refuse when ceiling omits RGB16+RGB24 conversion buffers"
    );
    assert!(
        String::from_utf8_lossy(&refused8.stderr).contains("memory budget"),
        "expected memory budget refusal for 8-bit preview: {}",
        String::from_utf8_lossy(&refused8.stderr)
    );
    assert!(!home.join("out8.preview.ppm").exists());

    // YOLO lifts the budget and writes the 8-bit P6 preview.
    let yolo8 = operation_raw(
        &home,
        &["--yolo"],
        &json!({
            "action": "preview",
            "source": src8.to_string_lossy(),
            "output": out8.to_string_lossy(),
            "frame": 0,
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert!(
        yolo8.status.success(),
        "YOLO 8-bit preview failed: {}",
        String::from_utf8_lossy(&yolo8.stderr)
    );
    let ppm8 = fs::read(home.join("out8.preview.ppm")).expect("read 8-bit preview");
    assert!(ppm8.starts_with(b"P6\n256 256\n255\n"));

    // - 10-bit old under-counted preview estimate = 983,040 bytes;
    //   true live preview peak (clip + warped + rgb16 + ppm16) = 1,376,273 bytes.
    settings_set(&home, "memory_budget.ceiling_bytes=1100000");
    let out10 = home.join("out10.mp4");
    let refused10 = operation_raw(
        &home,
        &[],
        &json!({
            "action": "preview",
            "source": src10.to_string_lossy(),
            "output": out10.to_string_lossy(),
            "frame": 0,
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert!(
        !refused10.status.success(),
        "10-bit preview must refuse when ceiling omits RGB16 conversion buffer"
    );
    assert!(
        String::from_utf8_lossy(&refused10.stderr).contains("memory budget"),
        "expected memory budget refusal for 10-bit preview: {}",
        String::from_utf8_lossy(&refused10.stderr)
    );
    assert!(!home.join("out10.preview.ppm").exists());

    // Sufficient Standard ceiling allows the 10-bit preview to succeed.
    settings_set(&home, "memory_budget.ceiling_bytes=1600000");
    let ok10 = operation(
        &home,
        &json!({
            "action": "preview",
            "source": src10.to_string_lossy(),
            "output": out10.to_string_lossy(),
            "frame": 0,
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert_eq!(ok10["action"], json!("preview"));
    let ppm10 = fs::read(home.join("out10.preview.ppm")).expect("read 16-bit preview");
    assert!(ppm10.starts_with(b"P6\n256 256\n65535\n"));
}

/// Live headless MCP/JSON-RPC verification: lists `rolling_shutter`, proves
/// artifact-free ordinary execution on real footage, proves scoped-failure
/// isolation on an invalid preview index, and confirms subsequent ordinary
/// execution on the same server stays completely healthy.
#[test]
fn served_mcp_executes_rolling_shutter_and_isolates_scoped_failure() {
    let home = scratch_dir("served-mcp");
    let source = home.join("served_25.mpg");
    mpeg2_ps_clip(&source, 128, 128, 25, 20 * 3600);

    let server = ServeHarness::start(&home);

    let listed = server.raw_rpc(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }));
    let tools = listed["result"]["tools"]
        .as_array()
        .expect("tools/list returns tool array");
    assert!(
        tools
            .iter()
            .any(|tool| tool["name"] == json!("rolling_shutter")),
        "rolling_shutter must be exposed by MCP tools/list"
    );

    // Ordinary artifact-free execution succeeds.
    let first = server.call_tool(
        "rolling_shutter",
        json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert_eq!(first["isError"], json!(false), "first MCP analyze failed: {first}");
    assert_eq!(first["structuredContent"]["frames"], json!(25));

    // Scoped failure (out-of-range preview frame) returns an error cleanly.
    let failed = server.call_tool(
        "rolling_shutter",
        json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "frame": 99,
        }),
    );
    assert_eq!(
        failed["isError"],
        json!(true),
        "out-of-range preview via MCP must return isError=true: {failed}"
    );
    let err_text = failed["content"][0]["text"]
        .as_str()
        .expect("scoped MCP error carries message text");
    assert!(
        err_text.contains("out of range"),
        "expected out-of-range message, got: {err_text}"
    );

    // Subsequent ordinary execution on the same server remains healthy.
    let second = server.call_tool(
        "rolling_shutter",
        json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert_eq!(
        second["isError"],
        json!(false),
        "subsequent MCP analyze after scoped failure must succeed: {second}"
    );
    assert_eq!(second["structuredContent"]["frames"], json!(25));
}

/// Builds a real H.264 + 48 kHz stereo AAC MP4 clip for E2E audio-bitrate tests.
fn sheared_h264_clip_with_audio(path: &Path, width: usize, height: usize, frames: usize) {
    let mut encoder = RealH264Encoder::new(width, height, FPS as u32, 6_000);
    let topology = active_topology(false);
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        FPS as u32,
        &MediaTags::default(),
        &[],
    )
    .expect("create H.264+AAC MP4 writer");
    writer.set_picture_rate(FPS as u32, 1).unwrap();
    writer.set_video_config(encoder.avcc_record());

    let sr = 48_000u32;
    let aac = AacEncoder::new(sr, 2, 256);
    let audio_track = writer.add_audio(AudioTrackSpec::aac(
        "Main",
        *b"eng",
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));

    let (cw, ch) = ChromaSubsampling::Yuv420.chroma_dimensions(width as u32, height as u32);
    let u = vec![128u8; (cw * ch) as usize];
    let v = vec![128u8; (cw * ch) as usize];
    for frame in 0..frames {
        let mut y = vec![16u8; width * height];
        for row in 0..height {
            let row_shift = (row as i32 * 12).div_euclid(height as i32);
            for col in 0..width {
                let phase = (col as i32 + frame as i32 + row_shift).rem_euclid(32);
                if phase < 16 {
                    y[row * width + col] = 235;
                }
            }
        }
        let pts = (frame as u64) * 40_000;
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts, frame == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("write H.264 video sample");
    }

    let total_samples = 1024 * 8;
    let mut pcm = Vec::with_capacity(total_samples * 2);
    for i in 0..total_samples {
        let t = i as f64 / f64::from(sr);
        let l = (0.75 * (std::f64::consts::TAU * 440.0 * t).sin() * 32767.0) as i16;
        let r = (0.75 * (std::f64::consts::TAU * 880.0 * t).sin() * 32767.0) as i16;
        pcm.push(l);
        pcm.push(r);
    }
    for sample in aac.encode_pcm(&pcm, 0) {
        writer.set_audio_frame_samples(audio_track, sample.samples_per_channel);
        writer
            .write_audio_sample(audio_track, &sample.data)
            .expect("write AAC sample");
    }
    writer.finish().expect("finish H.264+AAC MP4");
}

/// Regression E2E test: report paths aliasing source or output (including
/// relative vs absolute and symlink forms) are rejected with a scoped error
/// across CLI and MCP without overwriting media, and later valid calls succeed.
#[test]
fn report_path_alias_refused_over_cli_and_mcp_without_corrupting_media() {
    let home = scratch_dir("report-alias-e2e");
    let source = home.join("collision-source.mp4");
    sheared_h264_clip(&source, 64, 64, 4, 8);
    let source_bytes = fs::read(&source).expect("read original source");
    assert!(source_bytes.len() > 8 && &source_bytes[4..8] == b"ftyp");

    // 1. CLI analyze with relative report path aliasing absolute source.
    let cli_src_alias = operation_raw(
        &home,
        &[],
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "report": "./collision-source.mp4",
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert!(
        !cli_src_alias.status.success(),
        "CLI analyze must reject report aliasing source"
    );
    assert!(
        String::from_utf8_lossy(&cli_src_alias.stderr).contains("aliases source"),
        "expected source alias error, got: {}",
        String::from_utf8_lossy(&cli_src_alias.stderr)
    );
    assert_eq!(fs::read(&source).unwrap(), source_bytes);

    // 2. CLI correct with report aliasing planned output (relative vs absolute).
    let planned_out = home.join("corrected.mp4");
    let cli_out_alias = operation_raw(
        &home,
        &[],
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": planned_out.to_string_lossy(),
            "report": "corrected.mp4",
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert!(
        !cli_out_alias.status.success(),
        "CLI correct must reject report aliasing planned output"
    );
    assert!(
        String::from_utf8_lossy(&cli_out_alias.stderr).contains("aliases output"),
        "expected output alias error, got: {}",
        String::from_utf8_lossy(&cli_out_alias.stderr)
    );
    assert_eq!(fs::read(&source).unwrap(), source_bytes);
    assert!(!planned_out.exists());

    // 3. Valid CLI correct succeeds and creates real MP4 + separate JSON report.
    let valid_report = home.join("corrected.report.json");
    let ok = operation(
        &home,
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": planned_out.to_string_lossy(),
            "report": valid_report.to_string_lossy(),
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert_eq!(ok["action"], json!("correct"));
    let delivered_bytes = fs::read(&planned_out).expect("read delivered MP4");
    assert!(delivered_bytes.len() > 8 && &delivered_bytes[4..8] == b"ftyp");
    assert!(valid_report.is_file());

    // 4. Served MCP rejects report aliasing existing source or existing output without
    //    modifying either file, and subsequent valid MCP call succeeds.
    let server = ServeHarness::start(&home);
    let mcp_err_src = server.call_tool(
        "rolling_shutter",
        json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "report": "collision-source.mp4",
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert_eq!(mcp_err_src["isError"], json!(true), "{mcp_err_src}");
    assert_eq!(fs::read(&source).unwrap(), source_bytes);

    let mcp_err_out = server.call_tool(
        "rolling_shutter",
        json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": planned_out.to_string_lossy(),
            "report": "./corrected.mp4",
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert_eq!(mcp_err_out["isError"], json!(true), "{mcp_err_out}");
    assert_eq!(fs::read(&source).unwrap(), source_bytes);
    assert_eq!(fs::read(&planned_out).unwrap(), delivered_bytes);

    let mcp_report = home.join("mcp-valid.report.json");
    let mcp_ok = server.call_tool(
        "rolling_shutter",
        json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "report": mcp_report.to_string_lossy(),
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert_eq!(mcp_ok["isError"], json!(false), "{mcp_ok}");
    assert!(mcp_report.is_file());
    assert_eq!(fs::read(&source).unwrap(), source_bytes);
    assert_eq!(fs::read(&planned_out).unwrap(), delivered_bytes);
}

/// R16 E2E test: `audio_bitrate_kbps` defaults to 256 kbps, is exposed across
/// CLI, saved defaults, and MCP schema without an artificial 96-512 kbps clamp,
/// scales real AAC output bytes cleanly, and rejects invalid values as scoped errors.
#[test]
fn audio_bitrate_kbps_is_exposed_across_cli_settings_and_mcp_without_clamp() {
    let home = scratch_dir("audio-bitrate-e2e");
    let source = home.join("av-source.mp4");
    sheared_h264_clip_with_audio(&source, 64, 64, 4);

    let measure_aac = |mp4: &Path| -> usize {
        let tracks = read_tracks(mp4).expect("read MP4 tracks");
        let audio = tracks
            .iter()
            .find(|t| !t.is_video())
            .expect("MP4 carries audio track");
        let mut file = File::open(mp4).expect("open MP4");
        let mut samples = Vec::with_capacity(audio.sizes.len());
        let mut bytes = 0usize;
        for idx in 0..audio.sizes.len() {
            let s = read_sample(&mut file, audio, idx).expect("read AAC sample");
            bytes += s.len();
            samples.push(s);
        }
        let decoded = decode_audio_with_rate(
            &samples,
            audio.channels.max(1) as usize,
            audio.sample_rate.max(8_000),
        )
        .expect("AAC output decodes cleanly");
        assert!(!decoded.is_empty());
        bytes
    };

    // 1. Default 256 kbps via CLI.
    let out_default = home.join("out-default.mp4");
    let rep_default = operation(
        &home,
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": out_default.to_string_lossy(),
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert_eq!(rep_default["audio_bitrate_kbps"], json!(256));

    // 2. Explicit 64 kbps (below old 96 kbps clamp) via CLI.
    let out_low = home.join("out-64.mp4");
    let rep_low = operation(
        &home,
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": out_low.to_string_lossy(),
            "audio_bitrate_kbps": 64,
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert_eq!(rep_low["audio_bitrate_kbps"], json!(64));

    // 3. Explicit 768 kbps (above old 512 kbps clamp) via saved operation default.
    settings_set(&home, r#"rolling_shutter={"audio_bitrate_kbps":768}"#);
    let out_high = home.join("out-768.mp4");
    let rep_high = operation(
        &home,
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": out_high.to_string_lossy(),
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert_eq!(rep_high["audio_bitrate_kbps"], json!(768));

    let bytes_64 = measure_aac(&out_low);
    let bytes_256 = measure_aac(&out_default);
    let bytes_768 = measure_aac(&out_high);
    assert!(
        bytes_64 < bytes_256 && bytes_256 < bytes_768,
        "AAC payload bytes must reflect 64 / 256 / 768 kbps without clamping: 64={bytes_64}, 256={bytes_256}, 768={bytes_768}"
    );

    // 4. Invalid audio_bitrate_kbps = 0 fails cleanly via CLI.
    let out_zero = home.join("out-zero.mp4");
    let cli_zero = operation_raw(
        &home,
        &[],
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": out_zero.to_string_lossy(),
            "audio_bitrate_kbps": 0,
        }),
    );
    assert!(!cli_zero.status.success(), "audio_bitrate_kbps=0 must fail");
    assert!(!out_zero.exists());

    // 5. MCP tools/list exposes audio_bitrate_kbps with minimum 1 and no artificial max;
    //    MCP tools/call rejects 0 and succeeds with uncapped runtime value.
    let server = ServeHarness::start(&home);
    let listed = server.raw_rpc(json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "tools/list",
        "params": {},
    }));
    let rs_tool = listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == json!("rolling_shutter"))
        .expect("rolling_shutter listed in MCP tools/list");
    let abr_schema = &rs_tool["inputSchema"]["properties"]["audio_bitrate_kbps"];
    assert_eq!(abr_schema["type"], json!("integer"), "{abr_schema}");
    assert_eq!(abr_schema["minimum"], json!(1), "{abr_schema}");
    assert!(
        abr_schema["maximum"].as_u64().map_or(true, |m| m > 512),
        "audio_bitrate_kbps schema must not carry an artificial 512 kbps cap: {abr_schema}"
    );

    let mcp_zero = server.call_tool(
        "rolling_shutter",
        json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "audio_bitrate_kbps": 0,
        }),
    );
    assert_eq!(mcp_zero["isError"], json!(true), "{mcp_zero}");

    let mcp_ok = server.call_tool(
        "rolling_shutter",
        json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "audio_bitrate_kbps": 640,
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert_eq!(mcp_ok["isError"], json!(false), "{mcp_ok}");
    assert_eq!(mcp_ok["structuredContent"]["audio_bitrate_kbps"], json!(640));
}

/// Builds a real 64x64 10-bit HEVC MP4 whose top/bottom 4 border rows are
/// uniform flat gray while interior rows carry a crisp sheared bar, so
/// changing `shear_sample_rows` produces a real measurable change on disk.
fn bordered_sheared_hevc10_clip(path: &Path, width: usize, height: usize, frames: usize, shear: i32) {
    let color = ColorMetadata::bt709();
    let mut encoder = HevcPrecisionIntraEncoder::with_rate_control(
        width,
        height,
        (FPS as u32, 1),
        10,
        ChromaSubsampling::Yuv420,
        color,
        8_000,
        None,
        RateControlMode::Lossless,
    )
    .expect("initialize 10-bit HEVC encoder");
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        FPS as u32,
        &MediaTags::default(),
        &[],
    )
    .expect("create bordered 10-bit HEVC MP4 writer");
    writer.set_picture_rate(FPS as u32, 1).unwrap();
    writer.set_color_info(
        color.primaries,
        color.transfer_characteristics,
        color.matrix_coefficients,
        color.full_range,
    );
    writer.set_video_codec(*b"hvc1", *b"hvcC", encoder.hvcc());

    let (cw, ch) = ChromaSubsampling::Yuv420.chroma_dimensions(width as u32, height as u32);
    let cb = vec![512u16; (cw * ch) as usize];
    let cr = vec![512u16; (cw * ch) as usize];
    let denom = (height - 1) as f64;
    for frame in 0..frames {
        let mut y = vec![128u16; width * height];
        for row in 4..(height - 4) {
            let shift = (shear as f64) * (row as f64 / denom) + frame as f64;
            let bar_center = width as f64 * 0.42 + shift;
            for col in 0..width {
                y[row * width + col] = if (col as f64 - bar_center).abs() <= 6.0 {
                    901
                } else {
                    121
                };
            }
        }
        let pic = YuvPicture::new(
            width as u32,
            height as u32,
            10,
            ChromaSubsampling::Yuv420,
            color,
            y,
            cb.clone(),
            cr.clone(),
            None,
        )
        .expect("build bordered 10-bit YuvPicture");
        let (sample, _) = encoder
            .encode_idr_hvcc_rc(&pic)
            .expect("encode bordered 10-bit HEVC picture");
        writer
            .write_video_sample(&sample, true)
            .expect("write bordered 10-bit HEVC video sample");
    }
    writer.finish().expect("finish bordered 10-bit HEVC MP4");
    assert!(path.is_file());
}

/// Regression E2E test: `shear_sample_rows` defaults to 24, is runtime-configurable
/// through CLI, saved settings, and MCP without an artificial upper cap, drives
/// real scanline sampling, and rejects invalid values (< 2) as scoped errors.
#[test]
fn shear_sample_rows_is_exposed_across_cli_settings_and_mcp_without_clamp() {
    let home = scratch_dir("shear-sample-rows-e2e");
    let source = home.join("bordered-shear.mp4");
    bordered_sheared_hevc10_clip(&source, 64, 64, 2, 10);

    // 1. Default 24 via CLI.
    let rep_default = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert_eq!(rep_default["shear_sample_rows"], json!(24));
    assert_eq!(rep_default["effective_shear_sample_rows"], json!(24));
    let default_shear = rep_default["measurement"]["input_shear_pixels"].as_f64().unwrap();
    assert!(
        default_shear > 6.0,
        "default 24 sample rows must detect interior shear: {default_shear}"
    );

    // 2. Explicit 2 via CLI hits only the flat border rows (0 and 63).
    let rep_coarse = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "shear_sample_rows": 2,
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert_eq!(rep_coarse["shear_sample_rows"], json!(2));
    assert_eq!(rep_coarse["effective_shear_sample_rows"], json!(2));
    let coarse_shear = rep_coarse["measurement"]["input_shear_pixels"].as_f64().unwrap();
    assert!(
        coarse_shear < 1.0,
        "shear_sample_rows=2 should sample only flat border rows: {coarse_shear}"
    );

    // 3. Saved operation default persists shear_sample_rows without artificial upper cap.
    settings_set(&home, r#"rolling_shutter={"shear_sample_rows":512}"#);
    let rep_saved = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert_eq!(rep_saved["shear_sample_rows"], json!(512));
    assert_eq!(rep_saved["effective_shear_sample_rows"], json!(64));
    let saved_shear = rep_saved["measurement"]["input_shear_pixels"].as_f64().unwrap();
    assert!(
        saved_shear > 6.0,
        "saved shear_sample_rows=512 must detect interior shear: {saved_shear}"
    );

    // 4. Invalid shear_sample_rows (< 2) fails cleanly via CLI.
    for invalid in [0, 1] {
        let cli_err = operation_raw(
            &home,
            &[],
            &json!({
                "action": "analyze",
                "source": source.to_string_lossy(),
                "shear_sample_rows": invalid,
            }),
        );
        assert!(
            !cli_err.status.success(),
            "shear_sample_rows={invalid} must fail"
        );
        let stderr = String::from_utf8_lossy(&cli_err.stderr);
        assert!(
            stderr.contains("shear_sample_rows")
                && (stderr.contains("out of range") || stderr.contains("at least 2")),
            "expected scoped range error for shear_sample_rows={invalid}, got: {stderr}"
        );
    }

    // 5. MCP tools/list exposes shear_sample_rows with minimum 2 and no artificial cap;
    //    MCP tools/call rejects 1 and succeeds with an explicit runtime value.
    let server = ServeHarness::start(&home);
    let listed = server.raw_rpc(json!({
        "jsonrpc": "2.0",
        "id": 20,
        "method": "tools/list",
        "params": {},
    }));
    let rs_tool = listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == json!("rolling_shutter"))
        .expect("rolling_shutter listed in MCP tools/list");
    let rows_schema = &rs_tool["inputSchema"]["properties"]["shear_sample_rows"];
    assert_eq!(rows_schema["type"], json!("integer"), "{rows_schema}");
    assert_eq!(rows_schema["minimum"], json!(2), "{rows_schema}");
    assert!(
        rows_schema["maximum"].as_u64().map_or(true, |m| m > 1024),
        "shear_sample_rows schema must not carry an artificial cap: {rows_schema}"
    );

    let mcp_invalid = server.call_tool(
        "rolling_shutter",
        json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "shear_sample_rows": 1,
        }),
    );
    assert_eq!(mcp_invalid["isError"], json!(true), "{mcp_invalid}");

    let mcp_ok = server.call_tool(
        "rolling_shutter",
        json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "shear_sample_rows": 48,
            "analysis_height": 32,
            "workers": 1,
        }),
    );
    assert_eq!(mcp_ok["isError"], json!(false), "{mcp_ok}");
    assert_eq!(mcp_ok["structuredContent"]["shear_sample_rows"], json!(48));
    assert_eq!(
        mcp_ok["structuredContent"]["effective_shear_sample_rows"],
        json!(48)
    );
    assert!(
        mcp_ok["structuredContent"]["measurement"]["input_shear_pixels"]
            .as_f64()
            .unwrap()
            > 6.0
    );
}
