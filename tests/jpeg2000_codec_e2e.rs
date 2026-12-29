//! End-to-end tests for native pure-Rust JPEG 2000 (ITU-T T.800 / ISO/IEC 15444-1)
//! and Motion JPEG 2000 (ISO/IEC 15444-3) across core, CLI, RPC/MCP, settings
//! registry, .dzv3 widget declarations, and real-media interoperability with ffmpeg.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use disc_library::jpeg2000::{
    compare_images, compute_video_batch_plan, decode_codestream_with_stats,
    decode_jp2_or_j2k_with_stats, encode_codestream_with_stats, encode_frames_to_mjp2, encode_jp2,
    encode_jp2_with_stats, estimate_frame_working_bytes, read_image_bytes, read_image_file,
    verify_output_clean, write_image_file, ChannelRole, CodestreamEncodeParams, ColorSpace,
    Component, J2kImage, Mjp2Container, Mjp2Reader, ProgressionOrder,
};
use disc_library::media_pipeline::metadata::verify_clean_metadata;
use disc_library::memory_budget::{
    host_cpu_cores, ResourceMode, UNBOUNDED_CEILING, YOLO_DELIVERY_CHUNK_BYTES,
};

struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("dl-j2k-e2e-{label}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(path.join("data")).unwrap();
        fs::create_dir_all(path.join("xdg")).unwrap();
        Self { path }
    }

    fn data_dir(&self) -> PathBuf {
        self.path.join("data")
    }

    fn xdg_dir(&self) -> PathBuf {
        self.path.join("xdg")
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn cli_cmd(dir: &ScratchDir) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", dir.data_dir());
    cmd.env("XDG_DATA_HOME", dir.xdg_dir());
    cmd.env("XDG_CONFIG_HOME", dir.xdg_dir());
    cmd.env("CUDA_VISIBLE_DEVICES", "");
    cmd.env("LIBVA_DRIVERS_PATH", "/nonexistent");
    cmd
}

fn cli_json(dir: &ScratchDir, args: &[&str]) -> Value {
    let out = cli_cmd(dir)
        .args(args)
        .output()
        .expect("spawn disc-library");
    assert!(
        out.status.success(),
        "CLI {args:?} failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "CLI {args:?} non-JSON output ({e}): {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn has_ffmpeg() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn make_gradient_image(
    w: usize,
    h: usize,
    bit_depth: u8,
    components: usize,
    phase: usize,
) -> J2kImage {
    let max_v = (1u64 << bit_depth) - 1;
    let mut comps = Vec::with_capacity(components);
    for c in 0..components {
        let mut samples = vec![0i64; w * h];
        for y in 0..h {
            for x in 0..w {
                let denom = (match c {
                    0 => w * 13 + h * 5 + 1,
                    1 => w * 7 + h * 19 + 1,
                    2 => w * 11 + h * 9 + 1,
                    _ => w * 3 + h * 3 + 1,
                }) as u128;
                let num = (match c {
                    0 => x * 13 + y * 5 + phase * 17,
                    1 => x * 7 + y * 19 + phase * 23,
                    2 => (w - x) * 11 + y * 9 + phase * 11,
                    _ => x * 3 + y * 3 + phase * 7,
                }) as u128;
                let v = ((num * (max_v as u128)) / denom) % ((max_v as u128) + 1);
                samples[y * w + x] = v as i64;
            }
        }
        let is_alpha = (components == 2 && c == 1) || (components == 4 && c == 3);
        comps.push(Component {
            width: w,
            height: h,
            bit_depth,
            signed: false,
            xrsiz: 1,
            yrsiz: 1,
            role: if is_alpha {
                ChannelRole::Alpha
            } else {
                ChannelRole::Color((c + 1) as u16)
            },
            samples,
        });
    }
    J2kImage {
        width: w,
        height: h,
        components: comps,
        color_space: if components <= 2 {
            ColorSpace::Grayscale
        } else {
            ColorSpace::Srgb
        },
    }
}

struct McpServer {
    port: u16,
    key: String,
    child: Child,
}

impl McpServer {
    fn start(dir: &ScratchDir) -> Self {
        let settings =
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
        fs::write(dir.data_dir().join("settings"), settings).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut child = cli_cmd(dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve");
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        assert!(
            line.trim().starts_with("http://127.0.0.1:"),
            "unexpected serve banner: {line:?}"
        );
        let key = fs::read_to_string(dir.data_dir().join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        Self { port, key, child }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        let req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key,
            payload.len(),
            payload
        );
        stream.write_all(req.as_bytes()).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let text = String::from_utf8_lossy(&raw);
        let (head, body_str) = text.split_once("\r\n\r\n").expect("HTTP response");
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let parsed: Value = serde_json::from_str(body_str).unwrap_or_else(|_| json!(body_str));
        (status, parsed)
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn j2k_and_jp2_lossless_and_lossy_interoperate_with_ffmpeg() {
    let dir = ScratchDir::new("interop-img");

    // 1. Create a real rich RGB test image and encode to .j2k and .jp2 via CLI (lossless & lossy)
    let src_pam = dir.file("source.pam");
    let orig = make_gradient_image(64, 48, 8, 3, 1);
    write_image_file(&src_pam, &orig).unwrap();

    let out_j2k_ll = dir.file("ours_lossless.j2k");
    let out_jp2_ll = dir.file("ours_lossless.jp2");
    let out_jp2_lossy = dir.file("ours_lossy.jp2");

    let enc_j2k = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "encode_image",
                "source": src_pam,
                "output": out_j2k_ll,
                "mode": "lossless",
                "container": "j2k",
                "decomposition_levels": 4
            })
            .to_string(),
        ],
    );
    assert_eq!(enc_j2k["metadata_clean"], true);
    assert_eq!(enc_j2k["mode"], "lossless");

    let enc_jp2 = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "encode_image",
                "source": src_pam,
                "output": out_jp2_ll,
                "mode": "lossless",
                "container": "jp2",
                "decomposition_levels": 4
            })
            .to_string(),
        ],
    );
    assert_eq!(enc_jp2["metadata_clean"], true);

    let enc_lossy = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "encode_image",
                "source": src_pam,
                "output": out_jp2_lossy,
                "mode": "lossy",
                "container": "jp2",
                "quantization_step": 0.5,
                "decomposition_levels": 4
            })
            .to_string(),
        ],
    );
    assert_eq!(enc_lossy["metadata_clean"], true);
    assert_eq!(enc_lossy["mode"], "lossy");

    // Verify lossless round-trip through our own verify action
    let ver_ll = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "verify",
                "source": out_jp2_ll,
                "reference": src_pam
            })
            .to_string(),
        ],
    );
    assert_eq!(ver_ll["metadata"]["clean"], true);
    assert_eq!(ver_ll["fidelity"]["bit_exact"], true);
    assert_eq!(ver_ll["fidelity"]["max_abs_error"], 0);

    // Verify lossy round-trip achieves high PSNR
    let ver_lossy = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "verify",
                "source": out_jp2_lossy,
                "reference": src_pam
            })
            .to_string(),
        ],
    );
    assert_eq!(ver_lossy["metadata"]["clean"], true);
    let psnr = ver_lossy["fidelity"]["psnr_db"].as_f64().unwrap_or(99.0);
    assert!(psnr > 34.0, "lossy JP2 PSNR too low: {psnr}");

    if has_ffmpeg() {
        // Cross-check A: ffmpeg decodes OUR lossless .j2k and .jp2 bit-for-bit!
        for (label, encoded) in [("j2k", &out_j2k_ll), ("jp2", &out_jp2_ll)] {
            let ff_dec = dir.file(&format!("ff_decoded_{label}.ppm"));
            let status = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-i",
                    encoded.to_str().unwrap(),
                    ff_dec.to_str().unwrap(),
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .output()
                .expect("run ffmpeg decode");
            assert!(
                status.status.success(),
                "ffmpeg failed to decode our {label}: {}",
                String::from_utf8_lossy(&status.stderr)
            );
            let ff_img = read_image_file(&ff_dec, 1).unwrap();
            let cmp = compare_images(&orig, &ff_img).unwrap();
            assert_eq!(
                cmp["bit_exact"], true,
                "ffmpeg decoded our lossless {label} with error: {cmp}"
            );
        }

        // Cross-check B: ffmpeg decodes OUR lossy .jp2 cleanly with high PSNR!
        let ff_lossy_dec = dir.file("ff_decoded_lossy.ppm");
        let st = Command::new("ffmpeg")
            .args([
                "-y",
                "-i",
                out_jp2_lossy.to_str().unwrap(),
                ff_lossy_dec.to_str().unwrap(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert!(
            st.status.success(),
            "ffmpeg failed to decode our lossy jp2: {}",
            String::from_utf8_lossy(&st.stderr)
        );
        let ff_lossy_img = read_image_file(&ff_lossy_dec, 1).unwrap();
        let cmp = compare_images(&orig, &ff_lossy_img).unwrap();
        let ff_psnr = cmp["psnr_db"].as_f64().unwrap_or(99.0);
        assert!(
            ff_psnr > 34.0,
            "ffmpeg decoded our lossy jp2 PSNR={ff_psnr}"
        );

        // Cross-check C: OUR decoder decodes ffmpeg-encoded lossless & lossy JP2 and J2K!
        let ff_src_ppm = dir.file("ff_src.ppm");
        write_image_file(&ff_src_ppm, &orig).unwrap();

        let ff_jp2_ll = dir.file("ffmpeg_lossless.jp2");
        let st = Command::new("ffmpeg")
            .args([
                "-y",
                "-i",
                ff_src_ppm.to_str().unwrap(),
                "-c:v",
                "jpeg2000",
                "-pred",
                "1",
                ff_jp2_ll.to_str().unwrap(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert!(
            st.status.success(),
            "ffmpeg encode lossless jp2 failed: {}",
            String::from_utf8_lossy(&st.stderr)
        );
        let ours_dec_ff = dir.file("ours_dec_ff_ll.pam");
        cli_json(
            &dir,
            &[
                "--jpeg2000",
                &json!({
                    "action": "decode_image",
                    "source": ff_jp2_ll,
                    "output": ours_dec_ff
                })
                .to_string(),
            ],
        );
        let dec_img = read_image_file(&ours_dec_ff, 2).unwrap();
        let cmp_rev = compare_images(&orig, &dec_img).unwrap();
        assert_eq!(
            cmp_rev["bit_exact"], true,
            "our decoder differed on ffmpeg lossless JP2: {cmp_rev}"
        );

        // Also test ffmpeg 9/7 lossy J2K -> our decoder
        let ff_j2k_lossy = dir.file("ffmpeg_lossy.j2k");
        let st = Command::new("ffmpeg")
            .args([
                "-y",
                "-i",
                ff_src_ppm.to_str().unwrap(),
                "-c:v",
                "jpeg2000",
                "-format",
                "j2k",
                ff_j2k_lossy.to_str().unwrap(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert!(st.status.success());
        let ours_dec_lossy = dir.file("ours_dec_ff_lossy.pam");
        cli_json(
            &dir,
            &[
                "--jpeg2000",
                &json!({
                    "action": "decode_image",
                    "source": ff_j2k_lossy,
                    "output": ours_dec_lossy
                })
                .to_string(),
            ],
        );
        let dec_lossy = read_image_file(&ours_dec_lossy, 2).unwrap();
        let cmp_lossy = compare_images(&orig, &dec_lossy).unwrap();
        let rev_psnr = cmp_lossy["psnr_db"].as_f64().unwrap_or(99.0);
        assert!(
            rev_psnr > 30.0,
            "our decoder on ffmpeg lossy J2K PSNR={rev_psnr}"
        );

        // Cross-check D: transcoding ffmpeg's JP2 (which contains Lavc COM marker) strips provenance!
        let cleaned = dir.file("cleaned.jp2");
        let tc = cli_json(
            &dir,
            &[
                "--jpeg2000",
                &json!({
                    "action": "transcode",
                    "source": ff_jp2_ll,
                    "output": cleaned,
                    "mode": "lossless"
                })
                .to_string(),
            ],
        );
        assert_eq!(tc["metadata_clean"], true);
        let clean_bytes = fs::read(&cleaned).unwrap();
        assert!(verify_clean_metadata(&clean_bytes).is_ok());
        assert!(
            !String::from_utf8_lossy(&clean_bytes).contains("Lavc"),
            "encoder string survived transcode"
        );
    }
}

#[test]
fn high_bit_depth_alpha_multitile_and_progression_orders_preserve_precision() {
    let dir = ScratchDir::new("precision");

    // 1. 16-bit RGBA with alpha (`cdef`) and multi-tile layout
    let src_16_rgba = dir.file("rgba16.pam");
    let orig_16_rgba = make_gradient_image(53, 47, 16, 4, 3);
    write_image_file(&src_16_rgba, &orig_16_rgba).unwrap();

    let out_16_jp2 = dir.file("rgba16_tiled.jp2");
    let enc = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "encode_image",
                "source": src_16_rgba,
                "output": out_16_jp2,
                "mode": "lossless",
                "tile_width": 24,
                "tile_height": 24,
                "decomposition_levels": 3,
                "progression_order": "rpcl",
                "quality_layers": 2,
                "workers": 2
            })
            .to_string(),
        ],
    );
    assert_eq!(enc["bit_depth"], 16);
    assert_eq!(enc["components"], 4);
    assert_eq!(enc["has_alpha"], true);
    assert_eq!(enc["metadata_clean"], true);

    let probe = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({"action": "probe", "source": out_16_jp2}).to_string(),
        ],
    );
    assert_eq!(probe["has_alpha"], true);
    assert_eq!(probe["tiles_x"], 3);
    assert_eq!(probe["tiles_y"], 2);
    assert_eq!(probe["progression_order"], "rpcl");
    assert_eq!(probe["quality_layers"], 2);
    assert_eq!(probe["components"][0]["bit_depth"], 16);
    assert_eq!(probe["components"][3]["bit_depth"], 16);

    let ver = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({"action": "verify", "source": out_16_jp2, "reference": src_16_rgba})
                .to_string(),
        ],
    );
    assert_eq!(ver["fidelity"]["bit_exact"], true);
    assert_eq!(ver["fidelity"]["max_abs_error"], 0);

    // 2. 12-bit Grayscale+Alpha PNG & PAM precision preservation
    let src_12_ga = dir.file("ga12.pam");
    let orig_12_ga = make_gradient_image(40, 32, 12, 2, 5);
    write_image_file(&src_12_ga, &orig_12_ga).unwrap();

    let out_12_jp2 = dir.file("ga12.jp2");
    cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "encode_image",
                "source": src_12_ga,
                "output": out_12_jp2,
                "mode": "lossless",
                "progression_order": "cprl",
                "decomposition_levels": 3
            })
            .to_string(),
        ],
    );
    let dec_12_png = dir.file("ga12_dec.png");
    cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({"action": "decode_image", "source": out_12_jp2, "output": dec_12_png})
                .to_string(),
        ],
    );
    let dec_12 = read_image_file(&dec_12_png, 2).unwrap();
    let cmp_12 = compare_images(&orig_12_ga, &dec_12).unwrap();
    assert_eq!(
        cmp_12["bit_exact"], true,
        "12-bit Gray+Alpha PNG precision mismatch: {cmp_12}"
    );

    // 3. Lossy target compression_ratio (PCRD-opt) produces compact output
    let out_ratio = dir.file("rgba16_ratio10.jp2");
    let enc_r = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "encode_image",
                "source": src_16_rgba,
                "output": out_ratio,
                "mode": "lossy",
                "compression_ratio": 10.0,
                "quantization_step": 0.25,
                "decomposition_levels": 3
            })
            .to_string(),
        ],
    );
    let ll_bytes = fs::metadata(&out_16_jp2).unwrap().len();
    let ratio_bytes = enc_r["bytes"].as_u64().unwrap();
    assert!(
        ratio_bytes < ll_bytes,
        "lossy ratio=10 ({ratio_bytes} B) should be smaller than lossless ({ll_bytes} B)"
    );
}

#[test]
fn motion_jpeg2000_mp4_mov_mj2_e2e_and_ffmpeg_interop() {
    let dir = ScratchDir::new("mjp2-video");
    let frames_dir = dir.file("in_frames");
    fs::create_dir_all(&frames_dir).unwrap();

    let mut orig_frames = Vec::new();
    for i in 0..4usize {
        let img = make_gradient_image(48, 32, 8, 3, i + 1);
        let p = frames_dir.join(format!("frame_{i:04}.pam"));
        write_image_file(&p, &img).unwrap();
        orig_frames.push(img);
    }

    // Encode Motion JPEG 2000 into MOV, MP4, and MJ2
    for (ext, container) in [("mov", "mov"), ("mp4", "mp4"), ("mj2", "mj2")] {
        let video_path = dir.file(&format!("clip.{ext}"));
        let enc = cli_json(
            &dir,
            &[
                "--jpeg2000",
                &json!({
                    "action": "encode_video",
                    "source": frames_dir,
                    "output": video_path,
                    "container": container,
                    "mode": "lossless",
                    "fps_num": 24,
                    "fps_den": 1,
                    "decomposition_levels": 3,
                    "workers": 2
                })
                .to_string(),
            ],
        );
        assert_eq!(enc["frames"], 4);
        assert_eq!(enc["metadata_clean"], true);
        let clean = verify_output_clean(&video_path).unwrap();
        assert_eq!(clean["clean"], true, "{ext} metadata violations: {clean}");

        let probe = cli_json(
            &dir,
            &[
                "--jpeg2000",
                &json!({"action": "probe", "source": video_path}).to_string(),
            ],
        );
        assert_eq!(probe["kind"], "motion_jpeg2000");
        assert_eq!(probe["frames"], 4);
        assert_eq!(probe["width"], 48);
        assert_eq!(probe["height"], 32);
        assert_eq!(probe["fps_num"], 24);
        assert_eq!(probe["fps_den"], 1);
        assert_eq!(probe["metadata_clean"], true);

        let dec_dir = dir.file(&format!("dec_{ext}"));
        let dec = cli_json(
            &dir,
            &[
                "--jpeg2000",
                &json!({
                    "action": "decode_video",
                    "source": video_path,
                    "output_dir": dec_dir,
                    "output_format": "pam"
                })
                .to_string(),
            ],
        );
        assert_eq!(dec["frames_decoded"], 4);
        for (i, orig) in orig_frames.iter().enumerate() {
            let fp = dec_dir.join(format!("frame_{i:06}.pam"));
            let got = read_image_file(&fp, 2).unwrap();
            let cmp = compare_images(orig, &got).unwrap();
            assert_eq!(cmp["bit_exact"], true, "{ext} frame {i} mismatch: {cmp}");
        }
    }

    // Test 12-bit RGBA Motion JPEG 2000 MOV directly via streaming API
    let rgba_frames: Vec<J2kImage> = (0..3)
        .map(|i| make_gradient_image(32, 24, 12, 4, i + 10))
        .collect();
    let rgba_mov = dir.file("rgba12.mov");
    let count = encode_frames_to_mjp2(
        &rgba_frames,
        &rgba_mov,
        Mjp2Container::Mov,
        30,
        1,
        &CodestreamEncodeParams {
            lossless: true,
            decomposition_levels: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(count, 3);
    let mut reader = Mjp2Reader::open(&rgba_mov).unwrap();
    assert_eq!(reader.frame_count(), 3);
    for (i, orig) in rgba_frames.iter().enumerate() {
        let dec = reader.decode_frame(i, 2).unwrap();
        assert!(dec.has_alpha());
        assert_eq!(dec.max_bit_depth(), 12);
        let cmp = compare_images(orig, &dec).unwrap();
        assert_eq!(cmp["bit_exact"], true);
    }

    if has_ffmpeg() {
        // Cross-check 1: ffmpeg decodes OUR Motion JPEG 2000 MOV and MP4!
        for ext in ["mov", "mp4"] {
            let ours = dir.file(&format!("clip.{ext}"));
            let ff_out_dir = dir.file(&format!("ff_mjp2_{ext}"));
            fs::create_dir_all(&ff_out_dir).unwrap();
            let pattern = ff_out_dir.join("f_%04d.ppm");
            let st = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-i",
                    ours.to_str().unwrap(),
                    pattern.to_str().unwrap(),
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .output()
                .unwrap();
            assert!(
                st.status.success(),
                "ffmpeg failed to decode our mjp2 .{ext}: {}",
                String::from_utf8_lossy(&st.stderr)
            );
            for (i, orig) in orig_frames.iter().enumerate() {
                let fp = ff_out_dir.join(format!("f_{:04}.ppm", i + 1));
                let got = read_image_file(&fp, 1).unwrap();
                let cmp = compare_images(orig, &got).unwrap();
                assert_eq!(
                    cmp["bit_exact"], true,
                    "ffmpeg decoded our mjp2 .{ext} frame {i} mismatch: {cmp}"
                );
            }
        }

        // Cross-check 2: OUR decoder decodes ffmpeg-produced Motion JPEG 2000 .mov and .mp4!
        let ff_mov = dir.file("ffmpeg_mjp2.mov");
        let st = Command::new("ffmpeg")
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=32x32:rate=24:duration=0.125",
                "-c:v",
                "jpeg2000",
                "-pred",
                "1",
                ff_mov.to_str().unwrap(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        assert!(st.status.success());

        let probe_ff = cli_json(
            &dir,
            &[
                "--jpeg2000",
                &json!({"action": "probe", "source": ff_mov}).to_string(),
            ],
        );
        assert_eq!(probe_ff["kind"], "motion_jpeg2000");
        assert!(probe_ff["frames"].as_u64().unwrap() >= 3);
        assert_eq!(probe_ff["width"], 32);
        assert_eq!(probe_ff["height"], 32);

        let dec_ff_dir = dir.file("ours_dec_ff_mov");
        let dec_ff = cli_json(
            &dir,
            &[
                "--jpeg2000",
                &json!({
                    "action": "decode_video",
                    "source": ff_mov,
                    "output_dir": dec_ff_dir,
                    "output_format": "ppm"
                })
                .to_string(),
            ],
        );
        assert_eq!(dec_ff["frames_decoded"], probe_ff["frames"]);

        // Transcode ffmpeg's MOV (which has udta/Lavf metadata) -> clean MP4!
        let clean_mp4 = dir.file("transcoded_clean.mp4");
        let tc = cli_json(
            &dir,
            &[
                "--jpeg2000",
                &json!({
                    "action": "transcode",
                    "source": ff_mov,
                    "output": clean_mp4,
                    "mode": "lossy",
                    "quantization_step": 0.5
                })
                .to_string(),
            ],
        );
        assert_eq!(tc["metadata_clean"], true);
        let clean_chk = verify_output_clean(&clean_mp4).unwrap();
        assert_eq!(
            clean_chk["clean"], true,
            "transcoded mp4 not clean: {clean_chk}"
        );
    }
}

#[test]
fn settings_registry_cli_mcp_rpc_and_scoped_failure_isolation() {
    let dir = ScratchDir::new("rpc-settings");

    // 1. Update runtime operational settings via CLI --settings-set
    for kv in [
        "jpeg2000.mode=lossy",
        "jpeg2000.container=j2k",
        "jpeg2000.decomposition_levels=4",
        "jpeg2000.progression_order=rpcl",
        "jpeg2000.quantization_step=0.5",
        "jpeg2000.yolo=true",
    ] {
        cli_json(&dir, &["--settings-set", kv]);
    }

    let status = cli_json(
        &dir,
        &["--jpeg2000", &json!({"action": "status"}).to_string()],
    );
    assert_eq!(status["mode"], "lossy");
    assert_eq!(status["container"], "j2k");
    assert_eq!(status["decomposition_levels"], 4);
    assert_eq!(status["progression_order"], "rpcl");
    assert_eq!(status["quantization_step"], 0.5);
    assert_eq!(status["yolo"], true);

    // 2. Start headless --serve MCP/RPC server and exercise tools/list + tools/call
    let server = McpServer::start(&dir);

    let (code, tools_resp) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {}
    }));
    assert_eq!(code, 200);
    let tools = tools_resp["result"]["tools"].as_array().unwrap();
    let j2k_tool = tools
        .iter()
        .find(|t| t["name"] == "jpeg2000")
        .expect("jpeg2000 tool registered in MCP tools/list");
    assert_eq!(j2k_tool["inputSchema"]["additionalProperties"], false);

    // Strict schema rejects unknown field cleanly (scoped error)
    let (code_bad, bad_resp) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "jpeg2000",
            "arguments": {"action": "status", "unexpected_unknown_field": 99}
        }
    }));
    assert!(
        code_bad >= 400 || bad_resp.get("error").is_some() || bad_resp["result"]["isError"] == true,
        "unknown field must be rejected: status={code_bad} resp={bad_resp}"
    );

    // Scoped failure on nonexistent media file must fail locally without degrading backend
    let (code_missing, missing_resp) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "jpeg2000",
            "arguments": {"action": "probe", "source": dir.file("does_not_exist.jp2")}
        }
    }));
    assert!(
        code_missing >= 400
            || missing_resp.get("error").is_some()
            || missing_resp["result"]["isError"] == true,
        "missing file must fail cleanly: {missing_resp}"
    );

    // Subsequent ordinary MCP execution succeeds immediately after scoped failures!
    let src_pam = dir.file("mcp_in.pam");
    let out_jp2 = dir.file("mcp_out.jp2");
    let img = make_gradient_image(32, 32, 10, 3, 2);
    write_image_file(&src_pam, &img).unwrap();

    let (code_ok, enc_resp) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "jpeg2000",
            "arguments": {
                "action": "encode_image",
                "source": src_pam,
                "output": out_jp2,
                "mode": "lossless",
                "container": "jp2"
            }
        }
    }));
    assert_eq!(code_ok, 200, "MCP encode_image failed: {enc_resp}");
    assert_ne!(
        enc_resp["result"]["isError"], true,
        "MCP encode_image error: {enc_resp}"
    );
    let text = enc_resp["result"]["content"][0]["text"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(text).unwrap();
    assert_eq!(parsed["action"], "encode_image");
    assert_eq!(parsed["bit_depth"], 10);
    assert_eq!(parsed["metadata_clean"], true);
    assert!(out_jp2.exists());

    // Wrapped envelope also works on MCP
    let (code_wrap, wrap_resp) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "jpeg2000",
            "arguments": {
                "input": {
                    "action": "verify",
                    "source": out_jp2,
                    "reference": src_pam
                }
            }
        }
    }));
    assert_eq!(code_wrap, 200, "MCP wrapped verify failed: {wrap_resp}");
    let ver_text = wrap_resp["result"]["content"][0]["text"].as_str().unwrap();
    let ver_parsed: Value = serde_json::from_str(ver_text).unwrap();
    assert_eq!(ver_parsed["fidelity"]["bit_exact"], true);
    assert_eq!(ver_parsed["metadata"]["clean"], true);
}

#[test]
fn dzv3_widget_and_operations_declarations_have_valid_canonical_digests() {
    for rel in [
        "design/widgets/widget.disc-library.jpeg2000-codec.dzv3",
        "design/widgets/widget.disc-library.operations.dzv3",
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        let raw = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        let mut doc: Value = serde_json::from_str(&raw).unwrap();
        let stored = doc["content_digest"]
            .as_str()
            .expect("content_digest string")
            .to_owned();
        doc.as_object_mut().unwrap().remove("content_digest");
        let serialized = serde_json::to_string(&doc).unwrap();
        let digest = Sha256::digest(serialized.as_bytes());
        let mut recomputed = String::from("sha256:");
        for b in digest {
            recomputed.push_str(&format!("{b:02x}"));
        }
        assert_eq!(stored, recomputed, "content_digest mismatch in {rel}");
    }

    // Verify lossless JP2 encoded directly via library API also passes clean metadata audit
    let img = make_gradient_image(24, 20, 12, 4, 7);
    let jp2 = encode_jp2(
        &img,
        &CodestreamEncodeParams {
            lossless: true,
            progression_order: ProgressionOrder::Rlcp,
            decomposition_levels: 3,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(verify_clean_metadata(&jp2).is_ok());

    // Verify CLI --widget-diagnostics validates jpeg2000 widget declaration alongside others.
    let dir = ScratchDir::new("widget-diag");
    let out = cli_cmd(&dir)
        .arg("--widget-diagnostics")
        .output()
        .expect("run --widget-diagnostics");
    assert!(
        out.status.success(),
        "--widget-diagnostics failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn single_tile_parallel_codeblocks_and_truthful_worker_reporting() {
    // 1. Default single-tile multi-component image with many code-blocks genuinely
    //    parallelizes across workers on both encode and decode and produces bit-exact
    //    deterministic codestreams identical to single-worker output.
    let img = make_gradient_image(192, 160, 12, 3, 5);
    let params_1 = CodestreamEncodeParams {
        lossless: true,
        decomposition_levels: 3,
        codeblock_width: 32,
        codeblock_height: 32,
        tile_width: 0,
        tile_height: 0,
        workers: 1,
        ..Default::default()
    };
    let params_4 = CodestreamEncodeParams {
        workers: 4,
        ..params_1.clone()
    };

    let (cs_1, enc_stats_1) = encode_codestream_with_stats(&img, &params_1).unwrap();
    let (cs_4, enc_stats_4) = encode_codestream_with_stats(&img, &params_4).unwrap();
    assert_eq!(
        cs_1, cs_4,
        "parallel single-tile encode must be bit-identical to serial"
    );
    assert_eq!(enc_stats_1.tiles, 1);
    assert_eq!(enc_stats_1.workers_used, 1);
    assert_eq!(enc_stats_4.tiles, 1);
    assert!(
        enc_stats_4.codeblocks >= 30,
        "expected >= 30 codeblocks, got {}",
        enc_stats_4.codeblocks
    );
    assert!(
        enc_stats_4.workers_used >= 2 && enc_stats_4.workers_used <= 4,
        "single-tile encode must actually parallelize across code-blocks/components, got workers_used={}",
        enc_stats_4.workers_used
    );

    let (dec_1, dec_stats_1) = decode_codestream_with_stats(&cs_4, 1).unwrap();
    let (dec_4, dec_stats_4) = decode_codestream_with_stats(&cs_4, 4).unwrap();
    assert_eq!(dec_1.components[0].samples, img.components[0].samples);
    assert_eq!(dec_4.components[0].samples, img.components[0].samples);
    assert_eq!(dec_stats_1.workers_used, 1);
    assert_eq!(dec_stats_4.tiles, 1);
    assert!(
        dec_stats_4.workers_used >= 2 && dec_stats_4.workers_used <= 4,
        "single-tile decode must actually parallelize across code-blocks/components, got workers_used={}",
        dec_stats_4.workers_used
    );

    // 2. Tiny 1-component, 1-codeblock image with auto workers (0) must report
    //    workers_used == 1 (never claim 32 workers when only 1 unit of work ran).
    let tiny = make_gradient_image(8, 8, 8, 1, 1);
    let tiny_params = CodestreamEncodeParams {
        lossless: true,
        decomposition_levels: 0,
        codeblock_width: 64,
        codeblock_height: 64,
        workers: 0,
        ..Default::default()
    };
    let (tiny_jp2, tiny_enc_stats) = encode_jp2_with_stats(&tiny, &tiny_params).unwrap();
    assert_eq!(tiny_enc_stats.codeblocks, 1);
    assert_eq!(
        tiny_enc_stats.workers_used, 1,
        "1-codeblock image must report 1 worker used, not all host cores"
    );
    let (tiny_dec, tiny_dec_stats) = decode_jp2_or_j2k_with_stats(&tiny_jp2, 0).unwrap();
    assert_eq!(tiny_dec.components[0].samples, tiny.components[0].samples);
    assert_eq!(
        tiny_dec_stats.workers_used, 1,
        "1-codeblock decode must report 1 worker used"
    );

    // 3. CLI encode_image & decode_image report actual worker usage truthfully.
    let dir = ScratchDir::new("single-tile-workers");
    let tiny_pam = dir.file("tiny.pam");
    let tiny_out = dir.file("tiny.jp2");
    let tiny_dec_out = dir.file("tiny_dec.pam");
    write_image_file(&tiny_pam, &tiny).unwrap();
    let enc_cli = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "encode_image",
                "source": tiny_pam,
                "output": tiny_out,
                "decomposition_levels": 0,
                "codeblock_width": 64,
                "codeblock_height": 64
            })
            .to_string(),
        ],
    );
    assert_eq!(enc_cli["workers"], 1);
    assert_eq!(enc_cli["tiles"], 1);
    let dec_cli = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "decode_image",
                "source": tiny_out,
                "output": tiny_dec_out
            })
            .to_string(),
        ],
    );
    assert_eq!(dec_cli["workers"], 1);
}

#[test]
fn video_memory_budget_resource_modes_yolo_and_streaming_clean_check() {
    // 1. Verify Standard vs Performance vs YOLO batch planning under a tight ceiling.
    let frame_4k_bytes = estimate_frame_working_bytes(3840, 2160, 4);
    assert!(frame_4k_bytes > 500 * 1024 * 1024);

    let std_tight = compute_video_batch_plan(
        frame_4k_bytes,
        16,
        &CodestreamEncodeParams {
            resource_mode: Some(ResourceMode::Standard),
            memory_ceiling_bytes: Some(frame_4k_bytes), // only fits 1 frame!
            ..Default::default()
        },
    );
    assert_eq!(std_tight.resource_mode, ResourceMode::Standard);
    assert!(std_tight.memory_budget_capped);
    assert_eq!(
        std_tight.batch_size, 1,
        "tight Standard budget must cap batch_size to 1"
    );
    assert_eq!(std_tight.io_buffer_bytes, 256 * 1024);

    let perf_plan = compute_video_batch_plan(
        frame_4k_bytes,
        16,
        &CodestreamEncodeParams {
            resource_mode: Some(ResourceMode::Performance),
            memory_ceiling_bytes: Some(frame_4k_bytes * 3),
            ..Default::default()
        },
    );
    assert_eq!(perf_plan.resource_mode, ResourceMode::Performance);
    assert!(perf_plan.memory_budget_capped);
    assert!(perf_plan.batch_size <= 3);
    assert!(perf_plan.io_buffer_bytes >= 1024 * 1024);

    let yolo_plan = compute_video_batch_plan(
        frame_4k_bytes,
        16,
        &CodestreamEncodeParams {
            yolo: true,
            // Even if a tight ceiling was previously set, YOLO lifts software budget caps!
            memory_ceiling_bytes: Some(frame_4k_bytes),
            ..Default::default()
        },
    );
    assert_eq!(yolo_plan.resource_mode, ResourceMode::Yolo);
    assert!(!yolo_plan.memory_budget_capped);
    assert_eq!(yolo_plan.memory_budget_bytes, UNBOUNDED_CEILING);
    assert_eq!(yolo_plan.batch_size, 16, "YOLO must lift memory batch cap");
    assert_eq!(yolo_plan.workers, host_cpu_cores());
    assert_eq!(yolo_plan.io_buffer_bytes, YOLO_DELIVERY_CHUNK_BYTES);
    if host_cpu_cores() > 2 {
        assert!(yolo_plan.workers > std_tight.workers);
    }

    // 2. Real CLI video encoding honoring Standard tight ceiling vs YOLO uncapped.
    let dir = ScratchDir::new("video-budget-modes");
    let frames_dir = dir.file("frames");
    fs::create_dir_all(&frames_dir).unwrap();
    for i in 0..6usize {
        let img = make_gradient_image(64, 48, 8, 3, i);
        write_image_file(&frames_dir.join(format!("f_{i:03}.pam")), &img).unwrap();
    }
    let frame_bytes = estimate_frame_working_bytes(64, 48, 3);
    // Configure tight Standard ceiling in studio settings (fits 1 frame).
    cli_json(&dir, &["--settings-set", "memory_budget.mode=standard"]);
    cli_json(
        &dir,
        &[
            "--settings-set",
            &format!("memory_budget.ceiling_bytes={frame_bytes}"),
        ],
    );

    let out_std = dir.file("out_std.mp4");
    let res_std = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "encode_video",
                "source": frames_dir,
                "output": out_std,
                "mode": "lossless",
                "decomposition_levels": 2
            })
            .to_string(),
        ],
    );
    assert_eq!(res_std["frames"], 6);
    assert_eq!(res_std["resource_mode"], "standard");
    assert_eq!(res_std["batch_size"], 1);
    assert_eq!(res_std["metadata_clean"], true);

    let out_yolo = dir.file("out_yolo.mp4");
    let res_yolo = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "encode_video",
                "source": frames_dir,
                "output": out_yolo,
                "mode": "lossless",
                "decomposition_levels": 2,
                "yolo": true
            })
            .to_string(),
        ],
    );
    assert_eq!(res_yolo["frames"], 6);
    assert_eq!(res_yolo["resource_mode"], "yolo");
    assert_eq!(res_yolo["yolo"], true);
    assert_eq!(res_yolo["memory_budget_bytes"], "uncapped");
    assert_eq!(res_yolo["batch_size"], 6);
    assert_eq!(res_yolo["io_buffer_bytes"], YOLO_DELIVERY_CHUNK_BYTES);
    assert_eq!(res_yolo["metadata_clean"], true);

    // 3. Streaming verify_output_clean detects forbidden strings straddling the
    //    256 KiB chunk boundary AND catches COM markers injected in non-zero frames.
    let boundary_path = dir.file("boundary_dirty.j2k");
    let mut big = encode_jp2(
        &make_gradient_image(16, 16, 8, 1, 0),
        &CodestreamEncodeParams::default(),
    )
    .unwrap();
    // Pad past 256 KiB and place "Lavf" straddling offset 256*1024 - 2.
    let target_len = 256 * 1024 + 64;
    big.resize(target_len, 0u8);
    let seam = 256 * 1024 - 2;
    big[seam..seam + 4].copy_from_slice(b"Lavf");
    fs::write(&boundary_path, &big).unwrap();
    let dirty_report = verify_output_clean(&boundary_path).unwrap();
    assert_eq!(
        dirty_report["clean"], false,
        "streaming verify_output_clean missed forbidden string straddling 256 KiB boundary: {dirty_report}"
    );

    // Inject a COM marker into a J2K codestream right after SOC and verify streaming catches it.
    let clean_cs = encode_codestream_with_stats(
        &make_gradient_image(16, 16, 8, 1, 2),
        &CodestreamEncodeParams::default(),
    )
    .unwrap()
    .0;
    let mut com_cs = Vec::with_capacity(clean_cs.len() + 10);
    com_cs.extend_from_slice(&clean_cs[..2]); // SOC
    com_cs.extend_from_slice(&[0xFF, 0x64, 0x00, 0x08, 0x00, 0x01, b't', b'e', b's', b't']); // COM
    com_cs.extend_from_slice(&clean_cs[2..]);
    let com_path = dir.file("with_com.j2k");
    fs::write(&com_path, &com_cs).unwrap();
    let com_report = verify_output_clean(&com_path).unwrap();
    assert_eq!(
        com_report["clean"], false,
        "streaming verify_output_clean missed COM marker"
    );
}

fn png_crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn png_adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn build_indexed_png(
    w: usize,
    h: usize,
    bit_depth: u8,
    palette: &[[u8; 3]],
    trns: Option<&[u8]>,
    indices: &[u8],
    filter_type: u8,
) -> Vec<u8> {
    fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = Vec::with_capacity(4 + data.len());
        body.extend_from_slice(kind);
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&png_crc32(&body).to_be_bytes());
    }

    let row_bytes = (w * bit_depth as usize).div_ceil(8);
    let mut raw = Vec::with_capacity(h * (1 + row_bytes));
    let mut prev = vec![0u8; row_bytes];
    for y in 0..h {
        let mut packed = vec![0u8; row_bytes];
        for x in 0..w {
            let idx = indices[y * w + x];
            match bit_depth {
                8 => packed[x] = idx,
                4 => packed[x / 2] |= (idx & 0x0F) << (4 * (1 - (x & 1))),
                2 => packed[x / 4] |= (idx & 0x03) << (2 * (3 - (x & 3))),
                1 => packed[x / 8] |= (idx & 0x01) << (7 - (x & 7)),
                _ => panic!("invalid indexed bit depth"),
            }
        }
        raw.push(filter_type);
        for i in 0..row_bytes {
            let a = if i >= 1 { packed[i - 1] } else { 0 };
            let b = prev[i];
            let filtered = match filter_type {
                0 => packed[i],
                1 => packed[i].wrapping_sub(a),
                2 => packed[i].wrapping_sub(b),
                _ => packed[i],
            };
            raw.push(filtered);
        }
        prev = packed;
    }

    // Stored zlib stream
    let mut z = vec![0x78, 0x01, 1];
    z.extend_from_slice(&(raw.len() as u16).to_le_bytes());
    z.extend_from_slice(&(!(raw.len() as u16)).to_le_bytes());
    z.extend_from_slice(&raw);
    z.extend_from_slice(&png_adler32(&raw).to_be_bytes());

    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[bit_depth, 3, 0, 0, 0]); // color type 3 = indexed
    push_chunk(&mut out, b"IHDR", &ihdr);
    let mut plte = Vec::with_capacity(palette.len() * 3);
    for rgb in palette {
        plte.extend_from_slice(rgb);
    }
    push_chunk(&mut out, b"PLTE", &plte);
    if let Some(t) = trns {
        push_chunk(&mut out, b"tRNS", t);
    }
    push_chunk(&mut out, b"IDAT", &z);
    push_chunk(&mut out, b"IEND", &[]);
    out
}

#[test]
fn indexed_png_color_type_3_with_palette_transparency_round_trips() {
    let palette = [
        [240, 20, 30],  // 0: transparent red
        [10, 220, 40],  // 1: semi-transparent green
        [25, 60, 250],  // 2: opaque blue (past tRNS length -> default alpha 255)
        [250, 240, 15], // 3: opaque yellow
    ];
    let trns: &[u8] = &[0, 128]; // idx 0 -> alpha 0, idx 1 -> alpha 128, idx 2..3 -> alpha 255

    // Test bit depths 1, 2, 4, and 8 with Sub/Up scanline filters, both with and without tRNS.
    let (w, h) = (17usize, 13usize);
    for (bd, filter) in [(8u8, 1u8), (4u8, 2u8), (2u8, 1u8), (1u8, 0u8)] {
        let max_idx = if bd == 1 { 2 } else { 4 };
        let indices: Vec<u8> = (0..w * h).map(|i| ((i * 5 + 1) % max_idx) as u8).collect();

        // With palette transparency (tRNS) -> 4 components RGBA
        let png_rgba =
            build_indexed_png(w, h, bd, &palette[..max_idx], Some(trns), &indices, filter);
        let img_rgba = read_image_bytes(&png_rgba, 1).unwrap();
        assert_eq!(img_rgba.width, w);
        assert_eq!(img_rgba.height, h);
        assert_eq!(
            img_rgba.components.len(),
            4,
            "indexed PNG with tRNS must expand to RGBA"
        );
        assert!(img_rgba.has_alpha());
        for (i, &idx) in indices.iter().enumerate() {
            let expected_a = trns.get(idx as usize).copied().unwrap_or(255) as i64;
            assert_eq!(
                img_rgba.components[0].samples[i],
                palette[idx as usize][0] as i64
            );
            assert_eq!(
                img_rgba.components[1].samples[i],
                palette[idx as usize][1] as i64
            );
            assert_eq!(
                img_rgba.components[2].samples[i],
                palette[idx as usize][2] as i64
            );
            assert_eq!(
                img_rgba.components[3].samples[i], expected_a,
                "alpha mismatch bd={bd} px={i}"
            );
        }

        // Without tRNS -> 3 components RGB
        let png_rgb = build_indexed_png(w, h, bd, &palette[..max_idx], None, &indices, filter);
        let img_rgb = read_image_bytes(&png_rgb, 1).unwrap();
        assert_eq!(
            img_rgb.components.len(),
            3,
            "indexed PNG without tRNS must expand to RGB"
        );
        assert!(!img_rgb.has_alpha());
    }

    // End-to-end CLI encode -> probe -> decode -> verify bit-exact on real indexed PNG with tRNS!
    let dir = ScratchDir::new("indexed-png-e2e");
    let indices: Vec<u8> = (0..32 * 24).map(|i| ((i * 7 + i / 32) % 4) as u8).collect();
    let png_bytes = build_indexed_png(32, 24, 4, &palette, Some(trns), &indices, 1);
    let src_png = dir.file("indexed_alpha.png");
    let out_jp2 = dir.file("indexed_alpha.jp2");
    let dec_pam = dir.file("indexed_alpha_dec.pam");
    fs::write(&src_png, &png_bytes).unwrap();

    let enc = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "encode_image",
                "source": src_png,
                "output": out_jp2,
                "mode": "lossless",
                "container": "jp2"
            })
            .to_string(),
        ],
    );
    assert_eq!(enc["components"], 4);
    assert_eq!(enc["has_alpha"], true);
    assert_eq!(enc["metadata_clean"], true);

    let ver = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "verify",
                "source": out_jp2,
                "reference": src_png
            })
            .to_string(),
        ],
    );
    assert_eq!(ver["fidelity"]["bit_exact"], true);
    assert_eq!(ver["probe"]["has_alpha"], true);
    assert_eq!(ver["metadata"]["clean"], true);

    let _ = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "decode_image",
                "source": out_jp2,
                "output": dec_pam
            })
            .to_string(),
        ],
    );
    let decoded = read_image_file(&dec_pam, 1).unwrap();
    let original = read_image_file(&src_png, 1).unwrap();
    let cmp = compare_images(&original, &decoded).unwrap();
    assert_eq!(cmp["bit_exact"], true);
}

#[test]
fn extended_bit_depths_beyond_16_to_38_bits_encode_decode_and_cli() {
    // 1. Lossless 5/3 bit-exact round-trip well beyond 16-bit (20, 24, 30, 32 unsigned & signed, 34-bit).
    for (bd, signed, comps, nl) in [
        (1u8, false, 1usize, 2u8),
        (20u8, false, 3usize, 3u8),
        (24u8, false, 4usize, 3u8),
        (30u8, false, 3usize, 2u8),
        (32u8, false, 1usize, 2u8),
        (32u8, true, 3usize, 2u8),
        (34u8, false, 1usize, 1u8),
    ] {
        let mut img = make_gradient_image(32, 24, bd, comps, 3);
        if signed {
            let half = 1i64 << (bd - 1);
            for comp in &mut img.components {
                comp.signed = true;
                for s in &mut comp.samples {
                    *s -= half;
                }
            }
        }
        let params = CodestreamEncodeParams {
            lossless: true,
            decomposition_levels: nl,
            codeblock_width: 32,
            codeblock_height: 32,
            workers: 2,
            ..Default::default()
        };
        let (jp2, _) = encode_jp2_with_stats(&img, &params).unwrap();
        let (dec, _) = decode_jp2_or_j2k_with_stats(&jp2, 2).unwrap();
        assert_eq!(dec.max_bit_depth(), bd);
        for (c, (orig, got)) in img.components.iter().zip(dec.components.iter()).enumerate() {
            assert_eq!(got.bit_depth, bd);
            assert_eq!(got.signed, signed);
            assert_eq!(
                got.samples, orig.samples,
                "lossless >16-bit mismatch at {bd}-bit signed={signed} comp={c}"
            );
        }
    }

    // 2. Lossy 9/7 across full ITU-T T.800 38-bit unsigned AND signed range!
    for signed in [false, true] {
        let mut img38 = make_gradient_image(48, 32, 38, 3, 9);
        if signed {
            let half = 1i64 << 37;
            for comp in &mut img38.components {
                comp.signed = true;
                for s in &mut comp.samples {
                    *s -= half;
                }
            }
        }
        let params = CodestreamEncodeParams {
            lossless: false,
            decomposition_levels: 3,
            quantization_step: 0.25,
            workers: 2,
            ..Default::default()
        };
        let (jp2, _) = encode_jp2_with_stats(&img38, &params).unwrap();
        let (dec, _) = decode_jp2_or_j2k_with_stats(&jp2, 2).unwrap();
        assert_eq!(dec.max_bit_depth(), 38);
        assert_eq!(dec.components[0].signed, signed);
        let cmp = compare_images(&img38, &dec).unwrap();
        let psnr = cmp["psnr_db"].as_f64().unwrap_or(99.0);
        assert!(
            psnr > 40.0,
            "expected >40 dB PSNR at 38-bit signed={signed}, got {psnr:.2} dB"
        );
    }

    // 3. CLI status, encode_image (24-bit lossless & 38-bit lossy), probe, and decode_image.
    let dir = ScratchDir::new("extended-bit-depth-cli");
    let status = cli_json(
        &dir,
        &["--jpeg2000", &json!({"action": "status"}).to_string()],
    );
    assert_eq!(status["supported_bit_depths"], "1..=38");

    let src_pam = dir.file("src16.pam");
    write_image_file(&src_pam, &make_gradient_image(32, 24, 16, 3, 4)).unwrap();

    let out_24 = dir.file("out24.jp2");
    let enc_24 = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "encode_image",
                "source": src_pam,
                "output": out_24,
                "mode": "lossless",
                "bit_depth": 24,
                "decomposition_levels": 3
            })
            .to_string(),
        ],
    );
    assert_eq!(enc_24["bit_depth"], 24);
    assert_eq!(enc_24["metadata_clean"], true);
    let probe_24 = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({"action": "probe", "source": out_24}).to_string(),
        ],
    );
    assert_eq!(probe_24["components"][0]["bit_depth"], 24);

    let out_38 = dir.file("out38.jp2");
    let enc_38 = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "encode_image",
                "source": src_pam,
                "output": out_38,
                "mode": "lossy",
                "bit_depth": 38,
                "decomposition_levels": 3
            })
            .to_string(),
        ],
    );
    assert_eq!(enc_38["bit_depth"], 38);
    assert_eq!(enc_38["metadata_clean"], true);

    // Decoding a 38-bit JP2 to a 16-bit raster PAM succeeds cleanly without shift overflow.
    let dec_38_pam = dir.file("dec38.pam");
    let dec_38 = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "decode_image",
                "source": out_38,
                "output": dec_38_pam
            })
            .to_string(),
        ],
    );
    assert_eq!(dec_38["bit_depth"], 38);
    assert!(dec_38_pam.exists());
}

fn patch_j2k_siz_geometry(
    cs: &[u8],
    xsiz: u32,
    ysiz: u32,
    xosiz: u32,
    yosiz: u32,
    xtsiz: u32,
    ytsiz: u32,
    xtosiz: u32,
    ytosiz: u32,
) -> Vec<u8> {
    let mut out = cs.to_vec();
    // SOC (2 bytes) + SIZ marker (2 bytes) + Lsiz (2 bytes) + Rsiz (2 bytes) = offset 8.
    assert_eq!(&out[0..4], &[0xFF, 0x4F, 0xFF, 0x51]);
    out[8..12].copy_from_slice(&xsiz.to_be_bytes());
    out[12..16].copy_from_slice(&ysiz.to_be_bytes());
    out[16..20].copy_from_slice(&xosiz.to_be_bytes());
    out[20..24].copy_from_slice(&yosiz.to_be_bytes());
    out[24..28].copy_from_slice(&xtsiz.to_be_bytes());
    out[28..32].copy_from_slice(&ytsiz.to_be_bytes());
    out[32..36].copy_from_slice(&xtosiz.to_be_bytes());
    out[36..40].copy_from_slice(&ytosiz.to_be_bytes());
    out
}

#[test]
fn regression_invalid_siz_tile_origins_rejected_without_panic() {
    let img = make_gradient_image(32, 32, 8, 3, 1);
    let base_cs = encode_codestream_with_stats(&img, &CodestreamEncodeParams::default())
        .unwrap()
        .0;

    // 1. XTOsiz > XOsiz (within Xsiz): leaves reference grid pixels uncovered.
    let bad_xto_gt_xo = patch_j2k_siz_geometry(&base_cs, 32, 32, 0, 0, 32, 32, 8, 0);
    assert!(
        disc_library::jpeg2000::probe_codestream(&bad_xto_gt_xo).is_err(),
        "SIZ with XTOsiz > XOsiz must be rejected by probe_codestream"
    );
    assert!(
        disc_library::jpeg2000::decode_codestream(&bad_xto_gt_xo, 1).is_err(),
        "SIZ with XTOsiz > XOsiz must be rejected by decode_codestream"
    );

    // 2. XTOsiz > Xsiz: previously panicked on xsiz - xtosiz underflow.
    let bad_xto_gt_xsiz = patch_j2k_siz_geometry(&base_cs, 32, 32, 0, 0, 32, 32, 64, 0);
    assert!(
        disc_library::jpeg2000::probe_codestream(&bad_xto_gt_xsiz).is_err(),
        "SIZ with XTOsiz > Xsiz must return Err instead of panicking"
    );
    assert!(
        disc_library::jpeg2000::decode_codestream(&bad_xto_gt_xsiz, 1).is_err(),
        "SIZ with XTOsiz > Xsiz must return Err instead of panicking"
    );

    // 3. YTOsiz > YOsiz and YTOsiz > Ysiz.
    let bad_yto = patch_j2k_siz_geometry(&base_cs, 32, 32, 0, 0, 32, 32, 0, 48);
    assert!(disc_library::jpeg2000::probe_codestream(&bad_yto).is_err());
    assert!(disc_library::jpeg2000::decode_codestream(&bad_yto, 1).is_err());

    // 4. XTOsiz + XTsiz <= XOsiz: previously panicked on tx1 - tx0 underflow in tile 0.
    let bad_xto_plus_xtsiz = patch_j2k_siz_geometry(&base_cs, 128, 32, 64, 0, 32, 32, 0, 0);
    assert!(
        disc_library::jpeg2000::probe_codestream(&bad_xto_plus_xtsiz).is_err(),
        "SIZ with XTOsiz + XTsiz <= XOsiz must be rejected"
    );
    assert!(
        disc_library::jpeg2000::decode_codestream(&bad_xto_plus_xtsiz, 1).is_err(),
        "SIZ with XTOsiz + XTsiz <= XOsiz must return Err instead of panicking"
    );

    // 5. YTOsiz + YTsiz <= YOsiz.
    let bad_yto_plus_ytsiz = patch_j2k_siz_geometry(&base_cs, 32, 128, 0, 64, 32, 32, 0, 0);
    assert!(disc_library::jpeg2000::probe_codestream(&bad_yto_plus_ytsiz).is_err());
    assert!(disc_library::jpeg2000::decode_codestream(&bad_yto_plus_ytsiz, 1).is_err());

    // 6. CLI probe and decode_image reject invalid SIZ tile origin cleanly (scoped error).
    let dir = ScratchDir::new("siz-tile-origin-cli");
    let bad_j2k = dir.file("bad_origin.j2k");
    let out_pam = dir.file("out.pam");
    fs::write(&bad_j2k, &bad_xto_plus_xtsiz).unwrap();
    let probe_fail = cli_cmd(&dir)
        .args([
            "--jpeg2000",
            &json!({"action": "probe", "source": bad_j2k}).to_string(),
        ])
        .output()
        .expect("run probe on invalid SIZ");
    assert!(
        !probe_fail.status.success(),
        "CLI probe must reject invalid SIZ tile origin"
    );
    let dec_fail = cli_cmd(&dir)
        .args([
            "--jpeg2000",
            &json!({"action": "decode_image", "source": bad_j2k, "output": out_pam}).to_string(),
        ])
        .output()
        .expect("run decode_image on invalid SIZ");
    assert!(
        !dec_fail.status.success(),
        "CLI decode_image must reject invalid SIZ tile origin"
    );
}

#[test]
fn regression_decode_allocations_honour_runtime_memory_policy() {
    // Encode a real 512x512 RGBA lossless JP2 (~8 MiB decoded i64 planes).
    let img = make_gradient_image(512, 512, 8, 4, 2);
    let jp2 = encode_jp2(
        &img,
        &CodestreamEncodeParams {
            lossless: true,
            decomposition_levels: 2,
            workers: 2,
            ..Default::default()
        },
    )
    .unwrap();

    let dir = ScratchDir::new("decode-mem-policy");
    let jp2_path = dir.file("big_512.jp2");
    fs::write(&jp2_path, &jp2).unwrap();
    let out_pam = dir.file("decoded.pam");

    // Set a tight Standard ceiling (1 MiB) via CLI settings; decoding 8 MiB must fail cleanly.
    cli_json(&dir, &["--settings-set", "memory_budget.mode=standard"]);
    cli_json(
        &dir,
        &["--settings-set", "memory_budget.ceiling_bytes=1048576"],
    );

    let fail_out = cli_cmd(&dir)
        .args([
            "--jpeg2000",
            &json!({
                "action": "decode_image",
                "source": jp2_path,
                "output": out_pam
            })
            .to_string(),
        ])
        .output()
        .expect("run constrained decode_image");
    assert!(
        !fail_out.status.success(),
        "decode_image exceeding 1 MiB Standard memory ceiling must fail cleanly, got stdout: {}",
        String::from_utf8_lossy(&fail_out.stdout)
    );

    // With yolo: true, software memory budget caps are lifted and the exact same decode succeeds!
    let ok_yolo = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "decode_image",
                "source": jp2_path,
                "output": out_pam,
                "yolo": true
            })
            .to_string(),
        ],
    );
    assert_eq!(ok_yolo["width"], 512);
    assert_eq!(ok_yolo["height"], 512);
    assert!(out_pam.exists());

    // Crafted tiny codestream claiming gigantic 100000x100000x3 image (~240 GB) must be
    // rejected immediately by runtime memory policy before allocating sample buffers!
    let tiny = make_gradient_image(16, 16, 8, 3, 1);
    let tiny_cs = encode_codestream_with_stats(&tiny, &CodestreamEncodeParams::default())
        .unwrap()
        .0;
    let bomb_cs = patch_j2k_siz_geometry(&tiny_cs, 100_000, 100_000, 0, 0, 100_000, 100_000, 0, 0);
    let bomb_err = disc_library::jpeg2000::decode_codestream(&bomb_cs, 1)
        .expect_err("100000x100000x3 codestream must be rejected by runtime memory policy");
    assert!(
        bomb_err.contains("memory") || bomb_err.contains("budget") || bomb_err.contains("allocate"),
        "unexpected error for oversized decode: {bomb_err}"
    );
}

#[test]
fn regression_png_inflation_beyond_declared_size_rejected() {
    fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = Vec::with_capacity(4 + data.len());
        body.extend_from_slice(kind);
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&png_crc32(&body).to_be_bytes());
    }

    // Declare a 2x2 8-bit grayscale PNG (declared scanline bytes = 2 * (1 + 2) = 6 bytes),
    // but embed a stored-zlib IDAT inflating to 16384 bytes!
    let bloated = vec![0u8; 16384];
    let mut z = vec![0x78, 0x01, 1];
    z.extend_from_slice(&(bloated.len() as u16).to_le_bytes());
    z.extend_from_slice(&(!(bloated.len() as u16)).to_le_bytes());
    z.extend_from_slice(&bloated);
    z.extend_from_slice(&png_adler32(&bloated).to_be_bytes());

    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&2u32.to_be_bytes());
    ihdr.extend_from_slice(&2u32.to_be_bytes());
    ihdr.extend_from_slice(&[8, 0, 0, 0, 0]);
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &z);
    push_chunk(&mut png, b"IEND", &[]);

    let err = read_image_bytes(&png, 1)
        .expect_err("PNG whose IDAT inflates beyond declared IHDR scanline size must be rejected");
    assert!(
        err.to_ascii_lowercase().contains("exceed")
            || err.to_ascii_lowercase().contains("declared")
            || err.to_ascii_lowercase().contains("size"),
        "unexpected error for oversized PNG inflate: {err}"
    );

    // Also test a fixed-Huffman LZ77 back-reference bomb (small compressed payload expanding
    // well past the 6-byte declared scanline size of a 2x2 8-bit grayscale PNG).
    // Fixed Huffman bitstream: BFINAL=1 (1), BTYPE=01 (10 LSB-first -> bits 1, 1, 0),
    // literal 0x00 (00110000 = 8 bits MSB-first -> 0x0C), length 258 (sym 285 = 11000101),
    // distance 1 (00000), end-of-block 256 (0000000).
    let mut bit_buf: u64 = 0;
    let mut bit_len: u32 = 0;
    let mut lz_bytes = vec![0x78, 0x01];
    let mut push_lsb = |val: u32, n: u32| {
        bit_buf |= (val as u64) << bit_len;
        bit_len += n;
        while bit_len >= 8 {
            lz_bytes.push((bit_buf & 0xFF) as u8);
            bit_buf >>= 8;
            bit_len -= 8;
        }
    };
    let push_msb = |val: u32, n: u32, push_lsb: &mut dyn FnMut(u32, u32)| {
        for shift in (0..n).rev() {
            push_lsb((val >> shift) & 1, 1);
        }
    };
    push_lsb(1, 1); // BFINAL = 1
    push_lsb(1, 2); // BTYPE = 1 (fixed Huffman)
    push_msb(0b0011_0000, 8, &mut push_lsb); // literal 0x00
    for _ in 0..8 {
        push_msb(0b1100_0101, 8, &mut push_lsb); // sym 285 -> length 258
        push_msb(0b00000, 5, &mut push_lsb); // dist code 0 -> dist 1
    }
    push_msb(0b0000000, 7, &mut push_lsb); // sym 256 -> EOB
    if bit_len > 0 {
        lz_bytes.push((bit_buf & 0xFF) as u8);
    }
    lz_bytes.extend_from_slice(&[0, 0, 0, 1]); // Adler-32 placeholder

    let mut png_lz = b"\x89PNG\r\n\x1a\n".to_vec();
    push_chunk(&mut png_lz, b"IHDR", &ihdr);
    push_chunk(&mut png_lz, b"IDAT", &lz_bytes);
    push_chunk(&mut png_lz, b"IEND", &[]);

    let lz_err = read_image_bytes(&png_lz, 1)
        .expect_err("PNG with LZ77 back-reference inflating beyond declared size must be rejected");
    assert!(
        lz_err.to_ascii_lowercase().contains("exceed")
            || lz_err.to_ascii_lowercase().contains("declared"),
        "unexpected error for LZ77 PNG inflate bomb: {lz_err}"
    );
}

#[test]
fn regression_pam_non_alpha_tuple_types_preserve_non_alpha_channels() {
    // 1. 4-channel CMYK PAM must NOT mark channel 3 as Alpha or force sRGB.
    let mut cmyk = b"P7\nWIDTH 4\nHEIGHT 3\nDEPTH 4\nMAXVAL 255\nTUPLTYPE CMYK\nENDHDR\n".to_vec();
    for i in 0..(4 * 3 * 4) {
        cmyk.push(((i * 19) % 256) as u8);
    }
    let img_cmyk = read_image_bytes(&cmyk, 1).unwrap();
    assert_eq!(img_cmyk.components.len(), 4);
    assert!(
        !img_cmyk.has_alpha(),
        "PAM TUPLTYPE CMYK must not be misclassified as alpha"
    );
    assert_eq!(img_cmyk.color_space, ColorSpace::Unspecified);
    for (idx, c) in img_cmyk.components.iter().enumerate() {
        assert_eq!(c.role, ChannelRole::Color((idx + 1) as u16));
    }

    // 2. 2-channel MULTICHANNEL PAM (e.g. stereo/dual-band sensor) must NOT mark channel 1 as Alpha.
    let mut dual =
        b"P7\nWIDTH 4\nHEIGHT 3\nDEPTH 2\nMAXVAL 65535\nTUPLTYPE MULTICHANNEL\nENDHDR\n".to_vec();
    for i in 0..(4 * 3 * 2) {
        dual.extend_from_slice(&(((i * 513) % 65536) as u16).to_be_bytes());
    }
    let img_dual = read_image_bytes(&dual, 1).unwrap();
    assert_eq!(img_dual.components.len(), 2);
    assert!(
        !img_dual.has_alpha(),
        "PAM TUPLTYPE MULTICHANNEL (depth 2) must not be misclassified as alpha"
    );
    assert_eq!(img_dual.color_space, ColorSpace::Unspecified);

    // 3. Round-trip 4-channel non-alpha PAM -> JP2 -> probe -> decode -> PAM preserves non-alpha!
    let dir = ScratchDir::new("pam-non-alpha-rt");
    let src = dir.file("cmyk.pam");
    let jp2 = dir.file("cmyk.jp2");
    let dec = dir.file("cmyk_dec.pam");
    fs::write(&src, &cmyk).unwrap();

    let enc = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({"action": "encode_image", "source": src, "output": jp2, "mode": "lossless"})
                .to_string(),
        ],
    );
    assert_eq!(enc["has_alpha"], false);

    let probe = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({"action": "probe", "source": jp2}).to_string(),
        ],
    );
    assert_eq!(probe["has_alpha"], false);

    let dec_res = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({"action": "decode_image", "source": jp2, "output": dec}).to_string(),
        ],
    );
    assert_eq!(dec_res["has_alpha"], false);
    let dec_img = read_image_file(&dec, 1).unwrap();
    assert!(!dec_img.has_alpha());
    let cmp = compare_images(&img_cmyk, &dec_img).unwrap();
    assert_eq!(cmp["bit_exact"], true);

    // 4. Omitted TUPLTYPE with DEPTH 4 and DEPTH 2 also must not fabricate Alpha,
    //    while explicit RGB_ALPHA and GRAYSCALE_ALPHA still report has_alpha() == true.
    let mut no_tupl = b"P7\nWIDTH 2\nHEIGHT 2\nDEPTH 4\nMAXVAL 255\nENDHDR\n".to_vec();
    no_tupl.extend_from_slice(&[10u8; 16]);
    let img_no_tupl = read_image_bytes(&no_tupl, 1).unwrap();
    assert!(
        !img_no_tupl.has_alpha(),
        "PAM without TUPLTYPE must not assume alpha"
    );

    let mut real_rgba =
        b"P7\nWIDTH 2\nHEIGHT 2\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n".to_vec();
    real_rgba.extend_from_slice(&[200u8; 16]);
    let img_real_rgba = read_image_bytes(&real_rgba, 1).unwrap();
    assert!(
        img_real_rgba.has_alpha(),
        "PAM TUPLTYPE RGB_ALPHA must report alpha"
    );
    assert_eq!(img_real_rgba.color_space, ColorSpace::Srgb);
}

#[test]
fn regression_inconsistent_mjp2_frame_metadata_rejected() {
    let dir = ScratchDir::new("mjp2-inconsistent");

    // 1. Mixed component counts (frame 0 = 3-comp RGB, frame 1 = 4-comp RGBA)
    let f0_rgb = make_gradient_image(32, 24, 8, 3, 1);
    let f1_rgba = make_gradient_image(32, 24, 8, 4, 2);
    let out_comps = dir.file("mixed_comps.mp4");
    assert!(
        encode_frames_to_mjp2(
            &[f0_rgb.clone(), f1_rgba],
            &out_comps,
            Mjp2Container::Mp4,
            24,
            1,
            &CodestreamEncodeParams::default(),
        )
        .is_err(),
        "MJP2 must reject frames with inconsistent component counts"
    );

    // 2. Mixed bit depths (frame 0 = 8-bit, frame 1 = 12-bit)
    let f1_12bit = make_gradient_image(32, 24, 12, 3, 2);
    let out_bd = dir.file("mixed_bitdepth.mov");
    assert!(
        encode_frames_to_mjp2(
            &[f0_rgb.clone(), f1_12bit],
            &out_bd,
            Mjp2Container::Mov,
            24,
            1,
            &CodestreamEncodeParams::default(),
        )
        .is_err(),
        "MJP2 must reject frames with inconsistent bit depths"
    );

    // 3. Mixed signedness (frame 0 = unsigned, frame 1 = signed)
    let mut f1_signed = make_gradient_image(32, 24, 8, 3, 2);
    for c in &mut f1_signed.components {
        c.signed = true;
        for s in &mut c.samples {
            *s -= 128;
        }
    }
    let out_signed = dir.file("mixed_signed.mj2");
    assert!(
        encode_frames_to_mjp2(
            &[f0_rgb.clone(), f1_signed],
            &out_signed,
            Mjp2Container::Mj2,
            24,
            1,
            &CodestreamEncodeParams::default(),
        )
        .is_err(),
        "MJP2 must reject frames with inconsistent component signedness"
    );

    // 4. Mixed alpha/channel roles (frame 0 = 4-ch RGBA, frame 1 = 4-ch non-alpha CMYK/MULTICHANNEL)
    let f0_rgba = make_gradient_image(32, 24, 8, 4, 1);
    let mut f1_non_alpha = make_gradient_image(32, 24, 8, 4, 2);
    f1_non_alpha.components[3].role = ChannelRole::Color(4);
    f1_non_alpha.color_space = ColorSpace::Unspecified;
    let out_roles = dir.file("mixed_roles.mp4");
    assert!(
        encode_frames_to_mjp2(
            &[f0_rgba, f1_non_alpha],
            &out_roles,
            Mjp2Container::Mp4,
            24,
            1,
            &CodestreamEncodeParams::default(),
        )
        .is_err(),
        "MJP2 must reject frames with inconsistent channel roles / color space"
    );

    // 5. CLI encode_video rejects mixed frame files on disk (RGB frame 0 + RGBA frame 1).
    let mixed_dir = dir.file("cli_mixed_frames");
    fs::create_dir_all(&mixed_dir).unwrap();
    write_image_file(&mixed_dir.join("f_000.pam"), &f0_rgb).unwrap();
    write_image_file(
        &mixed_dir.join("f_001.pam"),
        &make_gradient_image(32, 24, 12, 3, 2),
    )
    .unwrap();
    let cli_bad_out = dir.file("cli_bad.mp4");
    let cli_fail = cli_cmd(&dir)
        .args([
            "--jpeg2000",
            &json!({
                "action": "encode_video",
                "source": mixed_dir,
                "output": cli_bad_out
            })
            .to_string(),
        ])
        .output()
        .expect("run encode_video on mixed frames");
    assert!(
        !cli_fail.status.success(),
        "CLI encode_video must reject mixed bit-depth frame sequence"
    );

    // 6. Mjp2Reader & CLI verify reject a container where frame 1's codestream SIZ header
    //    was tampered to contradict frame 0 / track jp2h metadata!
    let valid_mp4 = dir.file("valid_2f.mp4");
    let f1_rgb = make_gradient_image(32, 24, 8, 3, 2);
    encode_frames_to_mjp2(
        &[f0_rgb.clone(), f1_rgb],
        &valid_mp4,
        Mjp2Container::Mp4,
        24,
        1,
        &CodestreamEncodeParams::default(),
    )
    .unwrap();
    let mut mp4_bytes = fs::read(&valid_mp4).unwrap();
    // Locate the second J2K SOC+SIZ (`FF 4F FF 51`) inside mdat and mutate frame 1's component 0 bit depth from 8 (ssiz=7) to 12 (ssiz=11).
    let soc_positions: Vec<usize> = mp4_bytes
        .windows(4)
        .enumerate()
        .filter_map(|(i, w)| (w == [0xFF, 0x4F, 0xFF, 0x51]).then_some(i))
        .collect();
    assert_eq!(soc_positions.len(), 2, "expected 2 J2K frames in mdat");
    let f1_ssiz_off = soc_positions[1] + 42; // SOC(2)+SIZ(2)+Lsiz(2)+Rsiz(2)+8*u32(32)+Csiz(2) = 42
    assert_eq!(mp4_bytes[f1_ssiz_off], 7, "expected 8-bit unsigned ssiz=7");
    mp4_bytes[f1_ssiz_off] = 11; // mutate frame 1 comp 0 to 12-bit!
    let tampered_mp4 = dir.file("tampered_frame1.mp4");
    fs::write(&tampered_mp4, &mp4_bytes).unwrap();

    let mut tampered_reader = Mjp2Reader::open(&tampered_mp4).unwrap();
    assert!(
        tampered_reader.validate_all_frame_headers().is_err(),
        "Mjp2Reader::validate_all_frame_headers must reject inconsistent frame 1 SIZ metadata"
    );
    assert!(
        tampered_reader.decode_frame(1, 1).is_err(),
        "Mjp2Reader::decode_frame(1) must reject frame contradicting track jp2h/frame 0 metadata"
    );
    let verify_fail = cli_cmd(&dir)
        .args([
            "--jpeg2000",
            &json!({"action": "verify", "source": tampered_mp4}).to_string(),
        ])
        .output()
        .expect("run verify on tampered mjp2");
    assert!(
        !verify_fail.status.success(),
        "CLI verify must reject MJP2 file with inconsistent frame metadata"
    );
}

#[test]
fn regression_retained_decode_table_leases_enforced_across_components_and_subbands() {
    // Encode a real 128x128 8-bit 4-component RGBA lossless JP2 using 4x4 code-blocks
    // and 3 decomposition levels (10 subbands x 4 components = 40 subbands, 4096 code-blocks).
    // Decoded i64 image planes alone are ~512 KiB and any single component's prec_slices
    // (~161 KiB) or single subband's band_cblks (~14 KiB) would fit under a 1 MiB ceiling
    // if leases were dropped early, whereas keeping all retained decode tables' leases alive
    // simultaneously totals ~1.36 MiB and must be rejected under a 1 MiB Standard ceiling.
    let img = make_gradient_image(128, 128, 8, 4, 5);
    let jp2 = encode_jp2(
        &img,
        &CodestreamEncodeParams {
            lossless: true,
            decomposition_levels: 3,
            codeblock_width: 4,
            codeblock_height: 4,
            workers: 2,
            ..Default::default()
        },
    )
    .unwrap();

    let dir = ScratchDir::new("decode-retained-leases");
    let jp2_path = dir.file("dense_cblks_128.jp2");
    fs::write(&jp2_path, &jp2).unwrap();
    let out_pam = dir.file("decoded.pam");

    // 1 MiB Standard ceiling: exceeds upfront 512 KiB + any single component/subband,
    // but is below the true combined peak (~1.36 MiB) when prec_slices and band_cblks
    // leases stay alive across all 4 components and 40 subbands.
    cli_json(&dir, &["--settings-set", "memory_budget.mode=standard"]);
    cli_json(
        &dir,
        &["--settings-set", "memory_budget.ceiling_bytes=1048576"],
    );

    let fail_out = cli_cmd(&dir)
        .args([
            "--jpeg2000",
            &json!({
                "action": "decode_image",
                "source": jp2_path,
                "output": out_pam
            })
            .to_string(),
        ])
        .output()
        .expect("run 1 MiB constrained decode_image");
    assert!(
        !fail_out.status.success(),
        "decode_image whose retained prec_slices + band_cblks exceed 1 MiB ceiling must fail cleanly, got stdout: {}",
        String::from_utf8_lossy(&fail_out.stdout)
    );
    let stderr = String::from_utf8_lossy(&fail_out.stderr);
    assert!(
        stderr.contains("memory budget")
            || stderr.contains("decode_layout")
            || stderr.contains("decode_cblks"),
        "expected memory budget refusal for retained decode tables, got stderr: {stderr}"
    );

    // Raising the Standard ceiling above the combined peak (~2 MiB) succeeds bit-exactly.
    cli_json(
        &dir,
        &["--settings-set", "memory_budget.ceiling_bytes=2097152"],
    );
    let ok_std = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "decode_image",
                "source": jp2_path,
                "output": out_pam
            })
            .to_string(),
        ],
    );
    assert_eq!(ok_std["width"], 128);
    assert_eq!(ok_std["height"], 128);
    let dec_std = read_image_file(&out_pam, 1).unwrap();
    let cmp_std = compare_images(&img, &dec_std).unwrap();
    assert_eq!(cmp_std["bit_exact"], true);

    // Restoring 1 MiB Standard ceiling + passing yolo: true lifts software caps and succeeds bit-exactly.
    cli_json(
        &dir,
        &["--settings-set", "memory_budget.ceiling_bytes=1048576"],
    );
    let out_yolo = dir.file("decoded_yolo.pam");
    let ok_yolo = cli_json(
        &dir,
        &[
            "--jpeg2000",
            &json!({
                "action": "decode_image",
                "source": jp2_path,
                "output": out_yolo,
                "yolo": true
            })
            .to_string(),
        ],
    );
    assert_eq!(ok_yolo["width"], 128);
    assert_eq!(ok_yolo["height"], 128);
    let dec_yolo = read_image_file(&out_yolo, 1).unwrap();
    let cmp_yolo = compare_images(&img, &dec_yolo).unwrap();
    assert_eq!(cmp_yolo["bit_exact"], true);
}
