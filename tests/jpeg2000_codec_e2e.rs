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
    compare_images, encode_frames_to_mjp2, encode_jp2, read_image_file, verify_output_clean,
    write_image_file, ChannelRole, CodestreamEncodeParams, ColorSpace, Component, J2kImage,
    Mjp2Container, Mjp2Reader, ProgressionOrder,
};
use disc_library::media_pipeline::metadata::verify_clean_metadata;

struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "dl-j2k-e2e-{label}-{}-{nanos}",
            std::process::id()
        ));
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
    let out = cli_cmd(dir).args(args).output().expect("spawn disc-library");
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

fn make_gradient_image(w: usize, h: usize, bit_depth: u8, components: usize, phase: usize) -> J2kImage {
    let max_v = ((1u32 << bit_depth) - 1) as usize;
    let mut comps = Vec::with_capacity(components);
    for c in 0..components {
        let mut samples = vec![0i32; w * h];
        for y in 0..h {
            for x in 0..w {
                let v = match c {
                    0 => ((x * 13 + y * 5 + phase * 17) * max_v) / (w * 13 + h * 5 + 1),
                    1 => ((x * 7 + y * 19 + phase * 23) * max_v) / (w * 7 + h * 19 + 1),
                    2 => (((w - x) * 11 + y * 9 + phase * 11) * max_v) / (w * 11 + h * 9 + 1),
                    _ => ((x * 3 + y * 3 + phase * 7) * max_v) / (w * 3 + h * 3 + 1),
                };
                samples[y * w + x] = (v % (max_v + 1)) as i32;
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
        assert!(ff_psnr > 34.0, "ffmpeg decoded our lossy jp2 PSNR={ff_psnr}");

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
        assert_eq!(clean_chk["clean"], true, "transcoded mp4 not clean: {clean_chk}");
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
    assert_ne!(enc_resp["result"]["isError"], true, "MCP encode_image error: {enc_resp}");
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
}
