//! End-to-end ownership of the native video filter chain: every container
//! the product reads, every filter effect it runs, the per-filter enable
//! switch, an uncapped chain, strict CLI and RPC validation, the served
//! tool schema, the settings registry description and the operations
//! widget digest.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

struct WorkDir(PathBuf);

impl WorkDir {
    fn new(tag: &str) -> Self {
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "video-filters-e2e-{tag}-{}-{seq}-{stamp}",
                std::process::id()
            ));
        fs::create_dir_all(&path).unwrap();
        // Line 9 of the settings file is the MCP door; --serve refuses to
        // listen until it reads true there.
        let mut settings = [""; 11];
        settings[9] = "true";
        fs::write(path.join("settings"), settings.join("\n")).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn bin(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.0);
        cmd.env("XDG_DATA_HOME", &self.0);
        cmd.env("CUDA_VISIBLE_DEVICES", "");
        cmd
    }

    fn run_cli(&self, args: &[&str]) -> String {
        let out = self.bin().args(args).output().expect("run disc-library");
        assert!(
            out.status.success(),
            "CLI {:?} failed (code {:?}):\nstdout: {}\nstderr: {}",
            args,
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn run_cli_json(&self, args: &[&str]) -> Value {
        let stdout = self.run_cli(args);
        serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("invalid JSON from {args:?}: {e}\nraw: {stdout}"))
    }

    /// The CLI must refuse the request with a non-zero exit and a message
    /// carrying `expected`, and must leave no output file behind.
    fn run_cli_refusal(&self, args: &[&str], expected: &str, output: &Path) -> String {
        let out = self.bin().args(args).output().expect("run disc-library");
        assert!(
            !out.status.success(),
            "CLI {:?} must fail:\nstdout: {}\nstderr: {}",
            args,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            stderr.contains(expected),
            "CLI {:?} refusal must name {expected:?}:\n{stderr}",
            args
        );
        assert!(
            !output.exists(),
            "a refused request must not write {}",
            output.display()
        );
        stderr
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct RpcServer {
    child: Child,
    port: u16,
    token: String,
}

impl RpcServer {
    fn start(work: &WorkDir) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = work
            .bin()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve");
        let mut ready = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut ready)
            .unwrap();
        assert!(ready.contains("/mcp"), "unexpected server banner: {ready}");
        // The bearer key appears once the state is configured; poll for it
        // instead of assuming the banner line is the last word on startup.
        let mut token = String::new();
        for _ in 0..200 {
            match fs::read_to_string(work.path("harness-v2.key")) {
                Ok(text) if !text.trim().is_empty() => {
                    token = text.trim().to_owned();
                    break;
                }
                _ => std::thread::sleep(Duration::from_millis(50)),
            }
        }
        assert!(!token.is_empty(), "the server never wrote a bearer key");
        Self { child, port, token }
    }

    fn post(&self, body: &str) -> Value {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.token,
            body.len(),
            body
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let (_, payload) = response
            .split_once("\r\n\r\n")
            .expect("HTTP body separator");
        serde_json::from_str(payload).expect("valid RPC JSON")
    }

    fn call_tool(&self, name: &str, input: Value) -> Value {
        let reply = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": name, "arguments": { "input": input.to_string() } }
        })
        .to_string());
        let result = &reply["result"];
        assert_eq!(result["isError"], false, "RPC error: {reply}");
        let text = result["content"][0]["text"]
            .as_str()
            .expect("tool content text");
        serde_json::from_str(text).expect("tool JSON result")
    }

    /// Call the tool with direct arguments (no `input` wrapper) and return
    /// the whole result object, errors included.
    fn call_arguments(&self, name: &str, arguments: Value) -> Value {
        let reply = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments }
        })
        .to_string());
        reply["result"].clone()
    }

    fn tools_list(&self) -> Value {
        let reply = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {}
        })
        .to_string());
        reply["result"]["tools"].clone()
    }
}

impl Drop for RpcServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn run_ffmpeg(args: &[&str]) {
    let out = Command::new("ffmpeg")
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-y")
        .args(args)
        .output()
        .expect("ffmpeg must be available in test environment");
    assert!(
        out.status.success(),
        "ffmpeg {:?} failed:\n{}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Mono f64 PCM of one file at 48 kHz, via the ffmpeg oracle.
fn pcm_samples(path: &Path) -> Vec<f64> {
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            &path.to_string_lossy(),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "s16le",
            "-",
        ])
        .output()
        .expect("ffmpeg PCM oracle");
    assert!(
        out.status.success(),
        "ffmpeg decode of {} failed: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
        .chunks_exact(2)
        .map(|chunk| {
            f64::from(i16::from_le_bytes([chunk[0], chunk[1]])) / f64::from(i16::MAX)
        })
        .collect()
}

/// The best normalized cross-correlation between two audio streams over a
/// +/-4096 sample lag window, searched on a stride-8 grid. Codec priming
/// shifts the streams by a few milliseconds; a preserved track correlates
/// at 1.0 at its true lag.
fn best_audio_correlation(source: &Path, output: &Path) -> f64 {
    let a = pcm_samples(source);
    let b = pcm_samples(output);
    assert!(
        !a.is_empty() && !b.is_empty(),
        "both {} and {} must carry audio",
        source.display(),
        output.display()
    );
    let stride = 8usize;
    let sa: Vec<f64> = a.iter().step_by(stride).copied().collect();
    let sb: Vec<f64> = b.iter().step_by(stride).copied().collect();
    let n = sa.len().min(sb.len());
    let lag_min = -(4096i64 / stride as i64);
    let lag_max = 4096i64 / stride as i64;
    let mut best = -2.0f64;
    for lag in lag_min..=lag_max {
        let (mut sum, mut na, mut nb, mut count) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        for i in 0..n {
            let j = i as i64 + lag;
            if j < 0 || j as usize >= sb.len() {
                continue;
            }
            sum += sa[i] * sb[j as usize];
            na += sa[i] * sa[i];
            nb += sb[j as usize] * sb[j as usize];
            count += 1;
        }
        if count < n / 4 || na <= 0.0 || nb <= 0.0 {
            continue;
        }
        best = best.max(sum / (na * nb).sqrt());
    }
    best
}

/// The first frame of a file as raw RGB24 bytes, via the ffmpeg oracle.
fn first_frame(path: &Path) -> Vec<u8> {
    let out = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            &path.to_string_lossy(),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .output()
        .expect("ffmpeg frame oracle");
    assert!(
        out.status.success(),
        "ffmpeg frame decode of {} failed: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn mean_abs_difference(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len(), "frames must carry the same geometry");
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from(x.abs_diff(*y) as u8))
        .sum::<f64>()
        / a.len() as f64
}

/// True when the ISO base media file carries a top-level box of `kind`.
fn has_top_level_box(data: &[u8], kind: &[u8; 4]) -> bool {
    let mut at = 0usize;
    while at + 8 <= data.len() {
        let size = u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]) as usize;
        if &data[at + 4..at + 8] == kind {
            return true;
        }
        if size < 8 {
            return false;
        }
        at += size;
    }
    false
}

fn find_subslice(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    (from..=haystack.len() - needle.len()).find(|&i| &haystack[i..i + needle.len()] == needle)
}

/// Blank every forbidden metadata string the product's digital-trail scan
/// refuses, so a hand-built fixture can pass through crash_safe_recover.
fn patch_forbidden(bytes: &mut [u8]) -> usize {
    const NEEDLES: &[&[u8]] = &[
        b"Lavf", b"Lavc", b"lavf", b"lavc", b"x264", b"X264", b"x265", b"X265",
        b"Media Foundation", b"FFmpeg", b"FFMCSP", b"ffmpeg", b"libav", b"Libav",
        b"LIBAV", b"HandBrake", b"MakeMKV", b"mkvmerge", b"mp4box", b"MP4Box",
        b"GPAC", b"Matroska", b"DISCLIB-STATS-01", b"Disc Library", b"DiscLibrary",
        b"disc-library", b"DISCLIB", b"disclib",
    ];
    let mut patched = 0usize;
    for needle in NEEDLES {
        let mut at = 0usize;
        while let Some(offset) = find_subslice(bytes, needle, at) {
            for slot in &mut bytes[offset..offset + needle.len()] {
                *slot = b' ';
            }
            patched += 1;
            at = offset + 1;
        }
    }
    patched
}

struct Fixtures {
    root: PathBuf,
    pub mp4: PathBuf,
    pub fmp4: PathBuf,
    pub hybrid: PathBuf,
    pub mkv: PathBuf,
    pub mov: PathBuf,
    pub webm: PathBuf,
    pub ts: PathBuf,
    pub m2ts: PathBuf,
    pub flv: PathBuf,
    pub mask: PathBuf,
}

impl Fixtures {
    /// Every container the operation reads, each with real container bytes
    /// and a real H.264 picture plus AAC sound.
    fn build(work: &WorkDir, tag: &str) -> Self {
        let root = work.path(tag);
        fs::create_dir_all(&root).unwrap();
        let base: &[&str] = &[
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=0.8",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.8",
            "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-g", "10",
            "-c:a", "aac", "-b:a", "128k",
        ];
        let fixture = |extra: &[&str], name: &str| {
            let mut args: Vec<String> = base.iter().map(|s| (*s).to_string()).collect();
            args.extend(extra.iter().map(|s| (*s).to_string()));
            args.push(root.join(name).to_string_lossy().into_owned());
            let owned: Vec<&str> = args.iter().map(String::as_str).collect();
            run_ffmpeg(&owned);
        };
        let mp4 = root.join("src.mp4");
        fixture(&[], "src.mp4");
        let fmp4 = root.join("src-fmp4.mp4");
        fixture(
            &["-movflags", "+frag_keyframe+empty_moov+default_base_moof"],
            "src-fmp4.mp4",
        );
        let mkv = root.join("src.mkv");
        fixture(&[], "src.mkv");
        let mov = root.join("src.mov");
        fixture(&[], "src.mov");
        let ts = root.join("src.ts");
        fixture(&["-f", "mpegts"], "src.ts");
        let flv = root.join("src.flv");
        fixture(&["-f", "flv"], "src.flv");
        // M2TS is the same MPEG transport stream the product's transport
        // reader parses; keep the bytes the muxer wrote.
        let m2ts = root.join("src.m2ts");
        fs::copy(&ts, &m2ts).unwrap();
        // WebM: rewrite the Matroska DocType element from "matroska" to
        // "webm", the DocType version to the WebM profile's, and shrink the
        // EBML header size by the four bytes the rewrite removes.
        let mut matroska = fs::read(&mkv).unwrap();
        let doctype = matroska
            .windows(11)
            .position(|window| window == b"\x42\x82\x88matroska")
            .expect("the Matroska fixture carries a DocType element");
        matroska.splice(doctype..doctype + 11, b"\x42\x82\x84webm".iter().copied());
        let header_size = matroska[4];
        assert!(header_size < 0xC0, "the fixture header carries a one-byte size");
        matroska[4] = header_size - 4;
        let version = matroska
            .windows(4)
            .position(|window| window == b"\x42\x87\x81\x04")
            .expect("the Matroska fixture carries DocTypeVersion 4");
        matroska[version + 3] = 2;
        let webm = root.join("src.webm");
        fs::write(&webm, &matroska).unwrap();
        assert!(fs::read(&webm).unwrap().windows(7).any(|w| w == b"\x42\x82\x84webm"));
        // Hybrid MP4: a fragmented recording the crash-safe recovery
        // finalizes into a progressive file with the movie header at the
        // front. The digital-trail scan refuses encoder metadata, so blank
        // it before recovery and assert recovery accepts the result.
        let hybrid = root.join("hybrid.mp4");
        let mut fragmented = fs::read(&fmp4).unwrap();
        assert!(patch_forbidden(&mut fragmented) > 0);
        fs::write(&hybrid, &fragmented).unwrap();
        let report = work.run_cli_json(&[
            "--crash-safe-recover",
            &json!({"path": hybrid.to_string_lossy()}).to_string(),
        ]);
        assert_eq!(report["recovered"], 1, "recovery must report one file: {report}");
        assert_eq!(report["files"][0]["recovered"], true, "{report}");
        assert!(report["files"][0]["fragments"].as_u64().unwrap_or(0) >= 1, "{report}");
        let recovered = fs::read(&hybrid).unwrap();
        assert!(has_top_level_box(&recovered, b"ftyp"));
        assert!(has_top_level_box(&recovered, b"moov"));
        assert!(has_top_level_box(&recovered, b"mdat"));
        // The picture mask for the image_mask effect, at frame size.
        let mask = root.join("mask.ppm");
        let mut ppm = b"P6\n320 240\n255\n".to_vec();
        for _ in 0..240u32 {
            for x in 0..320u32 {
                let level = if x < 160 { 220u8 } else { 40u8 };
                ppm.extend_from_slice(&[level, level, level]);
            }
        }
        fs::write(&mask, ppm).unwrap();
        Self {
            root,
            mp4,
            fmp4,
            hybrid,
            mkv,
            mov,
            webm,
            ts,
            m2ts,
            flv,
            mask,
        }
    }
}

/// A single H.264/AAC MP4 source, for the checks that only need one real
/// file to read before the engine validates a request field.
fn source_fixture(work: &WorkDir, tag: &str) -> PathBuf {
    let root = work.path(tag);
    fs::create_dir_all(&root).unwrap();
    let source = root.join("src.mp4");
    let mut args: Vec<String> = [
        "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=0.8",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.8",
        "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-g", "10",
        "-c:a", "aac", "-b:a", "128k",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    args.push(source.to_string_lossy().into_owned());
    let owned: Vec<&str> = args.iter().map(String::as_str).collect();
    run_ffmpeg(&owned);
    source
}

fn video_filters(work: &WorkDir, source: &Path, output: &Path, effects: Value) -> Value {
    work.run_cli_json(&[
        "--video-filters",
        &json!({"source": source.to_string_lossy(), "output": output.to_string_lossy(), "effects": effects})
            .to_string(),
    ])
}

/// The eight effects with parameters the fixture picture actually exercises.
fn effect_suite(mask: &Path) -> Vec<(&'static str, Value)> {
    vec![
        ("sharpen", json!({"effect": "sharpen", "amount": 0.4})),
        (
            "chroma_key",
            json!({"effect": "chroma_key", "key_color": "#202020", "similarity": 0.4, "smoothness": 0.1, "spill": 0.2}),
        ),
        ("luma_key", json!({"effect": "luma_key", "low": 0.1, "high": 0.9})),
        (
            "color_key",
            json!({"effect": "color_key", "key_color": "#FF00FF", "tolerance": 0.1, "softness": 0.05}),
        ),
        (
            "color_correction",
            json!({"effect": "color_correction", "gamma": 1.05, "contrast": 1.05, "brightness": 0.05, "saturation": 0.95, "hue": 3, "opacity": 0.95}),
        ),
        (
            "crop_pad",
            json!({"effect": "crop_pad", "crop_x": 10, "crop_y": 10, "crop_width": 300, "crop_height": 220, "pad_left": 10, "pad_top": 10, "pad_right": 10, "pad_bottom": 10, "fill_color": "#000000"}),
        ),
        (
            "image_mask",
            json!({"effect": "image_mask", "mask_source": mask.to_string_lossy(), "mask_mode": "mask", "opacity": 0.8, "floor": 0.0, "ceiling": 1.0, "inverted": false, "blend": "multiply"}),
        ),
        (
            "scroll",
            json!({"effect": "scroll", "offset_x": 20, "offset_y": 10, "wrap": true, "fill_color": "#000000"}),
        ),
    ]
}

#[test]
fn every_container_runs_the_chain_and_keeps_its_audio() {
    let work = WorkDir::new("containers");
    let fixtures = Fixtures::build(&work, "fixtures");
    let sources = [
        ("mp4", fixtures.mp4.as_path()),
        ("fmp4", fixtures.fmp4.as_path()),
        ("hybrid", fixtures.hybrid.as_path()),
        ("mkv", fixtures.mkv.as_path()),
        ("mov", fixtures.mov.as_path()),
        ("webm", fixtures.webm.as_path()),
        ("ts", fixtures.ts.as_path()),
        ("m2ts", fixtures.m2ts.as_path()),
        ("flv", fixtures.flv.as_path()),
    ];
    for (label, source) in sources {
        let output = fixtures.root.join(format!("filtered-{label}.mp4"));
        let answer = video_filters(
            &work,
            source,
            &output,
            json!([
                {"effect": "sharpen", "amount": 0.4},
                {"effect": "color_correction", "brightness": 0.05},
            ]),
        );
        assert_eq!(answer["format"], "video", "{label}");
        assert_eq!(answer["frames"], 20, "{label}");
        assert_eq!(answer["width"], 320, "{label}");
        assert_eq!(answer["height"], 240, "{label}");
        assert_eq!(answer["audio_preserved"], true, "{label} must keep its audio");
        assert_eq!(
            answer["output"],
            output.to_string_lossy().as_ref(),
            "{label}"
        );
        let correlation = best_audio_correlation(source, &output);
        assert!(
            correlation > 0.97,
            "{label}: the audio must survive the chain, correlation {correlation}"
        );
        let bytes = fs::read(&output).unwrap();
        assert!(has_top_level_box(&bytes, b"ftyp"), "{label}");
        assert!(has_top_level_box(&bytes, b"moov"), "{label}");
        assert!(has_top_level_box(&bytes, b"mdat"), "{label}");
    }
}

#[test]
fn every_effect_changes_the_picture_and_keeps_the_audio() {
    let work = WorkDir::new("effects");
    let fixtures = Fixtures::build(&work, "fixtures");
    let source_frame = first_frame(&fixtures.mp4);
    for (index, (label, effect)) in effect_suite(&fixtures.mask).into_iter().enumerate() {
        let output = fixtures.root.join(format!("effect-{index}.mp4"));
        let mut request = json!({"source": fixtures.mp4.to_string_lossy(), "output": output.to_string_lossy()});
        request
            .as_object_mut()
            .unwrap()
            .extend(effect.as_object().unwrap().clone());
        let answer = work.run_cli_json(&["--video-filters", &request.to_string()]);
        assert_eq!(answer["format"], "video", "{label}");
        assert_eq!(answer["frames"], 20, "{label}");
        assert_eq!(answer["audio_preserved"], true, "{label} must keep its audio");
        let output_frame = first_frame(&output);
        let difference = mean_abs_difference(&source_frame, &output_frame);
        assert!(
            difference > 0.5,
            "{label} must change the picture, mean absolute difference {difference}"
        );
    }
}

#[test]
fn a_disabled_filter_matches_a_removed_one_byte_for_byte() {
    let work = WorkDir::new("enable-switch");
    let fixtures = Fixtures::build(&work, "fixtures");
    let correction = json!({"effect": "color_correction", "brightness": 0.05});
    let sharpen_on = json!({"effect": "sharpen", "amount": 0.4});
    let sharpen_off = json!({"effect": "sharpen", "amount": 0.4, "enabled": false});
    let sharpen_zero = json!({"effect": "sharpen", "amount": 0.0});

    let run = |tag: &str, effects: Value| {
        let output = fixtures.root.join(format!("{tag}.mp4"));
        let answer = video_filters(&work, &fixtures.mp4, &output, effects);
        assert_eq!(answer["frames"], 20, "{tag}");
        fs::read(&output).unwrap()
    };
    let all_on = run("all-on", json!([sharpen_on.clone(), correction.clone()]));
    let disabled = run("disabled", json!([sharpen_off.clone(), correction.clone()]));
    let removed = run("removed", json!([correction.clone()]));
    let zeroed = run("zeroed", json!([sharpen_zero.clone(), correction.clone()]));
    assert_ne!(all_on, disabled, "an enabled filter must change the output");
    assert_eq!(disabled, removed, "enabled:false must match removing the entry");
    assert_eq!(disabled, zeroed, "enabled:false must match the filter's identity");

    // The single-effect spelling honors the same switch.
    let single = |tag: &str, mut request: Value| {
        request
            .as_object_mut()
            .unwrap()
            .insert("source".into(), fixtures.mp4.to_string_lossy().into());
        request
            .as_object_mut()
            .unwrap()
            .insert("output".into(), fixtures.root.join(format!("{tag}.mp4")).to_string_lossy().into());
        let answer = work.run_cli_json(&["--video-filters", &request.to_string()]);
        assert_eq!(answer["frames"], 20, "{tag}");
        fs::read(fixtures.root.join(format!("{tag}.mp4"))).unwrap()
    };
    let single_on = single("single-on", json!({"effect": "sharpen", "amount": 0.4}));
    let single_off = single(
        "single-off",
        json!({"effect": "sharpen", "amount": 0.4, "enabled": false}),
    );
    let single_zero = single("single-zero", json!({"effect": "sharpen", "amount": 0.0}));
    assert_ne!(single_on, single_off);
    assert_eq!(single_off, single_zero);
}

#[test]
fn a_sixteen_filter_chain_runs_uncapped() {
    let work = WorkDir::new("sixteen");
    let fixtures = Fixtures::build(&work, "fixtures");
    let suite = effect_suite(&fixtures.mask);
    let mut chain: Vec<Value> = Vec::new();
    for round in 0..2 {
        for (index, (name, effect)) in suite.iter().enumerate() {
            let mut entry = effect.as_object().unwrap().clone();
            entry.insert("enabled".into(), json!(round == 0 || index % 4 != 0));
            if round == 1 {
                // A second pass with a different parameter for the same
                // effect, proving repeated effects do not collide. Each
                // effect carries its own parameter set, so vary one field
                // the effect actually reads.
                let (field, value) = match *name {
                    "sharpen" => ("amount", json!(0.2)),
                    "chroma_key" => ("similarity", json!(0.3)),
                    "luma_key" => ("low", json!(0.2)),
                    "color_key" => ("tolerance", json!(0.2)),
                    "color_correction" => ("brightness", json!(-0.1)),
                    "crop_pad" => ("crop_x", json!(20)),
                    "image_mask" => ("opacity", json!(0.6)),
                    "scroll" => ("offset_x", json!(40)),
                    other => panic!("the effect suite lost {other}"),
                };
                entry.insert(field.into(), value);
            }
            chain.push(Value::Object(entry));
        }
    }
    assert_eq!(chain.len(), 16);
    let output = fixtures.root.join("chain16.mp4");
    let answer = video_filters(&work, &fixtures.mp4, &output, Value::Array(chain));
    assert_eq!(answer["format"], "video");
    assert_eq!(answer["frames"], 20);
    assert_eq!(answer["width"], 320);
    assert_eq!(answer["height"], 240);
    assert_eq!(answer["audio_preserved"], true);
    let correlation = best_audio_correlation(&fixtures.mp4, &output);
    assert!(
        correlation > 0.97,
        "the chain must keep the audio, correlation {correlation}"
    );
}

#[test]
fn strict_cli_validation_refuses_unknown_fields_effects_and_ranges() {
    let work = WorkDir::new("cli-validation");
    let source = work.path("missing.mp4").to_string_lossy().into_owned();
    let mut output_index = 0;
    let mut refuse = |request: Value, expected: &str| -> String {
        let output = work.path(&format!("refused-{output_index}.mp4"));
        output_index += 1;
        let args = ["--video-filters", &request.to_string()];
        work.run_cli_refusal(&args, expected, &output)
    };

    // Unknown fields at every level.
    refuse(
        json!({"source": source, "output": "a.mp4", "effect": "sharpen", "bogus": 1}),
        "Unknown video_filters field \"bogus\"",
    );
    refuse(
        json!({"source": source, "output": "a.mp4", "effects": [{"effect": "sharpen", "bogus": 1}]}),
        "Unknown sharpen field \"bogus\"",
    );
    // Unknown effects in both spellings.
    refuse(
        json!({"source": source, "output": "a.mp4", "effect": "wobble"}),
        "Unknown filter effect: wobble",
    );
    refuse(
        json!({"source": source, "output": "a.mp4", "effects": [{"effect": "wobble"}]}),
        "Unknown filter effect: wobble",
    );
    // The effects array itself.
    refuse(
        json!({"source": source, "output": "a.mp4", "effects": "nope"}),
        "effects must be an array",
    );
    refuse(
        json!({"source": source, "output": "a.mp4", "effects": []}),
        "effects must not be empty",
    );
    refuse(
        json!({"source": source, "output": "a.mp4", "effects": [["sharpen"]]}),
        "Each filter effect must be an object",
    );
    // A request the product accepts, for contrast: the same keys validate,
    // and the run only fails once it reaches the source file. The refusal
    // must be the file error, never a field error.
    let output = work.path("accepted.mp4");
    let expected_not_found = fs::File::open(work.path("missing.mp4"))
        .expect_err("missing source must fail to open")
        .to_string();
    work.run_cli_refusal(
        &[
            "--video-filters",
            &json!({"source": source, "output": output.to_string_lossy(), "effect": "sharpen", "amount": 0.4}).to_string(),
        ],
        &expected_not_found,
        &output,
    );
}

#[test]
fn runtime_validation_refuses_bad_switches_and_ranges() {
    let work = WorkDir::new("runtime-validation");
    let source = source_fixture(&work, "single");
    let mut output_index = 0;
    let mut refuse = |request: Value, expected: &str| {
        let output = work.path(&format!("refused-{output_index}.mp4"));
        output_index += 1;
        let mut request = request;
        request
            .as_object_mut()
            .unwrap()
            .insert("source".into(), source.to_string_lossy().into());
        request
            .as_object_mut()
            .unwrap()
            .insert("output".into(), output.to_string_lossy().into());
        let args = ["--video-filters", &request.to_string()];
        work.run_cli_refusal(&args, expected, &output);
    };

    // The enable switch must be a boolean.
    refuse(
        json!({"effects": [{"effect": "sharpen", "enabled": "yes"}]}),
        "enabled must be a boolean",
    );
    refuse(
        json!({"effect": "sharpen", "amount": 0.4, "enabled": "yes"}),
        "enabled must be a boolean",
    );
    // Ranges the settings enforce.
    refuse(
        json!({"effect": "color_correction", "brightness": 5}),
        "the brightness must be within -1 and 1",
    );
    // The mask floor and ceiling meet at the mask application, past the
    // mask file read.
    let mask = work.path("mask.ppm");
    let mut ppm = b"P6\n320 240\n255\n".to_vec();
    for _ in 0..240u32 {
        for x in 0..320u32 {
            let level = if x < 160 { 220u8 } else { 40u8 };
            ppm.extend_from_slice(&[level, level, level]);
        }
    }
    fs::write(&mask, ppm).unwrap();
    refuse(
        json!({"effect": "image_mask", "mask_source": mask.to_string_lossy(), "floor": 0.9, "ceiling": 0.1}),
        "the floor must not sit above the ceiling",
    );
    // Colors the picture path parses.
    refuse(
        json!({"effect": "chroma_key", "key_color": "nope"}),
        "Invalid key_color",
    );
    refuse(
        json!({"effects": [{"effect": "scroll", "fill_color": "nope"}]}),
        "Invalid fill_color",
    );
}

#[test]
fn the_served_schema_is_strict_and_complete() {
    let work = WorkDir::new("schema");
    let server = RpcServer::start(&work);
    let tools = server.tools_list();
    let tool = tools
        .as_array()
        .unwrap_or_else(|| panic!("tools/list must answer with a list: {tools}"))
        .iter()
        .find(|tool| tool["name"] == "video_filters")
        .unwrap_or_else(|| panic!("video_filters must be a served tool: {tools}"))
        .clone();
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], false, "the schema must be closed");
    let properties = schema["properties"].as_object().unwrap();
    // The control fields every call may carry.
    assert_eq!(properties["input"]["type"], json!(["object", "string"]));
    assert_eq!(properties["source"]["type"], json!("string"));
    assert_eq!(properties["output"]["type"], json!("string"));
    assert_eq!(properties["container"]["type"], json!("string"));
    assert_eq!(properties["effects"]["type"], json!("array"));
    assert_eq!(properties["effects"]["minItems"], json!(1));
    assert_eq!(properties["effects"]["items"]["additionalProperties"], json!(false));
    assert_eq!(properties["enabled"]["type"], json!("boolean"));
    assert_eq!(properties["effect"]["type"], json!("string"));
    assert_eq!(properties["bitrate_kbps"]["type"], json!("integer"));
    assert_eq!(properties["bitrate_kbps"]["minimum"], json!(1));
    // Every effect parameter field, with the type the engine reads.
    let expected: &[(&str, &str)] = &[
        ("amount", "number"),
        ("radius", "integer"),
        ("threshold", "number"),
        ("key_color", "string"),
        ("similarity", "number"),
        ("smoothness", "number"),
        ("spill", "number"),
        ("low", "number"),
        ("high", "number"),
        ("tolerance", "number"),
        ("softness", "number"),
        ("gamma", "number"),
        ("contrast", "number"),
        ("brightness", "number"),
        ("saturation", "number"),
        ("hue", "number"),
        ("opacity", "number"),
        ("crop_x", "integer"),
        ("crop_y", "integer"),
        ("crop_width", "integer"),
        ("crop_height", "integer"),
        ("pad_left", "integer"),
        ("pad_top", "integer"),
        ("pad_right", "integer"),
        ("pad_bottom", "integer"),
        ("fill_color", "string"),
        ("mask_source", "string"),
        ("mask_mode", "string"),
        ("floor", "number"),
        ("ceiling", "number"),
        ("inverted", "boolean"),
        ("blend", "string"),
        ("offset_x", "integer"),
        ("offset_y", "integer"),
        ("wrap", "boolean"),
    ];
    for (field, kind) in expected {
        let entry = properties
            .get(*field)
            .unwrap_or_else(|| panic!("the served schema must carry {field}"));
        assert_eq!(entry["type"], json!(kind), "the served type of {field}");
    }
    assert_eq!(
        properties["mask_mode"]["enum"],
        json!(["mask", "blend"])
    );
    assert_eq!(
        properties["blend"]["enum"],
        json!(["normal", "multiply", "screen", "overlay", "darken", "lighten", "add", "difference"])
    );
    let item_props = properties["effects"]["items"]["properties"]
        .as_object()
        .unwrap();
    assert_eq!(item_props["mask_mode"]["enum"], json!(["mask", "blend"]));
    assert_eq!(
        item_props["blend"]["enum"],
        json!(["normal", "multiply", "screen", "overlay", "darken", "lighten", "add", "difference"])
    );
    assert_eq!(
        properties.len(),
        expected.len() + 8,
        "the schema carries exactly the control fields and the effect parameters"
    );
}

#[test]
fn the_served_rpc_refuses_what_the_cli_refuses() {
    let work = WorkDir::new("rpc-validation");
    let source = source_fixture(&work, "single");
    let server = RpcServer::start(&work);
    let missing = work.path("missing.mp4").to_string_lossy().into_owned();
    let refuse = |result: &Value, expected: &str| {
        assert_eq!(result["isError"], true, "the RPC must refuse: {result}");
        let text = result["content"][0]["text"]
            .as_str()
            .expect("the refusal carries text");
        assert!(text.contains(expected), "the refusal must name {expected:?}: {text}");
    };

    // The served schema is the first gate: a key the closed schema does not
    // carry is refused before the engine sees the request.
    let result = server.call_arguments(
        "video_filters",
        json!({"source": missing, "output": "a.mp4", "effect": "sharpen", "bogus": 1}),
    );
    refuse(&result, "Unknown video_filters field 'bogus'");

    // The engine's own strict validation, reached through the input wrapper.
    let result = server.call_arguments(
        "video_filters",
        json!({"input": {"source": missing, "output": "a.mp4", "effect": "wobble"}}),
    );
    refuse(&result, "Unknown filter effect: wobble");
    let result = server.call_arguments(
        "video_filters",
        json!({"input": {"source": missing, "output": "a.mp4", "effects": []}}),
    );
    refuse(&result, "effects must not be empty");
    let result = server.call_arguments(
        "video_filters",
        json!({"input": {"source": missing, "output": "a.mp4", "effects": [{"effect": "sharpen", "bogus": 1}]}}),
    );
    refuse(&result, "Unknown sharpen field \"bogus\"");

    // Ranges the settings enforce, past the source read.
    let result = server.call_arguments(
        "video_filters",
        json!({"input": {"source": source.to_string_lossy(), "output": "a.mp4", "effect": "color_correction", "brightness": 5}}),
    );
    refuse(&result, "the brightness must be within -1 and 1");

    // The input wrapper and direct arguments are mutually exclusive.
    let result = server.call_arguments(
        "video_filters",
        json!({"input": {"effect": "sharpen"}, "source": missing}),
    );
    refuse(&result, "Use either input or direct operation arguments");
}

#[test]
fn the_registry_description_and_widget_digest_agree() {
    let work = WorkDir::new("registry");
    // The registry description the CLI help prints names the whole chain.
    let help = work.run_cli(&["--help"]);
    assert!(
        help.contains(
            "Picture filter chain: an effects array or a single effect (sharpen, chroma_key, luma_key, color_key, color_correction, crop_pad, image_mask, scroll)"
        ),
        "the help must carry the registry description:\n{help}"
    );
    // The operations widget carries the enable switch and self-verifies.
    let widget = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let text = fs::read_to_string(&widget).unwrap();
    let mut document: Value = serde_json::from_str(&text).unwrap();
    let declared = document["content_digest"]
        .as_str()
        .expect("the widget carries a content digest")
        .to_owned();
    document.as_object_mut().unwrap().remove("content_digest");
    let recomputed = format!("sha256:{}", Sha256::digest(serde_json::to_string(&document).unwrap()).iter().map(|byte| format!("{byte:02x}")).collect::<String>());
    assert_eq!(recomputed, declared, "the widget digest must self-verify");
    let control = &document["controls"]["video_filters"];
    let fields = control["fields"].as_array().unwrap();
    assert!(
        fields.iter().any(|field| field == "enabled:bool"),
        "the widget must expose the enable switch: {fields:?}"
    );
    assert!(
        fields.iter().any(|field| field == "bitrate_kbps:uint"),
        "the widget must expose bitrate_kbps: {fields:?}"
    );
    assert!(
        fields
            .iter()
            .any(|field| field.as_str().unwrap_or_default().starts_with("container:choice:")),
        "the widget must expose container selection: {fields:?}"
    );
    assert!(
        fields
            .iter()
            .any(|field| field.as_str().unwrap_or_default().starts_with("effects:list:")),
        "the widget must expose multi-filter chain rows: {fields:?}"
    );
    let effect_choice = fields
        .iter()
        .find(|field| field.as_str().unwrap_or_default().starts_with("effect:choice:"))
        .and_then(|field| field.as_str())
        .expect("the widget carries the effect choice");
    for effect in [
        "sharpen", "chroma_key", "luma_key", "color_key", "color_correction",
        "crop_pad", "image_mask", "scroll",
    ] {
        assert!(
            effect_choice.contains(effect),
            "the widget effect choice must name {effect}: {effect_choice}"
        );
    }
}

#[test]
fn the_served_operation_runs_the_chain_and_matches_the_cli() {
    let work = WorkDir::new("served-run");
    let fixtures = Fixtures::build(&work, "fixtures");
    let effects = json!([
        {"effect": "sharpen", "amount": 0.4},
        {"effect": "color_correction", "brightness": 0.05},
    ]);
    let server = RpcServer::start(&work);

    // Through the input wrapper.
    let wrapped = fixtures.root.join("served-wrapped.mp4");
    let answer = server.call_tool(
        "video_filters",
        json!({"source": fixtures.mp4.to_string_lossy(), "output": wrapped.to_string_lossy(), "effects": effects.clone()}),
    );
    assert_eq!(answer["frames"], 20);
    assert_eq!(answer["audio_preserved"], true);
    assert_eq!(answer["output"], wrapped.to_string_lossy().as_ref());

    // Through direct arguments.
    let direct = fixtures.root.join("served-direct.mp4");
    let result = server.call_arguments(
        "video_filters",
        json!({"source": fixtures.mp4.to_string_lossy(), "output": direct.to_string_lossy(), "effects": effects.clone()}),
    );
    assert_eq!(result["isError"], false, "{result}");
    assert_eq!(result["structuredContent"]["frames"], 20);
    assert_eq!(result["structuredContent"]["audio_preserved"], true);

    // The CLI produces the same bytes for the same request.
    let cli = fixtures.root.join("cli-parity.mp4");
    let cli_answer = video_filters(&work, &fixtures.mp4, &cli, effects);
    assert_eq!(cli_answer["audio_preserved"], true);
    assert_eq!(
        fs::read(&cli).unwrap(),
        fs::read(&wrapped).unwrap(),
        "the served and CLI paths must encode identically"
    );
    assert_eq!(
        fs::read(&direct).unwrap(),
        fs::read(&wrapped).unwrap(),
        "the wrapper and direct argument paths must encode identically"
    );
    let bytes = fs::read(&wrapped).unwrap();
    assert!(has_top_level_box(&bytes, b"ftyp"));
    assert!(has_top_level_box(&bytes, b"moov"));
    assert!(has_top_level_box(&bytes, b"mdat"));
    let correlation = best_audio_correlation(&fixtures.mp4, &wrapped);
    assert!(correlation > 0.97, "the served run must keep the audio: {correlation}");
}

fn ffprobe_json(path: &Path) -> Value {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            &path.to_string_lossy(),
        ])
        .output()
        .expect("ffprobe must be available in test environment");
    assert!(
        out.status.success(),
        "ffprobe failed on {}:\n{}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("valid ffprobe JSON")
}

#[test]
fn every_output_container_writes_genuine_bytes_and_preserves_audio() {
    let work = WorkDir::new("output-containers");
    let source = source_fixture(&work, "src");
    let effects = json!([
        {"effect": "sharpen", "amount": 0.4},
        {"effect": "color_correction", "brightness": 0.05},
    ]);

    let cases: &[(&str, &str, Option<&str>, &str, &str)] = &[
        ("mp4", "out.mp4", None, "h264", "aac"),
        ("hybrid_mp4", "out-hybrid.mp4", Some("hybrid_mp4"), "h264", "aac"),
        ("fmp4", "out-frag.fmp4", Some("fmp4"), "h264", "aac"),
        ("mov", "out.mov", None, "h264", "aac"),
        ("mkv", "out.mkv", None, "h264", "aac"),
        ("webm", "out.webm", None, "vp8", "opus"),
        ("ts", "out.ts", None, "h264", "aac"),
        ("m2ts", "out.m2ts", None, "h264", "aac"),
        ("flv", "out.flv", None, "h264", "aac"),
        ("avi", "out.avi", None, "h264", "pcm_s16le"),
    ];

    for &(expected_key, file_name, explicit_container, expected_vcodec, expected_acodec) in cases {
        let output = work.path(file_name);
        let mut req = json!({
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "effects": effects.clone(),
        });
        if let Some(c) = explicit_container {
            req["container"] = json!(c);
        }
        let answer = work.run_cli_json(&["--video-filters", &req.to_string()]);
        assert_eq!(answer["format"], "video", "{expected_key}");
        assert_eq!(answer["container"], expected_key, "{expected_key}");
        assert_eq!(answer["frames"], 20, "{expected_key}");
        assert_eq!(answer["width"], 320, "{expected_key}");
        assert_eq!(answer["height"], 240, "{expected_key}");
        assert_eq!(answer["audio_preserved"], true, "{expected_key}");
        assert_eq!(answer["audio_tracks"], 1, "{expected_key}");

        let bytes = fs::read(&output).unwrap();
        match expected_key {
            "mp4" | "hybrid_mp4" => {
                assert!(has_top_level_box(&bytes, b"ftyp"), "{expected_key}");
                assert!(has_top_level_box(&bytes, b"moov"), "{expected_key}");
                assert!(has_top_level_box(&bytes, b"mdat"), "{expected_key}");
            }
            "fmp4" => {
                assert!(has_top_level_box(&bytes, b"ftyp"), "{expected_key}");
                assert!(has_top_level_box(&bytes, b"moov"), "{expected_key}");
                assert!(has_top_level_box(&bytes, b"moof"), "{expected_key} must carry real moof boxes");
                assert!(has_top_level_box(&bytes, b"mdat"), "{expected_key}");
            }
            "mov" => {
                assert_eq!(&bytes[4..12], b"ftypqt  ", "MOV must carry QuickTime qt brand");
            }
            "mkv" => {
                assert_eq!(&bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3], "MKV EBML magic");
                assert!(bytes.windows(8).any(|w| w == b"matroska"), "MKV DocType");
            }
            "webm" => {
                assert_eq!(&bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3], "WebM EBML magic");
                assert!(bytes.windows(4).any(|w| w == b"webm"), "WebM DocType");
            }
            "ts" => {
                assert_eq!(bytes.len() % 188, 0, "TS must be 188-byte packets");
                assert_eq!(bytes[0], 0x47, "TS sync byte");
                assert_eq!(bytes[188], 0x47, "TS second sync byte");
            }
            "m2ts" => {
                assert_eq!(bytes.len() % 192, 0, "M2TS must be 192-byte BDAV packets");
                assert_eq!(bytes[4], 0x47, "M2TS sync byte at offset 4");
                assert_eq!(bytes[196], 0x47, "M2TS second sync byte at offset 196");
            }
            "flv" => {
                assert_eq!(&bytes[..4], b"FLV\x01", "FLV magic");
            }
            "avi" => {
                assert_eq!(&bytes[..4], b"RIFF", "AVI RIFF magic");
                assert_eq!(&bytes[8..12], b"AVI ", "AVI form type");
            }
            _ => unreachable!(),
        }

        let probe = ffprobe_json(&output);
        let streams = probe["streams"].as_array().expect("ffprobe streams");
        let vstream = streams
            .iter()
            .find(|s| s["codec_type"] == "video")
            .unwrap_or_else(|| panic!("{expected_key}: missing video stream in {probe}"));
        let astream = streams
            .iter()
            .find(|s| s["codec_type"] == "audio")
            .unwrap_or_else(|| panic!("{expected_key}: missing audio stream in {probe}"));
        assert_eq!(vstream["codec_name"], expected_vcodec, "{expected_key}: {vstream}");
        assert_eq!(astream["codec_name"], expected_acodec, "{expected_key}: {astream}");
        assert_eq!(vstream["width"], 320, "{expected_key}");
        assert_eq!(vstream["height"], 240, "{expected_key}");

        // Verify ffmpeg decodes a full RGB24 frame cleanly.
        let frame = first_frame(&output);
        assert_eq!(frame.len(), 320 * 240 * 3, "{expected_key}");

        // Verify audio survives with high waveform correlation.
        let corr = best_audio_correlation(&source, &output);
        let min_corr = if expected_key == "webm" { 0.85 } else { 0.97 };
        assert!(
            corr > min_corr,
            "{expected_key}: audio must survive container output, correlation {corr}"
        );

        // Round-trip WebM (VP8+Opus) and AVI (avc1+PCM) back into video_filters!
        if matches!(expected_key, "webm" | "avi") {
            let rt_out = work.path(&format!("roundtrip-{expected_key}.mp4"));
            let rt_answer = video_filters(
                &work,
                &output,
                &rt_out,
                json!([{"effect": "sharpen", "amount": 0.2}]),
            );
            assert_eq!(rt_answer["frames"], 20, "roundtrip {expected_key}");
            assert_eq!(rt_answer["audio_preserved"], true, "roundtrip {expected_key}");
        }
    }
}

#[test]
fn anti_spoofing_refuses_mismatched_container_extensions_and_overwrites() {
    let work = WorkDir::new("anti-spoofing");
    let source = source_fixture(&work, "src");

    // Extension vs container mismatch must be refused without writing a file.
    let mismatch = work.path("spoofed.mp4");
    work.run_cli_refusal(
        &[
            "--video-filters",
            &json!({
                "source": source.to_string_lossy(),
                "output": mismatch.to_string_lossy(),
                "container": "mkv",
                "effect": "sharpen",
                "amount": 0.4
            })
            .to_string(),
        ],
        "does not match requested container",
        &mismatch,
    );

    // Unknown container name must be refused.
    let bad_c = work.path("bad-container.mp4");
    work.run_cli_refusal(
        &[
            "--video-filters",
            &json!({
                "source": source.to_string_lossy(),
                "output": bad_c.to_string_lossy(),
                "container": "realmedia",
                "effect": "sharpen"
            })
            .to_string(),
        ],
        "Unsupported output container",
        &bad_c,
    );

    // Unknown output extension must be refused (no MP4 spoofing under .xyz).
    let bad_ext = work.path("out.xyz");
    work.run_cli_refusal(
        &[
            "--video-filters",
            &json!({
                "source": source.to_string_lossy(),
                "output": bad_ext.to_string_lossy(),
                "effect": "sharpen"
            })
            .to_string(),
        ],
        "Unsupported video output extension",
        &bad_ext,
    );

    // Existing file overwrite must be refused.
    let existing = work.path("existing.mp4");
    fs::write(&existing, b"keep-me").unwrap();
    let out = work
        .bin()
        .args([
            "--video-filters",
            &json!({
                "source": source.to_string_lossy(),
                "output": existing.to_string_lossy(),
                "effect": "sharpen"
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success(), "must refuse overwriting an existing output");
    assert_eq!(fs::read(&existing).unwrap(), b"keep-me");
}

#[test]
fn legacy_inputs_and_multi_track_audio_survive_filter_chain() {
    let work = WorkDir::new("legacy-and-multitrack");
    let root = work.path("fixtures");
    fs::create_dir_all(&root).unwrap();

    // 1. Multi-track audio source (English 440 Hz + French 660 Hz)
    let multi_src = root.join("dual-audio.mp4");
    run_ffmpeg(&[
        "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=0.6",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.6",
        "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000:duration=0.6",
        "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0",
        "-metadata:s:a:0", "language=eng",
        "-metadata:s:a:1", "language=fra",
        "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-g", "10",
        "-c:a", "aac", "-b:a", "128k",
        &multi_src.to_string_lossy(),
    ]);

    for ext in ["mp4", "mkv", "mov", "ts", "m2ts", "webm"] {
        let out = root.join(format!("dual-out.{ext}"));
        let ans = video_filters(
            &work,
            &multi_src,
            &out,
            json!([{"effect": "color_correction", "brightness": 0.04}]),
        );
        assert_eq!(ans["audio_tracks"], 2, "must preserve both audio tracks in .{ext}");
        assert_eq!(ans["audio_preserved"], true, ".{ext}");
        let probe = ffprobe_json(&out);
        let audio_count = probe["streams"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|s| s["codec_type"] == "audio")
            .count();
        assert_eq!(audio_count, 2, "ffprobe must confirm 2 audio streams in .{ext}: {probe}");
    }

    // 2. Legacy MPEG-2 Program Stream (.mpg) with AC-3 audio
    let mpg_src = root.join("legacy.mpg");
    run_ffmpeg(&[
        "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=0.6",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.6",
        "-c:v", "mpeg2video", "-b:v", "1500k", "-pix_fmt", "yuv420p",
        "-c:a", "ac3", "-b:a", "192k",
        "-f", "vob",
        &mpg_src.to_string_lossy(),
    ]);
    let mpg_out = root.join("legacy-mpg-filtered.mkv");
    let mpg_ans = video_filters(
        &work,
        &mpg_src,
        &mpg_out,
        json!([{"effect": "sharpen", "amount": 0.5}]),
    );
    assert_eq!(mpg_ans["audio_preserved"], true, "legacy .mpg must keep AC-3 audio");
    assert!(best_audio_correlation(&mpg_src, &mpg_out) > 0.95);

    // 3. Legacy AVI (.avi) with MPEG-2 video + PCM audio
    let avi_src = root.join("legacy.avi");
    run_ffmpeg(&[
        "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=0.6",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.6",
        "-c:v", "mpeg2video", "-vtag", "MPG2", "-b:v", "1500k", "-pix_fmt", "yuv420p",
        "-c:a", "pcm_s16le",
        &avi_src.to_string_lossy(),
    ]);
    let avi_out = root.join("legacy-avi-filtered.mp4");
    let avi_ans = video_filters(
        &work,
        &avi_src,
        &avi_out,
        json!([{"effect": "color_correction", "contrast": 1.1}]),
    );
    assert_eq!(avi_ans["audio_preserved"], true, "legacy .avi must keep PCM audio");
    assert!(best_audio_correlation(&avi_src, &avi_out) > 0.95);
}

#[test]
fn alpha_keying_and_masking_effects_visibly_matte_ppm_output() {
    let work = WorkDir::new("alpha-ppm");
    let src = work.path("scene.ppm");
    // 4x2 PPM: cols 0,3 = pure green screen [0,255,0]; cols 1,2 = bright red subject [200,30,30].
    let mut ppm = b"P6\n4 2\n255\n".to_vec();
    for _ in 0..2 {
        for x in 0..4 {
            if (1..3).contains(&x) {
                ppm.extend_from_slice(&[200, 30, 30]);
            } else {
                ppm.extend_from_slice(&[0, 255, 0]);
            }
        }
    }
    fs::write(&src, &ppm).unwrap();

    let read_ppm_pixels = |p: &Path| -> Vec<u8> {
        let bytes = fs::read(p).unwrap();
        bytes["P6\n4 2\n255\n".len()..].to_vec()
    };

    // chroma_key with spill=0 must composite keyed green pixels to black [0,0,0].
    let ck_out = work.path("chroma.ppm");
    work.run_cli_json(&[
        "--video-filters",
        &json!({
            "source": src.to_string_lossy(),
            "output": ck_out.to_string_lossy(),
            "effect": "chroma_key",
            "key_color": "#00ff00",
            "similarity": 0.4,
            "smoothness": 0.1,
            "spill": 0.0
        })
        .to_string(),
    ]);
    let ck_px = read_ppm_pixels(&ck_out);
    assert_eq!(&ck_px[0..3], &[0, 0, 0], "chroma_key must black out green screen in RGB");
    assert_eq!(&ck_px[3..6], &[200, 30, 30], "chroma_key must preserve subject RGB");

    // color_key must black out matching pixels.
    let col_out = work.path("colorkey.ppm");
    work.run_cli_json(&[
        "--video-filters",
        &json!({
            "source": src.to_string_lossy(),
            "output": col_out.to_string_lossy(),
            "effect": "color_key",
            "key_color": "#00ff00",
            "tolerance": 0.1,
            "softness": 0.05
        })
        .to_string(),
    ]);
    let col_px = read_ppm_pixels(&col_out);
    assert_eq!(&col_px[0..3], &[0, 0, 0], "color_key must black out keyed pixels");
    assert_eq!(&col_px[3..6], &[200, 30, 30], "color_key must preserve unkeyed subject");

    // luma_key must black out darker red pixels while keeping bright green pixels.
    let luma_out = work.path("lumakey.ppm");
    work.run_cli_json(&[
        "--video-filters",
        &json!({
            "source": src.to_string_lossy(),
            "output": luma_out.to_string_lossy(),
            "effect": "luma_key",
            "low": 0.5,
            "high": 0.6
        })
        .to_string(),
    ]);
    let luma_px = read_ppm_pixels(&luma_out);
    assert_eq!(&luma_px[0..3], &[0, 255, 0], "bright green exceeds luma high");
    assert_eq!(&luma_px[3..6], &[0, 0, 0], "darker red below luma low must be keyed to black");

    // image_mask in mask mode must darken black-masked pixels.
    let mask = work.path("mask4x2.ppm");
    let mut mask_ppm = b"P6\n4 2\n255\n".to_vec();
    for _ in 0..2 {
        for x in 0..4 {
            let v = if x < 2 { 0u8 } else { 255u8 };
            mask_ppm.extend_from_slice(&[v, v, v]);
        }
    }
    fs::write(&mask, &mask_ppm).unwrap();
    let mask_out = work.path("masked.ppm");
    work.run_cli_json(&[
        "--video-filters",
        &json!({
            "source": src.to_string_lossy(),
            "output": mask_out.to_string_lossy(),
            "effect": "image_mask",
            "mask_source": mask.to_string_lossy(),
            "mask_mode": "mask",
            "opacity": 1.0
        })
        .to_string(),
    ]);
    let mask_px = read_ppm_pixels(&mask_out);
    assert_eq!(&mask_px[3..6], &[0, 0, 0], "black mask region must become black");
    assert_eq!(&mask_px[6..9], &[200, 30, 30], "white mask region must stay full");

    // color_correction opacity=0.5 must halve pixel RGB over black.
    let op_out = work.path("opacity.ppm");
    work.run_cli_json(&[
        "--video-filters",
        &json!({
            "source": src.to_string_lossy(),
            "output": op_out.to_string_lossy(),
            "effect": "color_correction",
            "opacity": 0.5
        })
        .to_string(),
    ]);
    let op_px = read_ppm_pixels(&op_out);
    assert!((i16::from(op_px[3]) - 100).abs() <= 1, "opacity 0.5 halves red channel: {:?}", &op_px[3..6]);
}

#[test]
fn settings_persistence_validation_and_scoped_failure_isolation() {
    let work = WorkDir::new("settings-and-isolation");
    let source = source_fixture(&work, "src");

    // Invalid persisted defaults are refused on --settings-set.
    for bad in [
        r#"video_filters={"bogus":1}"#,
        r#"video_filters={"effect":"wobble"}"#,
        r#"video_filters={"effect":"color_correction","brightness":5}"#,
        r#"video_filters={"container":"bogus"}"#,
    ] {
        let out = work.bin().args(["--settings-set", bad]).output().unwrap();
        assert!(
            !out.status.success(),
            "--settings-set {bad} must be refused:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Valid defaults persist and apply, while explicit requests override them cleanly.
    work.run_cli(&[
        "--settings-set",
        r#"video_filters={"effects":[{"effect":"color_correction","brightness":0.08}]}"#,
    ]);
    let inherited = work.path("inherited.mp4");
    let inherited_ans = work.run_cli_json(&[
        "--video-filters",
        &json!({"source": source.to_string_lossy(), "output": inherited.to_string_lossy()}).to_string(),
    ]);
    assert_eq!(inherited_ans["frames"], 20);
    let explicit_single = work.path("explicit-single.mp4");
    let explicit_ans = work.run_cli_json(&[
        "--video-filters",
        &json!({
            "source": source.to_string_lossy(),
            "output": explicit_single.to_string_lossy(),
            "effect": "sharpen",
            "amount": 0.4
        })
        .to_string(),
    ]);
    assert_eq!(explicit_ans["frames"], 20);
    let inherited_bytes = fs::read(&inherited).unwrap();
    let explicit_bytes = fs::read(&explicit_single).unwrap();
    assert_ne!(
        inherited_bytes,
        explicit_bytes,
        "explicit single effect must override persisted effects chain"
    );

    // Omitting `"effect"` while supplying sharpen parameters (e.g. `amount`) must also drop
    // the persisted `effects` chain and match explicit sharpen byte-for-byte.
    let implicit_sharpen = work.path("implicit-sharpen.mp4");
    let implicit_ans = work.run_cli_json(&[
        "--video-filters",
        &json!({
            "source": source.to_string_lossy(),
            "output": implicit_sharpen.to_string_lossy(),
            "amount": 0.4
        })
        .to_string(),
    ]);
    assert_eq!(implicit_ans["frames"], 20);
    assert_eq!(
        fs::read(&implicit_sharpen).unwrap(),
        explicit_bytes,
        "explicit sharpen parameter without `effect` must drop persisted `effects` chain"
    );

    // Explicit `enabled: false` without `effect` must also drop persisted `effects` chain.
    let disabled_no_effect = work.path("disabled-no-effect.mp4");
    work.run_cli_json(&[
        "--video-filters",
        &json!({
            "source": source.to_string_lossy(),
            "output": disabled_no_effect.to_string_lossy(),
            "enabled": false
        })
        .to_string(),
    ]);
    let disabled_explicit = work.path("disabled-explicit.mp4");
    work.run_cli_json(&[
        "--video-filters",
        &json!({
            "source": source.to_string_lossy(),
            "output": disabled_explicit.to_string_lossy(),
            "effect": "sharpen",
            "enabled": false
        })
        .to_string(),
    ]);
    assert_eq!(
        fs::read(&disabled_no_effect).unwrap(),
        fs::read(&disabled_explicit).unwrap(),
        "explicit `enabled: false` without `effect` must bypass instead of running persisted `effects`"
    );

    // Scoped-failure isolation and implicit-sharpen override on live --serve RPC:
    // failures must stay local and never impair subsequent valid video_filters or unrelated tools.
    let server = RpcServer::start(&work);
    let rpc_implicit = work.path("rpc-implicit-sharpen.mp4");
    let rpc_implicit_ans = server.call_arguments(
        "video_filters",
        json!({
            "source": source.to_string_lossy(),
            "output": rpc_implicit.to_string_lossy(),
            "amount": 0.4
        }),
    );
    assert_eq!(
        rpc_implicit_ans["isError"], false,
        "MCP implicit sharpen override must succeed: {rpc_implicit_ans}"
    );
    assert_eq!(
        fs::read(&rpc_implicit).unwrap(),
        explicit_bytes,
        "MCP implicit sharpen without `effect` must drop persisted `effects` chain"
    );

    let bad_rpc = server.call_arguments(
        "video_filters",
        json!({"source": work.path("does-not-exist.mp4").to_string_lossy(), "output": work.path("never.mp4").to_string_lossy(), "effect": "sharpen"}),
    );
    assert_eq!(bad_rpc["isError"], true);
    let bad_input_null = server.call_arguments("video_filters", json!({"input": null}));
    assert_eq!(bad_input_null["isError"], true);

    let after_ok = work.path("after-failure.mkv");
    let ok_rpc = server.call_arguments(
        "video_filters",
        json!({
            "source": source.to_string_lossy(),
            "output": after_ok.to_string_lossy(),
            "effects": [{"effect": "sharpen", "amount": 0.4}]
        }),
    );
    assert_eq!(ok_rpc["isError"], false, "valid RPC after scoped failure must succeed: {ok_rpc}");
    assert_eq!(ok_rpc["structuredContent"]["container"], "mkv");
    assert_eq!(ok_rpc["structuredContent"]["audio_preserved"], true);

    // Explicit sharpen parameter without `effect` must also override a persisted non-sharpen single effect.
    work.run_cli(&[
        "--settings-set",
        r#"video_filters={"effect":"color_correction","brightness":0.2}"#,
    ]);
    let over_cc = work.path("implicit-over-cc.mp4");
    work.run_cli_json(&[
        "--video-filters",
        &json!({
            "source": source.to_string_lossy(),
            "output": over_cc.to_string_lossy(),
            "amount": 0.4
        })
        .to_string(),
    ]);
    assert_eq!(
        fs::read(&over_cc).unwrap(),
        explicit_bytes,
        "explicit sharpen param without `effect` must override persisted color_correction"
    );

    let unrelated = server.call_arguments("memory_budget", json!({"action": "status"}));
    assert_eq!(unrelated["isError"], false, "unrelated tool must remain healthy: {unrelated}");
}

#[test]
fn persisted_container_does_not_brick_ppm_or_cross_extension_and_ppm_enforces_path_safety() {
    let work = WorkDir::new("persisted-container-and-ppm-safety");
    let source_mp4 = source_fixture(&work, "src");
    let source_ppm = work.path("still.ppm");
    {
        let mut ppm = b"P6\n4 4\n255\n".to_vec();
        for i in 0..16u8 {
            ppm.extend_from_slice(&[80 + i * 5, 110, 140]);
        }
        fs::write(&source_ppm, ppm).unwrap();
    }

    // Persist container="mkv" default in studio.json.
    work.run_cli(&[
        "--settings-set",
        r#"video_filters={"container":"mkv","effect":"sharpen","amount":0.5}"#,
    ]);

    // 1. CLI PPM invocation without explicit container succeeds (inherits effect, ignores saved container).
    let cli_ppm = work.path("cli-out.ppm");
    let cli_ppm_ans = work.run_cli_json(&[
        "--video-filters",
        &json!({
            "source": source_ppm.to_string_lossy(),
            "output": cli_ppm.to_string_lossy()
        })
        .to_string(),
    ]);
    assert_eq!(cli_ppm_ans["format"], "ppm");
    assert!(cli_ppm.is_file());

    // 2. Explicit container on PPM is STILL refused (anti-spoofing preserved).
    let bad_ppm_container = work.bin().args([
        "--video-filters",
        &json!({
            "source": source_ppm.to_string_lossy(),
            "output": work.path("bad-container.ppm").to_string_lossy(),
            "container": "mkv"
        })
        .to_string(),
    ]).output().unwrap();
    assert!(!bad_ppm_container.status.success());
    let bad_ppm_msg = format!(
        "{}{}",
        String::from_utf8_lossy(&bad_ppm_container.stdout),
        String::from_utf8_lossy(&bad_ppm_container.stderr)
    );
    assert!(
        bad_ppm_msg.contains("container selection only applies to video outputs"),
        "unexpected error: {bad_ppm_msg}"
    );

    // 3. Cross-extension CLI video output (.mp4 when studio.json has container="mkv") succeeds.
    let cross_mp4 = work.path("cross-ext.mp4");
    let cross_mp4_ans = work.run_cli_json(&[
        "--video-filters",
        &json!({
            "source": source_mp4.to_string_lossy(),
            "output": cross_mp4.to_string_lossy()
        })
        .to_string(),
    ]);
    assert_eq!(cross_mp4_ans["container"], "mp4");
    assert!(cross_mp4.is_file());

    // 4. Explicit mismatched container on video is STILL refused (anti-spoofing preserved).
    let bad_vid_mismatch = work.bin().args([
        "--video-filters",
        &json!({
            "source": source_mp4.to_string_lossy(),
            "output": work.path("mismatch.mp4").to_string_lossy(),
            "container": "mkv"
        })
        .to_string(),
    ]).output().unwrap();
    assert!(!bad_vid_mismatch.status.success());

    // 5. Matching ambiguous saved container (`hybrid_mp4` on `.mp4`) IS still inherited.
    work.run_cli(&[
        "--settings-set",
        r#"video_filters={"container":"hybrid_mp4","effect":"sharpen","amount":0.5}"#,
    ]);
    let hybrid_out = work.path("inherited-hybrid.mp4");
    let hybrid_ans = work.run_cli_json(&[
        "--video-filters",
        &json!({
            "source": source_mp4.to_string_lossy(),
            "output": hybrid_out.to_string_lossy()
        })
        .to_string(),
    ]);
    assert_eq!(hybrid_ans["container"], "hybrid_mp4");

    // 6. Live MCP server obeys the exact same rules for PPM & cross-extension video.
    work.run_cli(&[
        "--settings-set",
        r#"video_filters={"container":"mkv","effect":"sharpen","amount":0.5}"#,
    ]);
    let server = RpcServer::start(&work);
    let mcp_ppm = work.path("mcp-out.ppm");
    let mcp_ppm_res = server.call_arguments(
        "video_filters",
        json!({
            "source": source_ppm.to_string_lossy(),
            "output": mcp_ppm.to_string_lossy()
        }),
    );
    assert_eq!(mcp_ppm_res["isError"], false, "MCP PPM with saved container must succeed: {mcp_ppm_res}");
    assert_eq!(fs::read(&mcp_ppm).unwrap(), fs::read(&cli_ppm).unwrap());

    let mcp_mp4 = work.path("mcp-cross.mp4");
    let mcp_mp4_res = server.call_arguments(
        "video_filters",
        json!({
            "source": source_mp4.to_string_lossy(),
            "output": mcp_mp4.to_string_lossy()
        }),
    );
    assert_eq!(mcp_mp4_res["isError"], false, "MCP cross-ext video with saved container must succeed: {mcp_mp4_res}");
    assert_eq!(mcp_mp4_res["structuredContent"]["container"], "mp4");

    // 7. PPM output path safety parity: reject `..` traversal, control characters, and symlinks.
    let sub = work.path("sub");
    fs::create_dir_all(&sub).unwrap();
    let trav_ppm = sub.join("..").join("escaped.ppm");
    let trav_out = work.bin().args([
        "--video-filters",
        &json!({
            "source": source_ppm.to_string_lossy(),
            "output": trav_ppm.to_string_lossy()
        })
        .to_string(),
    ]).output().unwrap();
    assert!(!trav_out.status.success(), "PPM parent directory traversal must be rejected");
    let trav_msg = format!(
        "{}{}",
        String::from_utf8_lossy(&trav_out.stdout),
        String::from_utf8_lossy(&trav_out.stderr)
    );
    assert!(
        trav_msg.contains("parent directory traversal"),
        "expected traversal error, got: {trav_msg}"
    );
    assert!(!work.path("escaped.ppm").exists());

    let ctrl_ppm = work.path("bad\nname.ppm");
    let ctrl_out = work.bin().args([
        "--video-filters",
        &json!({
            "source": source_ppm.to_string_lossy(),
            "output": ctrl_ppm.to_string_lossy()
        })
        .to_string(),
    ]).output().unwrap();
    assert!(!ctrl_out.status.success(), "PPM control character output path must be rejected");

    #[cfg(unix)]
    {
        let target = work.path("real-target.ppm");
        let sym = work.path("sym-out.ppm");
        std::os::unix::fs::symlink(&target, &sym).unwrap();
        let sym_out = work.bin().args([
            "--video-filters",
            &json!({
                "source": source_ppm.to_string_lossy(),
                "output": sym.to_string_lossy()
            })
            .to_string(),
        ]).output().unwrap();
        assert!(!sym_out.status.success(), "PPM symlink output path must be rejected");
        let sym_msg = format!(
            "{}{}",
            String::from_utf8_lossy(&sym_out.stdout),
            String::from_utf8_lossy(&sym_out.stderr)
        );
        assert!(
            sym_msg.contains("symbolic link"),
            "expected symlink error, got: {sym_msg}"
        );
        assert!(!target.exists());
    }
}
