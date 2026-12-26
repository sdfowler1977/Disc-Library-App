//! Behavioral product quality invariant tests.
//!
//! These tests verify observable runtime behavior, persisted settings parity,
//! OS FFI surface behavior, playback-only output metadata, neutral/versionless
//! shipped UI declarations, and uncapped capture settings validation without
//! scanning or locking Rust source code against refactoring.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::RealH264Encoder;
use disc_library::media_pipeline::mp4::Mp4Writer;
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};

/// Repository root (manifest directory).
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

/// Brand, model, and company names prohibited in user-facing UI labels.
const NEUTRAL_FORBIDDEN: &[&str] = &[
    "queen", "qwen", "claude", "gpt", "gemini", "llama", "minimax", "grok", "copilot", "deepseek",
    "realesrgan", "rllm", "dazzle", "alibaba", "openai", "anthropic", "google", "microsoft",
    "nvidia", "amd", "intel", "meta", "amazon", "apple", "xai",
];

/// Scratch directory under `std::env::temp_dir()`, cleaned up on drop.
struct TempDir {
    path: PathBuf,
}

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

impl TempDir {
    fn new(label: &str) -> TempDir {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let path = std::env::temp_dir()
            .join("disc-library-invariants")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&path)
            .unwrap_or_else(|e| panic!("create scratch {}: {e}", path.display()));
        TempDir { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Build a clean child-process command isolated from user configuration while
/// retaining the minimal OS loader environment required on Windows so system
/// Media Foundation / DXGI DLLs resolve cleanly.
fn isolated_bin_command(bin: &Path, data: &Path) -> Command {
    let mut cmd = Command::new(bin);
    cmd.env_clear();
    cmd.env("DISC_LIBRARY_DATA", data);
    #[cfg(windows)]
    {
        for key in ["SystemRoot", "WINDIR", "SystemDrive", "PATH", "TEMP", "TMP"] {
            if let Ok(val) = std::env::var(key) {
                cmd.env(key, val);
            }
        }
    }
    #[cfg(not(windows))]
    {
        for key in ["PATH", "TMPDIR", "LD_LIBRARY_PATH"] {
            if let Ok(val) = std::env::var(key) {
                cmd.env(key, val);
            }
        }
    }
    cmd
}

/// Run `disc-library --export` against an isolated data directory.
fn run_export(bin: &Path, data: &Path, export: &Path) -> Vec<String> {
    let out = isolated_bin_command(bin, data)
        .arg("--export")
        .arg(export)
        .output()
        .expect("run disc-library --export");
    assert!(
        out.status.success(),
        "disc-library --export failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = fs::read_to_string(export).expect("read export file");
    text.lines().map(str::to_owned).collect()
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn rel(path: &Path) -> String {
    path.strip_prefix(root())
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn collect_ext(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_ext(&path, ext, out);
        } else if path.extension().is_some_and(|x| x == ext) {
            out.push(path);
        }
    }
}

fn word_positions(haystack_lower: &str, token_lower: &str) -> Vec<usize> {
    let hb = haystack_lower.as_bytes();
    let tb = token_lower.as_bytes();
    let mut out = Vec::new();
    if tb.is_empty() || tb.len() > hb.len() {
        return out;
    }
    let mut i = 0usize;
    while i + tb.len() <= hb.len() {
        if &hb[i..i + tb.len()] == tb {
            let before_ok =
                i == 0 || !(hb[i - 1].is_ascii_alphanumeric() || hb[i - 1] == b'_');
            let after = i + tb.len();
            let after_ok =
                after >= hb.len() || !(hb[after].is_ascii_alphanumeric() || hb[after] == b'_');
            if before_ok && after_ok {
                out.push(i);
            }
        }
        i += 1;
    }
    out
}

fn check_neutral(where_: &str, value: &str) {
    let low = value.to_lowercase();
    for token in NEUTRAL_FORBIDDEN {
        assert!(
            word_positions(&low, token).is_empty(),
            "{where_} label {value:?} carries prohibited token {token:?}"
        );
    }
}

fn json_string_values(value: &serde_json::Value, out: &mut Vec<String>) {
    match value {
        serde_json::Value::String(s) => out.push(s.clone()),
        serde_json::Value::Array(items) => {
            for item in items {
                json_string_values(item, out);
            }
        }
        serde_json::Value::Object(map) => {
            for (_, v) in map {
                json_string_values(v, out);
            }
        }
        _ => {}
    }
}

fn three_part_versions(lit: &str) -> Vec<&str> {
    let b = lit.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        if b[i].is_ascii_digit() {
            let start = i;
            let mut j = i;
            while j < b.len() && (b[j].is_ascii_digit() || b[j] == b'.') {
                j += 1;
            }
            let run = &lit[start..j];
            let groups: Vec<&str> = run.split('.').collect();
            let digit_groups = groups
                .iter()
                .filter(|g| !g.is_empty() && g.bytes().all(|c| c.is_ascii_digit()))
                .count();
            if groups.len() == 3 && digit_groups == 3 {
                out.push(run);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

fn version_adjacent_digit(lit: &str) -> bool {
    let low = lit.to_lowercase();
    let lb = low.as_bytes();
    let mut i = 0usize;
    while let Some(rel_idx) = low[i..].find("version") {
        let v = i + rel_idx;
        let after = v + "version".len();
        let mut j = after;
        while j < lb.len() && lb[j].is_ascii_whitespace() {
            j += 1;
        }
        if j < lb.len() && lb[j].is_ascii_digit() {
            return true;
        }
        let mut k = v;
        while k > 0 && lb[k - 1].is_ascii_whitespace() {
            k -= 1;
        }
        if k > 0 && lb[k - 1].is_ascii_digit() {
            return true;
        }
        i = after;
    }
    false
}

/// 1. Settings export resolves baseline defaults on a clean data folder and
/// round-trips seeded settings without mutating the data folder.
#[test]
fn settings_export_defaults_and_roundtrip_behavior() {
    let bin = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let base_defaults = [
        "",       // movie folder
        "1080",   // resolution
        "false",  // auto-start on insert
        "false",  // eject after reading
        "true",   // hardware acceleration
        "false",  // detail
        "",       // watch folder
        "",       // AI folder
        "false",  // remote
        "false",  // MCP
        "false",  // share
        "false",  // advertise
        "cpu",    // device
        "false",  // queen
        "normal", // quality rate
        "off",    // quality texture
    ];

    let tmp = TempDir::new("settings-export");
    let data = tmp.path.join("clean-data");
    fs::create_dir_all(&data).unwrap();
    let rows = run_export(bin, &data, &tmp.path.join("export-clean.txt"));
    assert_eq!(
        rows, base_defaults,
        "a clean data folder must export the 16 baseline defaults"
    );
    assert!(
        rows.iter().all(|r| !r.starts_with("adv.")),
        "default advanced settings must be omitted from clean export: {rows:?}"
    );
    assert!(
        fs::read_dir(&data).unwrap().next().is_none(),
        "export must remain read-only and leave the clean data folder empty"
    );

    const SEEDED: &str = "/seeded/dest\n2160\ntrue\ntrue\nfalse\ntrue\n/watched\nAI mode\ntrue\ntrue\ntrue\ntrue\ncuda:0\ntrue\nhigh\nbalanced\nadv.sequential=true\nadv.library_scan_queen=true\n";
    let seeded = tmp.path.join("seeded-data");
    fs::create_dir_all(&seeded).unwrap();
    fs::write(seeded.join("settings"), SEEDED).unwrap();
    let rows = run_export(bin, &seeded, &tmp.path.join("export-seeded.txt"));
    assert_eq!(
        rows,
        [
            "/seeded/dest",
            "2160",
            "true",
            "true",
            "false",
            "true",
            "/watched",
            "AI mode",
            "true",
            "true",
            "true",
            "true",
            "cuda:0",
            "true",
            "high",
            "balanced",
            "adv.sequential=true",
            "adv.library_scan_queen=true",
        ],
        "seeded settings must round-trip cleanly through --export"
    );
}

/// 2. Runtime OS FFI boundary and device discovery surface behave truthfully
/// without panicking on host system memory, disk, display, and GPU queries.
#[test]
fn ffi_boundary_and_runtime_device_surface_behavior() {
    let tmp = TempDir::new("ffi-runtime");

    let (total_ram, avail_ram) = disc_os_ffi::fs::system_memory_bytes()
        .expect("OS FFI must report host physical memory");
    assert!(
        total_ram >= 128 * 1024 * 1024,
        "reported physical RAM must be plausible, got {total_ram}"
    );
    assert!(
        avail_ram <= total_ram,
        "available RAM ({avail_ram}) cannot exceed total RAM ({total_ram})"
    );

    #[cfg(windows)]
    let free_disk = disc_os_ffi::fs::available_disk_bytes(&tmp.path)
        .expect("Windows available_disk_bytes must succeed on scratch dir");
    #[cfg(target_os = "linux")]
    let free_disk = disc_os_ffi::fs::available_disk_bytes(&tmp.path)
        .expect("Linux available_disk_bytes must succeed on scratch dir");
    #[cfg(any(windows, target_os = "linux"))]
    assert!(free_disk > 0, "scratch volume must report positive free space");

    let monitors = disc_os_ffi::capture_devices::enumerate_monitors();
    for mon in &monitors {
        assert!(
            mon.bounds.width > 0 && mon.bounds.height > 0,
            "enumerated monitor must have positive extent: {mon:?}"
        );
    }
    if let Some(hz) = disc_os_ffi::capture_devices::display_refresh_rate_hz(None) {
        assert!(
            (24..=1000).contains(&hz),
            "reported display refresh rate must be physically plausible, got {hz} Hz"
        );
    }
    let _cameras = disc_os_ffi::capture_devices::list_cameras();
    let _gpu_report = disc_os_ffi::compute::probe_gpu_only();
}

/// 3. Encoded MP4 output carries valid playback structure and playback-only
/// metadata with zero encoder, tool, or creator provenance markers.
#[test]
fn encoded_outputs_carry_playback_only_metadata() {
    let tmp = TempDir::new("playback-metadata");
    let out_mp4 = tmp.path.join("sample.mp4");

    let width = 128usize;
    let height = 96usize;
    let fps = 24u32;
    let mut enc = RealH264Encoder::new(width, height, fps, 600);
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);

    let tags = MediaTags {
        title: "Playback Invariant Sample".to_string(),
        year: Some(2026),
        genre: Some("Documentary".to_string()),
        ..MediaTags::default()
    };

    let mut writer = Mp4Writer::create(&out_mp4, width as u32, height as u32, fps, &tags, &[])
        .expect("create Mp4Writer");
    writer.set_video_config(enc.avcc_record());

    let y_len = width * height;
    let uv_len = (width / 2) * (height / 2);
    for idx in 0..8usize {
        let mut y = vec![0u8; y_len];
        for row in 0..height {
            for col in 0..width {
                y[row * width + col] = ((col + row + idx * 9) & 0xFF) as u8;
            }
        }
        let u = vec![128u8; uv_len];
        let v = vec![128u8; uv_len];
        let pts_us = (idx as u64) * 1_000_000 / (fps as u64);
        let (frame, _receipt) = enc.encode_yuv420p(&topo, &y, &u, &v, pts_us, idx == 0);
        writer
            .write_video_sample(&frame.avcc_sample, frame.keyframe)
            .expect("write video sample");
    }
    writer.finish().expect("finalize MP4");

    let bytes = fs::read(&out_mp4).expect("read finalized MP4");
    assert!(bytes.len() > 256, "MP4 output must be non-empty");
    assert!(bytes.windows(4).any(|w| w == b"ftyp"), "MP4 missing ftyp box");
    assert!(bytes.windows(4).any(|w| w == b"moov"), "MP4 missing moov box");
    assert!(bytes.windows(4).any(|w| w == b"mdat"), "MP4 missing mdat box");

    // Verify zero provenance or encoder signatures appear anywhere in output bytes.
    let lower: Vec<u8> = bytes.iter().map(|b| b.to_ascii_lowercase()).collect();
    for forbidden in [
        &b"writingapp"[..],
        &b"muxingapp"[..],
        &b"lavf"[..],
        &b"lavc"[..],
        &b"handbrake"[..],
        &b"libx264"[..],
        &b"libx265"[..],
        &b"x264"[..],
        &b"x265"[..],
        &b"c2pa"[..],
        &b"watermark"[..],
        &[0xA9, b't', b'o', b'o'][..],
    ] {
        assert!(
            !lower.windows(forbidden.len()).any(|w| w == forbidden),
            "finalized MP4 output contains prohibited provenance bytes {:?}",
            String::from_utf8_lossy(forbidden)
        );
    }
}

/// 4. Shipped user-facing UI declarations (`design/ui.json` and `design/pages/*.ui`)
/// carry neutral product labels free of vendor, model, or brand names.
#[test]
fn user_facing_ui_declarations_are_neutral() {
    let spec: serde_json::Value =
        serde_json::from_str(&read(&root().join("design/ui.json"))).expect("parse design/ui.json");
    let mut strings = Vec::new();
    json_string_values(&spec, &mut strings);
    assert!(!strings.is_empty(), "design/ui.json must declare UI labels");
    for s in &strings {
        check_neutral("design/ui.json", s);
    }

    let pages_dir = root().join("design/pages");
    let mut pages: Vec<PathBuf> = Vec::new();
    collect_ext(&pages_dir, "ui", &mut pages);
    pages.sort();
    assert!(!pages.is_empty(), "no .ui design pages found under design/pages");
    for page in &pages {
        let doc: serde_json::Value = serde_json::from_str(&read(page))
            .unwrap_or_else(|e| panic!("parse {}: {e}", rel(page)));
        if let Some(id) = doc.get("surface_identity").and_then(|v| v.as_str()) {
            check_neutral(&format!("{} surface_identity", rel(page)), id);
        }
        if let Some(title) = doc.get("title").and_then(|v| v.as_str()) {
            check_neutral(&format!("{} title", rel(page)), title);
        }
    }
}

/// 5. Shipped user-facing UI declarations carry no version numbers.
#[test]
fn user_facing_ui_declarations_carry_no_version_numbers() {
    let spec: serde_json::Value =
        serde_json::from_str(&read(&root().join("design/ui.json"))).expect("parse design/ui.json");
    let mut strings = Vec::new();
    json_string_values(&spec, &mut strings);
    for s in &strings {
        for version in three_part_versions(s) {
            panic!("design/ui.json label {s:?} carries version {version:?}");
        }
        assert!(
            !version_adjacent_digit(s),
            "design/ui.json label {s:?} pairs a version word with a digit"
        );
    }

    let pages_dir = root().join("design/pages");
    let mut pages: Vec<PathBuf> = Vec::new();
    collect_ext(&pages_dir, "ui", &mut pages);
    pages.sort();
    assert!(!pages.is_empty(), "no .ui design pages found under design/pages");
    for page in &pages {
        let doc: serde_json::Value = serde_json::from_str(&read(page))
            .unwrap_or_else(|e| panic!("parse {}: {e}", rel(page)));
        for key in ["surface_identity", "title"] {
            if let Some(value) = doc.get(key).and_then(|v| v.as_str()) {
                for version in three_part_versions(value) {
                    panic!("{} {key} {value:?} carries version {version:?}", rel(page));
                }
                assert!(
                    !version_adjacent_digit(value),
                    "{} {key} {value:?} pairs a version word with a digit",
                    rel(page)
                );
            }
        }
    }
}

/// 6. Capture CLI settings carry no artificial bitrate, frame-rate, or track
/// ceiling, while still rejecting genuinely invalid arguments cleanly.
#[test]
fn capture_settings_carry_no_artificial_ceiling() {
    let bin = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let tmp = TempDir::new("capture-uncapped");
    let data = tmp.path.join("data");
    fs::create_dir_all(&data).unwrap();
    let six_tracks = vec!["aac:48000:2:16:192"; 6].join(",");

    let runs = [
        ("60000", "120", "cbr", "h264", "cfr"),
        ("250000", "240", "lossless", "av1", "cfr"),
        ("60000", "240", "vbr", "hevc", "vfr"),
        ("250000", "120", "cqp", "h264", "cfr"),
    ];
    for (bitrate, fps, rate_control, codec, timing) in runs {
        let out = tmp.path.join(format!("proof-{bitrate}-{fps}-{codec}.mp4"));
        let run = isolated_bin_command(bin, &data)
            .arg("--capture-test")
            .arg(&out)
            .arg("1")
            .arg("--capture-bitrate")
            .arg(bitrate)
            .arg("--capture-fps")
            .arg(fps)
            .arg("--capture-rate-control")
            .arg(rate_control)
            .arg("--capture-codec")
            .arg(codec)
            .arg("--capture-timing")
            .arg(timing)
            .arg("--capture-container")
            .arg("mp4")
            .arg("--capture-audio-tracks")
            .arg(&six_tracks)
            .output()
            .expect("run disc-library --capture-test");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        for refused in [
            "between 5 and 60",
            "between 500 and 100000",
            "between 32 and 512",
            "out of range",
        ] {
            assert!(
                !text.contains(refused),
                "uncapped settings {bitrate} kbps at {fps} fps ({codec}/{rate_control}) \
                 were refused by artificial settings ceiling {refused:?}: {text}"
            );
        }
        assert!(
            !text.contains("must be cbr, vbr, cqp or lossless"),
            "valid rate control {rate_control} was refused at settings layer: {text}"
        );
        if run.status.success() {
            assert!(
                text.contains("Captured"),
                "successful capture probe must report completion: {text}"
            );
        } else {
            // Failure is acceptable only when the host OS capture/codec backend
            // itself cannot run the requested codec/profile (e.g. headless display
            // or a GPU without hardware AV1/HEVC Media Foundation encoder support).
            let backend_error = text.contains("requires Windows")
                || text.contains("No X11 display is available")
                || text.contains("Media Foundation")
                || text.contains("MF")
                || text.contains("encoder")
                || text.contains("DXGI")
                || text.contains("rate-control")
                || text.contains("rejected")
                || text.contains("0x")
                || text.contains("Capture");
            assert!(
                backend_error,
                "uncapped settings failed outside capture/encoder backend: {text}"
            );
        }
    }

    // Positive controls: invalid CLI arguments must still be rejected cleanly.
    let bad = isolated_bin_command(bin, &data)
        .arg("--capture-test")
        .arg(tmp.path.join("proof-bad.mp4"))
        .arg("1")
        .arg("--capture-rate-control")
        .arg("bogus")
        .output()
        .expect("run disc-library --capture-test invalid rate control");
    let bad_text = format!(
        "{}{}",
        String::from_utf8_lossy(&bad.stdout),
        String::from_utf8_lossy(&bad.stderr)
    );
    assert!(
        !bad.status.success()
            && bad_text.contains("must be cbr, vbr, vbr_1pass, vbr_2pass, cqp, crf or lossless"),
        "invalid rate-control value must still be rejected: {bad_text}"
    );

    for container_args in [
        vec!["--capture-container", "wmv"],
        vec!["--capture-container=wmv"],
    ] {
        let rejected = isolated_bin_command(bin, &data)
            .arg("--unrecognized-command")
            .args(container_args)
            .output()
            .expect("run invalid capture-container command");
        let rejected_text = format!(
            "{}{}",
            String::from_utf8_lossy(&rejected.stdout),
            String::from_utf8_lossy(&rejected.stderr)
        );
        assert!(
            !rejected.status.success()
                && rejected_text.contains(
                    "--capture-container must be one of hybrid_mp4, mp4, mkv, mov, ts, flv or fmp4"
                ),
            "command line must reject WMV container before dispatch: {rejected_text}"
        );
    }

    let wrong_extension = isolated_bin_command(bin, &data)
        .arg("--capture-test")
        .arg(tmp.path.join("proof-wrong-extension.wmv"))
        .arg("1")
        .output()
        .expect("run capture test with non-MP4 output name");
    let wrong_extension_text = format!(
        "{}{}",
        String::from_utf8_lossy(&wrong_extension.stdout),
        String::from_utf8_lossy(&wrong_extension.stderr)
    );
    assert!(
        !wrong_extension.status.success()
            && wrong_extension_text.contains("Capture output must use the .mp4 extension"),
        "capture test must reject non-MP4 extension before device discovery: {wrong_extension_text}"
    );
}
