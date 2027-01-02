//! Quality-marker release gates for the shipped product.
//!
//! Kept as the repository's minimal quality-gate suite (`[[test]] name = "quality_gates"`):
//! 1. `settings_resolve_to_defaults` — clean data folders export the 16 persisted
//!    base defaults with no `adv.*` rows, and seeded folders round-trip cleanly.
//! 2. `playback_only_metadata` — outputs carry playback-only metadata with zero
//!    provenance markers (`WritingApp`, `MuxingApp`, `SEI`, `watermark`).
//! 3. `neutral_user_facing_labels` — compiled UI surfaces (`src/ui_assets/`) carry
//!    neutral labels with zero prohibited brand, model, or vendor names (R15).
//! 4. `no_version_number_in_ui_or_manifests` — UI modules, compiled UI surfaces,
//!    packaging scripts, and Cargo manifests carry no authored version labels (R22)
//!    and no false `0.4.41` baseline references.
//! 5. `no_branded_filenames_in_product_tree` — active product source filenames carry
//!    neutral domain names without branded tokens (R15).
//! 6. `capture_settings_carry_no_cap` — uncapped capture settings pass validation
//!    while genuinely invalid options are refused, and removed ceilings stay absent.
//! 7. `widget_diagnostics_pass` — the shipped binary's `--widget-diagnostics` passes
//!    across all embedded widget and page declarations.
//! 8. `tracked_markdown_and_repo_hygiene` — enforces an exact root Markdown allowlist
//!    (`README.md` plus optional `AGENTS.md`), clean professional root layout, and
//!    zero tracked bloat/docs/test/agent junk.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

struct Scan {
    literals: Vec<(usize, String)>,
    code: String,
}

fn string_span(chars: &[char], start: usize) -> Option<(usize, usize, usize, usize)> {
    let n = chars.len();
    let mut j = start;
    if j < n && (chars[j] == 'b' || chars[j] == 'c') {
        j += 1;
    }
    let mut raw = false;
    if j < n && chars[j] == 'r' {
        raw = true;
        j += 1;
    }
    let mut hashes = 0usize;
    while j < n && chars[j] == '#' {
        hashes += 1;
        j += 1;
    }
    if j >= n || chars[j] != '"' {
        return None;
    }
    let content_start = j + 1;
    if raw {
        let mut k = content_start;
        while k < n {
            if chars[k] == '"' {
                let mut h = 0usize;
                while h < hashes && chars.get(k + 1 + h) == Some(&'#') {
                    h += 1;
                }
                if h == hashes {
                    return Some((start, k + 1 + hashes, content_start, k));
                }
            }
            k += 1;
        }
        None
    } else {
        let mut k = content_start;
        while k < n {
            if chars[k] == '\\' {
                k += 2;
                continue;
            }
            if chars[k] == '"' {
                return Some((start, k + 1, content_start, k));
            }
            k += 1;
        }
        None
    }
}

fn scan(source: &str) -> Scan {
    let chars: Vec<char> = source.chars().collect();
    let n = chars.len();
    let mut code: Vec<char> = chars.clone();
    let mut literals: Vec<(usize, String)> = Vec::new();
    let mut line = 1usize;
    let mut i = 0usize;

    while i < n {
        let c = chars[i];
        if c == '\n' {
            line += 1;
            i += 1;
            continue;
        }
        if c == '/' && chars.get(i + 1) == Some(&'/') {
            while i < n && chars[i] != '\n' {
                code[i] = ' ';
                i += 1;
            }
            continue;
        }
        if c == '/' && chars.get(i + 1) == Some(&'*') {
            let mut depth = 1usize;
            i += 2;
            while i < n && depth > 0 {
                if chars[i] == '/' && chars.get(i + 1) == Some(&'*') {
                    depth += 1;
                    code[i] = ' ';
                    code[i + 1] = ' ';
                    i += 2;
                } else if chars[i] == '*' && chars.get(i + 1) == Some(&'/') {
                    depth -= 1;
                    code[i] = ' ';
                    code[i + 1] = ' ';
                    i += 2;
                } else {
                    if chars[i] == '\n' {
                        line += 1;
                    }
                    code[i] = ' ';
                    i += 1;
                }
            }
            continue;
        }
        if c == 'b' || c == 'c' || c == 'r' || c == '"' {
            if let Some((span_start, span_end, content_start, content_end)) =
                string_span(&chars, i)
            {
                for k in span_start..span_end {
                    code[k] = ' ';
                }
                let start_line = line;
                line += chars[span_start..span_end]
                    .iter()
                    .filter(|ch| **ch == '\n')
                    .count();
                literals.push((start_line, chars[content_start..content_end].iter().collect()));
                i = span_end;
                continue;
            }
        }
        if c == '\'' {
            if chars.get(i + 1) == Some(&'\\') {
                let mut k = i + 3;
                while k < n && chars[k] != '\'' {
                    if chars[k] == '\\' {
                        k += 1;
                    }
                    k += 1;
                }
                let end = if k < n { k } else { n - 1 };
                for x in i..=end {
                    code[x] = ' ';
                }
                i = end + 1;
                continue;
            }
            if chars.get(i + 2) == Some(&'\'') {
                for x in i..i + 3 {
                    code[x] = ' ';
                }
                i += 3;
                continue;
            }
            i += 1;
            while i < n && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    Scan {
        literals,
        code: code.into_iter().collect(),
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
            let after_ok = after >= hb.len()
                || !(hb[after].is_ascii_alphanumeric() || hb[after] == b'_');
            if before_ok && after_ok {
                out.push(i);
            }
        }
        i += 1;
    }
    out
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

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>, skip: &[&str]) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if skip.contains(&name.as_str()) {
                continue;
            }
            collect_rs(&path, out, skip);
        } else if path.extension().is_some_and(|x| x == "rs") {
            out.push(path);
        }
    }
}

fn product_sources() -> Vec<PathBuf> {
    let r = root();
    let mut out = Vec::new();
    collect_rs(&r.join("src"), &mut out, &["bloat"]);
    out.retain(|p| rel(p) != "src/quality_gates.rs");
    out.sort();
    out
}

const UI_MODULES: &[&str] = &[
    "src/capture.rs",
    "src/detail.rs",
    "src/dialogs.rs",
    "src/library_ui.rs",
    "src/overrides_ui.rs",
    "src/paint.rs",
    "src/ui.rs",
    "src/ui_capture_tab.rs",
    "src/ui_pro_workspace.rs",
    "src/ui_restore_tab.rs",
    "src/ui_settings_tab.rs",
];

struct TempDir {
    path: PathBuf,
}

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let path = std::env::temp_dir().join(format!(
            "disc-quality-{label}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn isolated_cmd(bin: &Path, data: &Path) -> Command {
    let mut cmd = Command::new(bin);
    cmd.env_clear();
    cmd.env("DISC_LIBRARY_DATA", data);
    #[cfg(windows)]
    {
        for var in ["SystemRoot", "WINDIR", "PATH", "TEMP", "TMP"] {
            if let Ok(val) = std::env::var(var) {
                cmd.env(var, val);
            }
        }
    }
    cmd
}

fn run_export(bin: &Path, data: &Path, export: &Path) -> Vec<String> {
    let out = isolated_cmd(bin, data)
        .arg("--export")
        .arg(export)
        .output()
        .expect("run disc-library --export");
    assert!(
        out.status.success(),
        "disc-library --export failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    fs::read_to_string(export)
        .expect("read export file")
        .lines()
        .map(str::to_owned)
        .collect()
}

#[test]
fn settings_resolve_to_defaults() {
    let bin = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let base_defaults = [
        "",
        "1080",
        "false",
        "false",
        "true",
        "false",
        "",
        "",
        "false",
        "false",
        "false",
        "false",
        "cpu",
        "false",
        "normal",
        "off",
    ];

    let tmp = TempDir::new("defaults");
    let data = tmp.path.join("clean-data");
    fs::create_dir_all(&data).unwrap();
    let rows = run_export(bin, &data, &tmp.path.join("export-clean.txt"));
    assert_eq!(rows, base_defaults);
    assert!(rows.iter().all(|r| !r.starts_with("adv.")));
    assert!(fs::read_dir(&data).unwrap().next().is_none());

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
        ]
    );
}

#[test]
fn playback_only_metadata() {
    let pure_markers = ["writingapp", "writing_app", "muxingapp", "muxing_app", "watermark", "sei"];
    for path in product_sources() {
        if rel(&path) == "src/media_pipeline/metadata.rs" {
            continue;
        }
        let s = scan(&read(&path));
        for (line, lit) in &s.literals {
            let low = lit.to_lowercase();
            for marker in &pure_markers {
                assert!(
                    word_positions(&low, marker).is_empty(),
                    "{}:{line} provenance marker {marker:?} in literal {lit:?}",
                    rel(&path)
                );
            }
        }
    }

    let mp4 = scan(&read(&root().join("src/mp4_mux.rs")));
    let provenance_atoms = ["udta", "ilst", "meta", "too", "wrt", "cmt", "day", "tim", "gnre", "covr"];
    for (line, lit) in &mp4.literals {
        let trimmed = lit.trim().to_lowercase();
        for atom in &provenance_atoms {
            assert!(
                trimmed != *atom,
                "src/mp4_mux.rs:{line} provenance atom {atom:?} in the MP4 tagger"
            );
        }
        assert!(
            word_positions(&lit.to_lowercase(), "encoder").is_empty(),
            "src/mp4_mux.rs:{line} encoder provenance in {lit:?}"
        );
    }
}

const NEUTRAL_FORBIDDEN: &[&str] = &[
    "queen", "qwen", "claude", "gpt", "gemini", "llama", "minimax", "grok", "copilot", "deepseek",
    "realesrgan", "rllm", "dazzle", "alibaba", "openai", "anthropic", "google", "microsoft",
    "nvidia", "amd", "intel", "meta", "amazon", "apple", "xai",
];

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

fn check_neutral(where_: &str, value: &str) {
    let low = value.to_lowercase();
    for token in NEUTRAL_FORBIDDEN {
        assert!(
            word_positions(&low, token).is_empty(),
            "{where_} label {value:?} carries {token:?}"
        );
    }
}

#[test]
fn neutral_user_facing_labels() {
    let spec: serde_json::Value =
        serde_json::from_str(&read(&root().join("src/ui_assets/ui.json")))
            .expect("parse src/ui_assets/ui.json");
    let mut strings = Vec::new();
    json_string_values(&spec, &mut strings);
    for s in &strings {
        check_neutral("src/ui_assets/ui.json", s);
    }
    let pages = root().join("src/ui_assets/pages");
    let mut decls = Vec::new();
    let Ok(entries) = fs::read_dir(&pages) else {
        panic!("src/ui_assets/pages missing");
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".dzv3"))
        {
            decls.push(path);
        }
    }
    decls.sort();
    assert!(!decls.is_empty(), "no .dzv3 page declarations found under src/ui_assets/pages");
    for decl in &decls {
        let text = read(decl);
        for l in text.lines() {
            let Some(rest) = l.trim().strip_prefix("\"surface_identity\":") else {
                continue;
            };
            let value = rest.trim().trim_end_matches(',').trim().trim_matches('"');
            check_neutral(&format!("{} surface_identity", rel(decl)), value);
        }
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

#[test]
fn no_version_number_in_ui_or_manifests() {
    for manifest in [
        "Cargo.toml",
        "crates/disc-os-ffi/Cargo.toml",
        "crates/disc-vcam-source/Cargo.toml",
    ] {
        let text = read(&root().join(manifest));
        for (line_no, line) in text.lines().enumerate() {
            let trimmed = line.trim();
            assert!(
                !trimmed.starts_with("version=") && !trimmed.starts_with("version ="),
                "{manifest}:{} carries a prohibited package version line: {trimmed}",
                line_no + 1
            );
        }
    }

    for module in UI_MODULES {
        let source = read(&root().join(module));
        assert!(!source.contains("CARGO_PKG_VERSION"), "{module} references CARGO_PKG_VERSION");
        assert!(!source.contains("DISC_INTERNAL_BUILD"), "{module} references DISC_INTERNAL_BUILD");
    }

    let spec: serde_json::Value =
        serde_json::from_str(&read(&root().join("src/ui_assets/ui.json")))
            .expect("parse src/ui_assets/ui.json");
    let mut strings = Vec::new();
    json_string_values(&spec, &mut strings);
    for s in &strings {
        assert!(three_part_versions(s).is_empty(), "src/ui_assets/ui.json label {s:?} carries a version");
        assert!(!version_adjacent_digit(s), "src/ui_assets/ui.json label {s:?} pairs version with digit");
    }

    // Ensure false 0.4.41 baseline claims never return to packaging or product sources.
    for path in [
        "README.md",
        "packaging/linux/install-linux.sh",
        "packaging/linux/build-release.sh",
        "packaging/qnap/build-qpkg.sh",
        "packaging/qnap/qpkg.cfg",
    ] {
        let text = read(&root().join(path));
        assert!(
            !text.contains("0.4.41"),
            "{path} must not contain false 0.4.41 baseline references"
        );
    }
    for path in product_sources() {
        let text = read(&path);
        assert!(
            !text.contains("0.4.41"),
            "{} must not contain false 0.4.41 baseline references",
            rel(&path)
        );
    }
}

#[test]
fn no_branded_filenames_in_product_tree() {
    let mut offenders = Vec::new();
    for dir_name in ["src", "crates"] {
        let mut files = Vec::new();
        collect_rs(&root().join(dir_name), &mut files, &["target", "bloat", "sources"]);
        for path in files {
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            for bad in ["dazzle", "sota", "frontier", "elite", "ultimate", "carbon", "neon"] {
                if fname.contains(bad) {
                    offenders.push(format!("{} (contains {bad:?})", rel(&path)));
                }
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "Prohibited branded filenames remain in product tree:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn capture_settings_carry_no_cap() {
    let bin = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let tmp = TempDir::new("nocap");
    let data = tmp.path.join("data");
    fs::create_dir_all(&data).unwrap();
    let six_tracks = vec!["aac:48000:2:16:192"; 6].join(",");

    let runs = [
        ("60000", "120", "cbr", "h264", "cfr"),
        ("250000", "240", "lossless", "av1", "cfr"),
        ("60000", "240", "vbr", "hevc", "vfr"),
        ("250000", "120", "vbr_2pass", "h264", "cfr"),
        ("250000", "120", "crf", "h264", "cfr"),
        ("250000", "120", "cqp", "h264", "cfr"),
    ];
    for (bitrate, fps, rate_control, codec, timing) in runs {
        let out = tmp.path.join(format!("proof-{bitrate}-{fps}-{rate_control}.mp4"));
        let run = isolated_cmd(bin, &data)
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
            "must be",
            "out of range",
        ] {
            assert!(
                !text.contains(refused),
                "uncapped settings {bitrate} kbps at {fps} fps ({rate_control}) refused by {refused:?}: {text}"
            );
        }
        if run.status.success() {
            assert!(text.contains("Captured"), "recording must report itself: {text}");
        } else {
            assert!(
                text.contains("requires Windows")
                    || text.contains("No X11 display is available")
                    || text.contains("MFCreateSinkWriterFromURL")
                    || text.contains("IDXGI")
                    || text.contains("DXGI")
                    || text.contains("HRESULT"),
                "uncapped settings failed outside the OS capture backend: {text}"
            );
        }
    }

    let bad = isolated_cmd(bin, &data)
        .arg("--capture-test")
        .arg(tmp.path.join("proof-bad.mp4"))
        .arg("1")
        .arg("--capture-rate-control")
        .arg("bogus")
        .output()
        .unwrap();
    let bad_text = format!(
        "{}{}",
        String::from_utf8_lossy(&bad.stdout),
        String::from_utf8_lossy(&bad.stderr)
    );
    assert!(
        !bad.status.success()
            && bad_text.contains("must be cbr, vbr, vbr_1pass, vbr_2pass, crf, cqp or lossless"),
        "invalid rate control must be refused: {bad_text}"
    );

    let wrong_ext = isolated_cmd(bin, &data)
        .arg("--capture-test")
        .arg(tmp.path.join("proof-wrong.wmv"))
        .arg("1")
        .output()
        .unwrap();
    let wrong_text = format!(
        "{}{}",
        String::from_utf8_lossy(&wrong_ext.stdout),
        String::from_utf8_lossy(&wrong_ext.stderr)
    );
    assert!(
        !wrong_ext.status.success()
            && wrong_text.contains("Capture output must use the .mp4 extension"),
        "non-MP4 extension must be refused: {wrong_text}"
    );

    let owned = [
        "src/capture.rs",
        "src/settings.rs",
        "src/hw_encoder_tuning.rs",
        "src/capture/config.rs",
        "src/capture/basic.rs",
        "src/capture/studio.rs",
        "src/capture/studio/recorder.rs",
        "src/capture/studio/encoder.rs",
        "src/capture/upscale.rs",
        "src/capture/e2e.rs",
        "src/capture/ai.rs",
        "crates/disc-os-ffi/src/capture_win.rs",
    ];
    let ceilings = [
        "5..=60",
        "500..=100_000",
        "500..=100000",
        "32..=512",
        "(1..=10)",
        "clamp(1,240)",
        "240..=4_320",
    ];
    for file in owned {
        let code = scan(&read(&root().join(file))).code;
        let squashed: String = code.chars().filter(|c| !c.is_whitespace()).collect();
        for ceiling in ceilings {
            assert!(
                !squashed.contains(ceiling),
                "{file} carries the removed ceiling {ceiling:?} again"
            );
        }
    }
}

#[test]
fn widget_diagnostics_pass() {
    let bin = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let tmp = TempDir::new("widget-diag");
    let out = isolated_cmd(bin, &tmp.path)
        .arg("--widget-diagnostics")
        .output()
        .expect("run disc-library --widget-diagnostics");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "--widget-diagnostics failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
}

#[test]
fn tracked_markdown_and_repo_hygiene() {
    let out = Command::new("git")
        .current_dir(root())
        .args(["ls-files", "-z"])
        .output()
        .expect("run git ls-files");
    assert!(
        out.status.success(),
        "git ls-files failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let tracked: Vec<String> = out
        .stdout
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect();
    assert!(!tracked.is_empty(), "repository must have tracked files");

    // Exact root Markdown allowlist: README.md (required) plus at most one
    // specifically named AI-agent install/use guide at the repository root.
    // Any other Markdown file (including any Markdown file in a subdirectory
    // or any other root filename) is rejected.
    const ALLOWED_MARKDOWN_PATHS: &[&str] = &["README.md", "AGENTS.md"];
    let md_files: Vec<&String> = tracked
        .iter()
        .filter(|p| {
            let low = p.to_ascii_lowercase();
            low.ends_with(".md") || low.ends_with(".markdown")
        })
        .collect();
    assert!(
        md_files.iter().any(|p| p.as_str() == "README.md"),
        "README.md must be tracked"
    );
    let disallowed_md: Vec<&String> = md_files
        .iter()
        .copied()
        .filter(|p| !ALLOWED_MARKDOWN_PATHS.contains(&p.as_str()))
        .collect();
    assert!(
        disallowed_md.is_empty(),
        "only exact root Markdown paths {:?} are allowed; found disallowed tracked Markdown: {:?}",
        ALLOWED_MARKDOWN_PATHS,
        disallowed_md
    );
    assert!(
        md_files.len() <= ALLOWED_MARKDOWN_PATHS.len(),
        "at most {} tracked Markdown files are allowed ({:?}); found {}: {:?}",
        ALLOWED_MARKDOWN_PATHS.len(),
        ALLOWED_MARKDOWN_PATHS,
        md_files.len(),
        md_files
    );

    // Prohibited tracked directories and bloat paths.
    let forbidden_prefixes = [
        "bloat/",
        ".qwen/",
        "docs/",
        "design/",
        "tests/",
        "examples/",
        "tools/",
        "integrations/",
    ];
    let mut bad_paths = Vec::new();
    let mut top_level = BTreeSet::new();
    for path in &tracked {
        let top = path.split('/').next().unwrap_or("");
        top_level.insert(top.to_owned());
        if forbidden_prefixes.iter().any(|p| path.starts_with(p)) {
            bad_paths.push(path.clone());
        }
        if path.contains("UPSTREAM_") || path.contains("Linux 0.4.") || path.contains("0.4.41") {
            bad_paths.push(path.clone());
        }
        if (path.starts_with("packaging/") || !path.contains('/')) && path.contains(' ') {
            bad_paths.push(format!("{path} (space in filename)"));
        }
    }
    assert!(
        bad_paths.is_empty(),
        "prohibited tracked paths remain:\n{}",
        bad_paths.join("\n")
    );

    // Professional root layout: only essential Rust project entries (plus optional AGENTS.md).
    let allowed_root: BTreeSet<&str> = [
        ".cargo",
        ".gitattributes",
        ".gitignore",
        "AGENTS.md",
        "Cargo.lock",
        "Cargo.toml",
        "LICENSE",
        "README.md",
        "crates",
        "packaging",
        "src",
    ]
    .into_iter()
    .collect();
    let unexpected_root: Vec<String> = top_level
        .into_iter()
        .filter(|entry| !allowed_root.contains(entry.as_str()))
        .collect();
    assert!(
        unexpected_root.is_empty(),
        "unexpected top-level entries at repo root: {:?}",
        unexpected_root
    );
}
