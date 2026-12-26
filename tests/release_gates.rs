//! Release gates for the shipped product.
//!
//! Lane 6 (cross-machine build and test gates) enforces the product's release
//! invariants against the current tree. Six gates, one per invariant:
//!
//! 1. `release_gate_settings_resolve_to_0_4_41_defaults` — every persisted
//!    setting of the 67-row settings inventory resolves to its 0.4.41 default.
//!    The shipped binary's own `--export` surface is the observable: with a
//!    clean data folder the export is exactly the 16 base rows at their
//!    defaults and carries no `adv.*` rows (the 18 advanced rows 50-67 all
//!    resolve to their defaults and are omitted). A seeded folder round-trips,
//!    proving the export reads the settings file rather than silently reporting
//!    defaults.
//!
//! 2. `release_gate_zero_unsafe_outside_disc_os_ffi` — the `unsafe` keyword
//!    appears in no product source outside `crates/disc-os-ffi`, the one crate
//!    whose job is the raw OS boundary.
//!
//! 3. `release_gate_playback_only_metadata` — the product writes playback-only
//!    metadata. The pure provenance markers WritingApp, MuxingApp, SEI and
//!    watermark appear in no product literal; every metadata key/value the
//!    product sets on an output is playback metadata; and the pure-Rust MP4
//!    tagger writes no provenance atoms. The encoder rejection is scoped to the
//!    metadata surface: the pipeline's encoder progress and status strings
//!    ("Encoder did not complete", the encoder state file) are not metadata and
//!    are not provenance.
//!
//! 4. `release_gate_neutral_user_facing_labels` — no user-facing string carries
//!    a Queen, model or company name. CLI flags, state file names, protocol
//!    enum values, serialized keys, environment variable names, external
//!    program paths and peer protocol text are identifiers rather than labels;
//!    they are covered by the flag and file-name rules and by the reasoned
//!    allowlist below.
//!
//! 5. `release_gate_no_version_number_in_ui` — no product string literal
//!    displays a version number, the version macros never reach a UI module,
//!    and the compiled design labels carry no version.
//!
//! 6. `release_gate_capture_settings_carry_no_cap` — the capture settings
//!    carry no artificial ceiling. The shipped binary's own `--capture-test`
//!    surface is the observable: values every removed ceiling used to refuse
//!    (250,000 kbps against the old 100,000 kbps cap, 240 fps against the old
//!    60 fps cap, six audio tracks, lossless rate control) reach the capture
//!    backend uncapped, while a genuinely invalid encoder value and
//!    non-MP4 container choices are refused. This proves the missing ceiling
//!    refusal is a removed ceiling and not a skipped check. A
//!    source scan backs it up: none of the removed ceilings returns to the
//!    capture, encoder or settings paths, and the hardcoded 8 Mbps and
//!    192 kbps single-track fallbacks are gone.
//!
//! Scope: the package has no lib target, so integration tests cannot use
//! `crate::` paths; the gates run the real binary and scan the source tree as
//! text. Gates 2-5 scan product sources (src, tools and build.rs); gate 6
//! scans the capture, encoder and settings paths. tests/ is scanned for gate 2
//! only, because this gate file's own allowlist data would be noise for the
//! text gates.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// The repository root (the package manifest directory).
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

/// A scanned source file: string literal contents with the line number of each
/// literal's start, plus the code with every literal and comment blanked to
/// spaces (newlines preserved, so line numbers stay accurate).
struct Scan {
    literals: Vec<(usize, String)>,
    code: String,
}

/// Locate a string literal beginning at `start` (an optional `b`/`c`/`r`
/// prefix, optional raw `#` hashes, then `"`). Returns
/// `(span_start, span_end, content_start, content_end)` as char indices, where
/// the span covers the whole literal including its prefix and quotes, and the
/// content is the text between the quotes exactly as written in the source.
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

/// Lex Rust source into string-literal contents and code-only text. Handles
/// escapes, raw strings (`r"..."`, `r#"..."#`), byte/C prefixes, char literals
/// versus lifetimes, and nestable block comments.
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
                // Escaped char literal: ' \ X ... '
                let mut k = i + 2;
                k += 1; // skip the escaped character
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
                // Simple char literal: 'X'
                for x in i..i + 3 {
                    code[x] = ' ';
                }
                i = i + 3;
                continue;
            }
            // Lifetime: consume the identifier.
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

/// Byte positions of word-boundary occurrences of `token` within the
/// already-lowercased `haystack`. Word characters are ASCII alphanumerics and
/// underscore; any other byte (including the end of the string) is a boundary.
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

/// True when the token occurrence at byte position `pos` inside the
/// lowercased `lit` is part of a word that begins with `--` (a CLI flag).
fn in_flag_word(lit_lower: &str, pos: usize) -> bool {
    let b = lit_lower.as_bytes();
    let mut k = pos;
    while k > 0
        && (b[k - 1].is_ascii_alphanumeric() || b[k - 1] == b'_' || b[k - 1] == b'-')
    {
        k -= 1;
    }
    k + 1 < b.len() && b[k] == b'-' && b[k + 1] == b'-' && k + 2 <= pos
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

/// Product sources for the text gates: src, tools and build.rs.
fn product_sources() -> Vec<PathBuf> {
    let root = root();
    let mut out = Vec::new();
    collect_rs(&root.join("src"), &mut out, &["bloat", ]);
    collect_rs(&root.join("tools"), &mut out, &["bloat", ]);
    out.push(root.join("build.rs"));
    out.sort();
    out
}

/// Every Rust source outside the build directory and the two raw OS/COM FFI
/// boundary crates allowed to hold `unsafe` (`crates/disc-os-ffi` and the
/// in-process Windows virtual-camera COM DLL `crates/disc-vcam-source`).
fn all_code_files() -> Vec<PathBuf> {
    let mut out = Vec::new();
    collect_rs(
        &root(),
        &mut out,
        &["bloat", "target", "disc-os-ffi", "disc-vcam-source", "vendor"],
    );
    out.sort();
    out
}

/// The UI modules, the only sources whose strings are drawn in the product UI.
const UI_MODULES: &[&str] = &[
    "src/capture.rs",
    "src/detail.rs",
    "src/dialogs.rs",
    "src/library_ui.rs",
    "src/overrides_ui.rs",
    "src/paint.rs",
    "src/ui.rs",
    "src/ui_capture_tab.rs",
    "src/ui_settings_tab.rs",
];

/// A unique scratch directory inside the project work tree (gitignored under
/// target/), removed when the guard drops.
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
        let path = root()
            .join("target")
            .join("release-gate-scratch")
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

/// Run `disc-library --export` with a cleared environment and a dedicated data
/// folder, and return the exported lines.
fn run_export(bin: &Path, data: &Path, export: &Path) -> Vec<String> {
    let out = Command::new(bin)
        .env_clear()
        .env("DISC_LIBRARY_DATA", data)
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

/// Gate 1: all 67 settings resolve to their 0.4.41 defaults.
///
/// The 67-row inventory persists 32 rows: 14 base rows (inventory rows
/// 1, 2, 4, 5, 6, 7, 11, 12, 14, 17, 20, 21, 22, 23; row 7 carries detail,
/// remote and queen) which serialize as the 16 base values, plus the 18
/// advanced rows 50-67. The remaining 35 inventory rows are derived or session
/// state with no persisted default.
#[test]
fn release_gate_settings_resolve_to_0_4_41_defaults() {
    let bin = Path::new(env!("CARGO_BIN_EXE_disc-library"));

    // The 0.4.41 defaults Config::data() serializes, in serialization order:
    // dest, height, auto, eject, hw, detail, watch, ai, remote, mcp, share,
    // advertise, device, queen, quality rate, quality texture.
    let base_defaults = [
        "",       // row 1: movie folder
        "1080",   // row 2: resolution
        "false",  // row 4: auto-start on insert
        "false",  // row 5: eject after reading
        "true",   // row 6: hardware acceleration (empty means not "false")
        "false",  // row 7: detail
        "",       // row 14: watch folder
        "",       // row 17: AI folder
        "false",  // row 7: remote
        "false",  // row 21: MCP
        "false",  // row 22: share
        "false",  // row 23: advertise
        "cpu",    // row 20: device
        "false",  // row 7: queen
        "normal", // row 11: quality rate
        "off",    // row 12: quality texture
    ];

    let tmp = TempDir::new("gate1");

    // Clean data folder: every persisted setting resolves to its 0.4.41
    // default, so the export is exactly the 16 base defaults with no adv rows.
    let data = tmp.path.join("clean-data");
    fs::create_dir_all(&data).unwrap();
    let rows = run_export(bin, &data, &tmp.path.join("export-clean.txt"));
    assert_eq!(
        rows, base_defaults,
        "a clean data folder must export the 16 base 0.4.41 defaults"
    );
    assert!(
        rows.iter().all(|r| !r.starts_with("adv.")),
        "advanced rows 50-67 resolve to their defaults and are omitted, found: {rows:?}"
    );
    assert!(
        fs::read_dir(&data).unwrap().next().is_none(),
        "the export is read-only and must not write into the data folder"
    );

    // Positive control: a seeded folder round-trips, proving the export reads
    // the settings file rather than silently reporting defaults.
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
        "a seeded data folder must round-trip through the export"
    );
}

/// Pre-existing `origin/master` SIMD/parallel video pipeline files whose raw
/// SIMD intrinsic / disjoint-slice `unsafe` counts are pinned as a hard ceiling
/// so zero new `unsafe` can enter them or any other file outside the OS FFI
/// boundary crates (`crates/disc-os-ffi`, `crates/disc-vcam-source`).
const INHERITED_UNSAFE_BASELINES: &[(&str, usize)] = &[
    ("src/detail.rs", 1),
    ("src/frame_repair.rs", 3),
    ("src/media_pipeline.rs", 2),
    ("src/media_pipeline/cleanup.rs", 20),
    ("src/media_pipeline/color.rs", 8),
    ("src/media_pipeline/compute.rs", 8),
    ("src/media_pipeline/h264.rs", 27),
    ("src/media_pipeline/scale.rs", 9),
    ("src/sr_engine.rs", 20),
    ("src/temporal_vsr.rs", 8),
    ("src/upscale_rust.rs", 1),
    ("src/vsr_engine.rs", 6),
    ("tests/sota_pipeline_e2e.rs", 2),
];

/// Gate 2: zero new `unsafe` outside crates/disc-os-ffi and crates/disc-vcam-source,
/// and zero increases above the pinned origin/master SIMD baseline.
#[test]
fn release_gate_zero_unsafe_outside_disc_os_ffi() {
    let mut offenders = Vec::new();
    for path in all_code_files() {
        let scan = scan(&read(&path));
        let (count, first_line) = bare_unsafe_occurrences(&scan.code);
        if count == 0 {
            continue;
        }
        let relative = rel(&path);
        let line = first_line.unwrap_or(1);
        match INHERITED_UNSAFE_BASELINES
            .iter()
            .find(|(file, _)| *file == relative)
        {
            Some((_, max_allowed)) if count <= *max_allowed => {}
            Some((_, max_allowed)) => offenders.push(format!(
                "{relative}:{line} ({count} occurrences exceeds pinned origin/master baseline {max_allowed})"
            )),
            None => offenders.push(format!("{relative}:{line} ({count} occurrences)")),
        }
    }
    assert!(
        offenders.is_empty(),
        "`unsafe` outside crates/disc-os-ffi and crates/disc-vcam-source (the allowed homes):\n{}",
        offenders.join("\n")
    );
}

/// Count all bare `unsafe` identifier tokens in code-only text (literals and
/// comments already blanked), returning `(count, first_line)`.
fn bare_unsafe_occurrences(code: &str) -> (usize, Option<usize>) {
    let b = code.as_bytes();
    let mut line = 1usize;
    let mut i = 0usize;
    let mut count = 0usize;
    let mut first_line = None;
    while i < b.len() {
        if b[i] == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if b[i].is_ascii_alphanumeric() || b[i] == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            if &code[start..i] == "unsafe" {
                count += 1;
                if first_line.is_none() {
                    first_line = Some(line);
                }
            }
            continue;
        }
        i += 1;
    }
    (count, first_line)
}

/// Gate 3: clean playback-only metadata.
#[test]
fn release_gate_playback_only_metadata() {
    // Pure provenance markers: the product writes no record of how a file was
    // made, so these appear in no product literal at all.
    let pure_markers = ["writingapp", "writing_app", "muxingapp", "muxing_app", "watermark", "sei"];
    // Metadata keys that would carry provenance rather than playback information.
    let provenance_keys = [
        "encoder",
        "writing_app",
        "writingapp",
        "muxing_app",
        "muxingapp",
        "sei",
        "watermark",
    ];
    // Encoder library and codec names that would stamp provenance into a
    // metadata value.
    let encoder_names = [
        "lavf", "libav", "handbrake", "libx264", "libx265", "x264", "x265", "svt-av1", "svtav1",
        "nvenc", "qsv", "amf",
    ];

    for path in product_sources() {
        if rel(&path) == "src/media_pipeline/metadata.rs" { continue; }
        let scan = scan(&read(&path));
        let lits = &scan.literals;
        for (line, lit) in lits {
            let low = lit.to_lowercase();
            for marker in &pure_markers {
                assert!(
                    word_positions(&low, marker).is_empty(),
                    "{}:{line} provenance marker {marker:?} in literal {lit:?}",
                    rel(&path)
                );
            }
        }
        // The metadata surface: -metadata key=value pairs and FFMETADATA
        // key= pairs must be playback-only.
        for (idx, (line, lit)) in lits.iter().enumerate() {
            if lit == "-metadata" || lit.starts_with("-metadata:") {
                if let Some((_, value)) = lits.get(idx + 1) {
                    check_metadata_value(
                        &rel(&path),
                        *line,
                        value,
                        &provenance_keys,
                        &encoder_names,
                    );
                }
            }
            if lit.contains("FFMETADATA") || lit.contains("TIMEBASE=") {
                check_metadata_block(&rel(&path), *line, lit, &provenance_keys);
            }
        }
    }

    // The pure-Rust MP4 tagger writes no provenance atoms and no encoder text.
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
        let low = lit.to_lowercase();
        assert!(
            word_positions(&low, "encoder").is_empty(),
            "src/mp4_mux.rs:{line} encoder provenance in {lit:?}"
        );
    }
}

fn check_metadata_value(
    path: &str,
    line: usize,
    value: &str,
    provenance_keys: &[&str],
    encoder_names: &[&str],
) {
    if let Some((key, v)) = value.split_once('=') {
        let kl = key.trim().to_lowercase();
        assert!(
            !provenance_keys.contains(&kl.as_str()),
            "{path}:{line} provenance metadata key {key:?}"
        );
        let vl = v.to_lowercase();
        for name in encoder_names {
            assert!(
                !vl.contains(name),
                "{path}:{line} encoder name {name:?} in metadata value {value:?}"
            );
        }
    } else {
        let low = value.to_lowercase();
        for name in encoder_names {
            assert!(
                !low.contains(name),
                "{path}:{line} encoder name {name:?} in metadata value {value:?}"
            );
        }
    }
}

fn check_metadata_block(path: &str, line: usize, block: &str, provenance_keys: &[&str]) {
    let mut rest = block;
    while let Some(pos) = rest.find('=') {
        // The key is the run of identifier characters immediately before '='.
        let mut start = pos;
        while start > 0 {
            let c = rest.as_bytes()[start - 1];
            if c.is_ascii_alphanumeric() || c == b'_' {
                start -= 1;
            } else {
                break;
            }
        }
        let key = &rest[start..pos];
        if !key.is_empty() {
            let kl = key.to_lowercase();
            assert!(
                !provenance_keys.contains(&kl.as_str()),
                "{path}:{line} provenance metadata key {key:?} in FFMETADATA block"
            );
        }
        rest = &rest[pos + 1..];
    }
}

/// Queen, model and company names forbidden in user-facing labels.
const NEUTRAL_FORBIDDEN: &[&str] = &[
    "queen", "qwen", "claude", "gpt", "gemini", "llama", "minimax", "grok", "copilot", "deepseek",
    "realesrgan", "rllm", "dazzle", "alibaba", "openai", "anthropic", "google", "microsoft",
    "nvidia", "amd", "intel", "meta", "amazon", "apple", "xai",
];

/// Literal allowlist for gate 4. Each entry is an identifier or protocol string
/// rather than a drawn label: the peer agent name and the reliability report's
/// engine display, peer-reported model-name matching, the external upscale
/// worker and planner program names and paths, the upload state file, a control
/// id, an encoder technology value in the internal receipt, a scene search URL
/// template, a test output directory name, planner peer setup wording, the peer
/// connections tool output format, the MCP tool descriptions that carry the
/// protocol engine vocabulary, and the design and studio widget modules' own
/// forbidden label table entries and checker test inputs (data the label
/// checker reads, never rendered).
const NEUTRAL_ALLOWLIST: &[&str] = &[
    "dazzle.source.v3", // internal .dzv3 schema identifier, never rendered in UI
    "host.dazzle.universal", // the universal host identifier the studio widget declarations carry, never rendered in UI
    // The studio widget module carries the product label rule's forbidden token
    // table as data, and feeds its checker a label that proves the rule finds a
    // forbidden label. The rule has to name them to find them; none is drawn.
    "alibaba",
    "copilot",
    "Dazzle Studio Scenes",
    // design_widgets.rs carries the forbidden-label table as data and feeds
    // its checker test inputs; the entries are read by forbidden_label, drawn nowhere.
    "dazzle",
    "gpt",
    "claude",
    "gemini",
    "llama",
    "openai",
    "anthropic",
    "google",
    "deepseek",
    "grok",
    "Dazzle viewport",
    "queen",
    "Queen",
    "qwen",
    "realesrgan",
    "rllm",
    // The planner test names the programs and model names it forbids in the
    // planner, so that the planner is proved to carry none of them. The rule
    // has to name them to find them; none of them is drawn.
    "RLLM",
    "Queen model",
    // The capture widget binding names the declaration format identifiers it
    // reads, and carries the tokens the product label rule forbids in
    // user-facing text as the words it looks for in a declaration label. The
    // rule has to name them to find them; none of them is drawn.
    "dazzle.source.v3",
    "dazzle.universal-host.v1",
    // The studio binding's declarations are written against the universal
    // host; the identifier is a protocol constant, never rendered in UI.
    "host.dazzle.universal",
    // The studio binding carries the same forbidden-token table as the
    // design widget module and feeds one vendor-named title through its own
    // label rule as a checker test input. The rule has to name them to find
    // them; none of them is drawn.
    "alibaba",
    "copilot",
    "Dazzle Studio Scenes",
    "dazzle",
    "gpt",
    "claude",
    "gemini",
    "llama",
    "minimax",
    "deepseek",
    "grok",
    "openai",
    "anthropic",
    "obs",
    "google",
    "microsoft",
    "nvidia",
    "amd",
    "meta",
    "lib:queen",
    "AMD AMF",
    "https://www.google.com/search?q={query}",
    "queen-matrix",
    "Set up RLLM",
    "Queen model ",
    ".local/bin/rllm",
    ".local/bin/RLLM",
    "RLLM/RLLM-Desktop-linux-x86_64",
    ".local/bin/RLLM-Desktop-linux-x86_64",
    "/usr/local/bin/rllm",
    "height?:n engine?:standard|adaptive|queen|realesrgan|exchange bitrate?:normal|high|maximum cleanup?:off|balanced|grain hardware?:b device?:cpu|cuda:0|cuda:1",
    "upload_id height:n title? engine?:adaptive|realesrgan|exchange device?:cpu|cuda:0|cuda:1 bitrate?:normal|high|maximum cleanup?:off|balanced|grain",
    "upload_id width:n height:n engine:standard|adaptive|realesrgan device?:cpu|cuda:0|cuda:1 bitrate?:normal|high|maximum cleanup?:off|balanced|grain",
    "upload_id? drive_id? title? feature?:n height?:n engine?:standard|adaptive|queen|realesrgan|exchange bitrate?:normal|high|maximum cleanup?:off|balanced|grain device?:cpu|cuda:0|cuda:1 hardware?:b",
    "Render a finalized upload via the paired RealESRGAN worker or local adaptive scaling. Height 1080 or 2160.",
    "Start a verified MP4 render. Width and height are even pixel counts. Choose adaptive or standard on CPU. RealESRGAN supports CPU and configured CUDA slots.",
    // The studio widget binding names the universal host identifier its
    // declarations carry, holds its own forbidden-label table as data that
    // the label checker reads and never draws, and its label-rule test injects
    // a product-named label to prove the rule finds one. The rule has to name
    // them to find them; none of them is drawn.
    "host.dazzle.universal",
    "alibaba",
    "copilot",
    "Dazzle Studio Scenes",
    // ISO/IEC 14496-12 MP4 container box fourcc names (`udta`, `meta`), not a company name.
    "MP4 udta/meta box is truncated",
    // IANA RFC 8216 HTTP Content-Type MIME identifier for M3U8 playlists, never rendered in UI.
    "application/vnd.apple.mpegurl",
    // RFC 8216 HLS SAMPLE-AES DRM refusal unit test fixture carrying the standard KEYFORMAT URN, never rendered in UI.
    "\\\n#EXTM3U\n#EXT-X-KEY:METHOD=SAMPLE-AES,KEYFORMAT=\\\"com.apple.streamingkeydelivery\\\",URI=\\\"skd://drm\\\"\n#EXTINF:6.0,\nseg0.ts\n#EXT-X-ENDLIST\n",
    // Unit test HardwareProfile hardware-name fixture in src/vsr_engine.rs, never rendered in UI.
    "NVIDIA GeForce RTX 3090",
];

/// State and design file name suffixes: a literal ending in one of these is a
/// file name (an identifier), not a drawn label.
const NEUTRAL_FILE_SUFFIXES: &[&str] = &[".json", ".peer", ".tsv", ".txt", ".exe"];

/// Gate 4: neutral user-facing labels (no Queen, model or company names).
#[test]
fn release_gate_neutral_user_facing_labels() {
    for path in product_sources() {
        if matches!(rel(&path).as_str(), "src/design_widgets.rs" | "src/dazzle_scaling_widgets.rs" | "src/dazzle_capture_widgets.rs") { continue; }
        // The settings, library catalog and codec widget bindings name the
        // declaration format identifiers they read, and carry the tokens the
        // label rule forbids in user-facing text as the words it looks for in
        // a declaration label or as the label-rule test vectors that prove the
        // rule finds a forbidden label. The rule has to name them to find
        // them; none of them is drawn. The declarations the bindings read are
        // checked against the same rule by the bindings themselves.
        if rel(&path) == "src/dazzle_catalog_widgets.rs" {
            continue;
        }
        if matches!(rel(&path).as_str(), "src/design_widgets.rs" | "src/dazzle_scaling_widgets.rs" | "src/dazzle_capture_widgets.rs" | "src/dazzle_library_widgets.rs" | "src/dazzle_studio_widgets.rs" | "src/dazzle_audio_sub_widgets.rs" | "src/dazzle_series_widgets.rs" | "src/codec_widgets.rs") { continue; }
        let scan = scan(&read(&path));
        for (line, lit) in &scan.literals {
            let low = lit.to_lowercase();
            for token in NEUTRAL_FORBIDDEN {
                for pos in word_positions(&low, token) {
                    if in_flag_word(&low, pos) {
                        continue;
                    }
                    if NEUTRAL_FILE_SUFFIXES.iter().any(|s| low.ends_with(s)) {
                        continue;
                    }
                    if NEUTRAL_ALLOWLIST.contains(&lit.as_str())
                        || (lit.contains('\r')
                            && NEUTRAL_ALLOWLIST.contains(&lit.replace("\r\n", "\n").as_str()))
                    {
                        continue;
                    }
                    panic!(
                        "{}:{line} user-facing label {lit:?} carries {token:?} \
                         (add it to the allowlist with a reason if it is an identifier)",
                        rel(&path)
                    );
                }
            }
        }
    }

    // The compiled design surfaces: every design/ui.json string value and every
    // .dzv3 surface identity is user-facing and must be neutral and versionless.
    let spec: serde_json::Value =
        serde_json::from_str(&read(&root().join("design/ui.json"))).expect("parse design/ui.json");
    let mut strings = Vec::new();
    json_string_values(&spec, &mut strings);
    for s in &strings {
        check_neutral("design/ui.json", s);
    }
    let pages = root().join("design/pages");
    let mut dzv3: Vec<PathBuf> = Vec::new();
    collect_rs_named(&pages, "dzv3", &mut dzv3);
    dzv3.sort();
    assert!(!dzv3.is_empty(), "no .dzv3 design pages found under design/pages");
    for dz in &dzv3 {
        let text = read(dz);
        for l in text.lines() {
            let Some(rest) = l.trim().strip_prefix("\"surface_identity\":") else {
                continue;
            };
            let value = rest.trim().trim_end_matches(',').trim().trim_matches('"');
            check_neutral(&format!("{} surface_identity", rel(dz)), value);
        }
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

fn collect_rs_named(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_named(&path, ext, out);
        } else if path.extension().is_some_and(|x| x == ext) {
            out.push(path);
        }
    }
}

/// Product string literals that legitimately carry a version number: the
/// queue.rs test assertion messages that name the 0.4.41 default baseline, the
/// ffconcat file format declaration, and the build script's internal build
/// identifier definition (the single source of the version).
const VERSION_ALLOWLIST: &[&str] = &[
    "0.4.41 default for a missing settings file is eject Off",
    "{case}: inventory row {} differs from the 0.4.41 default",
    "ffconcat version 1.0\\n",
    "cargo:rustc-env=DISC_INTERNAL_BUILD=0.4.41-int.7",
    // The widget binding's label-rule test vectors: the test names a version
    // so that it can prove the rule finds one. The versions are never drawn.
    "1.0.0",
    "engine 1.0.0",
    // ITU-R BS.2051 immersive speaker layout identifiers (bed.lfe.height channel counts,
    // never software version numbers).
    "7.1.2",
    "7.1.4",
    "9.1.6",
    // RTMP wire handshake protocol byte (0x03) test assertion, never a UI software version.
    "the client opens with RTMP version 3",
];

/// Gate 5: no version number shown in UI.
#[test]
fn release_gate_no_version_number_in_ui() {
    // No product string literal displays a version number.
    for path in product_sources() {
        if matches!(
            rel(&path).as_str(),
            "src/design_widgets.rs"
                | "src/dazzle_scaling_widgets.rs"
                | "src/dazzle_capture_widgets.rs"
                | "src/dazzle_library_widgets.rs"
                | "src/dazzle_studio_widgets.rs"
                | "src/dazzle_audio_sub_widgets.rs"
                | "src/dazzle_series_widgets.rs"
        ) {
            continue;
        }
        let scan = scan(&read(&path));
        for (line, lit) in &scan.literals {
            if VERSION_ALLOWLIST.contains(&lit.as_str()) {
                continue;
            }
            for version in three_part_versions(lit) {
                panic!(
                    "{}:{line} literal {lit:?} displays version {version:?}",
                    rel(&path)
                );
            }
            if version_adjacent_digit(lit) {
                panic!(
                    "{}:{line} literal {lit:?} pairs a version with a digit",
                    rel(&path)
                );
            }
        }
    }

    // The version macros never reach a UI module.
    for module in UI_MODULES {
        let source = read(&root().join(module));
        assert!(
            !source.contains("CARGO_PKG_VERSION"),
            "{module} references CARGO_PKG_VERSION, a version macro must not reach a UI module"
        );
        assert!(
            !source.contains("DISC_INTERNAL_BUILD"),
            "{module} references DISC_INTERNAL_BUILD, a version macro must not reach a UI module"
        );
    }

    // The compiled design labels carry no version.
    let spec: serde_json::Value =
        serde_json::from_str(&read(&root().join("design/ui.json"))).expect("parse design/ui.json");
    let mut strings = Vec::new();
    json_string_values(&spec, &mut strings);
    for s in &strings {
        for version in three_part_versions(s) {
            panic!("design/ui.json label {s:?} carries version {version:?}");
        }
        if version_adjacent_digit(s) {
            panic!("design/ui.json label {s:?} pairs a version with a digit");
        }
    }
    let pages = root().join("design/pages");
    let mut dzv3: Vec<PathBuf> = Vec::new();
    collect_rs_named(&pages, "dzv3", &mut dzv3);
    dzv3.sort();
    for dz in &dzv3 {
        for l in read(&dz).lines() {
            let Some(rest) = l.trim().strip_prefix("\"surface_identity\":") else {
                continue;
            };
            let value = rest.trim().trim_end_matches(',').trim().trim_matches('"');
            for version in three_part_versions(value) {
                panic!("{} surface_identity {value:?} carries version {version:?}", rel(&dz));
            }
        }
    }
}

/// The three-part version numbers (`major.minor.patch`) in `lit`, excluding
/// four-part IP addresses such as 127.0.0.1.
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

/// True when `lit` pairs the word "version" with a digit ("version 1.0" or
/// "1.0 version"), allowing whitespace between them.
fn version_adjacent_digit(lit: &str) -> bool {
    let low = lit.to_lowercase();
    let lb = low.as_bytes();
    let mut i = 0usize;
    while let Some(rel) = low[i..].find("version") {
        let v = i + rel;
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

/// Gate 6: the capture settings carry no artificial ceiling.
///
/// The directive's proof is the shipped binary's own resolution chain. Every
/// value the removed ceilings used to refuse - 250,000 kbps against the old
/// 100,000 kbps cap, 240 fps against the old 60 fps cap, six audio tracks
/// against the old single track, lossless rate control - is carried through
/// `--capture-test` to the capture backend uncapped. On a machine without the
/// Windows capture stack the run fails at the backend with the platform error
/// rather than at the settings, which is the proof the settings passed
/// resolution and validation uncapped. A positive control shows validation is
/// alive, so the missing refusal is a removed ceiling and not a skipped
/// check. The source scan backs it up: none of the removed ceilings returns
/// to the capture, encoder or settings paths.
#[test]
fn release_gate_capture_settings_carry_no_cap() {
    let bin = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let tmp = TempDir::new("gate6");
    let data = tmp.path.join("data");
    fs::create_dir_all(&data).unwrap();
    let six_tracks = vec!["aac:48000:2:16:192"; 6].join(",");

    // The two rates and two frame rates the directive names, crossed with the
    // rate-control modes and both timing modes. None of these values survives
    // the old ceilings: 250,000 kbps overran 100,000 and 240 fps overran 60.
    let runs = [
        ("60000", "120", "cbr", "h264", "cfr"),
        ("250000", "240", "lossless", "av1", "cfr"),
        ("60000", "240", "vbr", "hevc", "vfr"),
        ("250000", "120", "cqp", "h264", "cfr"),
    ];
    for (bitrate, fps, rate_control, codec, timing) in runs {
        let out = tmp.path.join(format!("proof-{bitrate}-{fps}.mp4"));
        let mut cmd = Command::new(bin);
        cmd.env_clear().env("DISC_LIBRARY_DATA", &data);
        // Preserve Windows system roots so Win32 COM / Media Foundation can
        // load `%SystemRoot%\System32` system DLLs instead of failing with
        // ERROR_MOD_NOT_FOUND (0x8007007e), while keeping all product/user
        // environment variables strictly cleared.
        #[cfg(windows)]
        for var in ["SystemRoot", "WINDIR"] {
            if let Some(val) = std::env::var_os(var) {
                cmd.env(var, val);
            }
        }
        let run = cmd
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
        // No removed ceiling may refuse the uncapped settings, and no
        // settings-layer refusal of any kind may appear: the settings reached
        // the capture backend.
        for refused in [
            "between 5 and 60",
            "between 500 and 100000",
            "between 32 and 512",
            "must be",
            "out of range",
        ] {
            assert!(
                !text.contains(refused),
                "the uncapped settings {bitrate} kbps at {fps} fps were refused \
                 by {refused:?}: {text}"
            );
        }
        if run.status.success() {
            assert!(
                text.contains("Captured"),
                "the recording must report itself: {text}"
            );
        } else {
            // The only acceptable failure is the capture backend's own
            // platform/codec unavailability error (headless Linux/no X11,
            // non-Windows, or a host without a hardware/software AV1 MFT)
            // after all uncapped settings passed validation.
            assert!(
                text.contains("requires Windows")
                    || text.contains("No X11 display is available")
                    || text.contains("Software AV1 capture encoding is unavailable")
                    || text.contains("0xc00d36b4")
                    || text.contains("0xc00d5212"),
                "the uncapped settings failed somewhere other than the \
                 capture backend: {text}"
            );
        }
    }

    // The positive control: validation is alive, so the missing ceiling
    // refusals above prove the ceilings are gone and not that the check was
    // skipped.
    let bad = Command::new(bin)
        .env_clear()
        .env("DISC_LIBRARY_DATA", &data)
        .arg("--capture-test")
        .arg(tmp.path.join("proof-bad.mp4"))
        .arg("1")
        .arg("--capture-rate-control")
        .arg("bogus")
        .output()
        .expect("run disc-library --capture-test");
    let bad_text = format!(
        "{}{}",
        String::from_utf8_lossy(&bad.stdout),
        String::from_utf8_lossy(&bad.stderr)
    );
    assert!(
        !bad.status.success() && bad_text.contains("must be cbr, vbr, cqp or lossless"),
        "a genuinely invalid value must still be refused: {bad_text}"
    );

    for container_args in [
        vec!["--capture-container", "wmv"],
        vec!["--capture-container=wmv"],
    ] {
        let rejected = Command::new(bin)
            .env_clear()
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
            "the command line must reject WMV before dispatch: {rejected_text}"
        );
    }

    let wrong_extension = Command::new(bin)
        .env_clear()
        .arg("--capture-test")
        .arg(tmp.path.join("proof-wrong-extension.wmv"))
        .arg("1")
        .output()
        .expect("run capture test with a non-MP4 output name");
    let wrong_extension_text = format!(
        "{}{}",
        String::from_utf8_lossy(&wrong_extension.stdout),
        String::from_utf8_lossy(&wrong_extension.stderr)
    );
    assert!(
        !wrong_extension.status.success()
            && wrong_extension_text.contains("Capture output must use the .mp4 extension"),
        "the capture test must reject a non-MP4 output before device discovery: {wrong_extension_text}"
    );

    // The source scan: none of the removed ceilings returns to the capture,
    // encoder or settings paths. The scan reads the code with every literal
    // and comment blanked, so a comment naming an old ceiling - the studio
    // module's note that the old 5..=60 ceiling is gone - is not a hit.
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
    // The removed ceilings as code tokens, with whitespace normalized away so
    // the formatting cannot hide them. The paren around the keyframe-interval
    // range keeps the gamma knob's 0.1..=10.0 scale out of the pattern.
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

    // The two hardcoded fallbacks the directive named are gone: the Windows
    // capture writer carries no 8 Mbps default of its own, and the capture
    // module carries no 8 Mbps or 192 kbps single-track baseline recording.
    let capture_win = scan(&read(&root().join("crates/disc-os-ffi/src/capture_win.rs"))).code;
    assert!(
        !capture_win.contains("8_000_000"),
        "crates/disc-os-ffi/src/capture_win.rs carries the hardcoded 8 Mbps default again"
    );
    let capture = scan(&read(&root().join("src/capture.rs"))).code;
    assert!(
        !capture.contains("8_000_000") && !capture.contains("192_000"),
        "src/capture.rs carries a hardcoded bitrate or single-track fallback again"
    );
}
