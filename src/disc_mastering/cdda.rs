//! Pure-Rust Audio CD-DA (Red Book IEC 60908) mastering engine.
//!
//! Reads real audio sources (WAV PCM 8/16/24/32-bit integer or 32-bit float,
//! RFC 9639 FLAC lossless 8/12/16/20/24/32-bit at any sample rate and channel
//! count, or raw 44.1 kHz 16-bit stereo PCM),
//! converts and resamples to 44,100 Hz 16-bit signed little-endian stereo PCM,
//! pads every track to exact 2,352-byte CD-DA frames (1/75th second), writes
//! the raw `.bin` image, compliant `.cue` sheet with CD-Text metadata, and
//! binary `.cdt` Red Book R-W subchannel CD-Text pack file with CRC-16 checkwords
//! atomically via staged temporary files.

use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

/// Return `true` if `path` already exists on disk (including a dangling symlink).
pub(crate) fn path_exists_or_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok() || path.exists()
}

/// Refuse overwriting any pre-existing file, directory, valid symlink, or dangling symlink.
pub(crate) fn reject_existing_output_path(path: &Path, label: &str) -> Result<(), String> {
    if path_exists_or_symlink(path) {
        return Err(format!(
            "{label} {} already exists; refusing to overwrite existing path",
            path.display()
        ));
    }
    Ok(())
}

/// Normalize a possibly non-existent path by making it absolute, collapsing `.`/`..`,
/// and canonicalizing its deepest existing ancestor directory.
fn normalize_with_canonical_ancestor(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut clean = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                let _ = clean.pop();
            }
            other => clean.push(other.as_os_str()),
        }
    }

    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = clean.as_path();
    loop {
        if fs::symlink_metadata(cur).is_ok() {
            if let Ok(canon) = fs::canonicalize(cur) {
                let mut out = canon;
                for seg in tail.into_iter().rev() {
                    out.push(seg);
                }
                return out;
            }
        }
        let Some(name) = cur.file_name() else {
            break;
        };
        let Some(parent) = cur.parent() else {
            break;
        };
        if parent == cur {
            break;
        }
        tail.push(name.to_os_string());
        cur = parent;
    }
    clean
}

fn candidate_resolved_paths(path: &Path) -> Vec<PathBuf> {
    let mut out = vec![normalize_with_canonical_ancestor(path)];
    if let Ok(canon) = fs::canonicalize(path) {
        if !out.contains(&canon) {
            out.push(canon);
        }
    }
    // Follow up to 8 symlink hops manually so dangling symlinks resolve to their target path too.
    let mut cur = path.to_path_buf();
    for _ in 0..8 {
        let Ok(target) = fs::read_link(&cur) else {
            break;
        };
        let next = if target.is_absolute() {
            target
        } else {
            match cur.parent() {
                Some(p) if !p.as_os_str().is_empty() => p.join(target),
                _ => target,
            }
        };
        let norm = normalize_with_canonical_ancestor(&next);
        if out.contains(&norm) {
            break;
        }
        out.push(norm);
        cur = next;
    }
    out
}

/// Refuse when `output` matches, aliases (via symlink or hardlink), or overlaps `source`.
pub(crate) fn reject_output_source_collision(
    output: &Path,
    source: &Path,
    label: &str,
) -> Result<(), String> {
    let same_id = disc_os_ffi::optical_burn::same_file_identity(output, source);
    let out_candidates = candidate_resolved_paths(output);
    let src_candidates = candidate_resolved_paths(source);
    let same_resolved = out_candidates
        .iter()
        .any(|oc| src_candidates.iter().any(|sc| oc == sc));
    let src_is_dir = fs::metadata(source).is_ok_and(|m| m.is_dir());
    let nested_inside_source_dir = src_is_dir
        && out_candidates
            .iter()
            .any(|oc| src_candidates.iter().any(|sc| oc.starts_with(sc)));
    let source_inside_output = src_candidates.iter().any(|sc| {
        out_candidates
            .iter()
            .any(|oc| sc != oc && sc.starts_with(oc))
    });

    if same_id || same_resolved || nested_inside_source_dir || source_inside_output {
        if path_exists_or_symlink(output) {
            return Err(format!(
                "{label} {} matches source {} and already exists; refusing to overwrite source or existing path",
                output.display(),
                source.display()
            ));
        }
        return Err(format!(
            "{label} {} collides with source {}; refusing to overwrite source",
            output.display(),
            source.display()
        ));
    }
    Ok(())
}

/// Create any missing ancestor directories for `parent`, returning the newly created
/// directories in bottom-up order so an aborted operation can remove them cleanly.
pub(crate) fn create_missing_parent_dirs(parent: &Path) -> Result<Vec<PathBuf>, String> {
    if parent.as_os_str().is_empty() {
        return Ok(Vec::new());
    }
    let mut missing_ancestors = Vec::new();
    let mut cur = parent;
    while !cur.as_os_str().is_empty() && !path_exists_or_symlink(cur) {
        missing_ancestors.push(cur.to_path_buf());
        match cur.parent() {
            Some(p) if p != cur => cur = p,
            _ => break,
        }
    }
    let mut created = Vec::new();
    for anc in missing_ancestors.into_iter().rev() {
        if let Err(e) = fs::create_dir(&anc) {
            for p in created.iter().rev() {
                let _ = fs::remove_dir(p);
            }
            return Err(format!(
                "Cannot create parent directory {}: {e}",
                anc.display()
            ));
        }
        created.push(anc);
    }
    created.reverse();
    Ok(created)
}

/// RAII cleanup guard that deletes staged temp files (and newly created empty parent directories)
/// unless `.commit()` succeeds without overwriting any existing output or sibling file.
pub(crate) struct AtomicFileStager {
    staged: Vec<(PathBuf, PathBuf)>,
    guarded_siblings: Vec<PathBuf>,
    created_parents: Vec<PathBuf>,
    committed: bool,
}

impl AtomicFileStager {
    pub(crate) fn new() -> Self {
        Self {
            staged: Vec::new(),
            guarded_siblings: Vec::new(),
            created_parents: Vec::new(),
            committed: false,
        }
    }

    pub(crate) fn guard_sibling(&mut self, path: PathBuf) -> Result<(), String> {
        reject_existing_output_path(&path, "Output path")?;
        if !self.guarded_siblings.contains(&path) {
            self.guarded_siblings.push(path);
        }
        Ok(())
    }

    pub(crate) fn ensure_parent_dir(&mut self, parent: &Path) -> Result<(), String> {
        let mut created = create_missing_parent_dirs(parent)?;
        self.created_parents.append(&mut created);
        Ok(())
    }

    pub(crate) fn stage(&mut self, final_path: PathBuf) -> Result<PathBuf, String> {
        reject_existing_output_path(&final_path, "Output path")?;
        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let file_name = final_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("staged");
        let tmp_name = format!(".{file_name}.staging-{pid}-{seq}.tmp");
        let tmp_path = match final_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
            _ => PathBuf::from(tmp_name),
        };
        reject_existing_output_path(&tmp_path, "Staging path")?;
        self.staged.push((tmp_path.clone(), final_path));
        Ok(tmp_path)
    }

    pub(crate) fn commit(mut self) -> Result<(), String> {
        for sib in &self.guarded_siblings {
            reject_existing_output_path(sib, "Output path")?;
        }
        for (_, dst) in &self.staged {
            reject_existing_output_path(dst, "Output path")?;
        }
        let mut moved: Vec<PathBuf> = Vec::with_capacity(self.staged.len());
        for (tmp, dst) in &self.staged {
            if path_exists_or_symlink(dst) {
                for created_dst in moved.iter().rev() {
                    let _ = fs::remove_file(created_dst);
                }
                return Err(format!(
                    "Output path {} already exists; refusing to overwrite existing path",
                    dst.display()
                ));
            }
            if let Err(e) = fs::rename(tmp, dst) {
                for created_dst in moved.iter().rev() {
                    let _ = fs::remove_file(created_dst);
                }
                return Err(format!(
                    "Atomic commit rename {} -> {} failed: {e}",
                    tmp.display(),
                    dst.display()
                ));
            }
            moved.push(dst.clone());
        }
        self.committed = true;
        Ok(())
    }
}

impl Drop for AtomicFileStager {
    fn drop(&mut self) {
        if !self.committed {
            for (tmp, _) in &self.staged {
                let _ = fs::remove_file(tmp);
            }
            for p in &self.created_parents {
                let _ = fs::remove_dir(p);
            }
        }
    }
}

/// Reject empty paths, NUL bytes, and any `..` parent-directory traversal component.
pub(crate) fn reject_path_traversal(path: &Path, label: &str) -> Result<(), String> {
    let raw = path.to_string_lossy();
    if raw.trim().is_empty() || raw.contains('\0') {
        return Err(format!(
            "{label} path must not be empty or contain NUL bytes"
        ));
    }
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
        || raw.split(['/', '\\']).any(|seg| seg == "..")
    {
        return Err(format!(
            "{label} path {} must not contain '..' parent-directory traversal",
            path.display()
        ));
    }
    Ok(())
}

/// Reject a CUE `FILE`/`CDTEXTFILE` reference that escapes the sheet's own
/// directory. Only a single plain file name (one `Component::Normal`, zero path
/// separators `/` or `\`, no drive prefix `:`, no control chars or `.`/`..`) is allowed.
pub(crate) fn reject_cue_reference_escape(name: &str, role: &str) -> Result<(), String> {
    let invalid_chars = name.trim().is_empty()
        || name == "."
        || name == ".."
        || name
            .chars()
            .any(|c| c == '/' || c == '\\' || c == ':' || c == '\0' || c.is_control());
    let mut comps = Path::new(name).components();
    let single_normal =
        matches!(comps.next(), Some(std::path::Component::Normal(_))) && comps.next().is_none();
    if !invalid_chars && single_normal {
        Ok(())
    } else {
        Err(format!(
            "CUE {role} reference {name:?} must be a single plain file name in the sheet's directory"
        ))
    }
}

/// Resolve a CUE `FILE`/`CDTEXTFILE` reference strictly inside `base_dir`, refusing
/// path escapes, multi-segment paths, symbolic links, non-regular files, and canonical escapes.
pub(crate) fn resolve_contained_cue_reference(
    base_dir: &Path,
    name: &str,
    role: &str,
) -> Result<PathBuf, String> {
    reject_cue_reference_escape(name, role)?;
    let candidate = base_dir.join(name);
    let sym_meta = fs::symlink_metadata(&candidate).map_err(|e| {
        format!(
            "Referenced {role} file {} missing: {e}",
            candidate.display()
        )
    })?;
    if sym_meta.file_type().is_symlink() {
        return Err(format!(
            "CUE {role} reference {name:?} must not be a symbolic link"
        ));
    }
    if !sym_meta.is_file() {
        return Err(format!(
            "CUE {role} reference {name:?} must be a regular file in the sheet's directory"
        ));
    }
    let canon_base = fs::canonicalize(base_dir).map_err(|e| {
        format!(
            "Cannot canonicalize CUE directory {}: {e}",
            base_dir.display()
        )
    })?;
    let canon_target = fs::canonicalize(&candidate).map_err(|e| {
        format!(
            "Cannot canonicalize CUE {role} reference {}: {e}",
            candidate.display()
        )
    })?;
    if canon_target.parent() != Some(canon_base.as_path()) {
        return Err(format!(
            "CUE {role} reference {name:?} resolves outside the sheet's directory"
        ));
    }
    Ok(candidate)
}

/// Validate a directory-only authoring target (`author_dvd`, `author_bdmv`),
/// rejecting `..` traversal, spoofed file extensions, and pre-existing paths.
pub(crate) fn validate_directory_output_path(path: &Path, action_name: &str) -> Result<(), String> {
    reject_path_traversal(path, "output")?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            format!(
                "Invalid {action_name} output directory path {}",
                path.display()
            )
        })?;
    if name == "." || name.ends_with('.') {
        return Err(format!(
            "{action_name} output directory path {} must not end with '.'",
            path.display()
        ));
    }
    if let Some(ext) = path.extension() {
        return Err(format!(
            "{action_name} output path {} has a file extension (.{}); provide a directory path without a file extension",
            path.display(),
            ext.to_string_lossy()
        ));
    }
    if fs::symlink_metadata(path).is_ok() || path.exists() {
        return Err(format!(
            "Output path {} already exists; refusing to overwrite existing output path",
            path.display()
        ));
    }
    Ok(())
}

/// Validate an optional `iso_output` path: no `..` traversal, `.iso` extension required,
/// and must not overwrite an existing file or directory.
pub(crate) fn validate_new_iso_path(path: &Path, label: &str) -> Result<(), String> {
    reject_path_traversal(path, label)?;
    let has_iso_ext = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("iso"));
    if !has_iso_ext {
        return Err(format!(
            "{label} {} must use the .iso extension",
            path.display()
        ));
    }
    if fs::symlink_metadata(path).is_ok() || path.exists() {
        return Err(format!(
            "{label} {} already exists; refusing to overwrite existing path",
            path.display()
        ));
    }
    Ok(())
}

/// RAII staging directory guard that builds a directory tree inside a sibling hidden
/// staging directory and removes it (plus any newly created empty parent directories)
/// unless `.commit()` succeeds without overwriting an existing destination.
pub(crate) struct AtomicDirStager {
    stage_dir: PathBuf,
    final_dir: PathBuf,
    created_parents: Vec<PathBuf>,
    committed: bool,
}

impl AtomicDirStager {
    pub(crate) fn new(final_dir: &Path) -> Result<Self, String> {
        reject_path_traversal(final_dir, "output")?;
        if fs::symlink_metadata(final_dir).is_ok() || final_dir.exists() {
            return Err(format!(
                "Output path {} already exists; refusing to overwrite existing output path",
                final_dir.display()
            ));
        }
        let dir_name = final_dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("Invalid output directory path {}", final_dir.display()))?;

        let parent = match final_dir.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };

        let mut missing_ancestors = Vec::new();
        let mut cur = parent.as_path();
        while !cur.as_os_str().is_empty() && !cur.exists() {
            missing_ancestors.push(cur.to_path_buf());
            match cur.parent() {
                Some(p) if p != cur => cur = p,
                _ => break,
            }
        }
        let mut created_parents = Vec::new();
        for anc in missing_ancestors.into_iter().rev() {
            if let Err(e) = fs::create_dir(&anc) {
                for p in created_parents.iter().rev() {
                    let _ = fs::remove_dir(p);
                }
                return Err(format!(
                    "Cannot create parent directory {}: {e}",
                    anc.display()
                ));
            }
            created_parents.push(anc);
        }
        created_parents.reverse();

        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let stage_dir = parent.join(format!(".{dir_name}.staging-{pid}-{seq}"));
        if let Err(e) = fs::create_dir(&stage_dir) {
            for p in &created_parents {
                let _ = fs::remove_dir(p);
            }
            return Err(format!(
                "Cannot create staging directory {}: {e}",
                stage_dir.display()
            ));
        }

        Ok(Self {
            stage_dir,
            final_dir: final_dir.to_path_buf(),
            created_parents,
            committed: false,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.stage_dir
    }

    pub(crate) fn commit(mut self) -> Result<(), String> {
        if fs::symlink_metadata(&self.final_dir).is_ok() || self.final_dir.exists() {
            return Err(format!(
                "Output path {} already exists; refusing to overwrite existing output path",
                self.final_dir.display()
            ));
        }
        fs::rename(&self.stage_dir, &self.final_dir).map_err(|e| {
            format!(
                "Atomic directory publish {} -> {} failed: {e}",
                self.stage_dir.display(),
                self.final_dir.display()
            )
        })?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for AtomicDirStager {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_dir_all(&self.stage_dir);
            for p in &self.created_parents {
                let _ = fs::remove_dir(p);
            }
        }
    }
}

/// Red Book CD-DA sample rate in Hz.
pub const CDDA_SAMPLE_RATE: u32 = 44_100;
/// Red Book CD-DA channel count (stereo).
pub const CDDA_CHANNELS: usize = 2;
/// Red Book CD-DA bytes per frame (sector): 588 stereo 16-bit samples = 2,352 bytes.
pub const CDDA_FRAME_BYTES: usize = 2352;
/// Red Book CD-DA frames per second.
pub const CDDA_FRAMES_PER_SECOND: u64 = 75;
/// Standard 2-second pregap in CD-DA frames.
pub const DEFAULT_PREGAP_FRAMES: u64 = 150;
/// Maximum Red Book IEC 60908 CD-DA frame count (`99:59:74` = 449,999 frames).
pub const MAX_CDDA_DISC_FRAMES: u64 = 449_999;

/// Decoded floating-point PCM buffer read from a real audio file.
#[derive(Debug, Clone)]
pub struct DecodedPcm {
    pub sample_rate: u32,
    pub channels: usize,
    /// Interleaved samples normalized to [-1.0, 1.0].
    pub samples: Vec<f32>,
}

/// Specification for one Audio CD-DA track.
#[derive(Debug, Clone)]
pub struct CddaTrackSpec {
    pub source_path: PathBuf,
    pub title: String,
    pub performer: String,
    pub songwriter: Option<String>,
    pub isrc: Option<String>,
    /// Pregap in CD-DA frames (75 frames = 1 second).
    pub pregap_frames: u64,
}

/// Specification for mastering an Audio CD-DA release.
#[derive(Debug, Clone)]
pub struct CddaMasterSpec {
    pub album_title: String,
    pub album_performer: String,
    pub songwriter: Option<String>,
    pub genre: Option<String>,
    pub date: Option<String>,
    pub catalog: Option<String>,
    pub tracks: Vec<CddaTrackSpec>,
    pub write_cdtext_binary: bool,
}

/// Per-track verification & timing receipt for a mastered CD-DA track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CddaTrackReceipt {
    pub track_number: u8,
    pub title: String,
    pub performer: String,
    pub start_frame: u64,
    pub index01_msf: String,
    pub pregap_frames: u64,
    pub frame_count: u64,
    pub byte_len: u64,
    pub duration_ms: u64,
    pub sha256: String,
    pub peak_sample: u16,
}

/// Complete receipt returned after Audio CD-DA mastering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CddaMasterReceipt {
    pub cue_path: PathBuf,
    pub bin_path: PathBuf,
    pub cdt_path: Option<PathBuf>,
    pub album_title: String,
    pub album_performer: String,
    pub total_frames: u64,
    pub total_bytes: u64,
    pub duration_ms: u64,
    pub bin_sha256: String,
    pub cue_sha256: String,
    pub cdt_sha256: Option<String>,
    pub tracks: Vec<CddaTrackReceipt>,
}

/// Verification report returned by independent CD-DA CUE + BIN (+ CDT) parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedCddaReport {
    pub cue_path: PathBuf,
    pub bin_path: PathBuf,
    pub cdt_path: Option<PathBuf>,
    pub track_count: usize,
    pub total_frames: u64,
    pub total_bytes: u64,
    pub bin_sha256: String,
    pub cue_sha256: String,
    pub cdt_packs_verified: usize,
    pub verified: bool,
}

/// Decode a real RIFF/WAVE file (PCM 8/16/24/32-bit int or 32-bit IEEE float),
/// RFC 9639 FLAC lossless file (`fLaC`, with or without leading ID3v2 tags),
/// or raw 44.1 kHz 16-bit LE stereo PCM (`.pcm` / `.raw` / `.cdda`).
pub fn decode_audio_file(path: &Path) -> Result<DecodedPcm, String> {
    reject_path_traversal(path, "source")?;
    let bytes =
        fs::read(path).map_err(|e| format!("Cannot read audio input {}: {e}", path.display()))?;
    if bytes.is_empty() {
        return Err(format!("Audio input {} is empty", path.display()));
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "mp3" {
        let (_, _, _, _, clean_frames) = super::mp3_cd::verify_mp3_bytes(&bytes)
            .map_err(|e| format!("Invalid MP3 audio input {}: {e}", path.display()))?;
        return super::mp3_dec::decode_mp3_bytes(clean_frames, path);
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return decode_wav_bytes(&bytes, path);
    }
    let stripped = super::flac::strip_leading_id3v2(&bytes);
    if (stripped.len() >= 4 && &stripped[0..4] == b"fLaC") || ext == "flac" {
        return super::flac::decode_flac_bytes(&bytes, path);
    }
    if super::mp3_dec::looks_like_mp3_bytes(&bytes) {
        let (_, _, _, _, clean_frames) = super::mp3_cd::verify_mp3_bytes(&bytes)
            .map_err(|e| format!("Invalid MP3 audio input {}: {e}", path.display()))?;
        return super::mp3_dec::decode_mp3_bytes(clean_frames, path);
    }
    if matches!(ext.as_str(), "pcm" | "raw" | "cdda") {
        if bytes.len() < 4 || bytes.len() % 4 != 0 {
            return Err(format!(
                "Raw CD-DA PCM file {} must be a non-empty multiple of 4 bytes (16-bit stereo)",
                path.display()
            ));
        }
        let mut samples = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.chunks_exact(2) {
            let s = i16::from_le_bytes([chunk[0], chunk[1]]);
            samples.push(f32::from(s) / 32768.0);
        }
        return Ok(DecodedPcm {
            sample_rate: CDDA_SAMPLE_RATE,
            channels: CDDA_CHANNELS,
            samples,
        });
    }
    Err(format!(
        "Unsupported or invalid audio file {} (expected RIFF WAVE, FLAC, MP3, or raw 16-bit 44.1kHz stereo PCM)",
        path.display()
    ))
}

/// Decode RIFF/WAVE bytes into normalized floating-point interleaved samples.
pub fn decode_wav_bytes(bytes: &[u8], path: &Path) -> Result<DecodedPcm, String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("{} is not a valid RIFF WAVE file", path.display()));
    }
    let mut pos = 12usize;
    let mut fmt_tag = 0u16;
    let mut channels = 0usize;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            return Err(format!(
                "Truncated WAV chunk {:?} in {}",
                String::from_utf8_lossy(id),
                path.display()
            ));
        }
        let body = &bytes[pos..pos + size];
        if id == b"fmt " {
            if body.len() < 16 {
                return Err(format!("Malformed WAV fmt chunk in {}", path.display()));
            }
            fmt_tag = u16::from_le_bytes([body[0], body[1]]);
            channels = usize::from(u16::from_le_bytes([body[2], body[3]]));
            sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            bits_per_sample = u16::from_le_bytes([body[14], body[15]]);
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): read real SubFormat tag from bytes 24..26.
            if fmt_tag == 0xFFFE && body.len() >= 40 {
                fmt_tag = u16::from_le_bytes([body[24], body[25]]);
            }
        } else if id == b"data" {
            data_slice = Some(body);
        }
        pos += size + (size & 1);
    }

    if channels == 0 || sample_rate == 0 {
        return Err(format!("WAV file {} is missing fmt chunk", path.display()));
    }
    let data =
        data_slice.ok_or_else(|| format!("WAV file {} is missing data chunk", path.display()))?;
    if data.is_empty() {
        return Err(format!("WAV file {} has empty audio data", path.display()));
    }

    let samples = match (fmt_tag, bits_per_sample) {
        (1, 8) => data
            .iter()
            .map(|&b| (f32::from(b) - 128.0) / 128.0)
            .collect(),
        (1, 16) => {
            if data.len() % (2 * channels) != 0 {
                return Err(format!("Misaligned 16-bit WAV data in {}", path.display()));
            }
            data.chunks_exact(2)
                .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                .collect()
        }
        (1, 24) => {
            if data.len() % (3 * channels) != 0 {
                return Err(format!("Misaligned 24-bit WAV data in {}", path.display()));
            }
            data.chunks_exact(3)
                .map(|c| {
                    let sign = if c[2] & 0x80 != 0 { 0xFF } else { 0x00 };
                    let v = i32::from_le_bytes([c[0], c[1], c[2], sign]);
                    (v as f64 / 8_388_608.0) as f32
                })
                .collect()
        }
        (1, 32) => {
            if data.len() % (4 * channels) != 0 {
                return Err(format!("Misaligned 32-bit WAV data in {}", path.display()));
            }
            data.chunks_exact(4)
                .map(|c| {
                    let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    (v as f64 / 2_147_483_648.0) as f32
                })
                .collect()
        }
        (3, 32) => {
            if data.len() % (4 * channels) != 0 {
                return Err(format!("Misaligned float32 WAV data in {}", path.display()));
            }
            data.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(-1.0, 1.0))
                .collect()
        }
        _ => {
            return Err(format!(
                "Unsupported WAV encoding (format={fmt_tag}, bits={bits_per_sample}) in {}",
                path.display()
            ));
        }
    };

    Ok(DecodedPcm {
        sample_rate,
        channels,
        samples,
    })
}

/// Convert any decoded PCM audio buffer to stereo at `target_rate` Hz using
/// deterministic windowed-sinc resampling when rates differ.
pub fn resample_to_stereo(pcm: &DecodedPcm, target_rate: u32) -> Vec<[f32; 2]> {
    let src_frames = pcm.samples.len() / pcm.channels.max(1);
    if src_frames == 0 {
        return Vec::new();
    }

    // Fold channels to stereo first (mono -> L=R, stereo -> L/R, 5.1/multi -> ITU fold).
    let mut stereo = Vec::with_capacity(src_frames);
    for f in 0..src_frames {
        let base = f * pcm.channels;
        let (l, r) = match pcm.channels {
            1 => {
                let s = pcm.samples[base];
                (s, s)
            }
            2 => (pcm.samples[base], pcm.samples[base + 1]),
            3..=5 => {
                let c = pcm.samples[base + 2] * 0.707_106_77;
                (pcm.samples[base] + c, pcm.samples[base + 1] + c)
            }
            _ => {
                let c = pcm.samples[base + 2] * 0.707_106_77;
                let ls = pcm.samples[base + 4] * 0.707_106_77;
                let rs = pcm.samples[base + 5] * 0.707_106_77;
                (
                    (pcm.samples[base] + c + ls) * 0.7,
                    (pcm.samples[base + 1] + c + rs) * 0.7,
                )
            }
        };
        stereo.push([l.clamp(-1.0, 1.0), r.clamp(-1.0, 1.0)]);
    }

    if pcm.sample_rate == target_rate {
        return stereo;
    }

    let ratio = f64::from(target_rate) / f64::from(pcm.sample_rate);
    let dst_frames = ((src_frames as f64) * ratio).round().max(1.0) as usize;
    let step = f64::from(pcm.sample_rate) / f64::from(target_rate);
    let mut out = Vec::with_capacity(dst_frames);

    // 8-tap Hann-windowed sinc interpolation (high quality, deterministic, pure Rust).
    const HALF_TAPS: isize = 4;
    let cutoff = ratio.min(1.0);
    for i in 0..dst_frames {
        let pos = (i as f64) * step;
        let center = pos.floor() as isize;
        let mut acc_l = 0.0f64;
        let mut acc_r = 0.0f64;
        let mut norm = 0.0f64;
        for tap in (center - HALF_TAPS + 1)..=(center + HALF_TAPS) {
            let idx = tap.clamp(0, (src_frames - 1) as isize) as usize;
            let dx = pos - (tap as f64);
            let x = dx * std::f64::consts::PI * cutoff;
            let sinc = if x.abs() < 1e-9 {
                cutoff
            } else {
                (x.sin() / x) * cutoff
            };
            let w_arg = (dx / (HALF_TAPS as f64) + 1.0) * std::f64::consts::PI;
            let window = 0.5 * (1.0 - w_arg.cos());
            let coeff = sinc * window;
            acc_l += f64::from(stereo[idx][0]) * coeff;
            acc_r += f64::from(stereo[idx][1]) * coeff;
            norm += coeff;
        }
        let inv = if norm.abs() > 1e-9 { 1.0 / norm } else { 1.0 };
        out.push([
            (acc_l * inv).clamp(-1.0, 1.0) as f32,
            (acc_r * inv).clamp(-1.0, 1.0) as f32,
        ]);
    }
    out
}

/// Convert CD-DA frame count (75 frames/sec) into Red Book `MM:SS:FF`.
pub fn frames_to_msf(frames: u64) -> String {
    let total_secs = frames / CDDA_FRAMES_PER_SECOND;
    let ff = frames % CDDA_FRAMES_PER_SECOND;
    let mm = total_secs / 60;
    let ss = total_secs % 60;
    format!("{mm:02}:{ss:02}:{ff:02}")
}

/// Parse Red Book `MM:SS:FF` back to CD-DA frames.
pub fn msf_to_frames(msf: &str) -> Result<u64, String> {
    let parts: Vec<&str> = msf.trim().split(':').collect();
    if parts.len() != 3 {
        return Err(format!("Invalid CD-DA MSF timestamp {msf:?}"));
    }
    let mm: u64 = parts[0]
        .parse()
        .map_err(|_| format!("Invalid MSF minutes in {msf:?}"))?;
    let ss: u64 = parts[1]
        .parse()
        .map_err(|_| format!("Invalid MSF seconds in {msf:?}"))?;
    let ff: u64 = parts[2]
        .parse()
        .map_err(|_| format!("Invalid MSF frames in {msf:?}"))?;
    if ss >= 60 || ff >= 75 {
        return Err(format!("Out-of-range CD-DA MSF timestamp {msf:?}"));
    }
    Ok((mm * 60 + ss) * CDDA_FRAMES_PER_SECOND + ff)
}

fn sanitize_cue_quote(s: &str) -> String {
    s.replace('"', "'")
        .replace(['\r', '\n'], " ")
        .trim()
        .to_owned()
}

/// Compute Red Book CD-Text CRC-16 (CRC-16/X.25 / CCITT inverted checkword over 16 bytes).
pub fn cdtext_crc16(pack16: &[u8; 16]) -> u16 {
    let mut crc: u16 = 0;
    for &b in pack16 {
        crc ^= u16::from(b) << 8;
        for _ in 0..8 {
            if crc & 0x8000 != 0 {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
        }
    }
    !crc
}

fn append_cdtext_packs(packs: &mut Vec<[u8; 18]>, pack_type: u8, items: &[String], seq: &mut u8) {
    let mut buf = [0u8; 12];
    let mut pos = 0usize;
    let mut current_track: u8 = 0;
    let mut char_pos: u8 = 0;

    for (idx, text) in items.iter().enumerate() {
        let track_id = idx as u8;
        let bytes = text.as_bytes();
        let mut item_char_idx = 0usize;
        for &b in bytes.iter().chain(std::iter::once(&0u8)) {
            if pos == 0 {
                current_track = track_id;
                char_pos = (item_char_idx.min(15)) as u8;
            }
            buf[pos] = if b == 0 || (0x20..=0x7E).contains(&b) {
                b
            } else {
                b'?'
            };
            pos += 1;
            item_char_idx += 1;
            if pos == 12 {
                let mut header_and_body = [0u8; 16];
                header_and_body[0] = pack_type;
                header_and_body[1] = current_track;
                header_and_body[2] = *seq;
                header_and_body[3] = char_pos & 0x0F;
                header_and_body[4..16].copy_from_slice(&buf);
                let crc = cdtext_crc16(&header_and_body);
                let mut pack = [0u8; 18];
                pack[0..16].copy_from_slice(&header_and_body);
                pack[16..18].copy_from_slice(&crc.to_be_bytes());
                packs.push(pack);
                *seq = seq.wrapping_add(1);
                buf = [0u8; 12];
                pos = 0;
            }
        }
    }
    if pos > 0 {
        let mut header_and_body = [0u8; 16];
        header_and_body[0] = pack_type;
        header_and_body[1] = current_track;
        header_and_body[2] = *seq;
        header_and_body[3] = char_pos & 0x0F;
        header_and_body[4..16].copy_from_slice(&buf);
        let crc = cdtext_crc16(&header_and_body);
        let mut pack = [0u8; 18];
        pack[0..16].copy_from_slice(&header_and_body);
        pack[16..18].copy_from_slice(&crc.to_be_bytes());
        packs.push(pack);
        *seq = seq.wrapping_add(1);
    }
}

/// Build a valid binary Red Book CD-Text file (18-byte packs with CRC-16 checkwords).
pub fn build_cdtext_binary(spec: &CddaMasterSpec) -> Vec<u8> {
    let mut packs: Vec<[u8; 18]> = Vec::new();
    let mut seq = 0u8;

    let mut titles = Vec::with_capacity(1 + spec.tracks.len());
    titles.push(sanitize_cue_quote(&spec.album_title));
    for tr in &spec.tracks {
        titles.push(sanitize_cue_quote(&tr.title));
    }
    append_cdtext_packs(&mut packs, 0x80, &titles, &mut seq);
    let title_packs = packs.len() as u8;

    let mut performers = Vec::with_capacity(1 + spec.tracks.len());
    performers.push(sanitize_cue_quote(&spec.album_performer));
    for tr in &spec.tracks {
        performers.push(sanitize_cue_quote(&tr.performer));
    }
    let before_perf = packs.len();
    append_cdtext_packs(&mut packs, 0x81, &performers, &mut seq);
    let perf_packs = (packs.len() - before_perf) as u8;

    // Size Info packs (0x8F, 3 packs of 12 bytes = 36-byte SizeInfo block).
    let mut size_info = [0u8; 36];
    size_info[0] = 0x01; // ISO-8859-1 / ASCII character code
    size_info[1] = 1; // first track number
    size_info[2] = spec.tracks.len().min(99) as u8; // last track number
    size_info[3] = 0; // mode2 / copyright
    size_info[4] = title_packs; // count of 0x80 packs
    size_info[5] = perf_packs; // count of 0x81 packs
    size_info[19] = 3; // count of 0x8F packs
    size_info[20] = seq.wrapping_add(2); // last sequence number of block 0
    size_info[28] = 0x09; // language code: English

    for part in 0..3u8 {
        let mut h = [0u8; 16];
        h[0] = 0x8F;
        h[1] = part;
        h[2] = seq;
        h[3] = 0;
        let off = usize::from(part) * 12;
        h[4..16].copy_from_slice(&size_info[off..off + 12]);
        let crc = cdtext_crc16(&h);
        let mut pack = [0u8; 18];
        pack[0..16].copy_from_slice(&h);
        pack[16..18].copy_from_slice(&crc.to_be_bytes());
        packs.push(pack);
        seq = seq.wrapping_add(1);
    }

    let mut out = Vec::with_capacity(packs.len() * 18);
    for p in packs {
        out.extend_from_slice(&p);
    }
    out
}

/// Master a Red Book Audio CD-DA image (`.bin` + `.cue` + optional `.cdt`) from real audio inputs.
pub fn master_audio_cdda(
    spec: &CddaMasterSpec,
    cue_output_path: &Path,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<CddaMasterReceipt, String> {
    reject_path_traversal(cue_output_path, "output")?;
    if spec.tracks.is_empty() {
        return Err("Audio CD-DA mastering requires at least one audio track".to_owned());
    }
    if spec.tracks.len() > 99 {
        return Err(format!(
            "Red Book Audio CD-DA supports at most 99 tracks (got {})",
            spec.tracks.len()
        ));
    }
    if let Some(cat) = &spec.catalog {
        if cat.len() != 13 || !cat.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!(
                "CD-DA CATALOG must be exactly 13 ASCII digits, got {cat:?}"
            ));
        }
    }
    for (idx, tr) in spec.tracks.iter().enumerate() {
        reject_path_traversal(&tr.source_path, "source")?;
        if tr.pregap_frames > MAX_CDDA_DISC_FRAMES {
            return Err(format!(
                "Track {} pregap_frames ({}) exceeds Red Book CD-DA maximum ({MAX_CDDA_DISC_FRAMES} frames)",
                idx + 1,
                tr.pregap_frames
            ));
        }
        if let Some(isrc) = &tr.isrc {
            if isrc.len() != 12 || !isrc.bytes().all(|b| b.is_ascii_alphanumeric()) {
                return Err(format!(
                    "Track {} ISRC must be 12 alphanumeric characters, got {isrc:?}",
                    idx + 1
                ));
            }
        }
    }

    let cue_path = if cue_output_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("cue"))
    {
        cue_output_path.to_path_buf()
    } else {
        cue_output_path.with_extension("cue")
    };
    let bin_path = cue_path.with_extension("bin");
    let cdt_sibling = cue_path.with_extension("cdt");
    let cdt_path = if spec.write_cdtext_binary {
        Some(cdt_sibling.clone())
    } else {
        None
    };

    let mut guarded_outputs = vec![
        cue_output_path.to_path_buf(),
        cue_path.clone(),
        bin_path.clone(),
        cdt_sibling,
    ];
    guarded_outputs.dedup();

    // Check output and all .cue/.bin/.cdt siblings against every track source and pre-existing paths
    // (including dangling symlinks, valid symlinks, and hardlinks) BEFORE touching disk.
    for out_p in &guarded_outputs {
        for tr in &spec.tracks {
            reject_output_source_collision(out_p, &tr.source_path, "Output path")?;
        }
    }
    for out_p in &guarded_outputs {
        reject_existing_output_path(out_p, "Output path")?;
    }

    let mut stager = AtomicFileStager::new();
    for out_p in &guarded_outputs {
        stager.guard_sibling(out_p.clone())?;
    }
    if let Some(parent) = cue_path.parent() {
        if !parent.as_os_str().is_empty() {
            stager.ensure_parent_dir(parent)?;
        }
    }

    let tmp_bin_path = stager.stage(bin_path.clone())?;
    let tmp_cdt_path = match cdt_path.as_ref() {
        Some(p) => Some(stager.stage(p.clone())?),
        None => None,
    };
    let tmp_cue_path = stager.stage(cue_path.clone())?;

    let mut bin_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_bin_path)
        .map_err(|e| {
            format!(
                "Cannot create staged CD-DA bin {}: {e}",
                tmp_bin_path.display()
            )
        })?;
    let mut bin_hasher = Sha256::new();
    let mut cue_text = String::new();

    if let Some(cat) = &spec.catalog {
        cue_text.push_str(&format!("CATALOG {cat}\n"));
    }
    if let Some(genre) = &spec.genre {
        if !genre.trim().is_empty() {
            cue_text.push_str(&format!("REM GENRE \"{}\"\n", sanitize_cue_quote(genre)));
        }
    }
    if let Some(date) = &spec.date {
        if !date.trim().is_empty() {
            cue_text.push_str(&format!("REM DATE {}\n", sanitize_cue_quote(date)));
        }
    }
    if let Some(cdt) = &cdt_path {
        let cdt_name = cdt
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("cdtext.cdt");
        cue_text.push_str(&format!("CDTEXTFILE \"{cdt_name}\"\n"));
    }
    if !spec.album_performer.trim().is_empty() {
        cue_text.push_str(&format!(
            "PERFORMER \"{}\"\n",
            sanitize_cue_quote(&spec.album_performer)
        ));
    }
    if !spec.album_title.trim().is_empty() {
        cue_text.push_str(&format!(
            "TITLE \"{}\"\n",
            sanitize_cue_quote(&spec.album_title)
        ));
    }
    if let Some(sw) = &spec.songwriter {
        if !sw.trim().is_empty() {
            cue_text.push_str(&format!("SONGWRITER \"{}\"\n", sanitize_cue_quote(sw)));
        }
    }
    let bin_name = bin_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("audio.bin");
    cue_text.push_str(&format!("FILE \"{bin_name}\" BINARY\n"));

    let total_tracks = spec.tracks.len() as u64;
    let mut cumulative_frames = 0u64;
    let mut track_receipts = Vec::with_capacity(spec.tracks.len());

    for (idx, tr) in spec.tracks.iter().enumerate() {
        let track_num = (idx + 1) as u8;
        on_progress("mastering_cdda", idx as u64, total_tracks);

        let decoded = decode_audio_file(&tr.source_path)?;
        let stereo = resample_to_stereo(&decoded, CDDA_SAMPLE_RATE);
        if stereo.is_empty() {
            return Err(format!(
                "Track {track_num} ({}) produced zero audio samples",
                tr.source_path.display()
            ));
        }

        // Write pregap silence frames inside the binary stream for tracks > 1 when requested.
        let index00_frame = cumulative_frames;
        if idx > 0 && tr.pregap_frames > 0 {
            let zero_frame = [0u8; CDDA_FRAME_BYTES];
            for _ in 0..tr.pregap_frames {
                bin_file
                    .write_all(&zero_frame)
                    .map_err(|e| format!("Write CD-DA pregap: {e}"))?;
                bin_hasher.update(&zero_frame);
            }
            cumulative_frames += tr.pregap_frames;
        }

        let start_frame = cumulative_frames;
        let raw_pcm_bytes = stereo.len() * 4;
        let frame_count = raw_pcm_bytes.div_ceil(CDDA_FRAME_BYTES) as u64;
        let padded_bytes = (frame_count as usize) * CDDA_FRAME_BYTES;
        let mut track_buf = vec![0u8; padded_bytes];
        let mut peak_sample = 0u16;

        for (i, &[l, r]) in stereo.iter().enumerate() {
            let li = (f64::from(l) * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
            let ri = (f64::from(r) * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
            peak_sample = peak_sample.max(li.unsigned_abs()).max(ri.unsigned_abs());
            let off = i * 4;
            track_buf[off..off + 2].copy_from_slice(&li.to_le_bytes());
            track_buf[off + 2..off + 4].copy_from_slice(&ri.to_le_bytes());
        }

        bin_file
            .write_all(&track_buf)
            .map_err(|e| format!("Write CD-DA track {track_num}: {e}"))?;
        bin_hasher.update(&track_buf);
        let track_sha = format!("{:x}", Sha256::digest(&track_buf));
        cumulative_frames += frame_count;
        if cumulative_frames > MAX_CDDA_DISC_FRAMES {
            return Err(format!(
                "Total Audio CD-DA length ({cumulative_frames} frames) exceeds Red Book 99:59:74 limit ({MAX_CDDA_DISC_FRAMES} frames)"
            ));
        }

        let index01_msf = frames_to_msf(start_frame);
        cue_text.push_str(&format!("  TRACK {track_num:02} AUDIO\n"));
        if !tr.title.trim().is_empty() {
            cue_text.push_str(&format!(
                "    TITLE \"{}\"\n",
                sanitize_cue_quote(&tr.title)
            ));
        }
        if !tr.performer.trim().is_empty() {
            cue_text.push_str(&format!(
                "    PERFORMER \"{}\"\n",
                sanitize_cue_quote(&tr.performer)
            ));
        }
        if let Some(sw) = &tr.songwriter {
            if !sw.trim().is_empty() {
                cue_text.push_str(&format!("    SONGWRITER \"{}\"\n", sanitize_cue_quote(sw)));
            }
        }
        if let Some(isrc) = &tr.isrc {
            cue_text.push_str(&format!("    ISRC {isrc}\n"));
        }
        if idx == 0 && tr.pregap_frames > 0 {
            cue_text.push_str(&format!("    PREGAP {}\n", frames_to_msf(tr.pregap_frames)));
        } else if idx > 0 && tr.pregap_frames > 0 {
            cue_text.push_str(&format!("    INDEX 00 {}\n", frames_to_msf(index00_frame)));
        }
        cue_text.push_str(&format!("    INDEX 01 {index01_msf}\n"));

        track_receipts.push(CddaTrackReceipt {
            track_number: track_num,
            title: sanitize_cue_quote(&tr.title),
            performer: sanitize_cue_quote(&tr.performer),
            start_frame,
            index01_msf,
            pregap_frames: tr.pregap_frames,
            frame_count,
            byte_len: padded_bytes as u64,
            duration_ms: (frame_count * 1000) / CDDA_FRAMES_PER_SECOND,
            sha256: track_sha,
            peak_sample,
        });
    }

    bin_file
        .flush()
        .map_err(|e| format!("Flush CD-DA bin: {e}"))?;
    drop(bin_file);
    let bin_sha256 = format!("{:x}", bin_hasher.finalize());

    let cdt_sha256 = if let Some(ref tmp_cdt) = tmp_cdt_path {
        let cdt_bytes = build_cdtext_binary(spec);
        let mut cdt_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(tmp_cdt)
            .map_err(|e| format!("Cannot create staged CD-Text {}: {e}", tmp_cdt.display()))?;
        cdt_file
            .write_all(&cdt_bytes)
            .and_then(|()| cdt_file.flush())
            .map_err(|e| format!("Cannot write staged CD-Text {}: {e}", tmp_cdt.display()))?;
        Some(format!("{:x}", Sha256::digest(&cdt_bytes)))
    } else {
        None
    };

    let mut cue_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_cue_path)
        .map_err(|e| {
            format!(
                "Cannot create staged CUE sheet {}: {e}",
                tmp_cue_path.display()
            )
        })?;
    cue_file
        .write_all(cue_text.as_bytes())
        .and_then(|()| cue_file.flush())
        .map_err(|e| {
            format!(
                "Cannot write staged CUE sheet {}: {e}",
                tmp_cue_path.display()
            )
        })?;
    drop(cue_file);
    let cue_sha256 = format!("{:x}", Sha256::digest(cue_text.as_bytes()));

    // Atomically move BIN -> CDT -> CUE into place only after all outputs succeeded.
    stager.commit()?;

    on_progress("mastering_cdda", total_tracks, total_tracks);

    Ok(CddaMasterReceipt {
        cue_path,
        bin_path,
        cdt_path,
        album_title: sanitize_cue_quote(&spec.album_title),
        album_performer: sanitize_cue_quote(&spec.album_performer),
        total_frames: cumulative_frames,
        total_bytes: cumulative_frames * CDDA_FRAME_BYTES as u64,
        duration_ms: (cumulative_frames * 1000) / CDDA_FRAMES_PER_SECOND,
        bin_sha256,
        cue_sha256,
        cdt_sha256,
        tracks: track_receipts,
    })
}

/// Independently parse and verify a Red Book Audio CD-DA `.cue` + `.bin` (+ optional `.cdt`).
pub fn verify_cdda_cue(cue_path: &Path) -> Result<VerifiedCddaReport, String> {
    let text = fs::read_to_string(cue_path)
        .map_err(|e| format!("Cannot read CUE file {}: {e}", cue_path.display()))?;
    let cue_sha256 = format!("{:x}", Sha256::digest(text.as_bytes()));
    let base_dir = cue_path.parent().unwrap_or_else(|| Path::new("."));

    let mut bin_name: Option<String> = None;
    let mut cdt_name: Option<String> = None;
    let mut track_indices: Vec<(u8, u64)> = Vec::new();
    let mut current_track: Option<u8> = None;

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("FILE ") {
            if let Some(start) = rest.find('"') {
                if let Some(end) = rest[start + 1..].find('"') {
                    bin_name = Some(rest[start + 1..start + 1 + end].to_owned());
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("CDTEXTFILE ") {
            if let Some(start) = rest.find('"') {
                if let Some(end) = rest[start + 1..].find('"') {
                    cdt_name = Some(rest[start + 1..start + 1 + end].to_owned());
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("TRACK ") {
            let mut parts = rest.split_whitespace();
            let num: u8 = parts
                .next()
                .ok_or("Missing track number in CUE")?
                .parse()
                .map_err(|_| "Invalid track number in CUE")?;
            let kind = parts.next().unwrap_or("");
            if !kind.eq_ignore_ascii_case("AUDIO") {
                return Err(format!("Track {num:02} is not AUDIO ({kind})"));
            }
            current_track = Some(num);
        } else if let Some(rest) = trimmed.strip_prefix("INDEX 01 ") {
            let track = current_track.ok_or("INDEX 01 appeared before TRACK in CUE")?;
            let frames = msf_to_frames(rest)?;
            if let Some(&(_, prev)) = track_indices.last() {
                if frames < prev {
                    return Err(format!(
                        "Track {track:02} INDEX 01 ({frames}) precedes previous track ({prev})"
                    ));
                }
            }
            track_indices.push((track, frames));
        }
    }

    let bin_file_name = bin_name.ok_or("CUE sheet missing FILE ... BINARY declaration")?;
    let bin_path = resolve_contained_cue_reference(base_dir, &bin_file_name, "FILE")?;
    if track_indices.is_empty() {
        return Err("CUE sheet contains no AUDIO tracks with INDEX 01".to_owned());
    }
    let bin_meta = fs::metadata(&bin_path)
        .map_err(|e| format!("Referenced BIN file {} missing: {e}", bin_path.display()))?;
    let total_bytes = bin_meta.len();
    if total_bytes == 0 || total_bytes % CDDA_FRAME_BYTES as u64 != 0 {
        return Err(format!(
            "CD-DA BIN file {} size {total_bytes} is not a non-empty multiple of 2,352 bytes",
            bin_path.display()
        ));
    }
    let total_frames = total_bytes / CDDA_FRAME_BYTES as u64;
    if let Some(&(last_track, last_start)) = track_indices.last() {
        if last_start >= total_frames {
            return Err(format!(
                "Track {last_track:02} INDEX 01 frame {last_start} exceeds BIN total frames {total_frames}"
            ));
        }
    }

    let bin_sha256 = super::iso_udf::sha256_file(&bin_path)?;

    let mut cdt_path = None;
    let mut cdt_packs_verified = 0usize;
    if let Some(cdt_rel) = cdt_name {
        let p = resolve_contained_cue_reference(base_dir, &cdt_rel, "CDTEXTFILE")?;
        let cdt_bytes = fs::read(&p)
            .map_err(|e| format!("Referenced CDTEXTFILE {} missing: {e}", p.display()))?;
        if cdt_bytes.is_empty() || cdt_bytes.len() % 18 != 0 {
            return Err(format!(
                "CD-Text file {} size {} is not a multiple of 18-byte packs",
                p.display(),
                cdt_bytes.len()
            ));
        }
        for (i, pack) in cdt_bytes.chunks_exact(18).enumerate() {
            let head: [u8; 16] = pack[0..16].try_into().unwrap();
            let stored = u16::from_be_bytes([pack[16], pack[17]]);
            let expected = cdtext_crc16(&head);
            if stored != expected {
                return Err(format!(
                    "CD-Text pack {i} CRC mismatch: stored 0x{stored:04X}, expected 0x{expected:04X}"
                ));
            }
            cdt_packs_verified += 1;
        }
        cdt_path = Some(p);
    }

    Ok(VerifiedCddaReport {
        cue_path: cue_path.to_path_buf(),
        bin_path,
        cdt_path,
        track_count: track_indices.len(),
        total_frames,
        total_bytes,
        bin_sha256,
        cue_sha256,
        cdt_packs_verified,
        verified: true,
    })
}

/// Parse a verified Red Book `.cue` sheet into MMC-6 Session-At-Once track descriptors.
pub fn parse_cdda_cue_burn_plan(
    cue_path: &Path,
) -> Result<
    (
        VerifiedCddaReport,
        Vec<disc_os_ffi::optical_burn::CddaCueTrackEntry>,
    ),
    String,
> {
    let report = verify_cdda_cue(cue_path)?;
    let text = fs::read_to_string(cue_path)
        .map_err(|e| format!("Cannot read CUE file {}: {e}", cue_path.display()))?;

    let mut entries: Vec<disc_os_ffi::optical_burn::CddaCueTrackEntry> = Vec::new();
    let mut cur_track: Option<u8> = None;
    let mut cur_pregap: u64 = 0;
    let mut cur_idx00: Option<u64> = None;

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("TRACK ") {
            let mut parts = rest.split_whitespace();
            let num: u8 = parts
                .next()
                .ok_or("Missing track number in CUE")?
                .parse()
                .map_err(|_| "Invalid track number in CUE")?;
            cur_track = Some(num);
            cur_pregap = if entries.is_empty() {
                DEFAULT_PREGAP_FRAMES
            } else {
                0
            };
            cur_idx00 = None;
        } else if let Some(rest) = trimmed.strip_prefix("PREGAP ") {
            cur_pregap = msf_to_frames(rest)?;
        } else if let Some(rest) = trimmed.strip_prefix("INDEX 00 ") {
            cur_idx00 = Some(msf_to_frames(rest)?);
        } else if let Some(rest) = trimmed.strip_prefix("INDEX 01 ") {
            let track_number = cur_track.ok_or("INDEX 01 before TRACK in CUE")?;
            let index01_frame = msf_to_frames(rest)?;
            let pregap_frames = if let Some(idx00) = cur_idx00 {
                index01_frame.saturating_sub(idx00)
            } else {
                cur_pregap
            };
            entries.push(disc_os_ffi::optical_burn::CddaCueTrackEntry {
                track_number,
                index00_frame: cur_idx00,
                index01_frame,
                pregap_frames,
            });
        }
    }

    if entries.is_empty() {
        return Err("CUE sheet contains no burnable AUDIO tracks".to_owned());
    }
    Ok((report, entries))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cue_reference_escape_rejects_subpaths_backslashes_and_symlinks() {
        assert!(reject_cue_reference_escape("album.bin", "FILE").is_ok());
        for bad in [
            "",
            "   ",
            ".",
            "..",
            "sub/track.bin",
            "a/b/c.bin",
            "..\\..\\escape.bin",
            "sub\\track.bin",
            "/etc/passwd",
            "C:track.bin",
            "bad\0name.bin",
        ] {
            assert!(
                reject_cue_reference_escape(bad, "FILE").is_err(),
                "expected reject_cue_reference_escape to reject {bad:?}"
            );
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let root =
                std::env::temp_dir().join(format!("cue-symlink-unit-{}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            let cue_dir = root.join("cue");
            fs::create_dir_all(&cue_dir).unwrap();
            let outside = root.join("outside.bin");
            fs::write(&outside, vec![0u8; CDDA_FRAME_BYTES]).unwrap();
            let link = cue_dir.join("escaped.bin");
            symlink(&outside, &link).unwrap();
            let err = resolve_contained_cue_reference(&cue_dir, "escaped.bin", "FILE").unwrap_err();
            assert!(
                err.contains("symbolic link"),
                "expected symlink rejection, got: {err}"
            );
            let _ = fs::remove_dir_all(&root);
        }
    }
}
