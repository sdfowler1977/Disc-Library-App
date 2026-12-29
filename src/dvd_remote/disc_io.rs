//! Universal optical disc medium access: extracted directories, ISO 9660 /
//! Joliet / UDF 1.02 / UDF 2.50 disc images, and physical optical drives.
//!
//! All image parsing is pure Rust with bounded directory depth and bounded
//! extent reads so large DVD-9 and UHD Blu-ray images open in milliseconds
//! without reading payload streams until playback requests a sector range.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const SECTOR_SIZE: u64 = 2048;
const MAX_DIR_DEPTH: usize = 64;
const MAX_DIR_EXTENT_BYTES: u64 = 32 * 1024 * 1024;
const MAX_METADATA_FILE_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SourceKind {
    Directory,
    IsoImage,
    OpticalDrive,
}

impl SourceKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            SourceKind::Directory => "directory",
            SourceKind::IsoImage => "iso_image",
            SourceKind::OpticalDrive => "optical_drive",
        }
    }
}

#[derive(Clone, Debug)]
struct ImageFileEntry {
    /// Stored extents as `(byte_offset_in_image, byte_len)` or inline UDF data.
    extents: ImagePayloadLoc,
    size_bytes: u64,
}

#[derive(Clone, Debug)]
enum ImagePayloadLoc {
    Extents(Vec<(u64, u64)>),
    Inline(Vec<u8>),
}

#[derive(Clone, Debug)]
pub(crate) struct DiscMedium {
    source: PathBuf,
    kind: SourceKind,
    volume_label: Option<String>,
    /// For directory/drive sources: base directory (`root`) and whether the user
    /// pointed directly at `VIDEO_TS` or `BDMV`.
    dir_root: Option<PathBuf>,
    direct_subdir: Option<&'static str>,
    /// For ISO/IMG sources: normalized uppercase path (e.g. `"VIDEO_TS/VIDEO_TS.IFO"`)
    /// to its exact image extents.
    image_files: BTreeMap<String, ImageFileEntry>,
}

impl DiscMedium {
    pub(crate) fn open(raw_source: &Path) -> Result<Self, String> {
        let raw_str = raw_source.to_string_lossy();
        if let Some(resolved) = resolve_optical_drive_spec(raw_str.as_ref())? {
            return Self::open_directory(&resolved.root, SourceKind::OpticalDrive, resolved.label);
        }

        if raw_source.is_dir() {
            let (kind, label) = detect_mounted_optical_drive(raw_source);
            return Self::open_directory(raw_source, kind, label);
        }

        if raw_source.is_file() {
            return Self::open_image(raw_source);
        }

        Err(format!("{} holds no disc structure", raw_source.display()))
    }

    fn open_directory(
        source: &Path,
        kind: SourceKind,
        volume_label: Option<String>,
    ) -> Result<Self, String> {
        let canonical = fs::canonicalize(source).unwrap_or_else(|_| source.to_path_buf());
        let direct_subdir =
            if !canonical.join("VIDEO_TS").is_dir() && canonical.join("VIDEO_TS.IFO").is_file() {
                Some("VIDEO_TS")
            } else if !canonical.join("BDMV").is_dir()
                && (canonical.join("PLAYLIST").is_dir()
                    || canonical.join("CLIPINF").is_dir()
                    || canonical.join("STREAM").is_dir())
            {
                Some("BDMV")
            } else {
                None
            };
        Ok(Self {
            source: canonical.clone(),
            kind,
            volume_label,
            dir_root: Some(canonical),
            direct_subdir,
            image_files: BTreeMap::new(),
        })
    }

    fn open_image(path: &Path) -> Result<Self, String> {
        let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let mut file = File::open(&canonical)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("failed to inspect {}: {e}", path.display()))?
            .len();
        if file_len < 17 * SECTOR_SIZE {
            return Err(format!("{} holds no disc structure", path.display()));
        }

        let mut files: BTreeMap<String, ImageFileEntry> = BTreeMap::new();
        let mut volume_label: Option<String> = None;
        let mut recognized = false;

        // Parse ISO 9660 / Joliet volume descriptors first.
        if let Ok((iso_label, iso_files)) = parse_iso9660_image(&mut file, file_len) {
            recognized = true;
            if iso_label.as_deref().is_some_and(|s| !s.is_empty()) {
                volume_label = iso_label;
            }
            for (k, v) in iso_files {
                files.insert(k, v);
            }
        }

        // Parse UDF 1.02 / UDF 2.50 (overrides ISO 9660 names when both exist in a bridge).
        if let Ok((udf_label, udf_files)) = parse_udf_image(&mut file, file_len) {
            recognized = true;
            if udf_label.as_deref().is_some_and(|s| !s.is_empty()) {
                volume_label = udf_label;
            }
            for (k, v) in udf_files {
                files.insert(k, v);
            }
        }

        if !recognized {
            return Err(format!("{} holds no disc structure", path.display()));
        }

        Ok(Self {
            source: canonical,
            kind: SourceKind::IsoImage,
            volume_label,
            dir_root: None,
            direct_subdir: None,
            image_files: files,
        })
    }

    pub(crate) fn source(&self) -> &Path {
        &self.source
    }

    pub(crate) fn source_kind(&self) -> SourceKind {
        self.kind
    }

    pub(crate) fn volume_label(&self) -> Option<&str> {
        self.volume_label.as_deref()
    }

    /// Physical path on disk for directory/drive sources, or `<image>::<subdir>` for images.
    pub(crate) fn structure_root(&self, subdir: &str) -> PathBuf {
        if let Some(ref root) = self.dir_root {
            if self
                .direct_subdir
                .is_some_and(|s| s.eq_ignore_ascii_case(subdir))
            {
                root.clone()
            } else {
                let candidate = root.join(subdir);
                if candidate.is_dir() {
                    candidate
                } else {
                    root.clone()
                }
            }
        } else {
            PathBuf::from(format!("{}::{}", self.source.display(), subdir))
        }
    }

    pub(crate) fn has_dvd(&self) -> bool {
        self.has_file("VIDEO_TS/VIDEO_TS.IFO")
    }

    pub(crate) fn has_bluray(&self) -> bool {
        self.has_file("BDMV/index.bdmv")
            || !self.list_files("BDMV/PLAYLIST", "mpls").is_empty()
            || !self.list_files("BDMV/CLIPINF", "clpi").is_empty()
            || !self.list_files("BDMV/STREAM", "m2ts").is_empty()
    }

    pub(crate) fn has_file(&self, rel: &str) -> bool {
        if let Some(path) = self.resolve_dir_file(rel) {
            path.is_file()
        } else {
            let key = normalize_key(rel);
            self.image_files.contains_key(&key)
        }
    }

    pub(crate) fn file_len(&self, rel: &str) -> Option<u64> {
        if let Some(path) = self.resolve_dir_file(rel) {
            fs::metadata(path)
                .ok()
                .filter(|m| m.is_file())
                .map(|m| m.len())
        } else {
            let key = normalize_key(rel);
            self.image_files.get(&key).map(|entry| entry.size_bytes)
        }
    }

    pub(crate) fn read_file(&self, rel: &str) -> Result<Vec<u8>, String> {
        if let Some(path) = self.resolve_dir_file(rel) {
            let meta = fs::metadata(&path)
                .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            if meta.len() > MAX_METADATA_FILE_BYTES {
                return Err(format!(
                    "{} exceeds metadata read limit ({} bytes)",
                    path.display(),
                    meta.len()
                ));
            }
            return fs::read(&path).map_err(|e| format!("failed to read {}: {e}", path.display()));
        }
        let key = normalize_key(rel);
        let entry = self
            .image_files
            .get(&key)
            .ok_or_else(|| format!("missing disc file {rel} in {}", self.source.display()))?;
        if entry.size_bytes > MAX_METADATA_FILE_BYTES {
            return Err(format!(
                "{rel} exceeds metadata read limit ({} bytes)",
                entry.size_bytes
            ));
        }
        self.read_range(rel, 0, entry.size_bytes as usize)
    }

    pub(crate) fn read_range(&self, rel: &str, offset: u64, len: usize) -> Result<Vec<u8>, String> {
        if len == 0 {
            return Ok(Vec::new());
        }
        if let Some(path) = self.resolve_dir_file(rel) {
            let mut f =
                File::open(&path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
            let total = f
                .metadata()
                .map_err(|e| format!("failed to inspect {}: {e}", path.display()))?
                .len();
            if offset >= total {
                return Ok(Vec::new());
            }
            let avail = (total - offset).min(len as u64) as usize;
            f.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("failed to seek {}: {e}", path.display()))?;
            let mut out = vec![0u8; avail];
            f.read_exact(&mut out)
                .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            return Ok(out);
        }

        let key = normalize_key(rel);
        let entry = self
            .image_files
            .get(&key)
            .ok_or_else(|| format!("missing disc file {rel} in {}", self.source.display()))?;
        if offset >= entry.size_bytes {
            return Ok(Vec::new());
        }
        let want = (entry.size_bytes - offset).min(len as u64) as usize;
        match &entry.extents {
            ImagePayloadLoc::Inline(bytes) => {
                let start = (offset as usize).min(bytes.len());
                let end = start.saturating_add(want).min(bytes.len());
                Ok(bytes[start..end].to_vec())
            }
            ImagePayloadLoc::Extents(extents) => {
                let mut f = File::open(&self.source)
                    .map_err(|e| format!("failed to open {}: {e}", self.source.display()))?;
                let mut out = Vec::with_capacity(want);
                let mut skip = offset;
                let mut remaining = want as u64;
                for &(ext_off, ext_len) in extents {
                    if remaining == 0 {
                        break;
                    }
                    if skip >= ext_len {
                        skip -= ext_len;
                        continue;
                    }
                    let start = ext_off
                        .checked_add(skip)
                        .ok_or("disc image extent offset overflow")?;
                    let take = (ext_len - skip).min(remaining) as usize;
                    skip = 0;
                    f.seek(SeekFrom::Start(start))
                        .map_err(|e| format!("failed to seek {}: {e}", self.source.display()))?;
                    let cur = out.len();
                    out.resize(cur + take, 0);
                    f.read_exact(&mut out[cur..cur + take])
                        .map_err(|e| format!("failed to read {}: {e}", self.source.display()))?;
                    remaining -= take as u64;
                }
                Ok(out)
            }
        }
    }

    pub(crate) fn list_files(&self, rel_dir: &str, ext: &str) -> Vec<String> {
        let ext_lower = ext.to_ascii_lowercase();
        if let Some(dir_path) = self.resolve_dir_file(rel_dir) {
            let Ok(entries) = fs::read_dir(&dir_path) else {
                return Vec::new();
            };
            let prefix = rel_dir.trim_matches('/');
            let mut found = Vec::new();
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file()
                    && path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case(&ext_lower))
                {
                    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                        found.push(format!("{prefix}/{name}"));
                    }
                }
            }
            found.sort();
            return found;
        }

        let dir_key = normalize_key(rel_dir);
        let prefix = format!("{dir_key}/");
        let suffix = format!(".{}", ext.to_ascii_uppercase());
        let mut found: Vec<String> = self
            .image_files
            .keys()
            .filter(|k| {
                if let Some(rest) = k.strip_prefix(&prefix) {
                    !rest.contains('/') && rest.ends_with(&suffix)
                } else {
                    false
                }
            })
            .cloned()
            .collect();
        found.sort();
        found
    }

    fn resolve_dir_file(&self, rel: &str) -> Option<PathBuf> {
        let root = self.dir_root.as_ref()?;
        let normalized = rel.replace('\\', "/");
        let trimmed = normalized.trim_start_matches('/');
        let adjusted = if let Some(direct) = self.direct_subdir {
            let prefix = format!("{direct}/");
            if let Some(rest) = trimmed
                .get(..prefix.len())
                .filter(|head| head.eq_ignore_ascii_case(&prefix))
                .map(|_| &trimmed[prefix.len()..])
            {
                rest
            } else if trimmed.eq_ignore_ascii_case(direct) {
                ""
            } else {
                trimmed
            }
        } else {
            trimmed
        };
        if adjusted.is_empty() {
            return Some(root.clone());
        }
        let exact = root.join(adjusted);
        if exact.exists() {
            return Some(exact);
        }
        // Case-insensitive component lookup for Linux / case-sensitive volumes.
        let mut cur = root.clone();
        for seg in adjusted.split('/').filter(|s| !s.is_empty()) {
            let direct_child = cur.join(seg);
            if direct_child.exists() {
                cur = direct_child;
                continue;
            }
            let Ok(entries) = fs::read_dir(&cur) else {
                return Some(exact);
            };
            let matched = entries.flatten().find(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .eq_ignore_ascii_case(seg)
            });
            if let Some(found) = matched {
                cur = found.path();
            } else {
                return Some(exact);
            }
        }
        Some(cur)
    }
}

fn normalize_key(path: &str) -> String {
    path.replace('\\', "/")
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty() && *s != ".")
        .collect::<Vec<_>>()
        .join("/")
        .to_ascii_uppercase()
}

struct ResolvedOpticalDrive {
    root: PathBuf,
    label: Option<String>,
}

fn resolve_optical_drive_spec(raw: &str) -> Result<Option<ResolvedOpticalDrive>, String> {
    let trimmed = raw.trim();
    if let Some(spec) = trimmed
        .strip_prefix("drive:")
        .or_else(|| trimmed.strip_prefix("optical:"))
    {
        return resolve_drive_selector(spec.trim());
    }

    // Windows raw device path such as `\\.\D:` or `\\.\E:\`
    if let Some(rest) = trimmed.strip_prefix(r"\\.\") {
        let drive_token = rest.trim_end_matches(['\\', '/']);
        if drive_token.len() == 2 && drive_token.ends_with(':') {
            return resolve_drive_selector(drive_token);
        }
    }

    // Bare Windows drive letter like `D:` or `D:\` if it matches an optical drive.
    let bytes = trimmed.as_bytes();
    if (bytes.len() == 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':')
        || (bytes.len() == 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && matches!(bytes[2], b'\\' | b'/'))
    {
        let letter = (bytes[0] as char).to_ascii_uppercase();
        let drives = enumerate_optical_drives();
        if let Some(found) = drives
            .iter()
            .find(|d| drive_letter(&d.root) == Some(letter))
        {
            if !found.mounted {
                return Err(format!("optical drive {letter}: has no disc inserted"));
            }
            return Ok(Some(ResolvedOpticalDrive {
                root: found.root.clone(),
                label: (!found.label.is_empty()).then(|| found.label.clone()),
            }));
        }
    }

    Ok(None)
}

#[derive(Clone, Debug)]
struct OpticalDriveInfo {
    root: PathBuf,
    mounted: bool,
    label: String,
}

#[cfg(windows)]
fn enumerate_optical_drives() -> Vec<OpticalDriveInfo> {
    disc_os_ffi::drives::enumerate_optical_drives()
        .into_iter()
        .map(|d| OpticalDriveInfo {
            root: d.root,
            mounted: d.mounted,
            label: d.label,
        })
        .collect()
}

#[cfg(not(windows))]
fn enumerate_optical_drives() -> Vec<OpticalDriveInfo> {
    let Ok(mounts) = fs::read_to_string("/proc/mounts") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in mounts.lines() {
        let mut fields = line.split_whitespace();
        let Some(dev) = fields.next() else { continue };
        let Some(mount) = fields.next() else { continue };
        let Some(fstype) = fields.next() else {
            continue;
        };
        if dev.starts_with("/dev/") && matches!(fstype, "iso9660" | "udf" | "fuse.udf") {
            let root = PathBuf::from(mount.replace("\\040", " "));
            let label = root
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            out.push(OpticalDriveInfo {
                root,
                mounted: true,
                label,
            });
        }
    }
    out
}

fn drive_letter(path: &Path) -> Option<char> {
    let text = path.to_string_lossy();
    let b = text.as_bytes();
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        Some((b[0] as char).to_ascii_uppercase())
    } else {
        None
    }
}

fn resolve_drive_selector(spec: &str) -> Result<Option<ResolvedOpticalDrive>, String> {
    let drives = enumerate_optical_drives();
    if drives.is_empty() {
        return Err(format!("no optical drive found for selector \"{spec}\""));
    }
    let chosen = if spec.is_empty() || spec.eq_ignore_ascii_case("auto") {
        drives.iter().find(|d| d.mounted).or_else(|| drives.first())
    } else if let Ok(index) = spec.parse::<usize>() {
        drives.get(index)
    } else {
        let want = spec
            .trim_end_matches([':', '\\', '/'])
            .chars()
            .next()
            .map(|c| c.to_ascii_uppercase());
        drives.iter().find(|d| {
            want.is_some() && drive_letter(&d.root) == want
                || d.root.to_string_lossy().eq_ignore_ascii_case(spec)
        })
    };
    let Some(drive) = chosen else {
        return Err(format!("optical drive \"{spec}\" was not found"));
    };
    if !drive.mounted {
        return Err(format!(
            "optical drive {} has no disc inserted",
            drive.root.display()
        ));
    }
    Ok(Some(ResolvedOpticalDrive {
        root: drive.root.clone(),
        label: (!drive.label.is_empty()).then(|| drive.label.clone()),
    }))
}

fn detect_mounted_optical_drive(path: &Path) -> (SourceKind, Option<String>) {
    let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    for drive in enumerate_optical_drives() {
        let drive_canon = fs::canonicalize(&drive.root).unwrap_or_else(|_| drive.root.clone());
        if canonical == drive_canon || canonical.starts_with(&drive_canon) {
            return (
                SourceKind::OpticalDrive,
                (!drive.label.is_empty()).then_some(drive.label),
            );
        }
    }
    (SourceKind::Directory, None)
}

// ---------------------------------------------------------------------------
// ISO 9660 + Joliet image directory reader
// ---------------------------------------------------------------------------

fn read_sector(file: &mut File, lba: u32, file_len: u64) -> Result<[u8; 2048], String> {
    let off = u64::from(lba)
        .checked_mul(SECTOR_SIZE)
        .ok_or("ISO sector offset overflow")?;
    if off.saturating_add(SECTOR_SIZE) > file_len {
        return Err(format!("sector {lba} lies past end of disc image"));
    }
    file.seek(SeekFrom::Start(off))
        .map_err(|e| format!("seek sector {lba}: {e}"))?;
    let mut buf = [0u8; 2048];
    file.read_exact(&mut buf)
        .map_err(|e| format!("read sector {lba}: {e}"))?;
    Ok(buf)
}

fn read_bytes_bounded(
    file: &mut File,
    off: u64,
    len: u64,
    file_len: u64,
    cap: u64,
) -> Result<Vec<u8>, String> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if len > cap {
        return Err(format!(
            "disc image directory extent ({len} bytes) exceeds read limit"
        ));
    }
    if off.checked_add(len).is_none_or(|end| end > file_len) {
        return Err("disc image directory extent lies past end of file".into());
    }
    file.seek(SeekFrom::Start(off))
        .map_err(|e| format!("seek offset {off}: {e}"))?;
    let mut buf = vec![0u8; len as usize];
    file.read_exact(&mut buf)
        .map_err(|e| format!("read offset {off}: {e}"))?;
    Ok(buf)
}

fn parse_iso9660_image(
    file: &mut File,
    file_len: u64,
) -> Result<(Option<String>, BTreeMap<String, ImageFileEntry>), String> {
    let mut pvd_root: Option<(u32, u32)> = None;
    let mut joliet_root: Option<(u32, u32)> = None;
    let mut label: Option<String> = None;

    for lba in 16u32..48 {
        let Ok(sec) = read_sector(file, lba, file_len) else {
            break;
        };
        if &sec[1..6] != b"CD001" {
            break;
        }
        match sec[0] {
            1 => {
                let vol = String::from_utf8_lossy(&sec[40..72]).trim().to_owned();
                if !vol.is_empty() {
                    label = Some(vol);
                }
                let root_lba = u32::from_le_bytes(sec[158..162].try_into().unwrap());
                let root_len = u32::from_le_bytes(sec[166..170].try_into().unwrap());
                pvd_root = Some((root_lba, root_len));
            }
            2 => {
                // Joliet escape sequences at bytes 88..91 (`%/ @`, `%/C`, `%/E`).
                let esc = &sec[88..91];
                if esc == b"%/@" || esc == b"%/C" || esc == b"%/E" {
                    let root_lba = u32::from_le_bytes(sec[158..162].try_into().unwrap());
                    let root_len = u32::from_le_bytes(sec[166..170].try_into().unwrap());
                    joliet_root = Some((root_lba, root_len));
                }
            }
            255 => break,
            _ => {}
        }
    }

    if pvd_root.is_none() && joliet_root.is_none() {
        return Err("no ISO 9660 volume descriptor".into());
    }

    let mut out = BTreeMap::new();
    if let Some((lba, len)) = pvd_root {
        let mut ancestors = vec![(lba, len)];
        walk_iso_dir(
            file,
            file_len,
            lba,
            len,
            "",
            false,
            0,
            &mut ancestors,
            &mut out,
        )?;
    }
    if let Some((lba, len)) = joliet_root {
        let mut ancestors = vec![(lba, len)];
        walk_iso_dir(
            file,
            file_len,
            lba,
            len,
            "",
            true,
            0,
            &mut ancestors,
            &mut out,
        )?;
    }
    Ok((label, out))
}

#[allow(clippy::too_many_arguments)]
fn walk_iso_dir(
    file: &mut File,
    file_len: u64,
    dir_lba: u32,
    dir_len: u32,
    prefix: &str,
    joliet: bool,
    depth: usize,
    ancestors: &mut Vec<(u32, u32)>,
    out: &mut BTreeMap<String, ImageFileEntry>,
) -> Result<(), String> {
    if depth > MAX_DIR_DEPTH {
        return Err("ISO 9660 directory nesting exceeds limit".into());
    }
    let off = u64::from(dir_lba)
        .checked_mul(SECTOR_SIZE)
        .ok_or("ISO directory offset overflow")?;
    let bytes = read_bytes_bounded(
        file,
        off,
        u64::from(dir_len),
        file_len,
        MAX_DIR_EXTENT_BYTES,
    )?;
    let mut pos = 0usize;
    let mut pending: Option<(String, Vec<(u64, u64)>)> = None;

    while pos < bytes.len() {
        let rec_len = bytes[pos] as usize;
        if rec_len == 0 {
            pos = ((pos / SECTOR_SIZE as usize) + 1) * SECTOR_SIZE as usize;
            continue;
        }
        if rec_len < 34 || pos + rec_len > bytes.len() {
            return Err("malformed ISO 9660 directory record".into());
        }
        let lba = u32::from_le_bytes(bytes[pos + 2..pos + 6].try_into().unwrap());
        let len = u32::from_le_bytes(bytes[pos + 10..pos + 14].try_into().unwrap());
        let flags = bytes[pos + 25];
        let id_len = bytes[pos + 32] as usize;
        if 33 + id_len > rec_len {
            return Err("malformed ISO 9660 file identifier".into());
        }
        let id_bytes = &bytes[pos + 33..pos + 33 + id_len];
        pos += rec_len;
        if id_bytes == [0x00] || id_bytes == [0x01] {
            continue;
        }
        let name = if joliet {
            let units: Vec<u16> = id_bytes
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16_lossy(&units)
                .split(';')
                .next()
                .unwrap_or("")
                .trim_end_matches('.')
                .to_owned()
        } else {
            String::from_utf8_lossy(id_bytes)
                .split(';')
                .next()
                .unwrap_or("")
                .trim_end_matches('.')
                .to_owned()
        };
        if name.is_empty() {
            continue;
        }
        let path = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        let is_dir = (flags & 0x02) != 0;
        let is_multi = (flags & 0x80) != 0;
        if is_dir {
            if ancestors.contains(&(lba, len)) {
                return Err("cyclic ISO 9660 directory reference".into());
            }
            ancestors.push((lba, len));
            walk_iso_dir(
                file,
                file_len,
                lba,
                len,
                &path,
                joliet,
                depth + 1,
                ancestors,
                out,
            )?;
            ancestors.pop();
        } else {
            let ext_off = u64::from(lba)
                .checked_mul(SECTOR_SIZE)
                .ok_or("ISO file extent overflow")?;
            let ext_len = u64::from(len);
            let key = normalize_key(&path);
            if is_multi {
                match &mut pending {
                    Some((prev_key, exts)) if prev_key == &key => exts.push((ext_off, ext_len)),
                    _ => pending = Some((key, vec![(ext_off, ext_len)])),
                }
            } else if let Some((prev_key, mut exts)) = pending.take().filter(|(k, _)| k == &key) {
                exts.push((ext_off, ext_len));
                let total: u64 = exts.iter().map(|&(_, l)| l).sum();
                out.insert(
                    prev_key,
                    ImageFileEntry {
                        extents: ImagePayloadLoc::Extents(exts),
                        size_bytes: total,
                    },
                );
            } else {
                out.insert(
                    key,
                    ImageFileEntry {
                        extents: ImagePayloadLoc::Extents(vec![(ext_off, ext_len)]),
                        size_bytes: ext_len,
                    },
                );
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// UDF 1.02 / UDF 2.50 image directory reader (DVD-Video & Blu-ray)
// ---------------------------------------------------------------------------

fn decode_osta_dstring(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    match bytes[0] {
        8 => bytes[1..].iter().map(|&b| char::from(b)).collect(),
        16 => {
            let units: Vec<u16> = bytes[1..]
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16_lossy(&units)
        }
        _ => String::from_utf8_lossy(bytes).trim_matches('\0').to_owned(),
    }
}

fn udf_tag_id(sec: &[u8]) -> Option<u16> {
    if sec.len() < 16 {
        return None;
    }
    let mut sum = 0u8;
    for (i, &b) in sec[..16].iter().enumerate() {
        if i != 4 {
            sum = sum.wrapping_add(b);
        }
    }
    if sum != sec[4] {
        return None;
    }
    Some(u16::from_le_bytes([sec[0], sec[1]]))
}

fn parse_udf_image(
    file: &mut File,
    file_len: u64,
) -> Result<(Option<String>, BTreeMap<String, ImageFileEntry>), String> {
    let total_sectors = (file_len / SECTOR_SIZE) as u32;
    if total_sectors <= 256 {
        return Err("image too small for UDF anchor".into());
    }
    let avdp = read_sector(file, 256, file_len)
        .ok()
        .filter(|s| udf_tag_id(s) == Some(2))
        .or_else(|| {
            read_sector(file, total_sectors - 1, file_len)
                .ok()
                .filter(|s| udf_tag_id(s) == Some(2))
        })
        .ok_or("no UDF Anchor Volume Descriptor Pointer")?;

    let mvds_len = u32::from_le_bytes(avdp[16..20].try_into().unwrap());
    let mvds_loc = u32::from_le_bytes(avdp[20..24].try_into().unwrap());
    let mvds_sectors = (u64::from(mvds_len) / SECTOR_SIZE).clamp(1, 64) as u32;

    let mut part_start: Option<u32> = None;
    let mut fsd_block: Option<u32> = None;
    let mut label: Option<String> = None;

    for i in 0..mvds_sectors {
        let Ok(sec) = read_sector(file, mvds_loc.saturating_add(i), file_len) else {
            break;
        };
        match udf_tag_id(&sec) {
            Some(5) => {
                // Partition Descriptor
                part_start = Some(u32::from_le_bytes(sec[188..192].try_into().unwrap()));
            }
            Some(6) => {
                // Logical Volume Descriptor
                let lvid_len = sec[127] as usize;
                if lvid_len > 1 && lvid_len <= 127 {
                    let s = decode_osta_dstring(&sec[128..128 + lvid_len.min(127)])
                        .trim_matches('\0')
                        .trim()
                        .to_owned();
                    if !s.is_empty() {
                        label = Some(s);
                    }
                }
                // FSD long_ad at bytes 248..264: location is at 252..256.
                fsd_block = Some(u32::from_le_bytes(sec[252..256].try_into().unwrap()));
            }
            Some(8) => break, // Terminating Descriptor
            _ => {}
        }
    }

    let part_start = part_start.ok_or("UDF image missing Partition Descriptor")?;
    let fsd_block = fsd_block.ok_or("UDF image missing Logical Volume Descriptor")?;
    let fsd = read_sector(file, part_start.saturating_add(fsd_block), file_len)?;
    if udf_tag_id(&fsd) != Some(256) {
        return Err("UDF File Set Descriptor invalid".into());
    }
    let root_icb_block = u32::from_le_bytes(fsd[404..408].try_into().unwrap());

    let mut out = BTreeMap::new();
    let mut ancestors = vec![root_icb_block];
    walk_udf_dir(
        file,
        file_len,
        part_start,
        root_icb_block,
        "",
        0,
        &mut ancestors,
        &mut out,
    )?;
    Ok((label, out))
}

fn parse_udf_fe(
    file: &mut File,
    file_len: u64,
    part_start: u32,
    fe_block: u32,
) -> Result<(bool, u64, ImagePayloadLoc), String> {
    let sec = read_sector(
        file,
        part_start
            .checked_add(fe_block)
            .ok_or("UDF FE block overflow")?,
        file_len,
    )?;
    let tag_id = udf_tag_id(&sec).ok_or("invalid UDF FE tag")?;
    let file_type = sec[27];
    let is_dir = file_type == 4;
    let icb_flags = u16::from_le_bytes([sec[34], sec[35]]);
    let ad_type = icb_flags & 0x07;
    let info_len = u64::from_le_bytes(sec[56..64].try_into().unwrap());
    let (l_ad, ad_start) = match tag_id {
        261 => {
            let l_ea = u32::from_le_bytes(sec[168..172].try_into().unwrap()) as usize;
            let l_ad = u32::from_le_bytes(sec[172..176].try_into().unwrap()) as usize;
            (l_ad, 176usize.saturating_add(l_ea))
        }
        266 => {
            let l_ea = u32::from_le_bytes(sec[208..212].try_into().unwrap()) as usize;
            let l_ad = u32::from_le_bytes(sec[212..216].try_into().unwrap()) as usize;
            (l_ad, 216usize.saturating_add(l_ea))
        }
        other => return Err(format!("unexpected UDF FE tag {other}")),
    };
    if ad_start.saturating_add(l_ad) > 2048 {
        return Err("UDF allocation descriptors exceed sector".into());
    }
    let ad = &sec[ad_start..ad_start + l_ad];
    let payload = match ad_type {
        0 => {
            // short_ad (8 bytes each: len u32, pos u32 relative to partition)
            let mut extents = Vec::new();
            for chunk in ad.chunks_exact(8) {
                let raw_len = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
                let ext_kind = raw_len >> 30;
                let len = u64::from(raw_len & 0x3FFF_FFFF);
                let pos = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
                if ext_kind == 0 && len > 0 {
                    let abs = u64::from(part_start.saturating_add(pos)) * SECTOR_SIZE;
                    extents.push((abs, len));
                }
            }
            ImagePayloadLoc::Extents(extents)
        }
        1 => {
            // long_ad (16 bytes each: len u32, pos u32, part_ref u16, impl_use [u8;6])
            let mut extents = Vec::new();
            for chunk in ad.chunks_exact(16) {
                let raw_len = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
                let ext_kind = raw_len >> 30;
                let len = u64::from(raw_len & 0x3FFF_FFFF);
                let pos = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
                if ext_kind == 0 && len > 0 {
                    let abs = u64::from(part_start.saturating_add(pos)) * SECTOR_SIZE;
                    extents.push((abs, len));
                }
            }
            ImagePayloadLoc::Extents(extents)
        }
        3 => ImagePayloadLoc::Inline(ad.to_vec()),
        other => {
            return Err(format!(
                "unsupported UDF allocation descriptor type {other}"
            ))
        }
    };
    Ok((is_dir, info_len, payload))
}

#[allow(clippy::too_many_arguments)]
fn walk_udf_dir(
    file: &mut File,
    file_len: u64,
    part_start: u32,
    dir_fe_block: u32,
    prefix: &str,
    depth: usize,
    ancestors: &mut Vec<u32>,
    out: &mut BTreeMap<String, ImageFileEntry>,
) -> Result<(), String> {
    if depth > MAX_DIR_DEPTH {
        return Err("UDF directory nesting exceeds limit".into());
    }
    let (is_dir, info_len, payload) = parse_udf_fe(file, file_len, part_start, dir_fe_block)?;
    if !is_dir {
        return Err("UDF directory entry is not a directory".into());
    }
    if info_len > MAX_DIR_EXTENT_BYTES {
        return Err("UDF directory extent exceeds read limit".into());
    }
    let mut fid_bytes = match payload {
        ImagePayloadLoc::Inline(b) => b,
        ImagePayloadLoc::Extents(extents) => {
            let mut combined = Vec::with_capacity(info_len as usize);
            for (off, len) in extents {
                let chunk = read_bytes_bounded(file, off, len, file_len, MAX_DIR_EXTENT_BYTES)?;
                combined.extend_from_slice(&chunk);
            }
            combined
        }
    };
    fid_bytes.truncate(info_len as usize);

    let mut pos = 0usize;
    while pos + 38 <= fid_bytes.len() {
        let l_fi = fid_bytes[pos + 19] as usize;
        let l_iu = u16::from_le_bytes([fid_bytes[pos + 36], fid_bytes[pos + 37]]) as usize;
        let raw_len = 38 + l_iu + l_fi;
        let padded = (raw_len + 3) & !3;
        if pos + padded > fid_bytes.len() {
            break;
        }
        let fid = &fid_bytes[pos..pos + padded];
        pos += padded;
        if udf_tag_id(fid) != Some(257) {
            return Err("invalid UDF File Identifier Descriptor".into());
        }
        let chars = fid[18];
        if (chars & 0x08) != 0 || (chars & 0x04) != 0 {
            continue;
        }
        let child_fe = u32::from_le_bytes(fid[24..28].try_into().unwrap());
        let name = decode_osta_dstring(&fid[38 + l_iu..38 + l_iu + l_fi]);
        if name.is_empty() {
            continue;
        }
        let path = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        if (chars & 0x02) != 0 {
            if ancestors.contains(&child_fe) {
                return Err("cyclic UDF directory reference".into());
            }
            ancestors.push(child_fe);
            walk_udf_dir(
                file,
                file_len,
                part_start,
                child_fe,
                &path,
                depth + 1,
                ancestors,
                out,
            )?;
            ancestors.pop();
        } else {
            let (child_dir, child_len, child_payload) =
                parse_udf_fe(file, file_len, part_start, child_fe)?;
            if !child_dir {
                out.insert(
                    normalize_key(&path),
                    ImageFileEntry {
                        extents: child_payload,
                        size_bytes: child_len,
                    },
                );
            }
        }
    }
    Ok(())
}
