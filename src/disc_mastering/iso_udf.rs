//! Pure-Rust ISO 9660 (ECMA-119) + UDF 1.02 / UDF 2.50 (ECMA-167 / OSTA UDF)
//! optical disc image author, multi-session appender, and byte-level parser/verifier.
//!
//! Zero external subprocesses, zero `unsafe`, deterministic playback/data-only
//! headers with zero host/clock/provenance leaks.

use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

/// Standard optical sector size in bytes (ISO 9660 & UDF).
pub const SECTOR_SIZE: usize = 2048;

/// Maximum length of one UDF `short_ad` extent (must be a multiple of 2048 and < 2^30).
const MAX_UDF_EXTENT_BYTES: u64 = 0x3FFF_F800;

/// Maximum nesting depth of an ISO 9660 / Joliet / UDF directory tree accepted
/// during verification. A damaged or hostile image can point a directory
/// record at an LBA that leads back into the same path; the depth bound keeps
/// that walk finite even when the cycle itself is broken across distinct LBAs.
const MAX_DIR_TREE_DEPTH: usize = 64;

/// Largest single directory or file-identifier extent that one verification
/// read materialises in memory. Directory extents are proportional to the
/// number of entries they hold, so a multi-gigabyte claim is a damaged image,
/// not a real directory.
const MAX_DIR_EXTENT_BYTES: u64 = 64 * 1024 * 1024;

/// Validate an on-disc identifier before it can become a host path component.
/// The same rules apply on every host so an image checked on Linux remains
/// safe when staged on Windows.
pub fn safe_image_component(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.ends_with('.')
        || name.ends_with(' ')
        || name.chars().any(|c| {
            c.is_control()
                || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
        })
    {
        return Err(format!("Unsafe disc identifier {name:?}"));
    }
    let stem = name.split('.').next().unwrap_or("").to_ascii_uppercase();
    if matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (stem.len() == 4
            && (stem.starts_with("COM") || stem.starts_with("LPT"))
            && matches!(stem.as_bytes()[3], b'1'..=b'9'))
    {
        return Err(format!("Reserved disc identifier {name:?}"));
    }
    Ok(())
}

/// Validate a slash-separated on-disc relative path before staging it on a host
/// filesystem.
pub fn safe_image_path(path: &str) -> Result<(), String> {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') {
        return Err(format!("Unsafe disc path {path:?}"));
    }
    for part in path.split('/') {
        safe_image_component(part)?;
    }
    Ok(())
}

/// Supported optical disc filesystem layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscFilesystem {
    /// Pure ISO 9660 (ECMA-119).
    Iso9660,
    /// ISO 9660 + UDF 2.50 bridge (CD001 + BEA01/NSR03/TEA01, shared file extents).
    Iso9660Udf250,
    /// Pure UDF 2.50 (BEA01/NSR03/TEA01).
    Udf250,
    /// ISO 9660 + UDF 1.02 bridge (CD001 + BEA01/NSR02/TEA01, standard DVD-Video bridge).
    Iso9660Udf102,
}

impl DiscFilesystem {
    /// Every accepted spelling of a disc filesystem.
    ///
    /// The settings registry, the operation interface and the parser all
    /// read this one list, so a value the interface advertises is never
    /// refused by the settings rule.
    pub const ALIASES: &'static [&'static str] =
        crate::disc_filesystem::DISC_FILESYSTEM_ALIASES;

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "iso9660" | "iso" => Ok(Self::Iso9660),
            "iso9660_udf" | "iso9660+udf" | "iso9660_udf250" | "bridge" => {
                Ok(Self::Iso9660Udf250)
            }
            "udf250" | "udf" | "udf_250" => Ok(Self::Udf250),
            "udf102" | "iso9660_udf102" | "udf_102" => Ok(Self::Iso9660Udf102),
            other => Err(format!(
                "Unsupported disc filesystem {other:?}; expected one of: {}",
                Self::ALIASES.join(", ")
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Iso9660 => "iso9660",
            Self::Iso9660Udf250 => "iso9660_udf",
            Self::Udf250 => "udf250",
            Self::Iso9660Udf102 => "udf102",
        }
    }

    pub fn has_iso9660(self) -> bool {
        !matches!(self, Self::Udf250)
    }

    pub fn has_udf(self) -> bool {
        !matches!(self, Self::Iso9660)
    }

    pub fn udf_revision(self) -> u16 {
        match self {
            Self::Iso9660Udf102 => 0x0102,
            _ => 0x0250,
        }
    }

    pub fn udf_nsr_id(self) -> &'static [u8; 5] {
        match self {
            Self::Iso9660Udf102 => b"NSR02",
            _ => b"NSR03",
        }
    }

    pub fn udf_desc_version(self) -> u16 {
        match self {
            Self::Iso9660Udf102 => 2,
            _ => 3,
        }
    }
}

/// One file or directory entry to author into an optical disc image.
#[derive(Debug, Clone)]
pub enum ImagePayload {
    File(PathBuf),
    Bytes(Vec<u8>),
    EmptyDir,
}

/// One entry placed at a normalized disc path (e.g. `"VIDEO_TS/VIDEO_TS.IFO"`).
#[derive(Debug, Clone)]
pub struct ImageInputEntry {
    pub disc_path: String,
    pub payload: ImagePayload,
}

/// Specification for authoring an ISO 9660 / UDF disc image.
#[derive(Debug, Clone)]
pub struct IsoImageSpec {
    pub volume_label: String,
    pub filesystem: DiscFilesystem,
    pub entries: Vec<ImageInputEntry>,
    pub finalize: bool,
}

/// Recorded layout metadata for one authored file inside the disc image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthoredFileRecord {
    pub disc_path: String,
    pub iso_path: String,
    pub lba: u32,
    pub size_bytes: u64,
    pub sha256: String,
    pub session: u32,
}

/// Receipt returned after writing and optionally verifying an optical disc image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IsoImageReceipt {
    pub output_path: PathBuf,
    pub volume_label: String,
    pub filesystem: String,
    pub total_sectors: u32,
    pub total_bytes: u64,
    pub file_count: usize,
    pub directory_count: usize,
    pub session_count: u32,
    pub finalized: bool,
    pub image_sha256: String,
    pub files: Vec<AuthoredFileRecord>,
}

/// Parsed summary returned by independent ISO 9660 + UDF verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedIsoReport {
    pub image_path: PathBuf,
    pub total_sectors: u32,
    pub total_bytes: u64,
    pub image_sha256: String,
    pub has_iso9660_pvd: bool,
    pub has_joliet_svd: bool,
    pub iso_volume_label: Option<String>,
    pub has_udf_bea01: bool,
    pub udf_nsr: Option<String>,
    pub has_udf_tea01: bool,
    pub has_udf_avdp: bool,
    pub has_udf_backup_avdp: bool,
    pub udf_volume_label: Option<String>,
    pub udf_revision: Option<String>,
    pub iso_files: BTreeMap<String, (u32, u64, String)>,
    pub joliet_files: BTreeMap<String, (u32, u64, String)>,
    pub udf_files: BTreeMap<String, (u32, u64, String)>,
    pub session_count: u32,
    pub finalized: bool,
    pub verified: bool,
}

/// Multi-session footer/directory record stored in a neutral trailing metadata
/// file or read back from session descriptors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSummary {
    pub session_number: u32,
    pub start_lba: u32,
    pub end_lba: u32,
    pub file_count: usize,
}

// ---------------------------------------------------------------------------
// Internal tree representation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum FileSource {
    Disk(PathBuf),
    Memory(Vec<u8>),
    ExistingExtent {
        lba: u32,
        sha256: String,
    },
}

#[derive(Debug, Clone)]
struct TreeFile {
    name: String,
    iso_name: String,
    size_bytes: u64,
    source: FileSource,
    lba: u32,
    udf_fe_block: u32,
    unique_id: u64,
    sha256: String,
    session: u32,
}

#[derive(Debug, Clone)]
struct TreeDir {
    name: String,
    iso_name: String,
    parent_idx: usize,
    children_dirs: Vec<usize>,
    files: Vec<TreeFile>,
    // ISO 9660 layout fields
    iso_dir_lba: u32,
    iso_dir_len: u32,
    // Joliet UCS-2BE layout fields (pure ISO 9660 long mixed-case filenames)
    joliet_dir_lba: u32,
    joliet_dir_len: u32,
    // UDF layout fields
    udf_fe_block: u32,
    udf_fid_block: u32,
    udf_fid_len: u32,
    unique_id: u64,
}

/// Normalize a user-supplied disc path into clean path components, rejecting traversal.
pub fn normalize_disc_path(raw: &str) -> Result<Vec<String>, String> {
    let trimmed = raw.trim().replace('\\', "/");
    let mut parts = Vec::new();
    for seg in trimmed.split('/') {
        let seg = seg.trim();
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(format!("Disc path must not contain '..': {raw:?}"));
        }
        if seg.contains('\0') {
            return Err(format!("Disc path contains NUL byte: {raw:?}"));
        }
        parts.push(seg.to_owned());
    }
    if parts.is_empty() {
        return Err(format!("Disc path is empty: {raw:?}"));
    }
    Ok(parts)
}

/// Sanitize a volume label for ISO 9660 (d-characters, max 32 bytes, uppercase).
pub fn sanitize_volume_label(label: &str) -> String {
    let clean: String = label
        .trim()
        .chars()
        .map(|c| {
            let up = c.to_ascii_uppercase();
            if up.is_ascii_uppercase() || up.is_ascii_digit() || up == '_' {
                up
            } else {
                '_'
            }
        })
        .take(32)
        .collect();
    if clean.is_empty() {
        "OPTICAL_DISC".to_owned()
    } else {
        clean
    }
}

fn sanitize_iso_segment(name: &str, is_dir: bool) -> String {
    if is_dir {
        let clean: String = name
            .chars()
            .map(|c| {
                let u = c.to_ascii_uppercase();
                if u.is_ascii_uppercase() || u.is_ascii_digit() || u == '_' {
                    u
                } else {
                    '_'
                }
            })
            .take(31)
            .collect();
        if clean.is_empty() {
            "DIR".to_owned()
        } else {
            clean
        }
    } else {
        let (stem_raw, ext_raw) = match name.rsplit_once('.') {
            Some((s, e)) if !s.is_empty() && !e.is_empty() => (s, Some(e)),
            _ => (name, None),
        };
        let clean_part = |part: &str, max_len: usize| -> String {
            part.chars()
                .map(|c| {
                    let u = c.to_ascii_uppercase();
                    if u.is_ascii_uppercase() || u.is_ascii_digit() || u == '_' {
                        u
                    } else {
                        '_'
                    }
                })
                .take(max_len)
                .collect()
        };
        let mut stem = clean_part(stem_raw, 24);
        if stem.is_empty() {
            stem = "FILE".to_owned();
        }
        match ext_raw {
            Some(e) => {
                let ext = clean_part(e, 6);
                if ext.is_empty() {
                    format!("{stem};1")
                } else {
                    format!("{stem}.{ext};1")
                }
            }
            None => format!("{stem};1"),
        }
    }
}

fn ensure_unique_iso_name(existing: &[String], candidate: String, is_dir: bool) -> String {
    if !existing.contains(&candidate) {
        return candidate;
    }
    let (base, suffix) = if is_dir {
        (candidate.clone(), String::new())
    } else {
        let no_ver = candidate.strip_suffix(";1").unwrap_or(&candidate);
        match no_ver.rsplit_once('.') {
            Some((s, e)) => (s.to_owned(), format!(".{e};1")),
            None => (no_ver.to_owned(), ";1".to_owned()),
        }
    };
    for n in 1u32.. {
        let tag = format!("_{n}");
        let max_base = 24usize.saturating_sub(tag.len());
        let trimmed: String = base.chars().take(max_base).collect();
        let next = format!("{trimmed}{tag}{suffix}");
        if !existing.contains(&next) {
            return next;
        }
    }
    candidate
}

// ---------------------------------------------------------------------------
// ITU-T CRC-16 and UDF primitives (ECMA-167 / OSTA UDF)
// ---------------------------------------------------------------------------

/// Compute ITU-T CRC-16 (polynomial 0x1021, initial value 0x0000) used by UDF descriptor tags.
pub fn udf_crc16(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &b in data {
        crc ^= u16::from(b) << 8;
        for _ in 0..8 {
            if crc & 0x8000 != 0 {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn udf_tag_checksum(tag16: &[u8]) -> u8 {
    let mut sum = 0u8;
    for (i, &b) in tag16.iter().take(16).enumerate() {
        if i != 4 {
            sum = sum.wrapping_add(b);
        }
    }
    sum
}

fn write_udf_tag(buf: &mut [u8], tag_id: u16, desc_ver: u16, crc_len: usize, location: u32) {
    let crc = udf_crc16(&buf[16..16 + crc_len]);
    buf[0..2].copy_from_slice(&tag_id.to_le_bytes());
    buf[2..4].copy_from_slice(&desc_ver.to_le_bytes());
    buf[4] = 0;
    buf[5] = 0;
    buf[6..8].copy_from_slice(&1u16.to_le_bytes());
    buf[8..10].copy_from_slice(&crc.to_le_bytes());
    buf[10..12].copy_from_slice(&(crc_len as u16).to_le_bytes());
    buf[12..16].copy_from_slice(&location.to_le_bytes());
    buf[4] = udf_tag_checksum(&buf[..16]);
}

fn verify_udf_tag(buf: &[u8], expected_location: Option<u32>) -> Result<(u16, u16, usize, u32), String> {
    if buf.len() < 16 {
        return Err("UDF descriptor shorter than 16-byte tag".to_owned());
    }
    let expected_sum = udf_tag_checksum(&buf[..16]);
    if buf[4] != expected_sum {
        return Err(format!(
            "UDF tag checksum mismatch: stored 0x{:02X}, computed 0x{:02X}",
            buf[4], expected_sum
        ));
    }
    let tag_id = u16::from_le_bytes([buf[0], buf[1]]);
    let desc_ver = u16::from_le_bytes([buf[2], buf[3]]);
    let stored_crc = u16::from_le_bytes([buf[8], buf[9]]);
    let crc_len = u16::from_le_bytes([buf[10], buf[11]]) as usize;
    let location = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
    if 16 + crc_len > buf.len() {
        return Err(format!(
            "UDF tag {tag_id} CRC length {crc_len} exceeds buffer {}",
            buf.len()
        ));
    }
    let computed_crc = udf_crc16(&buf[16..16 + crc_len]);
    if stored_crc != computed_crc {
        return Err(format!(
            "UDF tag {tag_id} CRC mismatch at location {location}: stored 0x{stored_crc:04X}, computed 0x{computed_crc:04X}"
        ));
    }
    if let Some(exp) = expected_location {
        if location != exp {
            return Err(format!(
                "UDF tag {tag_id} location mismatch: stored {location}, expected {exp}"
            ));
        }
    }
    Ok((tag_id, desc_ver, crc_len, location))
}

fn encode_osta_dchars(s: &str) -> Vec<u8> {
    if s.is_empty() {
        return Vec::new();
    }
    if s.is_ascii() {
        let mut out = Vec::with_capacity(1 + s.len());
        out.push(8);
        out.extend_from_slice(s.as_bytes());
        out
    } else {
        let units: Vec<u16> = s.encode_utf16().collect();
        let mut out = Vec::with_capacity(1 + units.len() * 2);
        out.push(16);
        for u in units {
            out.extend_from_slice(&u.to_be_bytes());
        }
        out
    }
}

fn decode_osta_dchars(bytes: &[u8]) -> String {
    let Some(&cid) = bytes.first() else {
        return String::new();
    };
    match cid {
        8 => bytes[1..].iter().map(|&b| b as char).collect(),
        16 => {
            let units: Vec<u16> = bytes[1..]
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            String::from_utf16_lossy(&units)
        }
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

fn write_osta_dstring(dst: &mut [u8], s: &str) {
    dst.fill(0);
    if dst.len() < 2 || s.is_empty() {
        return;
    }
    let encoded = encode_osta_dchars(s);
    let max_payload = dst.len() - 1;
    let take = if encoded[0] == 16 {
        let even = ((max_payload - 1) / 2) * 2;
        (1 + even).min(encoded.len())
    } else {
        max_payload.min(encoded.len())
    };
    dst[..take].copy_from_slice(&encoded[..take]);
    dst[dst.len() - 1] = take as u8;
}

fn read_osta_dstring(src: &[u8]) -> String {
    if src.len() < 2 {
        return String::new();
    }
    let len = (src[src.len() - 1] as usize).min(src.len() - 1);
    if len == 0 {
        return String::new();
    }
    decode_osta_dchars(&src[..len])
}

fn write_udf_charspec(dst: &mut [u8]) {
    dst.fill(0);
    dst[0] = 0; // CS0
    let id = b"OSTA Compressed Unicode";
    dst[1..1 + id.len()].copy_from_slice(id);
}

fn write_udf_regid(dst: &mut [u8], flags: u8, id: &[u8], suffix: &[u8; 8]) {
    dst.fill(0);
    dst[0] = flags;
    let n = id.len().min(23);
    dst[1..1 + n].copy_from_slice(&id[..n]);
    dst[24..32].copy_from_slice(suffix);
}

fn write_udf_timestamp(dst: &mut [u8]) {
    dst.fill(0);
    // Type 1 (local time), TZ offset 0 (UTC). Deterministic neutral timestamp.
    dst[0..2].copy_from_slice(&0x1000u16.to_le_bytes());
    dst[2..4].copy_from_slice(&2026u16.to_le_bytes());
    dst[4] = 1; // month
    dst[5] = 1; // day
}

fn write_long_ad(dst: &mut [u8], length: u32, block: u32, part: u16) {
    dst[0..4].copy_from_slice(&length.to_le_bytes());
    dst[4..8].copy_from_slice(&block.to_le_bytes());
    dst[8..10].copy_from_slice(&part.to_le_bytes());
    dst[10..16].fill(0);
}

fn write_both_u16(dst: &mut [u8], v: u16) {
    dst[0..2].copy_from_slice(&v.to_le_bytes());
    dst[2..4].copy_from_slice(&v.to_be_bytes());
}

fn write_both_u32(dst: &mut [u8], v: u32) {
    dst[0..4].copy_from_slice(&v.to_le_bytes());
    dst[4..8].copy_from_slice(&v.to_be_bytes());
}

fn write_iso_str(dst: &mut [u8], s: &str) {
    dst.fill(b' ');
    let bytes = s.as_bytes();
    let n = bytes.len().min(dst.len());
    dst[..n].copy_from_slice(&bytes[..n]);
}

fn write_joliet_ucs2_str(dst: &mut [u8], s: &str) {
    for chunk in dst.chunks_exact_mut(2) {
        chunk[0] = 0x00;
        chunk[1] = 0x20;
    }
    let max_units = dst.len() / 2;
    for (i, u) in s.encode_utf16().take(max_units).enumerate() {
        let be = u.to_be_bytes();
        dst[i * 2] = be[0];
        dst[i * 2 + 1] = be[1];
    }
}

fn encode_joliet_file_id(name: &str, is_dir: bool) -> Vec<u8> {
    let cleaned: String = name
        .chars()
        .map(|c| match c {
            '*' | '/' | ':' | ';' | '?' | '\\' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .collect();
    let max_chars = if is_dir { 64 } else { 62 };
    let mut out = Vec::with_capacity((cleaned.len().min(max_chars) + 2) * 2);
    for u in cleaned.encode_utf16().take(max_chars) {
        out.extend_from_slice(&u.to_be_bytes());
    }
    if out.is_empty() {
        out.extend_from_slice(&0x005Fu16.to_be_bytes());
    }
    if !is_dir {
        // Append Joliet UCS-2BE version suffix ";1".
        out.extend_from_slice(&[0x00, b';', 0x00, b'1']);
    }
    out
}

fn build_rr_px(is_dir: bool, nlink: u32, ino: u32) -> [u8; 44] {
    let mut px = [0u8; 44];
    px[0] = b'P';
    px[1] = b'X';
    px[2] = 44;
    px[3] = 1;
    let mode: u32 = if is_dir { 0o040555 } else { 0o100444 };
    write_both_u32(&mut px[4..12], mode);
    write_both_u32(&mut px[12..20], nlink.max(1));
    write_both_u32(&mut px[20..28], 0);
    write_both_u32(&mut px[28..36], 0);
    write_both_u32(&mut px[36..44], ino.max(1));
    px
}

fn build_rr_root_dot_su(subdir_count: u32) -> Vec<u8> {
    let mut su = Vec::with_capacity(180);
    // SUSP SP indicator
    su.extend_from_slice(&[b'S', b'P', 7, 1, 0xBE, 0xEF, 0]);
    // RRIP RR flags (PX=0x01 | NM=0x08)
    su.extend_from_slice(&[b'R', b'R', 5, 1, 0x09]);
    // POSIX attributes for root
    su.extend_from_slice(&build_rr_px(true, 2 + subdir_count, 1));
    // SUSP ER entry declaring RRIP_1991A
    let id = b"RRIP_1991A";
    let des = b"THE ROCK RIDGE INTERCHANGE PROTOCOL PROVIDES SUPPORT FOR POSIX FILE SYSTEM SEMANTICS";
    let src = b"IEEE P1282";
    let er_len = 8 + id.len() + des.len() + src.len();
    su.extend_from_slice(&[
        b'E',
        b'R',
        er_len as u8,
        1,
        id.len() as u8,
        des.len() as u8,
        src.len() as u8,
        1,
    ]);
    su.extend_from_slice(id);
    su.extend_from_slice(des);
    su.extend_from_slice(src);
    su
}

fn build_rr_entry_su(name: &str, is_dir: bool, nlink: u32, ino: u32, base_rec_len: usize) -> Vec<u8> {
    let mut su = Vec::with_capacity(64 + name.len());
    let px = build_rr_px(is_dir, nlink, ino);
    let max_su = 254usize.saturating_sub(base_rec_len);
    if px.len() <= max_su {
        su.extend_from_slice(&px);
    }
    let rem = max_su.saturating_sub(su.len());
    if rem > 5 && !name.is_empty() {
        let name_bytes = name.as_bytes();
        let mut take = name_bytes.len().min(rem - 5);
        while take > 0 && !name.is_char_boundary(take) {
            take -= 1;
        }
        if take > 0 {
            su.extend_from_slice(&[b'N', b'M', (5 + take) as u8, 1, 0x00]);
            su.extend_from_slice(&name_bytes[..take]);
        }
    }
    su
}

/// Maximum bytes carried by one ISO 9660 / Joliet Level 3 file extent (ECMA-119 §6.5.1.1:
/// largest 2048-byte sector-aligned length fitting in u32 = 4,294,965,248 bytes).
pub const MAX_ISO_EXTENT_BYTES: u64 = 0xFFFF_F800;

/// Split a file starting at `base_lba` with `size_bytes` into ISO 9660 Level 3 extents
/// `(extent_lba, extent_len_bytes, is_non_final_multi_extent)` capped at `max_extent_bytes`.
pub(crate) fn iso_file_extents_with_cap(
    base_lba: u32,
    size_bytes: u64,
    max_extent_bytes: u64,
) -> Result<Vec<(u32, u32, bool)>, String> {
    if max_extent_bytes == 0
        || max_extent_bytes % SECTOR_SIZE as u64 != 0
        || max_extent_bytes > u64::from(u32::MAX)
    {
        return Err(format!(
            "Invalid ISO 9660 Level 3 extent cap {max_extent_bytes}"
        ));
    }
    if size_bytes == 0 {
        return Ok(vec![(base_lba, 0, false)]);
    }
    let mut extents = Vec::new();
    let mut remaining = size_bytes;
    let mut cur_lba = base_lba;
    while remaining > 0 {
        let take = remaining.min(max_extent_bytes);
        remaining -= take;
        let non_final = remaining > 0;
        extents.push((cur_lba, take as u32, non_final));
        if non_final {
            let step_sectors = u32::try_from(take / SECTOR_SIZE as u64)
                .map_err(|_| "ISO 9660 extent sector step overflow".to_owned())?;
            cur_lba = cur_lba
                .checked_add(step_sectors)
                .ok_or_else(|| "ISO 9660 multi-extent LBA overflowed 32-bit sector range".to_owned())?;
        }
    }
    Ok(extents)
}

fn iso_file_extents(base_lba: u32, size_bytes: u64) -> Result<Vec<(u32, u32, bool)>, String> {
    iso_file_extents_with_cap(base_lba, size_bytes, MAX_ISO_EXTENT_BYTES)
}

fn build_iso_dir_record_with_flags(
    extent_lba: u32,
    data_len: u32,
    flags: u8,
    file_id: &[u8],
    system_use: &[u8],
) -> Vec<u8> {
    let base_len = 33 + file_id.len();
    let pad = base_len % 2;
    let raw_total = base_len + pad + system_use.len();
    let total = raw_total + (raw_total % 2);
    debug_assert!(total <= 254);
    let mut rec = vec![0u8; total];
    rec[0] = total as u8;
    rec[1] = 0; // extended attribute record length
    write_both_u32(&mut rec[2..10], extent_lba);
    write_both_u32(&mut rec[10..18], data_len);
    // Recording date/time (deterministic 2026-01-01 00:00:00 UTC)
    rec[18] = 126; // years since 1900
    rec[19] = 1;
    rec[20] = 1;
    rec[21] = 0;
    rec[22] = 0;
    rec[23] = 0;
    rec[24] = 0;
    rec[25] = flags;
    rec[26] = 0;
    rec[27] = 0;
    write_both_u16(&mut rec[28..32], 1);
    rec[32] = file_id.len() as u8;
    rec[33..33 + file_id.len()].copy_from_slice(file_id);
    if !system_use.is_empty() {
        let su_off = base_len + pad;
        rec[su_off..su_off + system_use.len()].copy_from_slice(system_use);
    }
    rec
}

fn build_iso_dir_record_with_su(
    extent_lba: u32,
    data_len: u32,
    is_dir: bool,
    file_id: &[u8],
    system_use: &[u8],
) -> Vec<u8> {
    build_iso_dir_record_with_flags(
        extent_lba,
        data_len,
        if is_dir { 0x02 } else { 0x00 },
        file_id,
        system_use,
    )
}

fn build_iso_file_records_with_su(
    base_lba: u32,
    size_bytes: u64,
    file_id: &[u8],
    system_use: &[u8],
) -> Result<Vec<Vec<u8>>, String> {
    let extents = iso_file_extents(base_lba, size_bytes)?;
    let mut recs = Vec::with_capacity(extents.len());
    for (lba, len, non_final) in extents {
        let flags = if non_final { 0x80 } else { 0x00 };
        recs.push(build_iso_dir_record_with_flags(
            lba, len, flags, file_id, system_use,
        ));
    }
    Ok(recs)
}

fn build_iso_dir_record(
    extent_lba: u32,
    data_len: u32,
    is_dir: bool,
    file_id: &[u8],
) -> Vec<u8> {
    build_iso_dir_record_with_su(extent_lba, data_len, is_dir, file_id, &[])
}

fn pack_iso_directory_records(records: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for rec in records {
        let in_sector = out.len() % SECTOR_SIZE;
        if in_sector + rec.len() > SECTOR_SIZE {
            let pad = SECTOR_SIZE - in_sector;
            out.resize(out.len() + pad, 0);
        }
        out.extend_from_slice(rec);
    }
    if out.is_empty() {
        out.resize(SECTOR_SIZE, 0);
    } else if out.len() % SECTOR_SIZE != 0 {
        let pad = SECTOR_SIZE - (out.len() % SECTOR_SIZE);
        out.resize(out.len() + pad, 0);
    }
    out
}

fn build_path_tables(dirs: &[TreeDir]) -> (Vec<u8>, Vec<u8>) {
    let mut table_l = Vec::new();
    let mut table_m = Vec::new();
    for (idx, d) in dirs.iter().enumerate() {
        let id_bytes: &[u8] = if idx == 0 {
            &[0x00]
        } else {
            d.iso_name.as_bytes()
        };
        let parent_num = (d.parent_idx + 1) as u16;
        let pad = id_bytes.len() % 2;

        table_l.push(id_bytes.len() as u8);
        table_l.push(0);
        table_l.extend_from_slice(&d.iso_dir_lba.to_le_bytes());
        table_l.extend_from_slice(&parent_num.to_le_bytes());
        table_l.extend_from_slice(id_bytes);
        if pad == 1 {
            table_l.push(0);
        }

        table_m.push(id_bytes.len() as u8);
        table_m.push(0);
        table_m.extend_from_slice(&d.iso_dir_lba.to_be_bytes());
        table_m.extend_from_slice(&parent_num.to_be_bytes());
        table_m.extend_from_slice(id_bytes);
        if pad == 1 {
            table_m.push(0);
        }
    }
    (table_l, table_m)
}

fn build_joliet_path_tables(dirs: &[TreeDir]) -> (Vec<u8>, Vec<u8>) {
    let mut table_l = Vec::new();
    let mut table_m = Vec::new();
    for (idx, d) in dirs.iter().enumerate() {
        let id_bytes: Vec<u8> = if idx == 0 {
            vec![0x00]
        } else {
            encode_joliet_file_id(&d.name, true)
        };
        let parent_num = (d.parent_idx + 1) as u16;
        let pad = id_bytes.len() % 2;

        table_l.push(id_bytes.len() as u8);
        table_l.push(0);
        table_l.extend_from_slice(&d.joliet_dir_lba.to_le_bytes());
        table_l.extend_from_slice(&parent_num.to_le_bytes());
        table_l.extend_from_slice(&id_bytes);
        if pad == 1 {
            table_l.push(0);
        }

        table_m.push(id_bytes.len() as u8);
        table_m.push(0);
        table_m.extend_from_slice(&d.joliet_dir_lba.to_be_bytes());
        table_m.extend_from_slice(&parent_num.to_be_bytes());
        table_m.extend_from_slice(&id_bytes);
        if pad == 1 {
            table_m.push(0);
        }
    }
    (table_l, table_m)
}

fn build_udf_fid(
    desc_ver: u16,
    characteristics: u8,
    name: Option<&str>,
    icb_block: u32,
    tag_location: u32,
) -> Vec<u8> {
    let fi = name.map(encode_osta_dchars).unwrap_or_default();
    let raw_len = 38 + fi.len();
    let padded_len = (raw_len + 3) & !3;
    let mut fid = vec![0u8; padded_len];
    fid[16..18].copy_from_slice(&1u16.to_le_bytes()); // File Version Number
    fid[18] = characteristics;
    fid[19] = fi.len() as u8;
    write_long_ad(&mut fid[20..36], SECTOR_SIZE as u32, icb_block, 0);
    fid[36..38].copy_from_slice(&0u16.to_le_bytes()); // L_IU = 0
    if !fi.is_empty() {
        fid[38..38 + fi.len()].copy_from_slice(&fi);
    }
    write_udf_tag(&mut fid, 257, desc_ver, padded_len - 16, tag_location);
    fid
}

fn build_udf_file_entry(
    fs_kind: DiscFilesystem,
    fe_block: u32,
    is_dir: bool,
    link_count: u16,
    info_len: u64,
    unique_id: u64,
    data_start_block: u32,
) -> Vec<u8> {
    let desc_ver = fs_kind.udf_desc_version();
    let use_efe = !matches!(fs_kind, DiscFilesystem::Iso9660Udf102);

    // Build short_ad extents covering info_len bytes (supports files > 1 GiB seamlessly).
    let mut short_ads: Vec<(u32, u32)> = Vec::new();
    if info_len > 0 {
        let mut remaining = info_len;
        let mut cur_block = data_start_block;
        while remaining > 0 {
            let chunk = remaining.min(MAX_UDF_EXTENT_BYTES);
            short_ads.push((chunk as u32, cur_block));
            let sectors = chunk.div_ceil(SECTOR_SIZE as u64) as u32;
            cur_block = cur_block.saturating_add(sectors);
            remaining -= chunk;
        }
    }
    let l_ad = short_ads.len() * 8;
    let blocks_recorded = info_len.div_ceil(SECTOR_SIZE as u64);
    let permissions: u32 = if is_dir { 0x14A5 } else { 0x1084 };

    let mut sector = vec![0u8; SECTOR_SIZE];
    // ICB Tag (bytes 16..36)
    sector[20..22].copy_from_slice(&4u16.to_le_bytes()); // strategy type 4
    sector[24..26].copy_from_slice(&1u16.to_le_bytes()); // max entries = 1
    sector[27] = if is_dir { 4 } else { 5 };
    sector[34..36].copy_from_slice(&0u16.to_le_bytes()); // short_ad flags = 0

    sector[36..40].copy_from_slice(&u32::MAX.to_le_bytes()); // UID
    sector[40..44].copy_from_slice(&u32::MAX.to_le_bytes()); // GID
    sector[44..48].copy_from_slice(&permissions.to_le_bytes());
    sector[48..50].copy_from_slice(&link_count.to_le_bytes());
    sector[56..64].copy_from_slice(&info_len.to_le_bytes());

    let ad_offset = if use_efe {
        sector[64..72].copy_from_slice(&info_len.to_le_bytes()); // Object Size
        sector[72..80].copy_from_slice(&blocks_recorded.to_le_bytes());
        write_udf_timestamp(&mut sector[80..92]); // access
        write_udf_timestamp(&mut sector[92..104]); // modification
        write_udf_timestamp(&mut sector[104..116]); // creation
        write_udf_timestamp(&mut sector[116..128]); // attribute
        sector[128..132].copy_from_slice(&1u32.to_le_bytes()); // checkpoint
        write_udf_regid(
            &mut sector[168..200],
            0,
            b"*Optical Disc",
            &[0, 0, 0, 0, 0, 0, 0, 0],
        );
        sector[200..208].copy_from_slice(&unique_id.to_le_bytes());
        sector[208..212].copy_from_slice(&0u32.to_le_bytes()); // L_EA
        sector[212..216].copy_from_slice(&(l_ad as u32).to_le_bytes());
        216usize
    } else {
        sector[64..72].copy_from_slice(&blocks_recorded.to_le_bytes());
        write_udf_timestamp(&mut sector[72..84]); // access
        write_udf_timestamp(&mut sector[84..96]); // modification
        write_udf_timestamp(&mut sector[96..108]); // attribute
        sector[108..112].copy_from_slice(&1u32.to_le_bytes()); // checkpoint
        write_udf_regid(
            &mut sector[128..160],
            0,
            b"*Optical Disc",
            &[0, 0, 0, 0, 0, 0, 0, 0],
        );
        sector[160..168].copy_from_slice(&unique_id.to_le_bytes());
        sector[168..172].copy_from_slice(&0u32.to_le_bytes()); // L_EA
        sector[172..176].copy_from_slice(&(l_ad as u32).to_le_bytes());
        176usize
    };

    for (i, &(len, pos)) in short_ads.iter().enumerate() {
        let off = ad_offset + i * 8;
        sector[off..off + 4].copy_from_slice(&len.to_le_bytes());
        sector[off + 4..off + 8].copy_from_slice(&pos.to_le_bytes());
    }
    let tag_id = if use_efe { 266 } else { 261 };
    write_udf_tag(&mut sector, tag_id, desc_ver, ad_offset + l_ad - 16, fe_block);
    sector
}

fn build_vds_sectors(
    fs_kind: DiscFilesystem,
    vol_label: &str,
    vds_start_lba: u32,
    part_start_lba: u32,
    part_len_sectors: u32,
    lvid_lba: u32,
) -> Vec<[u8; SECTOR_SIZE]> {
    let desc_ver = fs_kind.udf_desc_version();
    let rev = fs_kind.udf_revision();
    let rev_bytes = rev.to_le_bytes();
    let udf_suffix = [rev_bytes[0], rev_bytes[1], 0, 0, 0, 0, 0, 0];
    let neutral_impl = [0u8; 8];

    // 0: Primary Volume Descriptor (Tag 1)
    let mut pvd = [0u8; SECTOR_SIZE];
    pvd[16..20].copy_from_slice(&0u32.to_le_bytes());
    pvd[20..24].copy_from_slice(&0u32.to_le_bytes());
    write_osta_dstring(&mut pvd[24..56], vol_label);
    pvd[56..58].copy_from_slice(&1u16.to_le_bytes());
    pvd[58..60].copy_from_slice(&1u16.to_le_bytes());
    pvd[60..62].copy_from_slice(&2u16.to_le_bytes());
    pvd[62..64].copy_from_slice(&2u16.to_le_bytes());
    pvd[64..68].copy_from_slice(&1u32.to_le_bytes());
    pvd[68..72].copy_from_slice(&1u32.to_le_bytes());
    let vol_set = format!("0000000100000001{vol_label}");
    write_osta_dstring(&mut pvd[72..200], &vol_set);
    write_udf_charspec(&mut pvd[200..264]);
    write_udf_charspec(&mut pvd[264..328]);
    write_udf_timestamp(&mut pvd[376..388]);
    write_udf_regid(&mut pvd[388..420], 0, b"*Optical Disc", &neutral_impl);
    write_udf_tag(&mut pvd, 1, desc_ver, 496, vds_start_lba);

    // 1: Implementation Use Volume Descriptor (Tag 4)
    let mut iuvd = [0u8; SECTOR_SIZE];
    iuvd[16..20].copy_from_slice(&1u32.to_le_bytes());
    write_udf_regid(&mut iuvd[20..52], 0, b"*UDF LV Info", &udf_suffix);
    write_udf_charspec(&mut iuvd[52..116]);
    write_osta_dstring(&mut iuvd[116..244], vol_label);
    write_udf_regid(&mut iuvd[352..384], 0, b"*Optical Disc", &neutral_impl);
    write_udf_tag(&mut iuvd, 4, desc_ver, 496, vds_start_lba + 1);

    // 2: Partition Descriptor (Tag 5)
    let mut pd = [0u8; SECTOR_SIZE];
    pd[16..20].copy_from_slice(&2u32.to_le_bytes());
    pd[20..22].copy_from_slice(&1u16.to_le_bytes()); // allocated
    pd[22..24].copy_from_slice(&0u16.to_le_bytes()); // partition number 0
    let mut part_contents_id = [0u8; 6];
    part_contents_id[0] = b'+';
    part_contents_id[1..6].copy_from_slice(fs_kind.udf_nsr_id());
    write_udf_regid(&mut pd[24..56], 0x02, &part_contents_id, &neutral_impl);
    pd[184..188].copy_from_slice(&1u32.to_le_bytes()); // read-only
    pd[188..192].copy_from_slice(&part_start_lba.to_le_bytes());
    pd[192..196].copy_from_slice(&part_len_sectors.to_le_bytes());
    write_udf_regid(&mut pd[196..228], 0, b"*Optical Disc", &neutral_impl);
    write_udf_tag(&mut pd, 5, desc_ver, 496, vds_start_lba + 2);

    // 3: Logical Volume Descriptor (Tag 6)
    let mut lvd = [0u8; SECTOR_SIZE];
    lvd[16..20].copy_from_slice(&3u32.to_le_bytes());
    write_udf_charspec(&mut lvd[20..84]);
    write_osta_dstring(&mut lvd[84..212], vol_label);
    lvd[212..216].copy_from_slice(&(SECTOR_SIZE as u32).to_le_bytes());
    write_udf_regid(&mut lvd[216..248], 0, b"*OSTA UDF Compliant", &udf_suffix);
    write_long_ad(&mut lvd[248..264], SECTOR_SIZE as u32, 0, 0); // FSD at partition block 0
    lvd[264..268].copy_from_slice(&6u32.to_le_bytes()); // map table length
    lvd[268..272].copy_from_slice(&1u32.to_le_bytes()); // 1 partition map
    write_udf_regid(&mut lvd[272..304], 0, b"*Optical Disc", &neutral_impl);
    lvd[432..436].copy_from_slice(&((2 * SECTOR_SIZE) as u32).to_le_bytes()); // LVID extent len
    lvd[436..440].copy_from_slice(&lvid_lba.to_le_bytes());
    // Type 1 Physical Partition Map (6 bytes at offset 440..446)
    lvd[440] = 1;
    lvd[441] = 6;
    lvd[442..444].copy_from_slice(&1u16.to_le_bytes());
    lvd[444..446].copy_from_slice(&0u16.to_le_bytes());
    write_udf_tag(&mut lvd, 6, desc_ver, 430, vds_start_lba + 3);

    // 4: Unallocated Space Descriptor (Tag 7)
    let mut usd = [0u8; SECTOR_SIZE];
    usd[16..20].copy_from_slice(&4u32.to_le_bytes());
    usd[20..24].copy_from_slice(&0u32.to_le_bytes());
    write_udf_tag(&mut usd, 7, desc_ver, 8, vds_start_lba + 4);

    // 5: Terminating Descriptor (Tag 8)
    let mut td = [0u8; SECTOR_SIZE];
    write_udf_tag(&mut td, 8, desc_ver, 496, vds_start_lba + 5);

    vec![pvd, iuvd, pd, lvd, usd, td]
}

fn build_lvid_sectors(
    fs_kind: DiscFilesystem,
    lvid_lba: u32,
    part_len_sectors: u32,
    next_unique_id: u64,
    num_files: u32,
    num_dirs: u32,
    session_count: u32,
    finalize: bool,
) -> [[u8; SECTOR_SIZE]; 2] {
    let desc_ver = fs_kind.udf_desc_version();
    let rev = fs_kind.udf_revision();
    let mut lvid = [0u8; SECTOR_SIZE];
    write_udf_timestamp(&mut lvid[16..28]);
    // ECMA-167 3/10.10.3: Integrity Type 0 = Open Integrity, 1 = Close Integrity.
    lvid[28..32].copy_from_slice(&u32::from(finalize).to_le_bytes());
    lvid[40..48].copy_from_slice(&next_unique_id.to_le_bytes());
    lvid[72..76].copy_from_slice(&1u32.to_le_bytes()); // num partitions
    // OSTA UDF 2.50 §2.2.6.4: 46 standard Implementation Use bytes + 11 optional trailing bytes
    // carrying the neutral multi-session counter and finalization flag ("MSESS1" + u32 + u8).
    lvid[76..80].copy_from_slice(&57u32.to_le_bytes()); // L_IU
    lvid[80..84].copy_from_slice(&0u32.to_le_bytes()); // free space
    lvid[84..88].copy_from_slice(&part_len_sectors.to_le_bytes()); // size table
    write_udf_regid(&mut lvid[88..120], 0, b"*Optical Disc", &[0u8; 8]);
    lvid[120..124].copy_from_slice(&num_files.to_le_bytes());
    lvid[124..128].copy_from_slice(&num_dirs.to_le_bytes());
    lvid[128..130].copy_from_slice(&rev.to_le_bytes());
    lvid[130..132].copy_from_slice(&rev.to_le_bytes());
    lvid[132..134].copy_from_slice(&rev.to_le_bytes());
    lvid[134..140].copy_from_slice(b"MSESS1");
    lvid[140..144].copy_from_slice(&session_count.max(1).to_le_bytes());
    lvid[144] = u8::from(finalize);
    write_udf_tag(&mut lvid, 9, desc_ver, 145 - 16, lvid_lba);

    let mut td = [0u8; SECTOR_SIZE];
    write_udf_tag(&mut td, 8, desc_ver, 496, lvid_lba + 1);
    [lvid, td]
}

fn build_avdp_sector(
    fs_kind: DiscFilesystem,
    avdp_lba: u32,
    main_vds_lba: u32,
    reserve_vds_lba: u32,
) -> [u8; SECTOR_SIZE] {
    let mut s = [0u8; SECTOR_SIZE];
    let vds_bytes = (16 * SECTOR_SIZE) as u32;
    s[16..20].copy_from_slice(&vds_bytes.to_le_bytes());
    s[20..24].copy_from_slice(&main_vds_lba.to_le_bytes());
    s[24..28].copy_from_slice(&vds_bytes.to_le_bytes());
    s[28..32].copy_from_slice(&reserve_vds_lba.to_le_bytes());
    write_udf_tag(&mut s, 2, fs_kind.udf_desc_version(), 496, avdp_lba);
    s
}

fn build_fsd_sectors(
    fs_kind: DiscFilesystem,
    vol_label: &str,
    root_fe_block: u32,
) -> [[u8; SECTOR_SIZE]; 2] {
    let desc_ver = fs_kind.udf_desc_version();
    let rev = fs_kind.udf_revision().to_le_bytes();
    let mut fsd = [0u8; SECTOR_SIZE];
    write_udf_timestamp(&mut fsd[16..28]);
    fsd[28..30].copy_from_slice(&3u16.to_le_bytes());
    fsd[30..32].copy_from_slice(&3u16.to_le_bytes());
    fsd[32..36].copy_from_slice(&1u32.to_le_bytes());
    fsd[36..40].copy_from_slice(&1u32.to_le_bytes());
    write_udf_charspec(&mut fsd[48..112]);
    write_osta_dstring(&mut fsd[112..240], vol_label);
    write_udf_charspec(&mut fsd[240..304]);
    write_osta_dstring(&mut fsd[304..336], vol_label);
    write_long_ad(&mut fsd[400..416], SECTOR_SIZE as u32, root_fe_block, 0);
    write_udf_regid(
        &mut fsd[416..448],
        0,
        b"*OSTA UDF Compliant",
        &[rev[0], rev[1], 0, 0, 0, 0, 0, 0],
    );
    write_udf_tag(&mut fsd, 256, desc_ver, 496, 0);

    let mut td = [0u8; SECTOR_SIZE];
    write_udf_tag(&mut td, 8, desc_ver, 496, 1);
    [fsd, td]
}

fn build_vrs_sector(id: &[u8; 5]) -> [u8; SECTOR_SIZE] {
    let mut s = [0u8; SECTOR_SIZE];
    s[0] = 0x00;
    s[1..6].copy_from_slice(id);
    s[6] = 0x01;
    s
}

// ---------------------------------------------------------------------------
// Tree construction & image authoring
// ---------------------------------------------------------------------------

fn build_tree(entries: &[ImageInputEntry], session_num: u32) -> Result<Vec<TreeDir>, String> {
    let mut dirs = vec![TreeDir {
        name: String::new(),
        iso_name: String::new(),
        parent_idx: 0,
        children_dirs: Vec::new(),
        files: Vec::new(),
        iso_dir_lba: 0,
        iso_dir_len: 0,
        joliet_dir_lba: 0,
        joliet_dir_len: 0,
        udf_fe_block: 0,
        udf_fid_block: 0,
        udf_fid_len: 0,
        unique_id: 0,
    }];

    let mut next_uid = 16u64;

    for entry in entries {
        let parts = normalize_disc_path(&entry.disc_path)?;
        let mut cur = 0usize;
        let dir_depth = match entry.payload {
            ImagePayload::EmptyDir => parts.len(),
            _ => parts.len() - 1,
        };
        for comp in &parts[..dir_depth] {
            let found = dirs[cur]
                .children_dirs
                .iter()
                .copied()
                .find(|&child| dirs[child].name == *comp);
            if let Some(child_idx) = found {
                cur = child_idx;
            } else {
                let existing: Vec<String> = dirs[cur]
                    .children_dirs
                    .iter()
                    .map(|&c| dirs[c].iso_name.clone())
                    .chain(dirs[cur].files.iter().map(|f| f.iso_name.clone()))
                    .collect();
                let iso_name =
                    ensure_unique_iso_name(&existing, sanitize_iso_segment(comp, true), true);
                let new_idx = dirs.len();
                dirs.push(TreeDir {
                    name: comp.clone(),
                    iso_name,
                    parent_idx: cur,
                    children_dirs: Vec::new(),
                    files: Vec::new(),
                    iso_dir_lba: 0,
                    iso_dir_len: 0,
                    joliet_dir_lba: 0,
                    joliet_dir_len: 0,
                    udf_fe_block: 0,
                    udf_fid_block: 0,
                    udf_fid_len: 0,
                    unique_id: next_uid,
                });
                next_uid += 1;
                dirs[cur].children_dirs.push(new_idx);
                cur = new_idx;
            }
        }
        if matches!(entry.payload, ImagePayload::EmptyDir) {
            continue;
        }
        let file_name = parts.last().unwrap().clone();
        let (size_bytes, source) = match &entry.payload {
            ImagePayload::File(path) => {
                let meta = fs::metadata(path)
                    .map_err(|e| format!("Cannot read source file {}: {e}", path.display()))?;
                if !meta.is_file() {
                    return Err(format!(
                        "Source path is not a regular file: {}",
                        path.display()
                    ));
                }
                (meta.len(), FileSource::Disk(path.clone()))
            }
            ImagePayload::Bytes(b) => (b.len() as u64, FileSource::Memory(b.clone())),
            ImagePayload::EmptyDir => unreachable!(),
        };
        // Replace existing file of same name if duplicated in input.
        if let Some(pos) = dirs[cur].files.iter().position(|f| f.name == file_name) {
            dirs[cur].files[pos].size_bytes = size_bytes;
            dirs[cur].files[pos].source = source;
            dirs[cur].files[pos].session = session_num;
        } else {
            let existing: Vec<String> = dirs[cur]
                .children_dirs
                .iter()
                .map(|&c| dirs[c].iso_name.clone())
                .chain(dirs[cur].files.iter().map(|f| f.iso_name.clone()))
                .collect();
            let iso_name =
                ensure_unique_iso_name(&existing, sanitize_iso_segment(&file_name, false), false);
            dirs[cur].files.push(TreeFile {
                name: file_name,
                iso_name,
                size_bytes,
                source,
                lba: 0,
                udf_fe_block: 0,
                unique_id: next_uid,
                sha256: String::new(),
                session: session_num,
            });
            next_uid += 1;
        }
    }

    // Sort directories in BFS order (required by ISO 9660 Path Table specification!)
    let mut bfs_order = Vec::with_capacity(dirs.len());
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(0usize);
    while let Some(idx) = queue.pop_front() {
        bfs_order.push(idx);
        let mut children = dirs[idx].children_dirs.clone();
        children.sort_by(|&a, &b| dirs[a].iso_name.cmp(&dirs[b].iso_name));
        dirs[idx].children_dirs = children.clone();
        dirs[idx].files.sort_by(|a, b| a.iso_name.cmp(&b.iso_name));
        for c in children {
            queue.push_back(c);
        }
    }

    let mut remap = vec![0usize; dirs.len()];
    for (new_idx, &old_idx) in bfs_order.iter().enumerate() {
        remap[old_idx] = new_idx;
    }
    let mut ordered = Vec::with_capacity(dirs.len());
    for &old_idx in &bfs_order {
        let mut d = dirs[old_idx].clone();
        d.parent_idx = remap[d.parent_idx];
        d.children_dirs = d.children_dirs.into_iter().map(|c| remap[c]).collect();
        ordered.push(d);
    }

    Ok(ordered)
}

fn full_dir_path(dirs: &[TreeDir], idx: usize, use_iso: bool) -> String {
    let mut stack = Vec::new();
    let mut cur = idx;
    while cur != 0 {
        stack.push(if use_iso {
            dirs[cur].iso_name.as_str()
        } else {
            dirs[cur].name.as_str()
        });
        cur = dirs[cur].parent_idx;
    }
    stack.reverse();
    stack.join("/")
}

/// Author a genuine, byte-valid ISO 9660 and/or UDF 2.50 / UDF 1.02 optical disc image.
pub fn write_iso_image(
    spec: &IsoImageSpec,
    output_path: &Path,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<IsoImageReceipt, String> {
    super::cdda::reject_path_traversal(output_path, "output")?;
    if spec.entries.is_empty() {
        return Err("Cannot master an optical image with zero input entries".to_owned());
    }
    for entry in &spec.entries {
        if let ImagePayload::File(ref src_path) = entry.payload {
            super::cdda::reject_path_traversal(src_path, "source")?;
            super::cdda::reject_output_source_collision(output_path, src_path, "Output path")?;
        }
    }
    super::cdda::reject_existing_output_path(output_path, "Output path")?;
    let dirs = build_tree(&spec.entries, 1)?;
    write_tree_image(
        dirs,
        &spec.volume_label,
        spec.filesystem,
        output_path,
        None,
        1,
        spec.finalize,
        on_progress,
    )
}

/// Append a new session onto an existing authored `.iso` image, preserving
/// all Session 1..N-1 file payloads at their original LBAs while adding new
/// or updated files in the appended session.
pub fn append_iso_session(
    existing_iso: &Path,
    new_entries: &[ImageInputEntry],
    volume_label_override: Option<&str>,
    finalize: bool,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<IsoImageReceipt, String> {
    super::cdda::reject_path_traversal(existing_iso, "image")?;
    if new_entries.is_empty() {
        return Err("Cannot append an empty session; supply at least one entry".to_owned());
    }
    for entry in new_entries {
        if let ImagePayload::File(ref src_path) = entry.payload {
            super::cdda::reject_path_traversal(src_path, "source")?;
            super::cdda::reject_output_source_collision(existing_iso, src_path, "Output image")?;
        }
    }
    let prior = verify_iso_image(existing_iso)?;
    if !prior.verified {
        return Err(format!(
            "Existing disc image {} failed verification before multi-session append",
            existing_iso.display()
        ));
    }
    if prior.finalized {
        return Err(format!(
            "Existing disc image {} is finalized; a finalized session cannot accept an append",
            existing_iso.display()
        ));
    }
    let fs_kind = match (prior.has_iso9660_pvd, prior.udf_nsr.as_deref()) {
        (true, Some("NSR03")) => DiscFilesystem::Iso9660Udf250,
        (true, Some("NSR02")) => DiscFilesystem::Iso9660Udf102,
        (true, None) => DiscFilesystem::Iso9660,
        (false, Some("NSR03")) => DiscFilesystem::Udf250,
        (false, Some("NSR02")) => DiscFilesystem::Iso9660Udf102,
        _ => DiscFilesystem::Iso9660Udf250,
    };
    let vol_label = volume_label_override
        .map(str::to_owned)
        .or(prior.udf_volume_label.clone())
        .or(prior.iso_volume_label.clone())
        .unwrap_or_else(|| "OPTICAL_DISC".to_owned());
    let next_session = prior.session_count.saturating_add(1);

    // Collect existing files (prefer UDF or Joliet full mixed-case paths when available).
    let existing_map = if !prior.udf_files.is_empty() {
        &prior.udf_files
    } else if !prior.joliet_files.is_empty() {
        &prior.joliet_files
    } else {
        &prior.iso_files
    };

    // Build combined tree keeping prior files as ExistingExtent references at their exact original LBAs!
    let mut all_entries: Vec<(String, Option<(u32, u64, String)>, Option<ImagePayload>)> =
        Vec::new();
    for (path, (lba, size, sha)) in existing_map {
        all_entries.push((path.clone(), Some((*lba, *size, sha.clone())), None));
    }
    for entry in new_entries {
        let norm = normalize_disc_path(&entry.disc_path)?.join("/");
        if let Some(slot) = all_entries.iter_mut().find(|(p, _, _)| *p == norm) {
            slot.1 = None;
            slot.2 = Some(entry.payload.clone());
        } else {
            all_entries.push((norm, None, Some(entry.payload.clone())));
        }
    }

    let mut dirs = vec![TreeDir {
        name: String::new(),
        iso_name: String::new(),
        parent_idx: 0,
        children_dirs: Vec::new(),
        files: Vec::new(),
        iso_dir_lba: 0,
        iso_dir_len: 0,
        joliet_dir_lba: 0,
        joliet_dir_len: 0,
        udf_fe_block: 0,
        udf_fid_block: 0,
        udf_fid_len: 0,
        unique_id: 0,
    }];
    let mut next_uid = 16u64;

    for (disc_path, existing_ext, new_payload) in all_entries {
        let parts = normalize_disc_path(&disc_path)?;
        let mut cur = 0usize;
        let is_empty_dir = matches!(new_payload, Some(ImagePayload::EmptyDir));
        let dir_depth = if is_empty_dir {
            parts.len()
        } else {
            parts.len() - 1
        };
        for comp in &parts[..dir_depth] {
            if let Some(child_idx) = dirs[cur]
                .children_dirs
                .iter()
                .copied()
                .find(|&c| dirs[c].name == *comp)
            {
                cur = child_idx;
            } else {
                let existing_names: Vec<String> = dirs[cur]
                    .children_dirs
                    .iter()
                    .map(|&c| dirs[c].iso_name.clone())
                    .chain(dirs[cur].files.iter().map(|f| f.iso_name.clone()))
                    .collect();
                let iso_name = ensure_unique_iso_name(
                    &existing_names,
                    sanitize_iso_segment(comp, true),
                    true,
                );
                let new_idx = dirs.len();
                dirs.push(TreeDir {
                    name: comp.clone(),
                    iso_name,
                    parent_idx: cur,
                    children_dirs: Vec::new(),
                    files: Vec::new(),
                    iso_dir_lba: 0,
                    iso_dir_len: 0,
                    joliet_dir_lba: 0,
                    joliet_dir_len: 0,
                    udf_fe_block: 0,
                    udf_fid_block: 0,
                    udf_fid_len: 0,
                    unique_id: next_uid,
                });
                next_uid += 1;
                dirs[cur].children_dirs.push(new_idx);
                cur = new_idx;
            }
        }
        if is_empty_dir {
            continue;
        }
        let file_name = parts.last().unwrap().clone();
        let existing_names: Vec<String> = dirs[cur]
            .children_dirs
            .iter()
            .map(|&c| dirs[c].iso_name.clone())
            .chain(dirs[cur].files.iter().map(|f| f.iso_name.clone()))
            .collect();
        let iso_name = ensure_unique_iso_name(
            &existing_names,
            sanitize_iso_segment(&file_name, false),
            false,
        );
        if let Some((lba, size_bytes, sha256)) = existing_ext {
            dirs[cur].files.push(TreeFile {
                name: file_name,
                iso_name,
                size_bytes,
                source: FileSource::ExistingExtent {
                    lba,
                    sha256: sha256.clone(),
                },
                lba,
                udf_fe_block: 0,
                unique_id: next_uid,
                sha256,
                session: prior.session_count,
            });
            next_uid += 1;
        } else if let Some(payload) = new_payload {
            let (size_bytes, source) = match payload {
                ImagePayload::File(path) => {
                    let meta = fs::metadata(&path)
                        .map_err(|e| format!("Cannot read source file {}: {e}", path.display()))?;
                    if !meta.is_file() {
                        return Err(format!("Source is not a regular file: {}", path.display()));
                    }
                    (meta.len(), FileSource::Disk(path))
                }
                ImagePayload::Bytes(b) => (b.len() as u64, FileSource::Memory(b)),
                ImagePayload::EmptyDir => unreachable!(),
            };
            dirs[cur].files.push(TreeFile {
                name: file_name,
                iso_name,
                size_bytes,
                source,
                lba: 0,
                udf_fe_block: 0,
                unique_id: next_uid,
                sha256: String::new(),
                session: next_session,
            });
            next_uid += 1;
        }
    }

    // BFS reorder for ISO 9660 path table compliance.
    let mut bfs_order = Vec::with_capacity(dirs.len());
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(0usize);
    while let Some(idx) = queue.pop_front() {
        bfs_order.push(idx);
        let mut children = dirs[idx].children_dirs.clone();
        children.sort_by(|&a, &b| dirs[a].iso_name.cmp(&dirs[b].iso_name));
        dirs[idx].children_dirs = children.clone();
        dirs[idx].files.sort_by(|a, b| a.iso_name.cmp(&b.iso_name));
        for c in children {
            queue.push_back(c);
        }
    }
    let mut remap = vec![0usize; dirs.len()];
    for (new_idx, &old_idx) in bfs_order.iter().enumerate() {
        remap[old_idx] = new_idx;
    }
    let mut ordered = Vec::with_capacity(dirs.len());
    for &old_idx in &bfs_order {
        let mut d = dirs[old_idx].clone();
        d.parent_idx = remap[d.parent_idx];
        d.children_dirs = d.children_dirs.into_iter().map(|c| remap[c]).collect();
        ordered.push(d);
    }

    write_tree_image(
        ordered,
        &vol_label,
        fs_kind,
        existing_iso,
        Some((existing_iso, prior.total_sectors)),
        next_session,
        finalize,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_tree_image(
    mut dirs: Vec<TreeDir>,
    raw_label: &str,
    fs_kind: DiscFilesystem,
    output_path: &Path,
    prior_session: Option<(&Path, u32)>,
    session_count: u32,
    finalize: bool,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<IsoImageReceipt, String> {
    let iso_label = sanitize_volume_label(raw_label);
    let udf_label = if raw_label.trim().is_empty() {
        iso_label.clone()
    } else {
        raw_label.trim().chars().take(30).collect()
    };

    // Determine layout starting sector.
    // Standard single-session layout:
    //   0..16   : System Area (zeros)
    //   16..21  : ISO PVD (16), VDST (17), UDF BEA01 (18), NSR02/03 (19), TEA01 (20)
    //   32..48  : UDF Main VDS
    //   48..64  : UDF Reserve VDS
    //   64..66  : UDF LVID + TD
    //   256     : UDF Primary AVDP
    //   257..   : ISO Path Tables + ISO Directories + UDF Partition (FSD, FEs, FIDs, File Data)
    //   N - 1   : UDF Backup AVDP
    //
    // Multi-session append layout:
    //   0..prior_end : Previous session's file data preserved at exact original LBAs!
    //   prior_end..  : New session's ISO Path Tables + ISO Directories + UDF FSD/FEs/FIDs + new file data!
    //   Partition spans from sector 257 (so both original-session LBAs and new-session LBAs lie inside Partition 0!).
    // The UDF partition always starts at sector 257: a first session writes
    // its ISO path tables and directories there, and an appended session
    // keeps the same partition so the file extents of the first session stay
    // at the LBAs they were written to.
    let part_start_lba: u32 = 257;

    let use_joliet_rr = fs_kind == DiscFilesystem::Iso9660;

    // Compute exact ISO 9660 (with Rock Ridge SU when pure ISO 9660) and Joliet directory sector counts
    // (record sizes depend only on names/attributes, not LBAs!).
    let mut iso_dir_sectors: Vec<u32> = Vec::with_capacity(dirs.len());
    let mut joliet_dir_sectors: Vec<u32> = Vec::with_capacity(dirs.len());
    for idx in 0..dirs.len() {
        let parent = dirs[idx].parent_idx;
        let mut recs = Vec::new();
        if use_joliet_rr {
            let dot_su = if idx == 0 {
                build_rr_root_dot_su(dirs[0].children_dirs.len() as u32)
            } else {
                build_rr_px(
                    true,
                    2 + dirs[idx].children_dirs.len() as u32,
                    dirs[idx].unique_id.max(2) as u32,
                )
                .to_vec()
            };
            let dotdot_su = build_rr_px(
                true,
                2 + dirs[parent].children_dirs.len() as u32,
                dirs[parent].unique_id.max(1) as u32,
            );
            recs.push(build_iso_dir_record_with_su(0, 0, true, &[0x00], &dot_su));
            recs.push(build_iso_dir_record_with_su(0, 0, true, &[0x01], &dotdot_su));
            for &child in &dirs[idx].children_dirs {
                let id = dirs[child].iso_name.as_bytes();
                let base_padded = 33 + id.len() + ((33 + id.len()) % 2);
                let su = build_rr_entry_su(
                    &dirs[child].name,
                    true,
                    2 + dirs[child].children_dirs.len() as u32,
                    dirs[child].unique_id.max(2) as u32,
                    base_padded,
                );
                recs.push(build_iso_dir_record_with_su(0, 0, true, id, &su));
            }
            for f in &dirs[idx].files {
                let id = f.iso_name.as_bytes();
                let base_padded = 33 + id.len() + ((33 + id.len()) % 2);
                let su = build_rr_entry_su(
                    &f.name,
                    false,
                    1,
                    f.unique_id.max(2) as u32,
                    base_padded,
                );
                recs.extend(build_iso_file_records_with_su(0, f.size_bytes, id, &su)?);
            }
        } else {
            recs.push(build_iso_dir_record(0, 0, true, &[0x00]));
            recs.push(build_iso_dir_record(0, 0, true, &[0x01]));
            for &child in &dirs[idx].children_dirs {
                recs.push(build_iso_dir_record(
                    0,
                    0,
                    true,
                    dirs[child].iso_name.as_bytes(),
                ));
            }
            for f in &dirs[idx].files {
                recs.extend(build_iso_file_records_with_su(
                    0,
                    f.size_bytes,
                    f.iso_name.as_bytes(),
                    &[],
                )?);
            }
        }
        let packed = pack_iso_directory_records(&recs);
        dirs[idx].iso_dir_len = packed.len() as u32;
        iso_dir_sectors.push((packed.len() / SECTOR_SIZE) as u32);

        if use_joliet_rr {
            let mut jrecs = Vec::new();
            jrecs.push(build_iso_dir_record(0, 0, true, &[0x00]));
            jrecs.push(build_iso_dir_record(0, 0, true, &[0x01]));
            let mut child_ids: Vec<Vec<u8>> = dirs[idx]
                .children_dirs
                .iter()
                .map(|&c| encode_joliet_file_id(&dirs[c].name, true))
                .collect();
            child_ids.sort();
            for jid in &child_ids {
                jrecs.push(build_iso_dir_record(0, 0, true, jid));
            }
            let mut file_ids: Vec<(Vec<u8>, u64)> = dirs[idx]
                .files
                .iter()
                .map(|f| (encode_joliet_file_id(&f.name, false), f.size_bytes))
                .collect();
            file_ids.sort_by(|a, b| a.0.cmp(&b.0));
            for (jid, sz) in &file_ids {
                jrecs.extend(build_iso_file_records_with_su(0, *sz, jid, &[])?);
            }
            let jpacked = pack_iso_directory_records(&jrecs);
            dirs[idx].joliet_dir_len = jpacked.len() as u32;
            joliet_dir_sectors.push((jpacked.len() / SECTOR_SIZE) as u32);
        } else {
            joliet_dir_sectors.push(0);
        }
    }

    let (sample_pt_l, _) = build_path_tables(&dirs);
    let path_table_bytes = sample_pt_l.len() as u32;
    let path_table_sectors = path_table_bytes.div_ceil(SECTOR_SIZE as u32).max(1);

    let (joliet_pt_bytes, joliet_pt_sectors) = if use_joliet_rr {
        let (sample_jpt_l, _) = build_joliet_path_tables(&dirs);
        let bytes = sample_jpt_l.len() as u32;
        (bytes, bytes.div_ceil(SECTOR_SIZE as u32).max(1))
    } else {
        (0u32, 0u32)
    };

    let mut joliet_meta_start = 0u32;
    let (iso_meta_start, final_part_start, mut next_lba, fsd_part_block) =
        if let Some((_, prior_sectors)) = prior_session {
            // Keep prior file extents untouched (all sit at >= 257 for UDF or >= 19 for ISO).
            // Place new session's ISO/Joliet tables + new UDF metadata + new file payloads starting at prior_sectors!
            let append_start = prior_sectors;
            let iso_start = append_start;
            let mut cur = iso_start;
            if fs_kind.has_iso9660() {
                cur += path_table_sectors * 2;
                for (idx, &sec_cnt) in iso_dir_sectors.iter().enumerate() {
                    dirs[idx].iso_dir_lba = cur;
                    cur += sec_cnt;
                }
            }
            if use_joliet_rr {
                joliet_meta_start = cur;
                cur += joliet_pt_sectors * 2;
                for (idx, &sec_cnt) in joliet_dir_sectors.iter().enumerate() {
                    dirs[idx].joliet_dir_lba = cur;
                    cur += sec_cnt;
                }
            }
            let fsd_blk = if fs_kind.has_udf() {
                cur - part_start_lba
            } else {
                0
            };
            (iso_start, part_start_lba, cur, fsd_blk)
        } else {
            // Pure ISO 9660 puts PVD at 16, Joliet SVD at 17, VDST at 18 -> metadata starts at 19.
            let mut cur = if fs_kind.has_udf() { 257u32 } else { 19u32 };
            let iso_start = cur;
            if fs_kind.has_iso9660() {
                cur += path_table_sectors * 2;
                for (idx, &sec_cnt) in iso_dir_sectors.iter().enumerate() {
                    dirs[idx].iso_dir_lba = cur;
                    cur += sec_cnt;
                }
            }
            if use_joliet_rr {
                joliet_meta_start = cur;
                cur += joliet_pt_sectors * 2;
                for (idx, &sec_cnt) in joliet_dir_sectors.iter().enumerate() {
                    dirs[idx].joliet_dir_lba = cur;
                    cur += sec_cnt;
                }
            }
            (iso_start, cur, cur, 0u32)
        };

    // Allocate UDF metadata blocks (FSD + TD, then directory FE + FID blocks, then file FEs).
    let mut num_files = 0u32;
    let num_dirs = dirs.len() as u32;
    if fs_kind.has_udf() {
        // 2 blocks for FSD + TD
        next_lba += 2;
        for idx in 0..dirs.len() {
            dirs[idx].udf_fe_block = next_lba - final_part_start;
            next_lba += 1;

            // Compute exact FID stream byte length for directory `idx`.
            let mut fid_len = 0usize;
            fid_len += build_udf_fid(fs_kind.udf_desc_version(), 0x0A, None, 0, 0).len();
            for &child in &dirs[idx].children_dirs {
                fid_len += build_udf_fid(
                    fs_kind.udf_desc_version(),
                    0x02,
                    Some(&dirs[child].name),
                    0,
                    0,
                )
                .len();
            }
            for f in &dirs[idx].files {
                fid_len += build_udf_fid(
                    fs_kind.udf_desc_version(),
                    0x00,
                    Some(&f.name),
                    0,
                    0,
                )
                .len();
            }
            dirs[idx].udf_fid_block = next_lba - final_part_start;
            dirs[idx].udf_fid_len = fid_len as u32;
            next_lba += fid_len.div_ceil(SECTOR_SIZE).max(1) as u32;
        }
        for d in &mut dirs {
            for f in &mut d.files {
                f.udf_fe_block = next_lba - final_part_start;
                next_lba += 1;
            }
        }
    }

    // Allocate file payload LBAs for new files (existing session files retain their original LBA).
    let mut total_payload_bytes = 0u64;
    for d in &mut dirs {
        for f in &mut d.files {
            num_files += 1;
            match &f.source {
                FileSource::ExistingExtent { lba, .. } => {
                    f.lba = *lba;
                }
                _ => {
                    f.lba = if f.size_bytes > 0 { next_lba } else { 0 };
                    let sectors = f.size_bytes.div_ceil(SECTOR_SIZE as u64) as u32;
                    next_lba += sectors;
                    total_payload_bytes += f.size_bytes;
                }
            }
        }
    }

    // Add 1 sector for Backup AVDP (when UDF is enabled).
    let part_len_sectors = if fs_kind.has_udf() {
        next_lba.saturating_sub(final_part_start).max(2)
    } else {
        0
    };
    let total_sectors = if fs_kind.has_udf() {
        (final_part_start + part_len_sectors + 1).max(258)
    } else {
        next_lba.max(20)
    };
    let backup_avdp_lba = total_sectors - 1;

    // Refuse source collisions or overwriting pre-existing output paths before touching disk.
    for d in &dirs {
        for f in &d.files {
            if let FileSource::Disk(ref src_path) = f.source {
                super::cdda::reject_path_traversal(src_path, "source")?;
                super::cdda::reject_output_source_collision(output_path, src_path, "Output path")?;
            }
        }
    }
    if prior_session.is_none() {
        super::cdda::reject_existing_output_path(output_path, "Output path")?;
    }

    let created_parents = match output_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => {
            super::cdda::create_missing_parent_dirs(parent)?
        }
        _ => Vec::new(),
    };
    struct TmpIsoGuard {
        path: PathBuf,
        created_parents: Vec<PathBuf>,
        committed: bool,
    }
    impl Drop for TmpIsoGuard {
        fn drop(&mut self) {
            if !self.committed {
                let _ = fs::remove_file(&self.path);
                for p in &self.created_parents {
                    let _ = fs::remove_dir(p);
                }
            }
        }
    }
    let seq = super::cdda::STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let out_file_name = output_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("image.iso");
    let tmp_name = format!(".{out_file_name}.staging-{pid}-{seq}.tmp");
    let tmp_path = match output_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    };
    let mut tmp_guard = TmpIsoGuard {
        path: tmp_path,
        created_parents,
        committed: false,
    };
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_guard.path)
        .map_err(|e| format!("Cannot create image {}: {e}", tmp_guard.path.display()))?;
    out.set_len(u64::from(total_sectors) * SECTOR_SIZE as u64)
        .map_err(|e| format!("Cannot size image {}: {e}", tmp_guard.path.display()))?;

    // If appending a session, stream-copy the intact previous-session data sectors in bounded chunks.
    if let Some((existing_path, prior_sectors)) = prior_session {
        let copy_total = u64::from(prior_sectors) * SECTOR_SIZE as u64;
        let mut src = File::open(existing_path)
            .map_err(|e| format!("Cannot open existing ISO {}: {e}", existing_path.display()))?;
        out.seek(SeekFrom::Start(0))
            .map_err(|e| format!("Seek failed: {e}"))?;
        let chunk_cap = crate::memory_budget::delivery_chunk_bytes(
            &crate::memory_budget::shared_system_policy(),
            1024 * 1024,
        )
        .max(SECTOR_SIZE);
        let mut copy_buf = vec![0u8; chunk_cap];
        let mut remaining = copy_total;
        while remaining > 0 {
            let want = (remaining as usize).min(copy_buf.len());
            src.read_exact(&mut copy_buf[..want])
                .map_err(|e| format!("Read prior session {} failed: {e}", existing_path.display()))?;
            out.write_all(&copy_buf[..want])
                .map_err(|e| format!("Copy prior session failed: {e}"))?;
            remaining -= want as u64;
        }
    }

    let write_sector = |file: &mut File, lba: u32, data: &[u8]| -> Result<(), String> {
        file.seek(SeekFrom::Start(u64::from(lba) * SECTOR_SIZE as u64))
            .map_err(|e| format!("Seek LBA {lba}: {e}"))?;
        file.write_all(data)
            .map_err(|e| format!("Write LBA {lba}: {e}"))
    };

    // 1. Write ISO 9660 Volume Descriptors (PVD + VDST) and Path Tables + Directories.
    if fs_kind.has_iso9660() {
        let pt_l_lba = iso_meta_start;
        let pt_m_lba = iso_meta_start + path_table_sectors;
        let (pt_l, pt_m) = build_path_tables(&dirs);

        let mut pvd = [0u8; SECTOR_SIZE];
        pvd[0] = 0x01;
        pvd[1..6].copy_from_slice(b"CD001");
        pvd[6] = 0x01;
        write_iso_str(&mut pvd[8..40], "OPTICAL");
        write_iso_str(&mut pvd[40..72], &iso_label);
        write_both_u32(&mut pvd[80..88], total_sectors);
        write_both_u16(&mut pvd[120..124], 1);
        write_both_u16(&mut pvd[124..128], 1);
        write_both_u16(&mut pvd[128..132], SECTOR_SIZE as u16);
        write_both_u32(&mut pvd[132..140], path_table_bytes);
        pvd[140..144].copy_from_slice(&pt_l_lba.to_le_bytes());
        pvd[148..152].copy_from_slice(&pt_m_lba.to_be_bytes());
        let root_rec = build_iso_dir_record(dirs[0].iso_dir_lba, dirs[0].iso_dir_len, true, &[0x00]);
        pvd[156..156 + root_rec.len()].copy_from_slice(&root_rec);
        write_iso_str(&mut pvd[190..318], &iso_label);
        write_iso_str(&mut pvd[318..446], "");
        write_iso_str(&mut pvd[446..574], "");
        write_iso_str(&mut pvd[574..702], "");
        write_iso_str(&mut pvd[702..739], "");
        write_iso_str(&mut pvd[739..776], "");
        write_iso_str(&mut pvd[776..813], "");
        pvd[813..830].copy_from_slice(b"2026010100000000\0");
        pvd[830..847].copy_from_slice(b"2026010100000000\0");
        pvd[847..864].copy_from_slice(b"0000000000000000\0");
        pvd[864..881].copy_from_slice(b"2026010100000000\0");
        pvd[881] = 0x01;
        // Record session count & finalize state in the reserved application-use area
        // (bytes 883..1395 of ECMA-119 PVD) using a neutral marker so multi-session
        // appends preserve exact session count cleanly without altering standard fields.
        pvd[883..889].copy_from_slice(b"MSESS1");
        pvd[889..893].copy_from_slice(&session_count.to_le_bytes());
        pvd[893] = u8::from(finalize);
        write_sector(&mut out, 16, &pvd)?;

        if use_joliet_rr {
            let jpt_l_lba = joliet_meta_start;
            let jpt_m_lba = joliet_meta_start + joliet_pt_sectors;
            let (jpt_l, jpt_m) = build_joliet_path_tables(&dirs);

            let mut svd = [0u8; SECTOR_SIZE];
            svd[0] = 0x02;
            svd[1..6].copy_from_slice(b"CD001");
            svd[6] = 0x01;
            svd[7] = 0x00;
            write_joliet_ucs2_str(&mut svd[8..40], "OPTICAL");
            write_joliet_ucs2_str(&mut svd[40..72], &udf_label);
            write_both_u32(&mut svd[80..88], total_sectors);
            // Joliet UCS-2 Level 3 escape sequence "%/E" (IEEE / Microsoft Joliet spec).
            svd[88..91].copy_from_slice(b"%/E");
            write_both_u16(&mut svd[120..124], 1);
            write_both_u16(&mut svd[124..128], 1);
            write_both_u16(&mut svd[128..132], SECTOR_SIZE as u16);
            write_both_u32(&mut svd[132..140], joliet_pt_bytes);
            svd[140..144].copy_from_slice(&jpt_l_lba.to_le_bytes());
            svd[148..152].copy_from_slice(&jpt_m_lba.to_be_bytes());
            let jroot_rec = build_iso_dir_record(
                dirs[0].joliet_dir_lba,
                dirs[0].joliet_dir_len,
                true,
                &[0x00],
            );
            svd[156..156 + jroot_rec.len()].copy_from_slice(&jroot_rec);
            write_joliet_ucs2_str(&mut svd[190..318], &udf_label);
            write_joliet_ucs2_str(&mut svd[318..446], "");
            write_joliet_ucs2_str(&mut svd[446..574], "");
            write_joliet_ucs2_str(&mut svd[574..702], "");
            svd[813..830].copy_from_slice(b"2026010100000000\0");
            svd[830..847].copy_from_slice(b"2026010100000000\0");
            svd[847..864].copy_from_slice(b"0000000000000000\0");
            svd[864..881].copy_from_slice(b"2026010100000000\0");
            svd[881] = 0x01;
            write_sector(&mut out, 17, &svd)?;

            let mut vdst = [0u8; SECTOR_SIZE];
            vdst[0] = 0xFF;
            vdst[1..6].copy_from_slice(b"CD001");
            vdst[6] = 0x01;
            write_sector(&mut out, 18, &vdst)?;

            write_sector(&mut out, jpt_l_lba, &jpt_l)?;
            write_sector(&mut out, jpt_m_lba, &jpt_m)?;
        } else {
            let mut vdst = [0u8; SECTOR_SIZE];
            vdst[0] = 0xFF;
            vdst[1..6].copy_from_slice(b"CD001");
            vdst[6] = 0x01;
            write_sector(&mut out, 17, &vdst)?;
        }

        write_sector(&mut out, pt_l_lba, &pt_l)?;
        write_sector(&mut out, pt_m_lba, &pt_m)?;

        for idx in 0..dirs.len() {
            let parent = dirs[idx].parent_idx;
            let mut recs = Vec::new();
            if use_joliet_rr {
                let dot_su = if idx == 0 {
                    build_rr_root_dot_su(dirs[0].children_dirs.len() as u32)
                } else {
                    build_rr_px(
                        true,
                        2 + dirs[idx].children_dirs.len() as u32,
                        dirs[idx].unique_id.max(2) as u32,
                    )
                    .to_vec()
                };
                let dotdot_su = build_rr_px(
                    true,
                    2 + dirs[parent].children_dirs.len() as u32,
                    dirs[parent].unique_id.max(1) as u32,
                );
                recs.push(build_iso_dir_record_with_su(
                    dirs[idx].iso_dir_lba,
                    dirs[idx].iso_dir_len,
                    true,
                    &[0x00],
                    &dot_su,
                ));
                recs.push(build_iso_dir_record_with_su(
                    dirs[parent].iso_dir_lba,
                    dirs[parent].iso_dir_len,
                    true,
                    &[0x01],
                    &dotdot_su,
                ));
                for &child in &dirs[idx].children_dirs {
                    let id = dirs[child].iso_name.as_bytes();
                    let base_padded = 33 + id.len() + ((33 + id.len()) % 2);
                    let su = build_rr_entry_su(
                        &dirs[child].name,
                        true,
                        2 + dirs[child].children_dirs.len() as u32,
                        dirs[child].unique_id.max(2) as u32,
                        base_padded,
                    );
                    recs.push(build_iso_dir_record_with_su(
                        dirs[child].iso_dir_lba,
                        dirs[child].iso_dir_len,
                        true,
                        id,
                        &su,
                    ));
                }
                for f in &dirs[idx].files {
                    let id = f.iso_name.as_bytes();
                    let base_padded = 33 + id.len() + ((33 + id.len()) % 2);
                    let su = build_rr_entry_su(
                        &f.name,
                        false,
                        1,
                        f.unique_id.max(2) as u32,
                        base_padded,
                    );
                    recs.extend(build_iso_file_records_with_su(f.lba, f.size_bytes, id, &su)?);
                }
            } else {
                recs.push(build_iso_dir_record(
                    dirs[idx].iso_dir_lba,
                    dirs[idx].iso_dir_len,
                    true,
                    &[0x00],
                ));
                recs.push(build_iso_dir_record(
                    dirs[parent].iso_dir_lba,
                    dirs[parent].iso_dir_len,
                    true,
                    &[0x01],
                ));
                for &child in &dirs[idx].children_dirs {
                    recs.push(build_iso_dir_record(
                        dirs[child].iso_dir_lba,
                        dirs[child].iso_dir_len,
                        true,
                        dirs[child].iso_name.as_bytes(),
                    ));
                }
                for f in &dirs[idx].files {
                    recs.extend(build_iso_file_records_with_su(
                        f.lba,
                        f.size_bytes,
                        f.iso_name.as_bytes(),
                        &[],
                    )?);
                }
            }
            let packed = pack_iso_directory_records(&recs);
            write_sector(&mut out, dirs[idx].iso_dir_lba, &packed)?;

            if use_joliet_rr {
                let mut jrecs = Vec::new();
                jrecs.push(build_iso_dir_record(
                    dirs[idx].joliet_dir_lba,
                    dirs[idx].joliet_dir_len,
                    true,
                    &[0x00],
                ));
                jrecs.push(build_iso_dir_record(
                    dirs[parent].joliet_dir_lba,
                    dirs[parent].joliet_dir_len,
                    true,
                    &[0x01],
                ));
                let mut jchildren: Vec<(Vec<u8>, u32, u32)> = dirs[idx]
                    .children_dirs
                    .iter()
                    .map(|&c| {
                        (
                            encode_joliet_file_id(&dirs[c].name, true),
                            dirs[c].joliet_dir_lba,
                            dirs[c].joliet_dir_len,
                        )
                    })
                    .collect();
                jchildren.sort_by(|a, b| a.0.cmp(&b.0));
                for (jid, lba, len) in &jchildren {
                    jrecs.push(build_iso_dir_record(*lba, *len, true, jid));
                }
                let mut jfiles: Vec<(Vec<u8>, u32, u64)> = dirs[idx]
                    .files
                    .iter()
                    .map(|f| (encode_joliet_file_id(&f.name, false), f.lba, f.size_bytes))
                    .collect();
                jfiles.sort_by(|a, b| a.0.cmp(&b.0));
                for (jid, lba, sz) in &jfiles {
                    jrecs.extend(build_iso_file_records_with_su(*lba, *sz, jid, &[])?);
                }
                let jpacked = pack_iso_directory_records(&jrecs);
                write_sector(&mut out, dirs[idx].joliet_dir_lba, &jpacked)?;
            }
        }
    }

    // 2. Write UDF Volume Recognition Sequence, Main/Reserve VDS, LVID, AVDP, FSD, FEs, and FIDs.
    if fs_kind.has_udf() {
        let vrs_base = if fs_kind.has_iso9660() { 18u32 } else { 16u32 };
        write_sector(&mut out, vrs_base, &build_vrs_sector(b"BEA01"))?;
        write_sector(&mut out, vrs_base + 1, &build_vrs_sector(fs_kind.udf_nsr_id()))?;
        write_sector(&mut out, vrs_base + 2, &build_vrs_sector(b"TEA01"))?;

        let main_vds = build_vds_sectors(
            fs_kind,
            &udf_label,
            32,
            final_part_start,
            part_len_sectors,
            64,
        );
        for (i, sec) in main_vds.iter().enumerate() {
            let mut s = *sec;
            // Patch LVD's FSD block pointer for multi-session append where FSD lives at fsd_part_block.
            if i == 3 && fsd_part_block != 0 {
                write_long_ad(&mut s[248..264], SECTOR_SIZE as u32, fsd_part_block, 0);
                write_udf_tag(&mut s, 6, fs_kind.udf_desc_version(), 430, 32 + i as u32);
            }
            write_sector(&mut out, 32 + i as u32, &s)?;
        }
        let res_vds = build_vds_sectors(
            fs_kind,
            &udf_label,
            48,
            final_part_start,
            part_len_sectors,
            64,
        );
        for (i, sec) in res_vds.iter().enumerate() {
            let mut s = *sec;
            if i == 3 && fsd_part_block != 0 {
                write_long_ad(&mut s[248..264], SECTOR_SIZE as u32, fsd_part_block, 0);
                write_udf_tag(&mut s, 6, fs_kind.udf_desc_version(), 430, 48 + i as u32);
            }
            write_sector(&mut out, 48 + i as u32, &s)?;
        }

        let max_uid = dirs
            .iter()
            .map(|d| d.unique_id)
            .chain(dirs.iter().flat_map(|d| d.files.iter().map(|f| f.unique_id)))
            .max()
            .unwrap_or(16)
            + 1;
        let lvid_pair = build_lvid_sectors(
            fs_kind,
            64,
            part_len_sectors,
            max_uid,
            num_files,
            num_dirs,
            session_count,
            finalize,
        );
        write_sector(&mut out, 64, &lvid_pair[0])?;
        write_sector(&mut out, 65, &lvid_pair[1])?;

        // Primary AVDP at LBA 256 and Backup AVDP at last sector.
        write_sector(&mut out, 256, &build_avdp_sector(fs_kind, 256, 32, 48))?;
        write_sector(
            &mut out,
            backup_avdp_lba,
            &build_avdp_sector(fs_kind, backup_avdp_lba, 32, 48),
        )?;

        // File Set Descriptor + Terminating Descriptor.
        let mut fsd_pair = build_fsd_sectors(fs_kind, &udf_label, dirs[0].udf_fe_block);
        if fsd_part_block != 0 {
            write_udf_tag(
                &mut fsd_pair[0],
                256,
                fs_kind.udf_desc_version(),
                496,
                fsd_part_block,
            );
            write_udf_tag(
                &mut fsd_pair[1],
                8,
                fs_kind.udf_desc_version(),
                496,
                fsd_part_block + 1,
            );
        }
        write_sector(&mut out, final_part_start + fsd_part_block, &fsd_pair[0])?;
        write_sector(&mut out, final_part_start + fsd_part_block + 1, &fsd_pair[1])?;

        // Directory FEs + FID streams.
        for idx in 0..dirs.len() {
            let parent_fe = dirs[dirs[idx].parent_idx].udf_fe_block;
            let link_count = (1 + dirs[idx].children_dirs.len()).min(usize::from(u16::MAX)) as u16;
            let fe = build_udf_file_entry(
                fs_kind,
                dirs[idx].udf_fe_block,
                true,
                link_count,
                u64::from(dirs[idx].udf_fid_len),
                dirs[idx].unique_id,
                dirs[idx].udf_fid_block,
            );
            write_sector(&mut out, final_part_start + dirs[idx].udf_fe_block, &fe)?;

            let mut fid_stream = Vec::with_capacity(dirs[idx].udf_fid_len as usize);
            let push_fid = |stream: &mut Vec<u8>,
                            chars: u8,
                            name: Option<&str>,
                            target_fe: u32| {
                let loc = dirs[idx].udf_fid_block + (stream.len() / SECTOR_SIZE) as u32;
                let fid = build_udf_fid(fs_kind.udf_desc_version(), chars, name, target_fe, loc);
                stream.extend_from_slice(&fid);
            };
            push_fid(&mut fid_stream, 0x0A, None, parent_fe);
            for &child in &dirs[idx].children_dirs {
                push_fid(
                    &mut fid_stream,
                    0x02,
                    Some(&dirs[child].name),
                    dirs[child].udf_fe_block,
                );
            }
            for f in &dirs[idx].files {
                push_fid(&mut fid_stream, 0x00, Some(&f.name), f.udf_fe_block);
            }
            write_sector(&mut out, final_part_start + dirs[idx].udf_fid_block, &fid_stream)?;
        }

        // File FEs.
        for d in &dirs {
            for f in &d.files {
                let data_rel_block = if f.size_bytes > 0 {
                    f.lba.saturating_sub(final_part_start)
                } else {
                    0
                };
                let fe = build_udf_file_entry(
                    fs_kind,
                    f.udf_fe_block,
                    false,
                    1,
                    f.size_bytes,
                    f.unique_id,
                    data_rel_block,
                );
                write_sector(&mut out, final_part_start + f.udf_fe_block, &fe)?;
            }
        }
    }

    // 3. Stream all new file payloads to their allocated LBAs and compute per-file SHA-256.
    let mut written_payload_bytes = 0u64;
    let mut file_records = Vec::new();
    let mut copy_buf = vec![0u8; 64 * 1024];

    for idx in 0..dirs.len() {
        let dir_udf = full_dir_path(&dirs, idx, false);
        let dir_iso = full_dir_path(&dirs, idx, true);
        for f in &mut dirs[idx].files {
            let disc_path = if dir_udf.is_empty() {
                f.name.clone()
            } else {
                format!("{dir_udf}/{}", f.name)
            };
            let iso_clean = f.iso_name.strip_suffix(";1").unwrap_or(&f.iso_name);
            let iso_path = if dir_iso.is_empty() {
                iso_clean.to_owned()
            } else {
                format!("{dir_iso}/{iso_clean}")
            };

            let sha = match &f.source {
                FileSource::ExistingExtent { sha256, .. } => sha256.clone(),
                FileSource::Memory(bytes) => {
                    if !bytes.is_empty() {
                        write_sector(&mut out, f.lba, bytes)?;
                    }
                    written_payload_bytes += bytes.len() as u64;
                    on_progress("mastering", written_payload_bytes, total_payload_bytes.max(1));
                    format!("{:x}", Sha256::digest(bytes))
                }
                FileSource::Disk(src_path) => {
                    let mut src = File::open(src_path).map_err(|e| {
                        format!("Cannot open source {}: {e}", src_path.display())
                    })?;
                    let mut hasher = Sha256::new();
                    if f.size_bytes > 0 {
                        out.seek(SeekFrom::Start(u64::from(f.lba) * SECTOR_SIZE as u64))
                            .map_err(|e| format!("Seek LBA {}: {e}", f.lba))?;
                    }
                    let mut copied = 0u64;
                    loop {
                        let n = src
                            .read(&mut copy_buf)
                            .map_err(|e| format!("Read {}: {e}", src_path.display()))?;
                        if n == 0 {
                            break;
                        }
                        out.write_all(&copy_buf[..n])
                            .map_err(|e| format!("Write {}: {e}", tmp_guard.path.display()))?;
                        hasher.update(&copy_buf[..n]);
                        copied += n as u64;
                        written_payload_bytes += n as u64;
                        on_progress(
                            "mastering",
                            written_payload_bytes,
                            total_payload_bytes.max(1),
                        );
                    }
                    if copied != f.size_bytes {
                        return Err(format!(
                            "Source file {} changed size while mastering (expected {}, read {})",
                            src_path.display(),
                            f.size_bytes,
                            copied
                        ));
                    }
                    format!("{:x}", hasher.finalize())
                }
            };
            f.sha256 = sha.clone();
            file_records.push(AuthoredFileRecord {
                disc_path,
                iso_path,
                lba: f.lba,
                size_bytes: f.size_bytes,
                sha256: sha,
                session: f.session,
            });
        }
    }

    out.flush().map_err(|e| format!("Flush image: {e}"))?;
    drop(out);

    for d in &dirs {
        for f in &d.files {
            if let FileSource::Disk(ref src_path) = f.source {
                super::cdda::reject_path_traversal(src_path, "source")?;
                super::cdda::reject_output_source_collision(output_path, src_path, "Output path")?;
            }
        }
    }
    if prior_session.is_none() {
        super::cdda::reject_existing_output_path(output_path, "Output path")?;
    }

    // Rename temp file into place atomically.
    fs::rename(&tmp_guard.path, output_path)
        .map_err(|e| format!("Publish image {}: {e}", output_path.display()))?;
    tmp_guard.committed = true;

    // Compute whole-image SHA-256.
    on_progress("checksumming", 0, u64::from(total_sectors) * SECTOR_SIZE as u64);
    let image_sha256 = sha256_file(output_path)?;
    on_progress(
        "checksumming",
        u64::from(total_sectors) * SECTOR_SIZE as u64,
        u64::from(total_sectors) * SECTOR_SIZE as u64,
    );

    Ok(IsoImageReceipt {
        output_path: output_path.to_path_buf(),
        volume_label: udf_label,
        filesystem: fs_kind.as_str().to_owned(),
        total_sectors,
        total_bytes: u64::from(total_sectors) * SECTOR_SIZE as u64,
        file_count: file_records.len(),
        directory_count: dirs.len(),
        session_count,
        finalized: finalize,
        image_sha256,
        files: file_records,
    })
}

/// Compute streaming SHA-256 hex digest of any file on disk.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

// ---------------------------------------------------------------------------
// Independent byte-level ISO 9660 + UDF 1.02 / 2.50 parser & verifier
// ---------------------------------------------------------------------------

fn sector_offset(lba: u32) -> Result<u64, String> {
    u64::from(lba)
        .checked_mul(SECTOR_SIZE as u64)
        .ok_or_else(|| format!("LBA {lba} overflows the sector offset"))
}

fn read_sector(file: &mut File, lba: u32) -> Result<[u8; SECTOR_SIZE], String> {
    let mut buf = [0u8; SECTOR_SIZE];
    file.seek(SeekFrom::Start(sector_offset(lba)?))
        .map_err(|e| format!("Seek LBA {lba}: {e}"))?;
    file.read_exact(&mut buf)
        .map_err(|e| format!("Read LBA {lba}: {e}"))?;
    Ok(buf)
}

fn read_extent_bytes(
    file: &mut File,
    lba: u32,
    len: u64,
    max_len: u64,
) -> Result<Vec<u8>, String> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if len > max_len {
        return Err(format!(
            "Extent at LBA {lba} claims {len} bytes, beyond the {max_len}-byte verification read cap"
        ));
    }
    let mut buf = vec![0u8; len as usize];
    file.seek(SeekFrom::Start(sector_offset(lba)?))
        .map_err(|e| format!("Seek extent LBA {lba}: {e}"))?;
    file.read_exact(&mut buf)
        .map_err(|e| format!("Read extent LBA {lba} ({len} bytes): {e}"))?;
    Ok(buf)
}

fn sha256_extents(file: &mut File, extents: &[(u32, u32)]) -> Result<String, String> {
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    for &(lba, len) in extents {
        if len == 0 {
            continue;
        }
        file.seek(SeekFrom::Start(sector_offset(lba)?))
            .map_err(|e| format!("Seek extent LBA {lba}: {e}"))?;
        let mut remaining = u64::from(len);
        while remaining > 0 {
            let want = (remaining as usize).min(buf.len());
            file.read_exact(&mut buf[..want])
                .map_err(|e| format!("Read extent LBA {lba}: {e}"))?;
            hasher.update(&buf[..want]);
            remaining -= want as u64;
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn sha256_extent(file: &mut File, lba: u32, len: u64) -> Result<String, String> {
    if len == 0 {
        return Ok(format!("{:x}", Sha256::digest([])));
    }
    file.seek(SeekFrom::Start(sector_offset(lba)?))
        .map_err(|e| format!("Seek extent LBA {lba}: {e}"))?;
    let mut hasher = Sha256::new();
    let mut remaining = len;
    let mut buf = [0u8; 64 * 1024];
    while remaining > 0 {
        let want = (remaining as usize).min(buf.len());
        file.read_exact(&mut buf[..want])
            .map_err(|e| format!("Read extent LBA {lba}: {e}"))?;
        hasher.update(&buf[..want]);
        remaining -= want as u64;
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Disc identifiers are individual path components, never host paths.
fn validate_image_identifier(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.chars().any(|ch| matches!(ch, '/' | '\\' | ':'))
        || name.chars().any(char::is_control)
    {
        return Err(format!("Unsafe disc identifier {name:?}"));
    }
    Ok(())
}

/// Validate an ISO 9660 or Joliet directory-record file identifier.
///
/// Preserves lossy decoding and ECMA-119 trailing space padding accepted on
/// real foreign images while rejecting malformed `;version` suffixes (such as
/// `NAME.;1/ESCAPE`) and unsafe path-traversal or control-character components.
fn parse_record_identifier(raw: &str, iso_trailing_dot: bool) -> Result<String, String> {
    let base = match raw.split_once(';') {
        Some((base, version)) => {
            let trimmed_ver = version.trim_end_matches(' ');
            if trimmed_ver.is_empty() || !trimmed_ver.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!("Unsafe disc identifier {raw:?}"));
            }
            base
        }
        None => raw,
    };
    let clean = if iso_trailing_dot {
        base.trim_end_matches('.')
    } else {
        base
    };
    validate_image_identifier(clean)?;
    Ok(clean.to_owned())
}

fn parse_iso_dir_tree(
    file: &mut File,
    dir_lba: u32,
    dir_len: u32,
    prefix: &str,
    depth: usize,
    ancestors: &mut Vec<(u32, u32)>,
    out: &mut BTreeMap<String, (u32, u64, String)>,
) -> Result<(), String> {
    if depth > MAX_DIR_TREE_DEPTH {
        return Err(format!(
            "ISO 9660 directory tree exceeds the depth bound of {MAX_DIR_TREE_DEPTH}"
        ));
    }
    let bytes =
        read_extent_bytes(file, dir_lba, u64::from(dir_len), MAX_DIR_EXTENT_BYTES)?;
    let mut pos = 0usize;
    let mut pending_multi: Option<(String, Vec<(u32, u32)>)> = None;
    let mut seen_entries = BTreeSet::new();
    while pos < bytes.len() {
        let rec_len = bytes[pos] as usize;
        if rec_len == 0 {
            pos = ((pos / SECTOR_SIZE) + 1) * SECTOR_SIZE;
            continue;
        }
        if rec_len < 34 || pos + rec_len > bytes.len() {
            return Err(format!("Malformed ISO 9660 directory record at offset {pos}"));
        }
        let lba_le = u32::from_le_bytes(bytes[pos + 2..pos + 6].try_into().unwrap());
        let lba_be = u32::from_be_bytes(bytes[pos + 6..pos + 10].try_into().unwrap());
        if lba_le != lba_be {
            return Err(format!("ISO 9660 both-endian LBA mismatch at offset {pos}"));
        }
        let len_le = u32::from_le_bytes(bytes[pos + 10..pos + 14].try_into().unwrap());
        let len_be = u32::from_be_bytes(bytes[pos + 14..pos + 18].try_into().unwrap());
        if len_le != len_be {
            return Err(format!("ISO 9660 both-endian length mismatch at offset {pos}"));
        }
        let flags = bytes[pos + 25];
        let id_len = bytes[pos + 32] as usize;
        if 33 + id_len > rec_len {
            return Err(format!("ISO 9660 file id length overflows record at {pos}"));
        }
        let id_bytes = &bytes[pos + 33..pos + 33 + id_len];
        pos += rec_len;
        if id_bytes == [0x00] || id_bytes == [0x01] {
            continue;
        }
        let raw_name = String::from_utf8_lossy(id_bytes);
        let clean = parse_record_identifier(&raw_name, true)?;
        let path = if prefix.is_empty() {
            clean.clone()
        } else {
            format!("{prefix}/{clean}")
        };
        let is_dir = (flags & 0x02) != 0;
        let is_multi_cont = (flags & 0x80) != 0;
        if is_dir {
            if is_multi_cont {
                return Err(format!(
                    "ISO 9660 directory {path:?} illegally sets Level 3 multi-extent flag 0x80"
                ));
            }
            if pending_multi.is_some() {
                return Err(format!(
                    "ISO 9660 multi-extent file record interrupted by directory {path:?}"
                ));
            }
            if !seen_entries.insert(clean) {
                return Err(format!("Duplicate ISO 9660 path {path:?}"));
            }
            if ancestors.contains(&(lba_le, len_le)) {
                return Err(format!(
                    "Cyclic ISO 9660 directory reference: LBA {lba_le} ({len_le} sectors) repeats on the current path"
                ));
            }
            ancestors.push((lba_le, len_le));
            parse_iso_dir_tree(file, lba_le, len_le, &path, depth + 1, ancestors, out)?;
            ancestors.pop();
        } else if is_multi_cont {
            if len_le == 0 || (len_le as usize) % SECTOR_SIZE != 0 {
                return Err(format!(
                    "ISO 9660 Level 3 non-final extent for {path:?} has non-sector-aligned length {len_le}"
                ));
            }
            match &mut pending_multi {
                Some((prev_path, exts)) if prev_path == &path => {
                    exts.push((lba_le, len_le));
                }
                Some((prev_path, _)) => {
                    return Err(format!(
                        "ISO 9660 multi-extent sequence for {prev_path:?} interrupted by {path:?}"
                    ));
                }
                None => {
                    pending_multi = Some((path, vec![(lba_le, len_le)]));
                }
            }
        } else if let Some((prev_path, mut exts)) = pending_multi.take() {
            if prev_path != path {
                return Err(format!(
                    "ISO 9660 multi-extent sequence for {prev_path:?} interrupted by {path:?}"
                ));
            }
            if !seen_entries.insert(clean) {
                return Err(format!("Duplicate ISO 9660 path {path:?}"));
            }
            exts.push((lba_le, len_le));
            let first_lba = exts[0].0;
            let total_len: u64 = exts.iter().map(|&(_, l)| u64::from(l)).sum();
            let sha = sha256_extents(file, &exts)?;
            if out.insert(path.clone(), (first_lba, total_len, sha)).is_some() {
                return Err(format!("Duplicate ISO 9660 path {path:?}"));
            }
        } else {
            if !seen_entries.insert(clean) {
                return Err(format!("Duplicate ISO 9660 path {path:?}"));
            }
            let sha = sha256_extent(file, lba_le, u64::from(len_le))?;
            if out.insert(path.clone(), (lba_le, u64::from(len_le), sha)).is_some() {
                return Err(format!("Duplicate ISO 9660 path {path:?}"));
            }
        }
    }
    if let Some((unfinished, _)) = pending_multi {
        return Err(format!(
            "Unterminated ISO 9660 Level 3 multi-extent file record for {unfinished:?}"
        ));
    }
    Ok(())
}

fn parse_joliet_dir_tree(
    file: &mut File,
    dir_lba: u32,
    dir_len: u32,
    prefix: &str,
    depth: usize,
    ancestors: &mut Vec<(u32, u32)>,
    out: &mut BTreeMap<String, (u32, u64, String)>,
) -> Result<(), String> {
    if depth > MAX_DIR_TREE_DEPTH {
        return Err(format!(
            "Joliet directory tree exceeds the depth bound of {MAX_DIR_TREE_DEPTH}"
        ));
    }
    let bytes =
        read_extent_bytes(file, dir_lba, u64::from(dir_len), MAX_DIR_EXTENT_BYTES)?;
    let mut pos = 0usize;
    let mut pending_multi: Option<(String, Vec<(u32, u32)>)> = None;
    let mut seen_entries = BTreeSet::new();
    while pos < bytes.len() {
        let rec_len = bytes[pos] as usize;
        if rec_len == 0 {
            pos = ((pos / SECTOR_SIZE) + 1) * SECTOR_SIZE;
            continue;
        }
        if rec_len < 34 || pos + rec_len > bytes.len() {
            return Err(format!("Malformed Joliet directory record at offset {pos}"));
        }
        let lba_le = u32::from_le_bytes(bytes[pos + 2..pos + 6].try_into().unwrap());
        let lba_be = u32::from_be_bytes(bytes[pos + 6..pos + 10].try_into().unwrap());
        if lba_le != lba_be {
            return Err(format!("Joliet both-endian LBA mismatch at offset {pos}"));
        }
        let len_le = u32::from_le_bytes(bytes[pos + 10..pos + 14].try_into().unwrap());
        let len_be = u32::from_be_bytes(bytes[pos + 14..pos + 18].try_into().unwrap());
        if len_le != len_be {
            return Err(format!("Joliet both-endian length mismatch at offset {pos}"));
        }
        let flags = bytes[pos + 25];
        let id_len = bytes[pos + 32] as usize;
        if 33 + id_len > rec_len {
            return Err(format!("Joliet file id length overflows record at {pos}"));
        }
        let id_bytes = &bytes[pos + 33..pos + 33 + id_len];
        pos += rec_len;
        if id_bytes == [0x00] || id_bytes == [0x01] {
            continue;
        }
        if id_len % 2 != 0 {
            return Err(format!("Odd Joliet file id length at {pos}"));
        }
        let units: Vec<u16> = id_bytes
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        let raw_name = String::from_utf16_lossy(&units);
        let clean = parse_record_identifier(&raw_name, false)?;
        let path = if prefix.is_empty() {
            clean.clone()
        } else {
            format!("{prefix}/{clean}")
        };
        let is_dir = (flags & 0x02) != 0;
        let is_multi_cont = (flags & 0x80) != 0;
        if is_dir {
            if is_multi_cont {
                return Err(format!(
                    "Joliet directory {path:?} illegally sets Level 3 multi-extent flag 0x80"
                ));
            }
            if pending_multi.is_some() {
                return Err(format!(
                    "Joliet multi-extent file record interrupted by directory {path:?}"
                ));
            }
            if !seen_entries.insert(clean) {
                return Err(format!("Duplicate Joliet path {path:?}"));
            }
            if ancestors.contains(&(lba_le, len_le)) {
                return Err(format!(
                    "Cyclic Joliet directory reference: LBA {lba_le} ({len_le} sectors) repeats on the current path"
                ));
            }
            ancestors.push((lba_le, len_le));
            parse_joliet_dir_tree(file, lba_le, len_le, &path, depth + 1, ancestors, out)?;
            ancestors.pop();
        } else if is_multi_cont {
            if len_le == 0 || (len_le as usize) % SECTOR_SIZE != 0 {
                return Err(format!(
                    "Joliet Level 3 non-final extent for {path:?} has non-sector-aligned length {len_le}"
                ));
            }
            match &mut pending_multi {
                Some((prev_path, exts)) if prev_path == &path => {
                    exts.push((lba_le, len_le));
                }
                Some((prev_path, _)) => {
                    return Err(format!(
                        "Joliet multi-extent sequence for {prev_path:?} interrupted by {path:?}"
                    ));
                }
                None => {
                    pending_multi = Some((path, vec![(lba_le, len_le)]));
                }
            }
        } else if let Some((prev_path, mut exts)) = pending_multi.take() {
            if prev_path != path {
                return Err(format!(
                    "Joliet multi-extent sequence for {prev_path:?} interrupted by {path:?}"
                ));
            }
            if !seen_entries.insert(clean) {
                return Err(format!("Duplicate Joliet path {path:?}"));
            }
            exts.push((lba_le, len_le));
            let first_lba = exts[0].0;
            let total_len: u64 = exts.iter().map(|&(_, l)| u64::from(l)).sum();
            let sha = sha256_extents(file, &exts)?;
            if out.insert(path.clone(), (first_lba, total_len, sha)).is_some() {
                return Err(format!("Duplicate Joliet path {path:?}"));
            }
        } else {
            if !seen_entries.insert(clean) {
                return Err(format!("Duplicate Joliet path {path:?}"));
            }
            let sha = sha256_extent(file, lba_le, u64::from(len_le))?;
            if out.insert(path.clone(), (lba_le, u64::from(len_le), sha)).is_some() {
                return Err(format!("Duplicate Joliet path {path:?}"));
            }
        }
    }
    if let Some((unfinished, _)) = pending_multi {
        return Err(format!(
            "Unterminated Joliet Level 3 multi-extent file record for {unfinished:?}"
        ));
    }
    Ok(())
}

fn parse_udf_fe_extents(
    file: &mut File,
    part_start_lba: u32,
    fe_block: u32,
) -> Result<(bool, u64, Vec<(u32, u32)>), String> {
    let sec = read_sector(
        file,
        part_start_lba
            .checked_add(fe_block)
            .ok_or_else(|| "UDF partition start plus FE block overflows".to_owned())?,
    )?;
    let (tag_id, _, _, _) = verify_udf_tag(&sec, Some(fe_block))?;
    let file_type = sec[27];
    let is_dir = file_type == 4;
    let info_len = u64::from_le_bytes(sec[56..64].try_into().unwrap());
    let (l_ea, l_ad, ad_start) = match tag_id {
        261 => {
            let l_ea = u32::from_le_bytes(sec[168..172].try_into().unwrap()) as usize;
            let l_ad = u32::from_le_bytes(sec[172..176].try_into().unwrap()) as usize;
            (l_ea, l_ad, 176 + l_ea)
        }
        266 => {
            let l_ea = u32::from_le_bytes(sec[208..212].try_into().unwrap()) as usize;
            let l_ad = u32::from_le_bytes(sec[212..216].try_into().unwrap()) as usize;
            (l_ea, l_ad, 216 + l_ea)
        }
        other => return Err(format!("Expected UDF FE/EFE (261/266), found tag {other}")),
    };
    let _ = l_ea;
    if ad_start + l_ad > SECTOR_SIZE {
        return Err("UDF allocation descriptors overflow FE sector".to_owned());
    }
    let mut extents = Vec::new();
    for chunk in sec[ad_start..ad_start + l_ad].chunks_exact(8) {
        let len = u32::from_le_bytes(chunk[0..4].try_into().unwrap()) & 0x3FFF_FFFF;
        let pos = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        if len > 0 {
            extents.push((len, pos));
        }
    }
    Ok((is_dir, info_len, extents))
}

fn parse_udf_dir_tree(
    file: &mut File,
    part_start_lba: u32,
    dir_fe_block: u32,
    prefix: &str,
    depth: usize,
    ancestors: &mut Vec<u32>,
    out: &mut BTreeMap<String, (u32, u64, String)>,
) -> Result<(), String> {
    if depth > MAX_DIR_TREE_DEPTH {
        return Err(format!(
            "UDF directory tree exceeds the depth bound of {MAX_DIR_TREE_DEPTH}"
        ));
    }
    let (is_dir, info_len, extents) = parse_udf_fe_extents(file, part_start_lba, dir_fe_block)?;
    if !is_dir {
        return Err(format!("UDF block {dir_fe_block} is not a directory"));
    }
    if info_len > MAX_DIR_EXTENT_BYTES {
        return Err(format!(
            "UDF directory FE claims {info_len} identifier bytes, beyond the {MAX_DIR_EXTENT_BYTES}-byte verification cap"
        ));
    }
    let mut fid_bytes = Vec::with_capacity(info_len as usize);
    let mut base_block = 0u32;
    for (i, &(ext_len, ext_pos)) in extents.iter().enumerate() {
        if i == 0 {
            base_block = ext_pos;
        }
        let chunk = read_extent_bytes(
            file,
            part_start_lba
                .checked_add(ext_pos)
                .ok_or_else(|| "UDF partition start plus FID extent overflows".to_owned())?,
            u64::from(ext_len),
            MAX_DIR_EXTENT_BYTES,
        )?;
        fid_bytes.extend_from_slice(&chunk);
    }
    fid_bytes.truncate(info_len as usize);

    let mut pos = 0usize;
    let mut seen_entries = BTreeSet::new();
    while pos < fid_bytes.len() {
        let expected_loc = base_block + (pos / SECTOR_SIZE) as u32;
        if pos + 38 > fid_bytes.len() {
            return Err(format!("Truncated UDF FID at offset {pos}"));
        }
        let l_fi = fid_bytes[pos + 19] as usize;
        let l_iu = u16::from_le_bytes([fid_bytes[pos + 36], fid_bytes[pos + 37]]) as usize;
        let raw_len = 38 + l_iu + l_fi;
        let padded_len = (raw_len + 3) & !3;
        if pos + padded_len > fid_bytes.len() {
            return Err(format!("UDF FID overflows directory stream at {pos}"));
        }
        let fid = &fid_bytes[pos..pos + padded_len];
        let (tag_id, _, _, _) = verify_udf_tag(fid, Some(expected_loc))?;
        if tag_id != 257 {
            return Err(format!("Expected UDF FID tag 257, found {tag_id}"));
        }
        let chars = fid[18];
        let child_fe = u32::from_le_bytes(fid[24..28].try_into().unwrap());
        let name = decode_osta_dchars(&fid[38 + l_iu..38 + l_iu + l_fi]);
        pos += padded_len;
        if chars & 0x08 != 0 || chars & 0x04 != 0 {
            // Parent or deleted entry
            continue;
        }
        validate_image_identifier(&name)?;
        let path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}/{name}")
        };
        if !seen_entries.insert(name) {
            return Err(format!("Duplicate UDF path {path:?}"));
        }
        if chars & 0x02 != 0 {
            if ancestors.contains(&child_fe) {
                return Err(format!(
                    "Cyclic UDF directory reference: FE block {child_fe} repeats on the current path"
                ));
            }
            ancestors.push(child_fe);
            parse_udf_dir_tree(file, part_start_lba, child_fe, &path, depth + 1, ancestors, out)?;
            ancestors.pop();
        } else {
            let (child_is_dir, child_len, child_extents) =
                parse_udf_fe_extents(file, part_start_lba, child_fe)?;
            if child_is_dir {
                return Err(format!("UDF file {path} points to directory ICB"));
            }
            let first_lba = child_extents
                .first()
                .map(|&(_, blk)| {
                    part_start_lba.checked_add(blk).ok_or_else(|| {
                        format!("UDF partition start plus extent overflows for {path}")
                    })
                })
                .transpose()?
                .unwrap_or(0);
            let mut hasher = Sha256::new();
            let mut remaining = child_len;
            let mut buf = [0u8; 64 * 1024];
            for &(ext_len, ext_blk) in &child_extents {
                let extent_lba = part_start_lba.checked_add(ext_blk).ok_or_else(|| {
                    format!("UDF partition start plus extent overflows for {path}")
                })?;
                file.seek(SeekFrom::Start(sector_offset(extent_lba)?))
                    .map_err(|e| format!("Seek UDF extent LBA {extent_lba}: {e}"))?;
                let mut take = u64::from(ext_len).min(remaining);
                while take > 0 {
                    let want = (take as usize).min(buf.len());
                    file.read_exact(&mut buf[..want])
                        .map_err(|e| format!("Read UDF extent LBA {extent_lba}: {e}"))?;
                    hasher.update(&buf[..want]);
                    take -= want as u64;
                }
                remaining -= u64::from(ext_len).min(remaining);
            }
            if remaining != 0 {
                return Err(format!("UDF file {path} extents shorter than information length"));
            }
            let sha = format!("{:x}", hasher.finalize());
            if out.insert(path.clone(), (first_lba, child_len, sha)).is_some() {
                return Err(format!("Duplicate UDF path {path:?}"));
            }
        }
    }
    Ok(())
}

/// Independently parse and verify an ISO 9660 and/or UDF 1.02 / UDF 2.50 optical disc image.
pub fn verify_iso_image(iso_path: &Path) -> Result<VerifiedIsoReport, String> {
    let meta = fs::metadata(iso_path)
        .map_err(|e| format!("Cannot inspect {}: {e}", iso_path.display()))?;
    let total_bytes = meta.len();
    if total_bytes < 17 * SECTOR_SIZE as u64 || total_bytes % SECTOR_SIZE as u64 != 0 {
        return Err(format!(
            "Invalid optical image size {total_bytes} bytes (must be a non-empty multiple of 2048 bytes >= 17 sectors)"
        ));
    }
    let total_sectors = (total_bytes / SECTOR_SIZE as u64) as u32;
    let image_sha256 = sha256_file(iso_path)?;
    let mut file = File::open(iso_path)
        .map_err(|e| format!("Cannot open {}: {e}", iso_path.display()))?;

    let mut has_iso9660_pvd = false;
    let mut has_joliet_svd = false;
    let mut iso_volume_label = None;
    let mut iso_files = BTreeMap::new();
    let mut joliet_files = BTreeMap::new();
    let mut session_count = 1u32;
    let mut finalized = false;

    let mut has_udf_bea01 = false;
    let mut udf_nsr = None;
    let mut has_udf_tea01 = false;
    let mut has_udf_avdp = false;
    let mut has_udf_backup_avdp = false;
    let mut udf_volume_label = None;
    let mut udf_revision = None;
    let mut udf_files = BTreeMap::new();

    // Scan Volume Recognition Area starting at sector 16.
    for sec_idx in 16..total_sectors.min(32) {
        let sec = read_sector(&mut file, sec_idx)?;
        if sec[0] == 0x01 && &sec[1..6] == b"CD001" && sec[6] == 0x01 {
            has_iso9660_pvd = true;
            iso_volume_label = Some(String::from_utf8_lossy(&sec[40..72]).trim().to_owned());
            if &sec[883..889] == b"MSESS1" {
                session_count = u32::from_le_bytes(sec[889..893].try_into().unwrap()).max(1);
                finalized = sec[893] != 0;
            }
            let root_lba = u32::from_le_bytes(sec[158..162].try_into().unwrap());
            let root_len = u32::from_le_bytes(sec[166..170].try_into().unwrap());
            let mut ancestors = Vec::new();
            ancestors.push((root_lba, root_len));
            parse_iso_dir_tree(&mut file, root_lba, root_len, "", 0, &mut ancestors, &mut iso_files)?;
        } else if sec[0] == 0x02
            && &sec[1..6] == b"CD001"
            && sec[6] == 0x01
            && (&sec[88..91] == b"%/E" || &sec[88..91] == b"%/@" || &sec[88..91] == b"%/C")
        {
            has_joliet_svd = true;
            let root_lba = u32::from_le_bytes(sec[158..162].try_into().unwrap());
            let root_len = u32::from_le_bytes(sec[166..170].try_into().unwrap());
            let mut ancestors = Vec::new();
            ancestors.push((root_lba, root_len));
            parse_joliet_dir_tree(&mut file, root_lba, root_len, "", 0, &mut ancestors, &mut joliet_files)?;
        } else if &sec[1..6] == b"BEA01" {
            has_udf_bea01 = true;
        } else if &sec[1..6] == b"NSR02" || &sec[1..6] == b"NSR03" {
            udf_nsr = Some(String::from_utf8_lossy(&sec[1..6]).into_owned());
        } else if &sec[1..6] == b"TEA01" {
            has_udf_tea01 = true;
            break;
        }
    }

    // Parse UDF descriptors when present.
    if has_udf_bea01 && udf_nsr.is_some() && has_udf_tea01 {
        if total_sectors <= 256 {
            return Err("UDF image is too small to contain AVDP at sector 256".to_owned());
        }
        let avdp = read_sector(&mut file, 256)?;
        let (tag_id, _, _, _) = verify_udf_tag(&avdp, Some(256))?;
        if tag_id != 2 {
            return Err(format!("Expected UDF AVDP tag 2 at sector 256, found {tag_id}"));
        }
        has_udf_avdp = true;

        let backup_lba = total_sectors - 1;
        let backup = read_sector(&mut file, backup_lba)?;
        if let Ok((2, _, _, _)) = verify_udf_tag(&backup, Some(backup_lba)) {
            has_udf_backup_avdp = true;
        }

        let main_vds_len = u32::from_le_bytes(avdp[16..20].try_into().unwrap());
        let main_vds_lba = u32::from_le_bytes(avdp[20..24].try_into().unwrap());
        let vds_sectors = main_vds_len.div_ceil(SECTOR_SIZE as u32);

        let mut part_start_lba = None;
        let mut fsd_block = None;
        let mut lvid_extent = None;

        for i in 0..vds_sectors {
            let lba = main_vds_lba + i;
            let sec = read_sector(&mut file, lba)?;
            let (tag, _, _, _) = verify_udf_tag(&sec, Some(lba))?;
            match tag {
                1 => {
                    udf_volume_label = Some(read_osta_dstring(&sec[24..56]));
                }
                5 => {
                    part_start_lba = Some(u32::from_le_bytes(sec[188..192].try_into().unwrap()));
                }
                6 => {
                    let rev = u16::from_le_bytes([sec[240], sec[241]]);
                    udf_revision = Some(format!("{}.{:02x}", rev >> 8, rev & 0xFF));
                    fsd_block = Some(u32::from_le_bytes(sec[252..256].try_into().unwrap()));
                    let lvid_len = u32::from_le_bytes(sec[432..436].try_into().unwrap());
                    let lvid_lba = u32::from_le_bytes(sec[436..440].try_into().unwrap());
                    if lvid_len >= SECTOR_SIZE as u32 && lvid_lba < total_sectors {
                        lvid_extent = Some((lvid_len, lvid_lba));
                    }
                }
                8 => break,
                _ => {}
            }
        }

        if let Some((_lvid_len, lvid_lba)) = lvid_extent {
            let lvid_sec = read_sector(&mut file, lvid_lba)?;
            let (lvid_tag, _, _, _) = verify_udf_tag(&lvid_sec, Some(lvid_lba))?;
            if lvid_tag != 9 {
                return Err(format!(
                    "Expected UDF LVID tag 9 at sector {lvid_lba}, found {lvid_tag}"
                ));
            }
            let integrity_type = u32::from_le_bytes(lvid_sec[28..32].try_into().unwrap());
            let num_parts = u32::from_le_bytes(lvid_sec[72..76].try_into().unwrap()) as usize;
            let l_iu = u32::from_le_bytes(lvid_sec[76..80].try_into().unwrap()) as usize;
            let iu_off = 80usize.saturating_add(num_parts.saturating_mul(8));
            let (udf_sessions, udf_finalized) = if l_iu >= 57
                && iu_off + 57 <= SECTOR_SIZE
                && &lvid_sec[iu_off + 46..iu_off + 52] == b"MSESS1"
            {
                let sc = u32::from_le_bytes(
                    lvid_sec[iu_off + 52..iu_off + 56].try_into().unwrap(),
                )
                .max(1);
                let fin = lvid_sec[iu_off + 56] != 0 || integrity_type == 1;
                (Some(sc), fin)
            } else {
                (None, integrity_type == 1)
            };
            if !has_iso9660_pvd {
                if let Some(sc) = udf_sessions {
                    session_count = sc;
                }
                finalized = udf_finalized;
            }
        }

        let p_start = part_start_lba.ok_or("UDF Main VDS missing Partition Descriptor")?;
        let fsd_blk = fsd_block.ok_or("UDF Main VDS missing Logical Volume Descriptor")?;
        let fsd_sec = read_sector(&mut file, p_start + fsd_blk)?;
        let (fsd_tag, _, _, _) = verify_udf_tag(&fsd_sec, Some(fsd_blk))?;
        if fsd_tag != 256 {
            return Err(format!("Expected UDF FSD tag 256, found {fsd_tag}"));
        }
        let root_fe_block = u32::from_le_bytes(fsd_sec[404..408].try_into().unwrap());
        let mut ancestors = vec![root_fe_block];
        parse_udf_dir_tree(&mut file, p_start, root_fe_block, "", 0, &mut ancestors, &mut udf_files)?;
    }

    if !has_iso9660_pvd && !has_udf_avdp {
        return Err("Image contains neither a valid ISO 9660 PVD nor a valid UDF AVDP".to_owned());
    }

    // For Joliet images, confirm Joliet and ISO 9660 trees carry the same file count.
    if has_iso9660_pvd && has_joliet_svd && iso_files.len() != joliet_files.len() {
        return Err(format!(
            "Joliet image mismatch: ISO 9660 lists {} files while Joliet lists {} files",
            iso_files.len(),
            joliet_files.len()
        ));
    }

    // For bridge images, confirm every UDF file matches the ISO 9660 extent
    // SHA-256. The ISO 9660 tree carries upper-case names while the UDF tree
    // carries the original case, and colliding ISO names may carry a rename
    // suffix, so the trees pair by content: both must yield the same sorted
    // (length, SHA-256) list.
    if has_iso9660_pvd && has_udf_avdp {
        if iso_files.len() != udf_files.len() {
            return Err(format!(
                "Bridge image mismatch: ISO 9660 lists {} files while UDF lists {} files",
                iso_files.len(),
                udf_files.len()
            ));
        }
        let mut iso_extents: Vec<(u64, String)> = iso_files
            .values()
            .map(|(_lba, len, sha)| (*len, sha.clone()))
            .collect();
        let mut udf_extents: Vec<(u64, String)> = udf_files
            .values()
            .map(|(_lba, len, sha)| (*len, sha.clone()))
            .collect();
        iso_extents.sort();
        udf_extents.sort();
        for (index, (iso_entry, udf_entry)) in
            iso_extents.iter().zip(udf_extents.iter()).enumerate()
        {
            if iso_entry != udf_entry {
                return Err(format!(
                    "Bridge image mismatch: ISO 9660 extent {index} is {} bytes with SHA-256 {}, the UDF tree holds {} bytes with SHA-256 {}",
                    iso_entry.0, iso_entry.1, udf_entry.0, udf_entry.1
                ));
            }
        }
    }

    Ok(VerifiedIsoReport {
        image_path: iso_path.to_path_buf(),
        total_sectors,
        total_bytes,
        image_sha256,
        has_iso9660_pvd,
        has_joliet_svd,
        iso_volume_label,
        has_udf_bea01,
        udf_nsr,
        has_udf_tea01,
        has_udf_avdp,
        has_udf_backup_avdp,
        udf_volume_label,
        udf_revision,
        iso_files,
        joliet_files,
        udf_files,
        session_count,
        finalized,
        verified: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_directory_parsers_reject_unsafe_identifiers() {
        let dir = std::env::temp_dir().join(format!("iso-identifiers-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let image = dir.join("records.bin");
        for name in ["..", "A/B", "A\\B", "C:FILE", ""] {
            let iso_records = vec![
                build_iso_dir_record(0, SECTOR_SIZE as u32, true, &[0]),
                build_iso_dir_record(1, 0, false, name.as_bytes()),
            ];
            let mut file = File::options().read(true).write(true).create(true).truncate(true).open(&image).unwrap();
            file.write_all(&pack_iso_directory_records(&iso_records)).unwrap();
            file.set_len((2 * SECTOR_SIZE) as u64).unwrap();
            let err = parse_iso_dir_tree(&mut file, 0, SECTOR_SIZE as u32, "", 0,
                &mut vec![(0, SECTOR_SIZE as u32)], &mut BTreeMap::new()).unwrap_err();
            assert!(err.contains("Unsafe disc identifier"), "{name:?}: {err}");

            let joliet_records = vec![
                build_iso_dir_record(0, SECTOR_SIZE as u32, true, &[0]),
                build_iso_dir_record(1, 0, false, &name.encode_utf16().flat_map(u16::to_be_bytes).collect::<Vec<_>>()),
            ];
            file.seek(SeekFrom::Start(0)).unwrap();
            file.write_all(&pack_iso_directory_records(&joliet_records)).unwrap();
            let err = parse_joliet_dir_tree(&mut file, 0, SECTOR_SIZE as u32, "", 0,
                &mut vec![(0, SECTOR_SIZE as u32)], &mut BTreeMap::new()).unwrap_err();
            assert!(err.contains("Unsafe disc identifier"), "{name:?}: {err}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn iso_level3_multi_extent_splits_over_4gib_and_coalesces_in_iso_and_joliet_parsers() {
        // 1. Verify exact ECMA-119 Level 3 split for a 5 GiB file (> u32::MAX)
        let five_gib: u64 = 5u64 * 1024 * 1024 * 1024;
        let exts = iso_file_extents(500, five_gib).expect("5 GiB multi-extent split");
        assert_eq!(exts.len(), 2);
        assert_eq!(exts[0], (500, MAX_ISO_EXTENT_BYTES as u32, true));
        let expected_step = (MAX_ISO_EXTENT_BYTES / SECTOR_SIZE as u64) as u32;
        let expected_rem = (five_gib - MAX_ISO_EXTENT_BYTES) as u32;
        assert_eq!(exts[1], (500 + expected_step, expected_rem, false));
        assert_eq!(u64::from(exts[0].1) + u64::from(exts[1].1), five_gib);

        // 2. Round-trip multi-extent ISO 9660 and Joliet directory records on disk using a
        //    small 2-sector extent cap so we verify real sector hashing & coalescing fast!
        let dir = std::env::temp_dir().join(format!(
            "iso-l3-multi-extent-unit-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let img_path = dir.join("multi_extent.bin");
        let payload: Vec<u8> = (0..(SECTOR_SIZE * 2 + 517))
            .map(|i| ((i * 37 + 11) & 0xFF) as u8)
            .collect();
        let expected_sha = format!("{:x}", Sha256::digest(&payload));

        // Layout: sector 0 = ISO dir, sector 1 = Joliet dir, sectors 2..5 = file payload.
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&img_path)
            .unwrap();
        f.set_len((6 * SECTOR_SIZE) as u64).unwrap();

        // Write payload across sectors 2..5
        f.seek(SeekFrom::Start((2 * SECTOR_SIZE) as u64)).unwrap();
        f.write_all(&payload).unwrap();

        let small_exts =
            iso_file_extents_with_cap(2, payload.len() as u64, SECTOR_SIZE as u64).unwrap();
        assert_eq!(small_exts.len(), 3);
        assert!(small_exts[0].2 && small_exts[1].2 && !small_exts[2].2);

        // Write ISO 9660 directory at sector 0 with 3 Level-3 multi-extent records for BIG.BIN;1
        let mut iso_recs = vec![
            build_iso_dir_record(0, SECTOR_SIZE as u32, true, &[0x00]),
            build_iso_dir_record(0, SECTOR_SIZE as u32, true, &[0x01]),
        ];
        for &(lba, len, non_final) in &small_exts {
            iso_recs.push(build_iso_dir_record_with_flags(
                lba,
                len,
                if non_final { 0x80 } else { 0x00 },
                b"BIG.BIN;1",
                &[],
            ));
        }
        let iso_dir_bytes = pack_iso_directory_records(&iso_recs);
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&iso_dir_bytes).unwrap();

        // Write Joliet directory at sector 1 with 3 Level-3 multi-extent records for BigArchive.bin;1
        let jid = encode_joliet_file_id("BigArchive.bin", false);
        let mut jrecs = vec![
            build_iso_dir_record(1, SECTOR_SIZE as u32, true, &[0x00]),
            build_iso_dir_record(1, SECTOR_SIZE as u32, true, &[0x01]),
        ];
        for &(lba, len, non_final) in &small_exts {
            jrecs.push(build_iso_dir_record_with_flags(
                lba,
                len,
                if non_final { 0x80 } else { 0x00 },
                &jid,
                &[],
            ));
        }
        let joliet_dir_bytes = pack_iso_directory_records(&jrecs);
        f.seek(SeekFrom::Start(SECTOR_SIZE as u64)).unwrap();
        f.write_all(&joliet_dir_bytes).unwrap();
        f.flush().unwrap();

        let mut iso_out = BTreeMap::new();
        let mut anc = vec![(0, SECTOR_SIZE as u32)];
        parse_iso_dir_tree(&mut f, 0, SECTOR_SIZE as u32, "", 0, &mut anc, &mut iso_out).unwrap();
        assert_eq!(
            iso_out.get("BIG.BIN"),
            Some(&(2u32, payload.len() as u64, expected_sha.clone()))
        );

        let mut joliet_out = BTreeMap::new();
        let mut janc = vec![(1, SECTOR_SIZE as u32)];
        parse_joliet_dir_tree(&mut f, 1, SECTOR_SIZE as u32, "", 0, &mut janc, &mut joliet_out)
            .unwrap();
        assert_eq!(
            joliet_out.get("BigArchive.bin"),
            Some(&(2u32, payload.len() as u64, expected_sha))
        );

        // 3. Unterminated multi-extent (final record still has flag 0x80) must be rejected.
        let bad_recs = vec![
            build_iso_dir_record(0, SECTOR_SIZE as u32, true, &[0x00]),
            build_iso_dir_record_with_flags(2, SECTOR_SIZE as u32, 0x80, b"BROKEN.BIN;1", &[]),
        ];
        let bad_dir = pack_iso_directory_records(&bad_recs);
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&bad_dir).unwrap();
        f.flush().unwrap();
        let mut bad_out = BTreeMap::new();
        let err = parse_iso_dir_tree(&mut f, 0, SECTOR_SIZE as u32, "", 0, &mut vec![(0, 2048)], &mut bad_out)
            .unwrap_err();
        assert!(err.contains("Unterminated"), "unexpected error: {err}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pure_udf250_persists_session_count_and_finalized_and_rejects_post_finalize_append() {
        let dir = std::env::temp_dir().join(format!(
            "pure-udf250-session-unit-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let iso_path = dir.join("pure_udf.iso");
        let mut progress = |_: &str, _: u64, _: u64| {};

        // 1. Author finalized pure UDF 2.50 image -> must verify as finalized=true, session_count=1,
        //    and immediately refuse append_iso_session!
        let fin_iso = dir.join("pure_udf_finalized.iso");
        let r_fin = write_iso_image(
            &IsoImageSpec {
                volume_label: "PURE_UDF_FIN".to_owned(),
                filesystem: DiscFilesystem::Udf250,
                entries: vec![ImageInputEntry {
                    disc_path: "docs/readme.txt".to_owned(),
                    payload: ImagePayload::Bytes(b"session-1-finalized".to_vec()),
                }],
                finalize: true,
            },
            &fin_iso,
            &mut progress,
        )
        .expect("build finalized pure UDF 2.50");
        assert!(r_fin.finalized);
        assert_eq!(r_fin.session_count, 1);
        let v_fin = verify_iso_image(&fin_iso).expect("verify finalized pure UDF 2.50");
        assert!(!v_fin.has_iso9660_pvd);
        assert!(v_fin.has_udf_avdp);
        assert!(v_fin.finalized, "pure UDF 2.50 must persist finalized=true");
        assert_eq!(v_fin.session_count, 1);

        let rej = append_iso_session(
            &fin_iso,
            &[ImageInputEntry {
                disc_path: "docs/extra.txt".to_owned(),
                payload: ImagePayload::Bytes(b"should-fail".to_vec()),
            }],
            None,
            true,
            &mut progress,
        )
        .unwrap_err();
        assert!(
            rej.contains("finalized"),
            "expected finalized refusal on pure UDF 2.50, got: {rej}"
        );

        // 2. Author open pure UDF 2.50 -> append session 2 (open) -> append session 3 (finalized) -> reject session 4.
        let r1 = write_iso_image(
            &IsoImageSpec {
                volume_label: "PURE_UDF_MULTI".to_owned(),
                filesystem: DiscFilesystem::Udf250,
                entries: vec![ImageInputEntry {
                    disc_path: "session1/a.bin".to_owned(),
                    payload: ImagePayload::Bytes(b"alpha-session-1".to_vec()),
                }],
                finalize: false,
            },
            &iso_path,
            &mut progress,
        )
        .expect("build open pure UDF 2.50");
        assert!(!r1.finalized);
        assert_eq!(r1.session_count, 1);
        let v1 = verify_iso_image(&iso_path).expect("verify open pure UDF 2.50");
        assert!(!v1.finalized);
        assert_eq!(v1.session_count, 1);

        let r2 = append_iso_session(
            &iso_path,
            &[ImageInputEntry {
                disc_path: "session2/b.bin".to_owned(),
                payload: ImagePayload::Bytes(b"beta-session-2".to_vec()),
            }],
            None,
            false,
            &mut progress,
        )
        .expect("append open session 2 on pure UDF 2.50");
        assert!(!r2.finalized);
        assert_eq!(r2.session_count, 2);
        let v2 = verify_iso_image(&iso_path).expect("verify session 2 pure UDF 2.50");
        assert!(!v2.finalized);
        assert_eq!(v2.session_count, 2);
        assert!(v2.udf_files.contains_key("session1/a.bin"));
        assert!(v2.udf_files.contains_key("session2/b.bin"));

        let r3 = append_iso_session(
            &iso_path,
            &[ImageInputEntry {
                disc_path: "session3/c.bin".to_owned(),
                payload: ImagePayload::Bytes(b"gamma-session-3".to_vec()),
            }],
            None,
            true,
            &mut progress,
        )
        .expect("append finalized session 3 on pure UDF 2.50");
        assert!(r3.finalized);
        assert_eq!(r3.session_count, 3);
        let v3 = verify_iso_image(&iso_path).expect("verify session 3 pure UDF 2.50");
        assert!(v3.finalized);
        assert_eq!(v3.session_count, 3);
        assert_eq!(v3.udf_files.len(), 3);

        let rej4 = append_iso_session(
            &iso_path,
            &[ImageInputEntry {
                disc_path: "session4/d.bin".to_owned(),
                payload: ImagePayload::Bytes(b"delta-rejected".to_vec()),
            }],
            None,
            true,
            &mut progress,
        )
        .unwrap_err();
        assert!(
            rej4.contains("finalized"),
            "expected finalized refusal on session 4, got: {rej4}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
