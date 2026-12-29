//! The media behind a CD-DA: an optical drive, or a disc image on disk.
//!
//! Both answer the same questions - where the tracks are, what the CD-TEXT
//! says, and what the audio frames sound like - so the rip does not care
//! which one it is reading.

use super::cdtext::{self, CdText};
use super::toc::{msf_to_frame, Toc};
use crate::memory_budget::{AccountedVec, BudgetLease};
use disc_os_ffi::cdda::{CddaDrive, Msf, TransferStats};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Prefix a memory-budget or allocation error with the `cd_rip:` scope.
pub(crate) fn scoped_err(err: String) -> String {
    if err.starts_with("cd_rip:") {
        err
    } else {
        format!("cd_rip: {err}")
    }
}

/// Read an entire regular file under the active R16 memory budget with
/// fallible allocation and a bounded size probe so a growing file cannot
/// allocate past its reserved byte count.
pub(crate) fn read_file_budgeted(
    path: &Path,
    scope: &'static str,
    what: &str,
) -> Result<(Vec<u8>, BudgetLease), String> {
    let mut file = File::open(path)
        .map_err(|e| format!("cd_rip: cannot open {what} {}: {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("cd_rip: cannot stat {what} {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!(
            "cd_rip: {what} {} is not a regular file",
            path.display()
        ));
    }
    let len = meta.len();
    let len_usize = usize::try_from(len).map_err(|_| {
        format!(
            "cd_rip: {what} {} ({len} bytes) exceeds host address space",
            path.display()
        )
    })?;
    let lease = BudgetLease::reserve(scope, len, false).map_err(scoped_err)?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len_usize).map_err(|e| {
        format!(
            "cd_rip: cannot allocate {what} buffer for {} ({len_usize} bytes): {e}",
            path.display()
        )
    })?;
    Read::by_ref(&mut file)
        .take(len)
        .read_to_end(&mut buf)
        .map_err(|e| format!("cd_rip: cannot read {what} {}: {e}", path.display()))?;
    let mut extra = [0u8; 1];
    let more = file
        .read(&mut extra)
        .map_err(|e| format!("cd_rip: cannot read {what} {}: {e}", path.display()))?;
    if more > 0 {
        return Err(format!(
            "cd_rip: {what} {} grew past {len} bytes while reading",
            path.display()
        ));
    }
    Ok((buf, lease))
}

/// Checked byte length for `frames` CD-DA audio frames.
pub(crate) fn checked_frame_bytes(frames: u64, what: &str) -> Result<usize, String> {
    let bytes = frames
        .checked_mul(FRAME_BYTES)
        .ok_or_else(|| format!("cd_rip: {what} byte count for {frames} frames overflows u64"))?;
    usize::try_from(bytes).map_err(|_| {
        format!("cd_rip: {what} byte count ({bytes} bytes) exceeds host address space")
    })
}

/// The size of one CD-DA audio frame.
pub const FRAME_BYTES: u64 = 2352;

/// How many frames one read asks the media for by default.
pub const READ_BLOCK_FRAMES: u32 = 75;

/// Default CD-DA frames transferred per single OS drive I/O call.
pub const DEFAULT_TRANSFER_FRAMES: u32 = disc_os_ffi::cdda::DEFAULT_TRANSFER_FRAMES;

/// A CD-DA source the rip can read.
pub trait CddaMedia {
    /// The disc's table of contents.
    fn toc(&mut self) -> Result<Toc, String>;
    /// The disc's CD-TEXT, when it carries any.
    fn cd_text(&mut self) -> Result<Option<CdText>, String>;
    /// Read `frames` raw audio frames starting at `frame`.
    fn read_frames(&mut self, frame: u64, frames: u32) -> Result<Vec<u8>, String>;
    /// Read `frames` raw audio frames starting at `frame` directly into `dest`.
    ///
    /// Local image and optical drive backends override this to write straight
    /// into the caller's accounted buffer without an extra allocation.
    fn read_frames_into(&mut self, frame: u64, frames: u32, dest: &mut [u8]) -> Result<(), String> {
        let expected = checked_frame_bytes(u64::from(frames), "CD-DA read")?;
        if dest.len() != expected {
            return Err(format!(
                "cd_rip: read buffer holds {} bytes, expected {expected} for {frames} frames",
                dest.len()
            ));
        }
        let raw = self.read_frames(frame, frames)?;
        if raw.len() < expected {
            return Err(format!(
                "cd_rip: short read at frame {frame}: got {} bytes, expected {expected}",
                raw.len()
            ));
        }
        dest.copy_from_slice(&raw[..expected]);
        Ok(())
    }
    /// Where the media comes from, for the receipt.
    fn describe(&self) -> String;
    /// Total readable frame count of the medium, when known in advance.
    fn total_frames(&self) -> Option<u64> {
        None
    }
    /// Configure the maximum CD-DA frames transferred per single OS drive I/O
    /// call. Media backends without OS drive transfers ignore this setting.
    fn set_transfer_frames(&mut self, _transfer_frames: u32) -> Result<(), String> {
        Ok(())
    }
    /// Measured OS drive transfer statistics, when backed by an optical drive
    /// or transfer-chunked reader.
    fn transfer_stats(&self) -> Option<TransferStats> {
        None
    }
}

/// The media a rip reads from.
pub enum Source {
    /// A disc image on disk: a `.cue` sheet with its audio file(s) and optional `.cdt`.
    Image(ImageMedia),
    /// An optical drive.
    Drive(DriveMedia),
}

impl Source {
    /// Open the media at `path`.
    ///
    /// A path that names a drive device (including Windows optical drive roots
    /// such as `D:\` or `\\.\D:`) is read as a drive; a path that names a
    /// `.cue` sheet, an image file beside one, or a directory holding a single
    /// sheet is read as a disc image.
    pub fn open(path: &Path) -> Result<Self, String> {
        if disc_os_ffi::cdda::is_optical_drive_path(path) {
            return Ok(Source::Drive(DriveMedia::open(path)?));
        }
        let metadata = fs::metadata(path)
            .map_err(|e| format!("Cannot read the CD-DA source {}: {e}", path.display()))?;
        if metadata.is_dir() {
            let sheet = find_sheet_in(path)?;
            return Ok(Source::Image(ImageMedia::open(&sheet)?));
        }
        if !metadata.is_file() {
            return Ok(Source::Drive(DriveMedia::open(path)?));
        }
        let extension = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        match extension.as_str() {
            "cue" => Ok(Source::Image(ImageMedia::open(path)?)),
            "cdt" => Err(format!(
                "{} carries CD-TEXT only; give the .cue sheet beside it or the optical drive",
                path.display()
            )),
            "bin" | "img" | "raw" => {
                let sheet = sheet_beside(path)?;
                Ok(Source::Image(ImageMedia::open(&sheet)?))
            }
            _ => Err(format!(
                "Cannot tell what kind of CD-DA source {} is; give a .cue sheet or an optical drive",
                path.display()
            )),
        }
    }
}

impl CddaMedia for Source {
    fn toc(&mut self) -> Result<Toc, String> {
        match self {
            Source::Image(image) => image.toc(),
            Source::Drive(drive) => drive.toc(),
        }
    }

    fn cd_text(&mut self) -> Result<Option<CdText>, String> {
        match self {
            Source::Image(image) => image.cd_text(),
            Source::Drive(drive) => drive.cd_text(),
        }
    }

    fn read_frames(&mut self, frame: u64, frames: u32) -> Result<Vec<u8>, String> {
        match self {
            Source::Image(image) => image.read_frames(frame, frames),
            Source::Drive(drive) => drive.read_frames(frame, frames),
        }
    }

    fn read_frames_into(&mut self, frame: u64, frames: u32, dest: &mut [u8]) -> Result<(), String> {
        match self {
            Source::Image(image) => image.read_frames_into(frame, frames, dest),
            Source::Drive(drive) => drive.read_frames_into(frame, frames, dest),
        }
    }

    fn describe(&self) -> String {
        match self {
            Source::Image(image) => image.describe(),
            Source::Drive(drive) => drive.describe(),
        }
    }

    fn total_frames(&self) -> Option<u64> {
        match self {
            Source::Image(image) => image.total_frames(),
            Source::Drive(drive) => drive.total_frames(),
        }
    }

    fn set_transfer_frames(&mut self, transfer_frames: u32) -> Result<(), String> {
        match self {
            Source::Image(image) => image.set_transfer_frames(transfer_frames),
            Source::Drive(drive) => drive.set_transfer_frames(transfer_frames),
        }
    }

    fn transfer_stats(&self) -> Option<TransferStats> {
        match self {
            Source::Image(image) => image.transfer_stats(),
            Source::Drive(drive) => drive.transfer_stats(),
        }
    }
}

/// The one `.cue` sheet inside a directory.
fn find_sheet_in(dir: &Path) -> Result<PathBuf, String> {
    let mut sheets: Vec<PathBuf> = Vec::new();
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("Cannot read the CD-DA source folder {}: {e}", dir.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("cue"))
        {
            sheets.push(path);
        }
    }
    sheets.sort();
    match sheets.len() {
        1 => Ok(sheets.remove(0)),
        0 => Err(format!(
            "the folder {} holds no .cue sheet for the disc image",
            dir.display()
        )),
        _ => Err(format!(
            "the folder {} holds {} .cue sheets; give the one to read",
            dir.display(),
            sheets.len()
        )),
    }
}

/// The `.cue` sheet that sits beside a disc image file.
fn sheet_beside(image: &Path) -> Result<PathBuf, String> {
    let stem = image
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_owned();
    let dir = image.parent().unwrap_or_else(|| Path::new("."));
    let candidate = dir.join(format!("{stem}.cue"));
    if candidate.is_file() {
        return Ok(candidate);
    }
    Err(format!(
        "the disc image {} has no .cue sheet beside it, so the tracks are unknown",
        image.display()
    ))
}

/// Declared CUE `FILE` container/byte-order kinds supported for Red Book CD-DA audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CueFileKind {
    /// Raw little-endian 16-bit stereo 44.1 kHz PCM frames (2352 bytes/frame).
    Binary,
    /// Raw big-endian 16-bit stereo 44.1 kHz PCM frames (2352 bytes/frame).
    Motorola,
    /// RIFF WAVE 16-bit stereo 44.1 kHz linear PCM.
    Wave,
    /// Apple AIFF 16-bit stereo 44.1 kHz linear PCM (big-endian).
    Aiff,
}

impl CueFileKind {
    fn parse(raw: &str, file_name: &str) -> Result<Self, String> {
        let normalized = raw.trim().to_ascii_uppercase();
        match normalized.as_str() {
            "BINARY" => Ok(CueFileKind::Binary),
            "MOTOROLA" => Ok(CueFileKind::Motorola),
            "WAVE" => Ok(CueFileKind::Wave),
            "AIFF" => Ok(CueFileKind::Aiff),
            "" => Err(format!(
                "the CUE sheet declares FILE {file_name:?} without a file kind; expected BINARY, MOTOROLA, WAVE or AIFF"
            )),
            other => Err(format!(
                "the CUE sheet declares unsupported FILE kind {other:?} for {file_name:?}; supported kinds are BINARY, MOTOROLA, WAVE and AIFF"
            )),
        }
    }

    fn is_big_endian(self) -> bool {
        matches!(self, CueFileKind::Motorola | CueFileKind::Aiff)
    }
}

/// One audio file referenced by a CUE sheet, mapped onto the linear disc timeline.
struct ImageSegment {
    path: PathBuf,
    file: File,
    kind: CueFileKind,
    data_offset: u64,
    data_len: u64,
    base_frame: u64,
    frame_count: u64,
}

impl ImageSegment {
    fn open(path: PathBuf, kind: CueFileKind, base_frame: u64) -> Result<Self, String> {
        let mut file = File::open(&path)
            .map_err(|e| format!("Cannot open the disc image {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Cannot size the disc image {}: {e}", path.display()))?
            .len();

        let (data_offset, data_len, frame_count) = match kind {
            CueFileKind::Binary | CueFileKind::Motorola => {
                if file_len == 0 || file_len % FRAME_BYTES != 0 {
                    return Err(format!(
                        "the disc image {} holds {file_len} bytes, which is not a whole number of 2352-byte CD-DA frames",
                        path.display()
                    ));
                }
                (0u64, file_len, file_len / FRAME_BYTES)
            }
            CueFileKind::Wave => {
                let (off, len) = inspect_wave_cdda(&mut file, file_len, &path)?;
                (off, len, len.div_ceil(FRAME_BYTES))
            }
            CueFileKind::Aiff => {
                let (off, len) = inspect_aiff_cdda(&mut file, file_len, &path)?;
                (off, len, len.div_ceil(FRAME_BYTES))
            }
        };

        Ok(Self {
            path,
            file,
            kind,
            data_offset,
            data_len,
            base_frame,
            frame_count,
        })
    }

    /// Read `count` frames starting at `local_frame` inside this segment into `dest`.
    fn read_local_frames(
        &mut self,
        local_frame: u64,
        count: u32,
        dest: &mut [u8],
    ) -> Result<(), String> {
        let wanted_bytes = checked_frame_bytes(u64::from(count), "disc image segment read")?;
        if dest.len() != wanted_bytes {
            return Err(format!(
                "cd_rip: segment buffer length {} does not match {count} frames ({wanted_bytes} bytes)",
                dest.len()
            ));
        }
        let rel_byte_start = local_frame.checked_mul(FRAME_BYTES).ok_or_else(|| {
            format!(
                "cd_rip: byte offset for local frame {local_frame} in {} overflows u64",
                self.path.display()
            )
        })?;
        if rel_byte_start >= self.data_len {
            dest.fill(0);
            return Ok(());
        }
        let avail = (self.data_len - rel_byte_start).min(wanted_bytes as u64) as usize;
        let seek_pos = self
            .data_offset
            .checked_add(rel_byte_start)
            .ok_or_else(|| {
                format!(
                    "cd_rip: seek position in {} overflows u64",
                    self.path.display()
                )
            })?;
        self.file
            .seek(SeekFrom::Start(seek_pos))
            .map_err(|e| format!("Cannot seek in {}: {e}", self.path.display()))?;
        self.file
            .read_exact(&mut dest[..avail])
            .map_err(|e| format!("Cannot read {}: {e}", self.path.display()))?;
        if avail < wanted_bytes {
            dest[avail..].fill(0);
        }
        if self.kind.is_big_endian() {
            for pair in dest.chunks_exact_mut(2) {
                pair.swap(0, 1);
            }
        }
        Ok(())
    }
}

/// Inspect a RIFF WAVE file and validate it carries 44.1 kHz, 2-channel, 16-bit PCM.
fn inspect_wave_cdda(file: &mut File, file_len: u64, path: &Path) -> Result<(u64, u64), String> {
    if file_len < 44 {
        return Err(format!(
            "the WAVE file {} is too short ({file_len} bytes) to be a valid RIFF WAVE",
            path.display()
        ));
    }
    let mut header = [0u8; 12];
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("Cannot seek in {}: {e}", path.display()))?;
    file.read_exact(&mut header)
        .map_err(|e| format!("Cannot read WAVE header of {}: {e}", path.display()))?;
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return Err(format!(
            "the file {} declared as WAVE is not a RIFF WAVE file",
            path.display()
        ));
    }

    let mut cursor = 12u64;
    let mut fmt_valid = false;
    let mut data_span: Option<(u64, u64)> = None;
    while cursor + 8 <= file_len {
        file.seek(SeekFrom::Start(cursor))
            .map_err(|e| format!("Cannot seek in {}: {e}", path.display()))?;
        let mut chunk_hdr = [0u8; 8];
        file.read_exact(&mut chunk_hdr)
            .map_err(|e| format!("Cannot read WAVE chunk in {}: {e}", path.display()))?;
        let id = &chunk_hdr[0..4];
        let size =
            u32::from_le_bytes([chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]]) as u64;
        let body = cursor + 8;
        if body.saturating_add(size) > file_len {
            return Err(format!(
                "the WAVE file {} has a truncated chunk at byte {cursor}",
                path.display()
            ));
        }
        if id == b"fmt " {
            if size < 16 {
                return Err(format!(
                    "the WAVE file {} has an incomplete fmt chunk",
                    path.display()
                ));
            }
            let mut fmt = [0u8; 16];
            file.read_exact(&mut fmt)
                .map_err(|e| format!("Cannot read WAVE fmt chunk of {}: {e}", path.display()))?;
            let audio_format = u16::from_le_bytes([fmt[0], fmt[1]]);
            let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
            let sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
            let bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
            if audio_format != 1 || channels != 2 || sample_rate != 44_100 || bits_per_sample != 16
            {
                return Err(format!(
                    "the WAVE file {} must be 44100 Hz 16-bit stereo PCM for CD-DA (got format {audio_format}, {channels} ch, {sample_rate} Hz, {bits_per_sample}-bit)",
                    path.display()
                ));
            }
            fmt_valid = true;
        } else if id == b"data" {
            if size == 0 || size % 4 != 0 {
                return Err(format!(
                    "the WAVE file {} data chunk ({size} bytes) is empty or not aligned to 16-bit stereo samples",
                    path.display()
                ));
            }
            data_span = Some((body, size));
        }
        cursor = body + size + (size % 2);
    }

    if !fmt_valid {
        return Err(format!(
            "the WAVE file {} is missing a fmt chunk",
            path.display()
        ));
    }
    data_span.ok_or_else(|| format!("the WAVE file {} is missing a data chunk", path.display()))
}

/// Decode an 80-bit IEEE 754 big-endian extended float (used by AIFF `COMM` sample rate).
fn decode_ieee80_be(bytes: &[u8; 10]) -> f64 {
    let sign = if (bytes[0] & 0x80) != 0 { -1.0 } else { 1.0 };
    let exp = (((bytes[0] & 0x7f) as i32) << 8) | (bytes[1] as i32);
    let mantissa = u64::from_be_bytes([
        bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9],
    ]);
    if exp == 0 && mantissa == 0 {
        return 0.0;
    }
    if exp == 0x7fff {
        return f64::NAN;
    }
    sign * (mantissa as f64) * 2.0f64.powi(exp - 16383 - 63)
}

/// Inspect an AIFF file and validate it carries 44.1 kHz, 2-channel, 16-bit PCM.
fn inspect_aiff_cdda(file: &mut File, file_len: u64, path: &Path) -> Result<(u64, u64), String> {
    if file_len < 46 {
        return Err(format!(
            "the AIFF file {} is too short ({file_len} bytes) to be a valid AIFF",
            path.display()
        ));
    }
    let mut header = [0u8; 12];
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("Cannot seek in {}: {e}", path.display()))?;
    file.read_exact(&mut header)
        .map_err(|e| format!("Cannot read AIFF header of {}: {e}", path.display()))?;
    if &header[0..4] != b"FORM" || &header[8..12] != b"AIFF" {
        return Err(format!(
            "the file {} declared as AIFF is not an uncompressed AIFF file",
            path.display()
        ));
    }

    let mut cursor = 12u64;
    let mut comm_valid = false;
    let mut ssnd_span: Option<(u64, u64)> = None;
    while cursor + 8 <= file_len {
        file.seek(SeekFrom::Start(cursor))
            .map_err(|e| format!("Cannot seek in {}: {e}", path.display()))?;
        let mut chunk_hdr = [0u8; 8];
        file.read_exact(&mut chunk_hdr)
            .map_err(|e| format!("Cannot read AIFF chunk in {}: {e}", path.display()))?;
        let id = &chunk_hdr[0..4];
        let size =
            u32::from_be_bytes([chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]]) as u64;
        let body = cursor + 8;
        if body.saturating_add(size) > file_len {
            return Err(format!(
                "the AIFF file {} has a truncated chunk at byte {cursor}",
                path.display()
            ));
        }
        if id == b"COMM" {
            if size < 18 {
                return Err(format!(
                    "the AIFF file {} has an incomplete COMM chunk",
                    path.display()
                ));
            }
            let mut comm = [0u8; 18];
            file.read_exact(&mut comm)
                .map_err(|e| format!("Cannot read AIFF COMM chunk of {}: {e}", path.display()))?;
            let channels = u16::from_be_bytes([comm[0], comm[1]]);
            let sample_size = u16::from_be_bytes([comm[6], comm[7]]);
            let mut rate_bytes = [0u8; 10];
            rate_bytes.copy_from_slice(&comm[8..18]);
            let rate = decode_ieee80_be(&rate_bytes).round() as u32;
            if channels != 2 || sample_size != 16 || rate != 44_100 {
                return Err(format!(
                    "the AIFF file {} must be 44100 Hz 16-bit stereo PCM for CD-DA (got {channels} ch, {rate} Hz, {sample_size}-bit)",
                    path.display()
                ));
            }
            comm_valid = true;
        } else if id == b"SSND" {
            if size < 8 {
                return Err(format!(
                    "the AIFF file {} has an incomplete SSND chunk",
                    path.display()
                ));
            }
            let mut ssnd_hdr = [0u8; 8];
            file.read_exact(&mut ssnd_hdr)
                .map_err(|e| format!("Cannot read AIFF SSND header of {}: {e}", path.display()))?;
            let offset =
                u32::from_be_bytes([ssnd_hdr[0], ssnd_hdr[1], ssnd_hdr[2], ssnd_hdr[3]]) as u64;
            let pcm_offset = body + 8 + offset;
            let pcm_len = size.saturating_sub(8 + offset);
            if pcm_len == 0 || pcm_len % 4 != 0 || pcm_offset + pcm_len > file_len {
                return Err(format!(
                    "the AIFF file {} SSND audio payload ({pcm_len} bytes) is invalid or misaligned",
                    path.display()
                ));
            }
            ssnd_span = Some((pcm_offset, pcm_len));
        }
        cursor = body + size + (size % 2);
    }

    if !comm_valid {
        return Err(format!(
            "the AIFF file {} is missing a COMM chunk",
            path.display()
        ));
    }
    ssnd_span.ok_or_else(|| format!("the AIFF file {} is missing an SSND chunk", path.display()))
}

/// A disc image: a `.cue` sheet, one or more audio files it names, and an
/// optional `.cdt` CD-TEXT file.
pub struct ImageMedia {
    cue_path: PathBuf,
    segments: Vec<ImageSegment>,
    cdt_path: Option<PathBuf>,
    toc: Toc,
    total_frames: u64,
    sheet_album: Option<String>,
    sheet_artist: Option<String>,
    sheet_titles: BTreeMap<u8, (Option<String>, Option<String>)>,
    sheet_genre: Option<String>,
    sheet_date: Option<String>,
}

impl ImageMedia {
    /// Open the disc image the `.cue` sheet at `cue_path` describes.
    pub fn open(cue_path: &Path) -> Result<Self, String> {
        let (sheet_bytes, _sheet_lease) =
            read_file_budgeted(cue_path, "cd_rip:cue_sheet", "CUE sheet")?;
        let sheet = String::from_utf8(sheet_bytes).map_err(|e| {
            format!(
                "cd_rip: the CUE sheet {} is not valid UTF-8: {e}",
                cue_path.display()
            )
        })?;
        let parsed = parse_cue(&sheet)?;
        drop(sheet);
        drop(_sheet_lease);
        let base = cue_path.parent().unwrap_or_else(|| Path::new("."));

        let mut segments: Vec<ImageSegment> = Vec::new();
        segments
            .try_reserve_exact(parsed.files.len())
            .map_err(|e| {
                format!(
                    "cd_rip: cannot allocate image segment table for {}: {e}",
                    cue_path.display()
                )
            })?;
        let mut total_frames = 0u64;
        for cue_file in &parsed.files {
            let resolved = crate::disc_mastering::cdda::resolve_contained_cue_reference(
                base,
                &cue_file.name,
                "FILE",
            )?;
            let segment = ImageSegment::open(resolved, cue_file.kind, total_frames)?;
            total_frames = total_frames
                .checked_add(segment.frame_count)
                .ok_or_else(|| {
                    format!(
                        "cd_rip: total frame count of {} overflows u64",
                        cue_path.display()
                    )
                })?;
            segments.push(segment);
        }

        let cdt_path = match parsed.cdtext_file {
            Some(name) => Some(
                crate::disc_mastering::cdda::resolve_contained_cue_reference(
                    base,
                    &name,
                    "CDTEXTFILE",
                )?,
            ),
            None => None,
        };

        if parsed.tracks.is_empty() {
            return Err(format!(
                "the CUE sheet {} names no track",
                cue_path.display()
            ));
        }

        let mut descriptors: Vec<(u8, u64, Option<u64>, u64, u8)> = Vec::new();
        descriptors
            .try_reserve_exact(parsed.tracks.len())
            .map_err(|e| {
                format!(
                    "cd_rip: cannot allocate track descriptors for {}: {e}",
                    cue_path.display()
                )
            })?;
        let mut prev_track_last_index: Option<(u8, u64)> = None;
        for track in &parsed.tracks {
            let mut abs_index00: Option<u64> = None;
            let mut abs_index01: Option<u64> = None;
            let mut prev_in_track: Option<(u8, u64)> = None;

            for &(idx_num, pos) in &track.indices {
                let seg = segments.get(pos.file_index).ok_or_else(|| {
                    format!(
                        "cd_rip: track {} INDEX {idx_num:02} of {} references missing FILE index {}",
                        track.number,
                        cue_path.display(),
                        pos.file_index
                    )
                })?;
                if idx_num == 0 {
                    if pos.frame > seg.frame_count {
                        return Err(format!(
                            "cd_rip: track {} INDEX 00 of {} is at frame {} past {} ({} frames)",
                            track.number,
                            cue_path.display(),
                            pos.frame,
                            seg.path.display(),
                            seg.frame_count
                        ));
                    }
                } else if pos.frame >= seg.frame_count {
                    return Err(format!(
                        "cd_rip: track {} INDEX {idx_num:02} of {} starts at frame {} in {} which holds {} frames",
                        track.number,
                        cue_path.display(),
                        pos.frame,
                        seg.path.display(),
                        seg.frame_count
                    ));
                }
                let abs = seg.base_frame.checked_add(pos.frame).ok_or_else(|| {
                    format!(
                        "cd_rip: track {} INDEX {idx_num:02} of {} overflows disc frame count",
                        track.number,
                        cue_path.display()
                    )
                })?;
                if let Some((prev_idx, prev_abs)) = prev_in_track {
                    if idx_num == 1 {
                        if abs < prev_abs {
                            return Err(format!(
                                "cd_rip: inconsistent CUE index chronology in {}: track {} INDEX 00 ({prev_abs}) comes after INDEX 01 ({abs})",
                                cue_path.display(),
                                track.number
                            ));
                        }
                    } else if abs <= prev_abs {
                        return Err(format!(
                            "cd_rip: inconsistent CUE index chronology in {}: track {} INDEX {idx_num:02} ({abs}) does not advance past INDEX {prev_idx:02} ({prev_abs})",
                            cue_path.display(),
                            track.number
                        ));
                    }
                }
                if idx_num == 0 {
                    abs_index00 = Some(abs);
                } else if idx_num == 1 {
                    abs_index01 = Some(abs);
                }
                prev_in_track = Some((idx_num, abs));
            }

            let abs_index01 = abs_index01.ok_or_else(|| {
                format!(
                    "cd_rip: track {} of {} has no INDEX 01",
                    track.number,
                    cue_path.display()
                )
            })?;
            let earliest_abs = abs_index00.unwrap_or(abs_index01);
            let latest_abs = prev_in_track.map(|(_, abs)| abs).unwrap_or(abs_index01);

            if let Some((prev_num, prev_last)) = prev_track_last_index {
                if earliest_abs <= prev_last {
                    return Err(format!(
                        "cd_rip: inconsistent CUE index chronology in {}: track {} starts at frame {earliest_abs}, at or before track {} index frame {prev_last}",
                        cue_path.display(),
                        track.number,
                        prev_num
                    ));
                }
            }
            prev_track_last_index = Some((track.number, latest_abs));

            descriptors.push((
                track.number,
                abs_index01,
                abs_index00,
                track.synthetic_pregap_frames,
                1u8,
            ));
        }

        let toc = Toc::from_descriptors(&descriptors, total_frames);
        Ok(Self {
            cue_path: cue_path.to_path_buf(),
            segments,
            cdt_path,
            toc,
            total_frames,
            sheet_album: parsed.album,
            sheet_artist: parsed.artist,
            sheet_titles: parsed.titles,
            sheet_genre: parsed.genre,
            sheet_date: parsed.date,
        })
    }

    /// The `.cue` sheet the image came from.
    pub fn cue_path(&self) -> &Path {
        &self.cue_path
    }

    /// The first audio file the sheet names.
    pub fn bin_path(&self) -> &Path {
        &self.segments[0].path
    }

    /// The `.cdt` file the sheet names, when it names one.
    pub fn cdt_path(&self) -> Option<&Path> {
        self.cdt_path.as_deref()
    }

    /// The album title declared at the top of the CUE sheet, if any.
    pub fn sheet_album(&self) -> Option<&str> {
        self.sheet_album.as_deref()
    }

    /// The album performer declared at the top of the CUE sheet, if any.
    pub fn sheet_artist(&self) -> Option<&str> {
        self.sheet_artist.as_deref()
    }

    /// The titles and performers the sheet itself carries, used when the
    /// disc carries no CD-TEXT.
    pub fn sheet_titles(&self) -> &BTreeMap<u8, (Option<String>, Option<String>)> {
        &self.sheet_titles
    }

    /// The genre the sheet itself carries, used when the disc carries no
    /// CD-TEXT genre.
    pub fn sheet_genre(&self) -> Option<&str> {
        self.sheet_genre.as_deref()
    }

    /// The date the sheet itself carries, used when the disc carries no
    /// year.
    pub fn sheet_date(&self) -> Option<&str> {
        self.sheet_date.as_deref()
    }
}

impl CddaMedia for ImageMedia {
    fn toc(&mut self) -> Result<Toc, String> {
        Ok(self.toc.clone())
    }

    fn cd_text(&mut self) -> Result<Option<CdText>, String> {
        let Some(path) = self.cdt_path.clone() else {
            return Ok(None);
        };
        let (bytes, _lease) = read_file_budgeted(&path, "cd_rip:cdtext", "CD-TEXT file")?;
        if bytes.is_empty() {
            return Ok(None);
        }
        Ok(Some(cdtext::parse(&bytes)?))
    }

    fn read_frames(&mut self, frame: u64, frames: u32) -> Result<Vec<u8>, String> {
        let total_bytes = checked_frame_bytes(u64::from(frames), "disc image read")?;
        let mut buffer = AccountedVec::<u8>::try_with_exact_capacity(
            total_bytes,
            "cd_rip:image_read",
            "disc image read buffer",
            false,
        )
        .map_err(scoped_err)?;
        buffer
            .resize_filled(total_bytes, 0, "disc image read buffer")
            .map_err(scoped_err)?;
        self.read_frames_into(frame, frames, buffer.as_mut_slice())?;
        let (vec, _lease) = buffer.into_parts();
        Ok(vec)
    }

    fn read_frames_into(&mut self, frame: u64, frames: u32, dest: &mut [u8]) -> Result<(), String> {
        let end = frame.checked_add(u64::from(frames)).ok_or_else(|| {
            format!(
                "cd_rip: frame {frame} plus {frames} frames overflows u64 for {}",
                self.cue_path.display()
            )
        })?;
        if end > self.total_frames {
            return Err(format!(
                "cd_rip: frame {frame} plus {frames} frames runs past the end of {} ({} frames)",
                self.cue_path.display(),
                self.total_frames
            ));
        }
        let expected_bytes = checked_frame_bytes(u64::from(frames), "disc image read")?;
        if dest.len() != expected_bytes {
            return Err(format!(
                "cd_rip: read buffer length {} does not match {frames} frames ({expected_bytes} bytes)",
                dest.len()
            ));
        }
        let mut remaining = u64::from(frames);
        let mut cursor = frame;
        let mut out_offset = 0usize;

        while remaining > 0 {
            let seg = self
                .segments
                .iter_mut()
                .find(|s| cursor >= s.base_frame && cursor < s.base_frame + s.frame_count)
                .ok_or_else(|| {
                    format!(
                        "cd_rip: frame {cursor} is outside all audio files of {}",
                        self.cue_path.display()
                    )
                })?;
            let local_frame = cursor - seg.base_frame;
            let avail_frames = seg.frame_count - local_frame;
            let take = remaining.min(avail_frames) as u32;
            let take_bytes = checked_frame_bytes(u64::from(take), "disc image segment read")?;
            let end_offset = out_offset
                .checked_add(take_bytes)
                .ok_or_else(|| "cd_rip: disc image read buffer offset overflow".to_owned())?;
            seg.read_local_frames(local_frame, take, &mut dest[out_offset..end_offset])?;
            cursor += u64::from(take);
            remaining -= u64::from(take);
            out_offset = end_offset;
        }
        Ok(())
    }

    fn describe(&self) -> String {
        format!("disc image {}", self.cue_path.display())
    }

    fn total_frames(&self) -> Option<u64> {
        Some(self.total_frames)
    }
}

/// An optical drive holding a CD-DA.
pub struct DriveMedia {
    device: PathBuf,
    drive: CddaDrive,
}

impl DriveMedia {
    /// Open the optical drive at `device`.
    pub fn open(device: &Path) -> Result<Self, String> {
        let drive = CddaDrive::open(device)
            .map_err(|e| format!("Cannot open the optical drive {}: {e}", device.display()))?;
        Ok(Self {
            device: device.to_path_buf(),
            drive,
        })
    }

    /// The device path.
    pub fn device(&self) -> &Path {
        &self.device
    }
}

impl CddaMedia for DriveMedia {
    fn toc(&mut self) -> Result<Toc, String> {
        let header = self.drive.toc_header().map_err(|e| {
            format!(
                "Cannot read the table of contents of {}: {e}",
                self.device.display()
            )
        })?;
        if header.first_track == 0 || header.last_track < header.first_track {
            return Err(format!(
                "{} reports no playable track range ({}..{})",
                self.device.display(),
                header.first_track,
                header.last_track
            ));
        }
        let mut raw_entries = Vec::new();
        for number in header.first_track..=header.last_track {
            let entry = self.drive.track_address(number).map_err(|e| {
                format!(
                    "Cannot read the address of track {number} from {}: {e}",
                    self.device.display()
                )
            })?;
            raw_entries.push((
                entry.track,
                msf_to_frame(
                    entry.address.minute,
                    entry.address.second,
                    entry.address.frame,
                ),
                entry.is_audio(),
            ));
        }
        let lead_out = self
            .drive
            .track_address(0xaa)
            .map_err(|e| {
                format!(
                    "Cannot read the lead-out address from {}: {e}",
                    self.device.display()
                )
            })?
            .address;
        let lead_out_frame = msf_to_frame(lead_out.minute, lead_out.second, lead_out.frame);
        Toc::from_drive_entries(&raw_entries, lead_out_frame)
            .map_err(|e| format!("{}: {e}", self.device.display()))
    }

    fn cd_text(&mut self) -> Result<Option<CdText>, String> {
        let bytes = self
            .drive
            .read_cd_text()
            .map_err(|e| format!("Cannot read the CD-TEXT of {}: {e}", self.device.display()))?;
        if bytes.is_empty() {
            return Ok(None);
        }
        Ok(Some(cdtext::parse(&bytes)?))
    }

    fn read_frames(&mut self, frame: u64, frames: u32) -> Result<Vec<u8>, String> {
        let total_bytes = checked_frame_bytes(u64::from(frames), "optical drive read")?;
        let mut buffer = AccountedVec::<u8>::try_with_exact_capacity(
            total_bytes,
            "cd_rip:drive_read",
            "optical drive audio buffer",
            false,
        )
        .map_err(scoped_err)?;
        buffer
            .resize_filled(total_bytes, 0, "optical drive audio buffer")
            .map_err(scoped_err)?;
        self.read_frames_into(frame, frames, buffer.as_mut_slice())?;
        let (vec, _lease) = buffer.into_parts();
        Ok(vec)
    }

    fn read_frames_into(&mut self, frame: u64, frames: u32, dest: &mut [u8]) -> Result<(), String> {
        let expected_bytes = checked_frame_bytes(u64::from(frames), "optical drive read")?;
        if dest.len() != expected_bytes {
            return Err(format!(
                "cd_rip: drive read buffer length {} does not match {frames} frames ({expected_bytes} bytes)",
                dest.len()
            ));
        }
        let address = checked_frame_to_msf(frame)?;
        self.drive.read_audio(address, frames, dest).map_err(|e| {
            format!(
                "cd_rip: cannot read the audio of {}: {e}",
                self.device.display()
            )
        })?;
        Ok(())
    }

    fn describe(&self) -> String {
        format!("optical drive {}", self.device.display())
    }

    fn set_transfer_frames(&mut self, transfer_frames: u32) -> Result<(), String> {
        self.drive
            .set_transfer_frames(transfer_frames)
            .map_err(|e| format!("cd_rip: {e}"))
    }

    fn transfer_stats(&self) -> Option<TransferStats> {
        Some(self.drive.transfer_stats())
    }
}

/// Turn a frame number back into a Red Book address.
pub fn frame_to_msf(frame: u64) -> Msf {
    Msf {
        minute: (frame / (60 * 75)) as u8,
        second: ((frame / 75) % 60) as u8,
        frame: (frame % 75) as u8,
    }
}

fn checked_frame_to_msf(frame: u64) -> Result<Msf, String> {
    let minutes = frame / (60 * 75);
    let minute = u8::try_from(minutes).map_err(|_| {
        format!("cd_rip: frame {frame} exceeds Red Book MSF minute range ({minutes} minutes)")
    })?;
    Ok(Msf {
        minute,
        second: ((frame / 75) % 60) as u8,
        frame: (frame % 75) as u8,
    })
}

/// One `FILE` entry declared in a CUE sheet.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CueFile {
    name: String,
    kind: CueFileKind,
}

/// A frame position relative to one `FILE` entry of a CUE sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CuePosition {
    file_index: usize,
    frame: u64,
}

/// One track of a parsed CUE sheet.
#[derive(Debug, Clone)]
struct CueTrack {
    number: u8,
    indices: Vec<(u8, CuePosition)>,
    synthetic_pregap_frames: u64,
}

#[cfg(test)]
impl CueTrack {
    fn index01(&self) -> CuePosition {
        self.indices
            .iter()
            .find(|(idx, _)| *idx == 1)
            .map(|(_, pos)| *pos)
            .expect("parsed track always has INDEX 01")
    }

    fn index00(&self) -> Option<CuePosition> {
        self.indices
            .iter()
            .find(|(idx, _)| *idx == 0)
            .map(|(_, pos)| *pos)
    }
}

/// A parsed CUE sheet.
#[derive(Debug, Default)]
struct CueSheet {
    files: Vec<CueFile>,
    cdtext_file: Option<String>,
    album: Option<String>,
    artist: Option<String>,
    tracks: Vec<CueTrack>,
    titles: BTreeMap<u8, (Option<String>, Option<String>)>,
    genre: Option<String>,
    date: Option<String>,
}

/// Parse a CUE sheet, supporting single-file and multi-file sheets, declared
/// file kinds (`BINARY`, `MOTOROLA`, `WAVE`, `AIFF`), stored `INDEX 00`
/// pregaps, and synthetic `PREGAP` silence, while rejecting inconsistent
/// track or index chronology.
fn parse_cue(sheet: &str) -> Result<CueSheet, String> {
    let mut parsed = CueSheet::default();
    let mut current_file: Option<usize> = None;
    let mut current_track: Option<u8> = None;
    let mut current_title: Option<String> = None;
    let mut current_performer: Option<String> = None;
    let mut current_indices: Vec<(u8, CuePosition)> = Vec::new();
    let mut current_pregap_frames: u64 = 0;
    let mut saw_pregap = false;

    let finalize_track = |parsed: &mut CueSheet,
                          number: u8,
                          title: Option<String>,
                          performer: Option<String>,
                          indices: Vec<(u8, CuePosition)>,
                          synthetic_pregap_frames: u64|
     -> Result<(), String> {
        if !indices.iter().any(|(idx, _)| *idx == 1) {
            return Err(format!(
                "cd_rip: inconsistent CUE index chronology: track {number} has no INDEX 01"
            ));
        }
        parsed.titles.insert(number, (title, performer));
        parsed.tracks.push(CueTrack {
            number,
            indices,
            synthetic_pregap_frames,
        });
        Ok(())
    };

    for raw_line in sheet.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = strip_cue_keyword(line, "FILE") {
            let (name, kind_raw) = split_cue_name(rest)?;
            let kind = CueFileKind::parse(&kind_raw, &name)?;
            let idx = parsed.files.len();
            parsed.files.push(CueFile { name, kind });
            current_file = Some(idx);
        } else if let Some(rest) = strip_cue_keyword(line, "CDTEXTFILE") {
            let (name, _kind) = split_cue_name(rest)?;
            parsed.cdtext_file = Some(name);
        } else if let Some(rest) = strip_cue_keyword(line, "REM") {
            let rest = rest.trim();
            if let Some(value) = strip_cue_keyword(rest, "GENRE") {
                parsed.genre = Some(unquote(value).trim().to_owned());
            } else if let Some(value) = strip_cue_keyword(rest, "DATE") {
                parsed.date = Some(unquote(value).trim().to_owned());
            }
        } else if let Some(rest) = strip_cue_keyword(line, "TRACK") {
            let mut parts = rest.split_whitespace();
            let number: u8 = parts
                .next()
                .and_then(|n| n.parse().ok())
                .ok_or_else(|| format!("the CUE sheet names a track without a number: {line:?}"))?;
            if number == 0 || number > 99 {
                return Err(format!(
                    "cd_rip: track number {number} in the CUE sheet is outside the Red Book 1..=99 range"
                ));
            }
            let kind = parts.next().unwrap_or_default();
            if !kind.eq_ignore_ascii_case("AUDIO") {
                return Err(format!(
                    "track {number} of the CUE sheet is {kind}, not AUDIO, so the disc is not an audio CD"
                ));
            }
            if let Some(previous) = current_track {
                if number <= previous {
                    return Err(format!(
                        "cd_rip: inconsistent CUE track order: track {number} follows track {previous}"
                    ));
                }
                finalize_track(
                    &mut parsed,
                    previous,
                    current_title.take(),
                    current_performer.take(),
                    std::mem::take(&mut current_indices),
                    std::mem::take(&mut current_pregap_frames),
                )?;
            }
            current_track = Some(number);
            current_title = None;
            current_performer = None;
            current_indices.clear();
            current_pregap_frames = 0;
            saw_pregap = false;
        } else if let Some(rest) = strip_cue_keyword(line, "TITLE") {
            let value = unquote(rest).trim().to_owned();
            if !value.is_empty() {
                if current_track.is_some() {
                    current_title = Some(value);
                } else if parsed.album.is_none() {
                    parsed.album = Some(value);
                }
            }
        } else if let Some(rest) = strip_cue_keyword(line, "PERFORMER") {
            let value = unquote(rest).trim().to_owned();
            if !value.is_empty() {
                if current_track.is_some() {
                    current_performer = Some(value);
                } else if parsed.artist.is_none() {
                    parsed.artist = Some(value);
                }
            }
        } else if let Some(rest) = strip_cue_keyword(line, "PREGAP") {
            let track = current_track.ok_or("the CUE sheet has a PREGAP before any track")?;
            if saw_pregap {
                return Err(format!(
                    "cd_rip: track {track} in the CUE sheet declares multiple PREGAP directives"
                ));
            }
            if !current_indices.is_empty() {
                return Err(format!(
                    "cd_rip: inconsistent CUE chronology: track {track} declares PREGAP after INDEX"
                ));
            }
            current_pregap_frames = cue_msf_to_frame(rest)?;
            saw_pregap = true;
        } else if let Some(rest) = strip_cue_keyword(line, "INDEX") {
            let mut parts = rest.split_whitespace();
            let index_raw = parts.next().unwrap_or_default();
            let index_num: u8 = index_raw.parse().map_err(|_| {
                format!("cd_rip: the CUE sheet INDEX line has an invalid index number: {line:?}")
            })?;
            if index_num > 99 {
                return Err(format!(
                    "cd_rip: the CUE sheet INDEX {index_num} is outside 00..=99"
                ));
            }
            let addr = parts.next().ok_or_else(|| {
                format!("the CUE sheet INDEX line is missing an address: {line:?}")
            })?;
            let track = current_track.ok_or_else(|| {
                format!("the CUE sheet has an INDEX {index_num:02} before any track")
            })?;
            let file_index = current_file.ok_or_else(|| {
                format!("the CUE sheet has an INDEX {index_num:02} before any FILE declaration")
            })?;
            let frame = cue_msf_to_frame(addr)?;
            let pos = CuePosition { file_index, frame };
            if let Some(&(prev_idx, prev_pos)) = current_indices.last() {
                if index_num <= prev_idx {
                    return Err(format!(
                        "cd_rip: inconsistent CUE index chronology: track {track} INDEX {index_num:02} follows INDEX {prev_idx:02}"
                    ));
                }
                if pos.file_index < prev_pos.file_index {
                    return Err(format!(
                        "cd_rip: inconsistent CUE index chronology: track {track} INDEX {index_num:02} moves backwards to an earlier FILE"
                    ));
                }
                if pos.file_index == prev_pos.file_index {
                    if index_num == 1 {
                        if pos.frame < prev_pos.frame {
                            return Err(format!(
                                "cd_rip: inconsistent CUE index chronology: track {track} INDEX 00 ({}) comes after INDEX 01 ({})",
                                prev_pos.frame, pos.frame
                            ));
                        }
                    } else if pos.frame <= prev_pos.frame {
                        return Err(format!(
                            "cd_rip: inconsistent CUE index chronology: track {track} INDEX {index_num:02} ({}) does not advance past INDEX {prev_idx:02} ({})",
                            pos.frame, prev_pos.frame
                        ));
                    }
                }
            }
            current_indices.push((index_num, pos));
        }
    }
    if let Some(track) = current_track {
        finalize_track(
            &mut parsed,
            track,
            current_title,
            current_performer,
            current_indices,
            current_pregap_frames,
        )?;
    }
    if parsed.files.is_empty() {
        return Err("the CUE sheet names no FILE".to_owned());
    }
    Ok(parsed)
}

/// Strip a case-insensitive CUE keyword followed by ASCII whitespace.
fn strip_cue_keyword<'a>(line: &'a str, keyword: &str) -> Option<&'a str> {
    let bytes = line.as_bytes();
    let klen = keyword.len();
    if bytes.len() <= klen {
        return None;
    }
    if line[..klen].eq_ignore_ascii_case(keyword) && bytes[klen].is_ascii_whitespace() {
        Some(line[klen..].trim_start())
    } else {
        None
    }
}

/// Split a quoted CUE file name from the file type that follows it.
fn split_cue_name(rest: &str) -> Result<(String, String), String> {
    let rest = rest.trim();
    let (name, kind) = if let Some(stripped) = rest.strip_prefix('"') {
        let end = stripped.find('"').ok_or_else(|| {
            format!("the CUE sheet names a file without a closing quote: {rest:?}")
        })?;
        (
            stripped[..end].to_owned(),
            stripped[end + 1..].trim().to_owned(),
        )
    } else {
        let mut parts = rest.split_whitespace();
        let name = parts.next().unwrap_or_default().to_owned();
        (name, parts.next().unwrap_or_default().to_owned())
    };
    if name.trim().is_empty() {
        return Err(format!("the CUE sheet names an empty file: {rest:?}"));
    }
    Ok((name, kind))
}

/// Strip the quotes from a CUE string value.
fn unquote(value: &str) -> &str {
    let value = value.trim();
    value
        .strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .unwrap_or(value)
}

/// Turn a CUE `MM:SS:FF` address into a frame number.
fn cue_msf_to_frame(value: &str) -> Result<u64, String> {
    let parts: Vec<&str> = value.trim().split(':').collect();
    if parts.len() != 3 {
        return Err(format!(
            "the CUE sheet holds the address {value:?}, which is not MM:SS:FF"
        ));
    }
    let minute: u64 = parts[0].parse().map_err(|_| {
        format!("the CUE sheet holds the address {value:?}, whose minutes are not a number")
    })?;
    let second: u64 = parts[1].parse().map_err(|_| {
        format!("the CUE sheet holds the address {value:?}, whose seconds are not a number")
    })?;
    let frame: u64 = parts[2].parse().map_err(|_| {
        format!("the CUE sheet holds the address {value:?}, whose frames are not a number")
    })?;
    if second >= 60 || frame >= 75 {
        return Err(format!(
            "the CUE sheet holds the address {value:?}, which is out of range"
        ));
    }
    minute
        .checked_mul(60 * 75)
        .and_then(|m| m.checked_add(second * 75))
        .and_then(|m| m.checked_add(frame))
        .ok_or_else(|| format!("cd_rip: the CUE sheet address {value:?} overflows frame count"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cue_sheet_gives_the_tracks_and_the_names() {
        let sheet = "\
FILE \"album.bin\" BINARY
CDTEXTFILE \"album.cdt\"
  TRACK 01 AUDIO
    TITLE \"Opening\"
    PERFORMER \"The Lantern\"
    INDEX 01 00:00:00
  TRACK 02 AUDIO
    TITLE \"Closing\"
    INDEX 00 00:20:00
    INDEX 01 00:25:00
";
        let parsed = parse_cue(sheet).expect("the sheet parses");
        assert_eq!(parsed.files.len(), 1);
        assert_eq!(parsed.files[0].name, "album.bin");
        assert_eq!(parsed.files[0].kind, CueFileKind::Binary);
        assert_eq!(parsed.cdtext_file.as_deref(), Some("album.cdt"));
        assert_eq!(parsed.tracks.len(), 2);
        assert_eq!(parsed.tracks[0].index01().frame, 0);
        assert_eq!(parsed.tracks[1].index01().frame, 25 * 75);
        assert_eq!(parsed.tracks[1].index00().map(|p| p.frame), Some(20 * 75));
        assert_eq!(
            parsed.titles.get(&1).and_then(|t| t.0.clone()),
            Some("Opening".to_owned())
        );
    }

    #[test]
    fn a_pregap_line_is_kept_as_synthetic_silence_not_stored_index00() {
        let sheet = "\
FILE \"album.bin\" BINARY
  TRACK 01 AUDIO
    PREGAP 00:02:00
    INDEX 01 00:00:00
  TRACK 02 AUDIO
    PREGAP 00:01:00
    INDEX 01 00:10:00
";
        let parsed = parse_cue(sheet).expect("the sheet parses");
        assert_eq!(parsed.tracks[0].index01().frame, 0);
        assert_eq!(parsed.tracks[0].index00(), None);
        assert_eq!(parsed.tracks[0].synthetic_pregap_frames, 150);
        assert_eq!(parsed.tracks[1].index01().frame, 750);
        assert_eq!(parsed.tracks[1].index00(), None);
        assert_eq!(parsed.tracks[1].synthetic_pregap_frames, 75);
    }

    #[test]
    fn multi_file_cue_sheet_preserves_every_file_and_kind() {
        let sheet = "\
TITLE \"Multi Album\"
PERFORMER \"Multi Artist\"
FILE \"track01.wav\" WAVE
  TRACK 01 AUDIO
    TITLE \"First\"
    INDEX 01 00:00:00
  TRACK 02 AUDIO
    TITLE \"Second\"
    INDEX 00 00:05:00
FILE \"track02.bin\" MOTOROLA
    INDEX 01 00:00:00
";
        let parsed = parse_cue(sheet).expect("the multi-file sheet parses");
        assert_eq!(parsed.album.as_deref(), Some("Multi Album"));
        assert_eq!(parsed.artist.as_deref(), Some("Multi Artist"));
        assert_eq!(parsed.files.len(), 2);
        assert_eq!(parsed.files[0].name, "track01.wav");
        assert_eq!(parsed.files[0].kind, CueFileKind::Wave);
        assert_eq!(parsed.files[1].name, "track02.bin");
        assert_eq!(parsed.files[1].kind, CueFileKind::Motorola);
        assert_eq!(
            parsed.tracks[0].index01(),
            CuePosition {
                file_index: 0,
                frame: 0
            }
        );
        assert_eq!(
            parsed.tracks[1].index00(),
            Some(CuePosition {
                file_index: 0,
                frame: 375
            })
        );
        assert_eq!(
            parsed.tracks[1].index01(),
            CuePosition {
                file_index: 1,
                frame: 0
            }
        );
    }

    #[test]
    fn unsupported_or_missing_file_kind_is_refused() {
        let mp3_sheet = "FILE \"track01.mp3\" MP3\n  TRACK 01 AUDIO\n    INDEX 01 00:00:00\n";
        assert!(parse_cue(mp3_sheet).is_err());
        let missing_kind = "FILE \"track01.bin\"\n  TRACK 01 AUDIO\n    INDEX 01 00:00:00\n";
        assert!(parse_cue(missing_kind).is_err());
    }

    #[test]
    fn a_sheet_carries_the_genre_and_the_date_of_the_disc() {
        let sheet = "\
REM GENRE \"Ambient\"
REM DATE 2026
FILE \"album.bin\" BINARY
  TRACK 01 AUDIO
    INDEX 01 00:00:00
";
        let parsed = parse_cue(sheet).expect("the sheet parses");
        assert_eq!(parsed.genre.as_deref(), Some("Ambient"));
        assert_eq!(parsed.date.as_deref(), Some("2026"));
    }

    #[test]
    fn a_data_track_is_refused() {
        let sheet = "FILE \"data.bin\" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n";
        assert!(parse_cue(sheet).is_err());
    }

    #[test]
    fn inconsistent_cue_index_chronology_is_rejected() {
        // INDEX 00 after INDEX 01 in the same track.
        let reversed_index = "\
FILE \"album.bin\" BINARY
  TRACK 01 AUDIO
    INDEX 01 00:00:00
    INDEX 00 00:02:00
";
        assert!(parse_cue(reversed_index).is_err());

        // INDEX 00 timestamp greater than INDEX 01.
        let pregap_after_start = "\
FILE \"album.bin\" BINARY
  TRACK 01 AUDIO
    INDEX 00 00:05:00
    INDEX 01 00:02:00
";
        assert!(parse_cue(pregap_after_start).is_err());

        // Sub-index INDEX 02 moving backwards.
        let backwards_subindex = "\
FILE \"album.bin\" BINARY
  TRACK 01 AUDIO
    INDEX 01 00:05:00
    INDEX 02 00:04:00
";
        assert!(parse_cue(backwards_subindex).is_err());

        // Duplicate INDEX 01.
        let dup_index = "\
FILE \"album.bin\" BINARY
  TRACK 01 AUDIO
    INDEX 01 00:00:00
    INDEX 01 00:01:00
";
        assert!(parse_cue(dup_index).is_err());

        // Track without INDEX 01.
        let missing_index01 = "\
FILE \"album.bin\" BINARY
  TRACK 01 AUDIO
    INDEX 00 00:00:00
  TRACK 02 AUDIO
    INDEX 01 00:02:00
";
        assert!(parse_cue(missing_index01).is_err());

        // Out-of-order track numbers.
        let out_of_order_tracks = "\
FILE \"album.bin\" BINARY
  TRACK 02 AUDIO
    INDEX 01 00:00:00
  TRACK 01 AUDIO
    INDEX 01 00:02:00
";
        assert!(parse_cue(out_of_order_tracks).is_err());

        // PREGAP after INDEX 01.
        let late_pregap = "\
FILE \"album.bin\" BINARY
  TRACK 01 AUDIO
    INDEX 01 00:00:00
    PREGAP 00:02:00
";
        assert!(parse_cue(late_pregap).is_err());

        // Cross-track INDEX 00 <= previous track INDEX 01 (must be rejected by ImageMedia::open).
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("cd-rip-cue-chron-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("album.bin");
        fs::write(&bin, vec![0u8; 30 * FRAME_BYTES as usize]).unwrap();

        let overlap_cue = dir.join("overlap.cue");
        fs::write(
            &overlap_cue,
            "\
FILE \"album.bin\" BINARY
  TRACK 01 AUDIO
    INDEX 01 00:00:10
  TRACK 02 AUDIO
    INDEX 00 00:00:05
    INDEX 01 00:00:20
",
        )
        .unwrap();
        let err = ImageMedia::open(&overlap_cue)
            .err()
            .expect("track 2 INDEX 00 before track 1 INDEX 01 must fail");
        assert!(err.contains("chronology"), "clear chronology error: {err}");

        let zero_len_cue = dir.join("zero_len.cue");
        fs::write(
            &zero_len_cue,
            "\
FILE \"album.bin\" BINARY
  TRACK 01 AUDIO
    INDEX 01 00:00:10
  TRACK 02 AUDIO
    INDEX 00 00:00:10
    INDEX 01 00:00:20
",
        )
        .unwrap();
        assert!(
            ImageMedia::open(&zero_len_cue).is_err(),
            "track 2 INDEX 00 equal to track 1 INDEX 01 must fail"
        );

        let subindex_overlap_cue = dir.join("subindex_overlap.cue");
        fs::write(
            &subindex_overlap_cue,
            "\
FILE \"album.bin\" BINARY
  TRACK 01 AUDIO
    INDEX 01 00:00:00
    INDEX 02 00:00:15
  TRACK 02 AUDIO
    INDEX 00 00:00:12
    INDEX 01 00:00:20
",
        )
        .unwrap();
        assert!(
            ImageMedia::open(&subindex_overlap_cue).is_err(),
            "track 2 INDEX 00 before track 1 INDEX 02 must fail"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_frame_number_becomes_a_red_book_address() {
        assert_eq!(
            frame_to_msf(0),
            Msf {
                minute: 0,
                second: 0,
                frame: 0
            }
        );
        assert_eq!(
            frame_to_msf(150),
            Msf {
                minute: 0,
                second: 2,
                frame: 0
            }
        );
        assert_eq!(
            frame_to_msf(4500),
            Msf {
                minute: 1,
                second: 0,
                frame: 0
            }
        );
    }
}
