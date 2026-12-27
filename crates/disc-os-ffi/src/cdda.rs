//! CD-DA (Red Book audio CD) drive access: the table of contents, the raw
//! audio frames and the CD-TEXT pack area.
//!
//! On Linux this module uses `CDROMREADTOCHDR`, `CDROMREADTOCENTRY` (with an
//! explicit `CDROM_MSF` address format), and `CDROMREADAUDIO` ioctls, plus the
//! SCSI MMC `READ TOC/PMA/ATIP` (`0x43`, format `0x05`) command over `SG_IO`
//! for CD-TEXT.
//!
//! On Windows this module opens the optical volume (`\\.\D:` or `\\.\CdRomN`)
//! via `CreateFileW` and uses `IOCTL_CDROM_READ_TOC` for the table of contents,
//! `IOCTL_CDROM_RAW_READ` (with SCSI `READ CD` `0xBE` pass-through fallback)
//! for 2352-byte audio frames, and `IOCTL_CDROM_READ_TOC_EX` format `0x05`
//! (with SCSI `READ TOC/PMA/ATIP` `0x43` format `0x05` pass-through fallback)
//! for CD-TEXT.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// The device file of a drive, on Linux.
#[cfg(target_os = "linux")]
use std::fs::File;

/// One CD-DA audio frame: 588 stereo 16-bit samples.
pub const CDDA_FRAME_BYTES: usize = 2352;

/// Default number of CD-DA frames transferred per single OS drive I/O call.
///
/// 26 frames (61,152 bytes) fits inside the 64 KiB transfer ceiling common on
/// Windows USB/ATAPI/SATA optical controllers while callers can configure any
/// positive transfer size at runtime.
pub const DEFAULT_TRANSFER_FRAMES: u32 = 26;

/// Upper bound imposed by 32-bit byte-length fields in Win32 `DeviceIoControl`
/// and SCSI pass-through descriptors (`u32::MAX / 2352` = 1,826,091 frames).
pub const WIN32_MAX_TRANSFER_FRAMES: u32 = u32::MAX / CDDA_FRAME_BYTES as u32;

/// Upper bound imposed by Linux `cdrom_read_audio.nframes: i32` and host
/// addressable transfer length.
pub const LINUX_MAX_TRANSFER_FRAMES: u32 =
    if (usize::MAX / CDDA_FRAME_BYTES) > (i32::MAX as usize) {
        i32::MAX as u32
    } else {
        (usize::MAX / CDDA_FRAME_BYTES) as u32
    };

fn alloc_zeroed_bytes(len: usize, what: &str) -> io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|err| {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!("cannot allocate {what} ({len} bytes): {err}"),
        )
    })?;
    buf.resize(len, 0);
    Ok(buf)
}

/// Measured transfer sizing statistics for optical drive CD-DA reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TransferStats {
    /// Transfer chunk size (in CD-DA frames) requested by the caller.
    pub requested_transfer_frames: u32,
    /// Effective transfer chunk size (in CD-DA frames) after honoring any real
    /// adapter or driver transfer limit.
    pub effective_transfer_frames: u32,
    /// Adapter-reported maximum CD-DA frames per transfer (for example from
    /// Windows `IOCTL_STORAGE_QUERY_PROPERTY`), when reported by the OS.
    pub adapter_limit_frames: Option<u32>,
    /// Total OS drive transfer calls completed.
    pub transfers_issued: u64,
    /// Number of times the transfer size was reduced to satisfy a real OS
    /// adapter or driver transfer constraint.
    pub constraint_reductions: u64,
}

/// Classification of a single OS CD-DA drive transfer failure.
#[derive(Debug)]
pub enum TransferFailure {
    /// The OS driver or storage controller rejected the transfer size as too
    /// large, so retrying with a smaller transfer chunk is warranted.
    TransferTooLarge(io::Error),
    /// Any other I/O, media, permission, or device error that must be surfaced
    /// directly without masking it via chunk reduction.
    Other(io::Error),
}

/// Compute the CD-DA frame transfer limit implied by a Windows storage
/// adapter's `MaximumTransferLength` and `MaximumPhysicalPages` values.
///
/// Returns `None` when neither value reports a positive hardware limit.
pub fn adapter_max_transfer_frames(
    max_transfer_length: u32,
    max_physical_pages: u32,
    page_size: u32,
) -> Option<u32> {
    let len_bytes = (max_transfer_length > 0).then_some(max_transfer_length as usize);
    let page_bytes = if max_physical_pages > 0 && page_size > 0 {
        let usable_pages = max_physical_pages.saturating_sub(1).max(1) as usize;
        Some(usable_pages.saturating_mul(page_size as usize))
    } else {
        None
    };
    let max_bytes = match (len_bytes, page_bytes) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => return None,
    };
    let frames = max_bytes / CDDA_FRAME_BYTES;
    if frames == 0 {
        Some(1)
    } else {
        Some(u32::try_from(frames).unwrap_or(u32::MAX))
    }
}

/// Parse `MaximumTransferLength` and `MaximumPhysicalPages` from a raw Windows
/// `STORAGE_ADAPTER_DESCRIPTOR` returned by `IOCTL_STORAGE_QUERY_PROPERTY`.
pub fn parse_windows_storage_adapter_descriptor(buf: &[u8]) -> Option<(u32, u32)> {
    if buf.len() < 16 {
        return None;
    }
    let declared_size = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    if declared_size < 16 {
        return None;
    }
    let max_transfer_length = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
    let max_physical_pages = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
    Some((max_transfer_length, max_physical_pages))
}

/// Whether a Win32 error code from `IOCTL_CDROM_RAW_READ` or
/// `IOCTL_SCSI_PASS_THROUGH_DIRECT` indicates a driver or controller transfer
/// size or buffer constraint.
pub fn is_windows_transfer_size_error(raw_os_error: i32) -> bool {
    matches!(
        raw_os_error,
        8      // ERROR_NOT_ENOUGH_MEMORY
        | 87   // ERROR_INVALID_PARAMETER
        | 122  // ERROR_INSUFFICIENT_BUFFER
        | 1450 // ERROR_NO_SYSTEM_RESOURCES
        | 1784 // ERROR_INVALID_USER_BUFFER
    )
}

/// Whether a SCSI CHECK CONDITION sense response indicates the drive rejected
/// the requested transfer length (`Illegal Request` `0x05`, ASC `0x24`
/// Invalid Field in CDB).
pub fn is_scsi_transfer_size_sense(scsi_status: u8, sense: &[u8]) -> bool {
    scsi_status == 0x02
        && sense.len() >= 14
        && (sense[2] & 0x0f) == 0x05
        && sense[12] == 0x24
}

/// Execute a multi-frame CD-DA read using `requested_transfer_frames` per
/// transfer while handling real adapter/driver transfer constraints truthfully.
///
/// - Never silently caps `requested_transfer_frames` to a hardcoded constant.
/// - When `adapter_limit_frames` reports a real hardware ceiling smaller than
///   `requested_transfer_frames`, honors that ceiling and records the reduction
///   in [`TransferStats`].
/// - When `learned_limit_frames` holds a driver limit already discovered on a
///   previous transfer for this drive, reuses it without repeating failed
///   oversized transfers.
/// - When `transfer_fn` returns [`TransferFailure::TransferTooLarge`] for a
///   transfer larger than 1 frame, halves the transfer size and retries the
///   same frame cursor, recording each reduction in [`TransferStats`].
/// - Non-size errors ([`TransferFailure::Other`]) and 1-frame failures are
///   returned immediately without masking the underlying OS error.
pub fn execute_chunked_transfer<F>(
    start_frame: u32,
    total_frames: u32,
    requested_transfer_frames: u32,
    adapter_limit_frames: Option<u32>,
    learned_limit_frames: Option<u32>,
    buf: &mut [u8],
    mut transfer_fn: F,
) -> io::Result<(usize, TransferStats)>
where
    F: FnMut(u32, u32, &mut [u8]) -> Result<usize, TransferFailure>,
{
    if requested_transfer_frames == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "CD-DA transfer_frames must be at least 1",
        ));
    }
    let wanted = (total_frames as usize)
        .checked_mul(CDDA_FRAME_BYTES)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("CD-DA transfer length for {total_frames} frames overflows host memory"),
            )
        })?;
    if buf.len() < wanted {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "the frame buffer holds {} bytes but {total_frames} CD-DA frames need {wanted}",
                buf.len()
            ),
        ));
    }

    let mut active_limit = requested_transfer_frames;
    let mut constraint_reductions = 0u64;
    if let Some(hw) = adapter_limit_frames.filter(|&l| l >= 1 && l < active_limit) {
        active_limit = hw;
        if learned_limit_frames.is_none() {
            constraint_reductions += 1;
        }
    }
    if let Some(learned) = learned_limit_frames.filter(|&l| l >= 1 && l < active_limit) {
        active_limit = learned;
    }

    if total_frames == 0 {
        return Ok((
            0,
            TransferStats {
                requested_transfer_frames,
                effective_transfer_frames: active_limit,
                adapter_limit_frames,
                transfers_issued: 0,
                constraint_reductions,
            },
        ));
    }

    let mut remaining = total_frames;
    let mut frame_cursor = start_frame;
    let mut byte_offset = 0usize;
    let mut transfers_issued = 0u64;

    while remaining > 0 {
        let chunk = remaining.min(active_limit);
        let chunk_bytes = (chunk as usize)
            .checked_mul(CDDA_FRAME_BYTES)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("CD-DA chunk size for {chunk} frames overflows host memory"),
                )
            })?;
        let end_offset = byte_offset.checked_add(chunk_bytes).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "CD-DA transfer buffer offset overflows host memory",
            )
        })?;
        let dest = &mut buf[byte_offset..end_offset];
        match transfer_fn(frame_cursor, chunk, dest) {
            Ok(got) => {
                if got != chunk_bytes {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "CD-DA drive transfer returned {got} bytes, expected {chunk_bytes}"
                        ),
                    ));
                }
                frame_cursor = frame_cursor.saturating_add(chunk);
                byte_offset += chunk_bytes;
                remaining -= chunk;
                transfers_issued += 1;
            }
            Err(TransferFailure::TransferTooLarge(err)) => {
                if chunk <= 1 {
                    return Err(err);
                }
                active_limit = (chunk / 2).max(1);
                constraint_reductions += 1;
            }
            Err(TransferFailure::Other(err)) => return Err(err),
        }
    }

    Ok((
        wanted,
        TransferStats {
            requested_transfer_frames,
            effective_transfer_frames: active_limit,
            adapter_limit_frames,
            transfers_issued,
            constraint_reductions,
        },
    ))
}

/// The two-second lead-in that Red Book places before track one.
pub const LEAD_IN_FRAMES: u32 = 150;

/// The control nibble's data-track bit. An audio CD's tracks are the ones
/// without it.
pub const CONTROL_DATA_TRACK: u8 = 0x04;

/// SCSI MMC `READ TOC/PMA/ATIP` opcode.
pub const MMC_READ_TOC_PMA_ATIP: u8 = 0x43;

/// SCSI MMC `READ TOC/PMA/ATIP` format code for CD-TEXT.
pub const MMC_TOC_FORMAT_CD_TEXT: u8 = 0x05;

/// SCSI MMC `READ CD` opcode (12-byte CDB) for raw CD-DA audio sectors.
pub const MMC_READ_CD: u8 = 0xbe;

/// A Red Book address. The minute, second and frame are binary counts, not
/// BCD, matching the OS CD-ROM interfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Msf {
    pub minute: u8,
    pub second: u8,
    pub frame: u8,
}

impl Msf {
    /// The address as a frame count from the start of the disc, with the
    /// two-second lead-in excluded the way Red Book does.
    pub fn lba(&self) -> u32 {
        self.frame_number().saturating_sub(LEAD_IN_FRAMES)
    }

    /// The signed Red Book LBA (`frame_number - 150`), which may be negative
    /// inside the Track 1 pregap.
    pub fn signed_lba(&self) -> i32 {
        self.frame_number() as i32 - LEAD_IN_FRAMES as i32
    }

    /// The frame count from the start of the disc, lead-in included. This is
    /// the address a raw frame read starts at.
    pub fn frame_number(&self) -> u32 {
        (self.minute as u32) * 60 * 75 + (self.second as u32) * 75 + self.frame as u32
    }
}

/// One track's place in the table of contents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackAddress {
    pub track: u8,
    pub address: Msf,
    pub control: u8,
}

impl TrackAddress {
    /// Whether the track holds audio rather than data.
    pub fn is_audio(&self) -> bool {
        self.control & CONTROL_DATA_TRACK == 0
    }
}

/// The first and last track numbers the disc carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TocHeader {
    pub first_track: u8,
    pub last_track: u8,
}

/// Build the 10-byte SCSI MMC `READ TOC/PMA/ATIP` (`0x43`) CDB for CD-TEXT
/// (format `0x05`) with the exact 16-bit big-endian allocation length.
pub fn build_read_cd_text_cdb(allocation_length: u16) -> [u8; 10] {
    let [alloc_hi, alloc_lo] = allocation_length.to_be_bytes();
    [
        MMC_READ_TOC_PMA_ATIP,
        0x00,
        MMC_TOC_FORMAT_CD_TEXT,
        0x00,
        0x00,
        0x00,
        0x00,
        alloc_hi,
        alloc_lo,
        0x00,
    ]
}

/// Decode the total CD-TEXT response byte length (including the 2-byte length
/// prefix) from a 4-byte MMC `READ TOC/PMA/ATIP` format `0x05` header.
///
/// Returns `None` when the header is shorter than 4 bytes or declares no
/// payload bytes beyond the 2-byte header remainder.
pub fn cd_text_total_length(header: &[u8]) -> Option<usize> {
    if header.len() < 4 {
        return None;
    }
    let data_length = u16::from_be_bytes([header[0], header[1]]) as usize;
    if data_length <= 2 {
        return None;
    }
    Some(data_length.saturating_add(2).min(u16::MAX as usize))
}

/// Build a 12-byte SCSI MMC `READ CD` (`0xBE`) CDB for `frames` raw 2352-byte
/// CD-DA user-data audio sectors starting at signed `lba`.
pub fn build_read_cd_cdda_cdb(lba: i32, frames: u32) -> io::Result<[u8; 12]> {
    if frames == 0 || frames > 0x00ff_ffff {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("CD-DA READ CD frame count {frames} is out of 24-bit CDB range"),
        ));
    }
    let [l0, l1, l2, l3] = lba.to_be_bytes();
    let [_, f1, f2, f3] = frames.to_be_bytes();
    Ok([
        MMC_READ_CD,
        0x04, // Expected Sector Type = 001b (CD-DA)
        l0,
        l1,
        l2,
        l3,
        f1,
        f2,
        f3,
        0x10, // User Data only (2352 bytes per CD-DA sector)
        0x00,
        0x00,
    ])
}

/// Normalize a Windows optical drive path (`D:`, `D:\`, `D:/`, `\\.\D:`,
/// `\\.\CdRom0`) into the Win32 device namespace path accepted by `CreateFileW`.
pub fn normalize_windows_device_path(device: &Path) -> Option<String> {
    let raw = device.to_string_lossy();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with(r"\\.\") || trimmed.starts_with(r"\\?\") {
        let stripped = trimmed.trim_end_matches(['\\', '/']);
        if stripped.len() > 4 {
            return Some(stripped.to_owned());
        }
        return None;
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let rest = &trimmed[2..];
        if rest.is_empty() || rest == "\\" || rest == "/" {
            let letter = bytes[0].to_ascii_uppercase() as char;
            return Some(format!(r"\\.\{letter}:"));
        }
    }
    None
}

/// Parse a Windows `CDROM_TOC` buffer returned by `IOCTL_CDROM_READ_TOC`.
pub fn parse_windows_cdrom_toc(buf: &[u8]) -> io::Result<(TocHeader, Vec<TrackAddress>)> {
    if buf.len() < 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "CDROM_TOC response is shorter than its 4-byte header",
        ));
    }
    let declared_len = u16::from_be_bytes([buf[0], buf[1]]) as usize;
    let total_len = declared_len.saturating_add(2).min(buf.len());
    if total_len < 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "CDROM_TOC header declares fewer than 2 body bytes",
        ));
    }
    let header = TocHeader {
        first_track: buf[2],
        last_track: buf[3],
    };
    let mut entries = Vec::new();
    let mut offset = 4usize;
    while offset + 8 <= total_len {
        let control = buf[offset + 1] & 0x0f;
        let track = buf[offset + 2];
        let address = Msf {
            minute: buf[offset + 5],
            second: buf[offset + 6],
            frame: buf[offset + 7],
        };
        entries.push(TrackAddress {
            track,
            address,
            control,
        });
        offset += 8;
    }
    Ok((header, entries))
}

/// Report whether `path` names a physical optical drive on this platform.
///
/// On Windows, a mounted optical drive root such as `D:\` reports `is_dir() == true`
/// through `std::fs::metadata`, and raw device paths such as `\\.\D:` are not
/// regular filesystem paths. Checking this helper first lets callers route optical
/// drives straight to `CddaDrive::open` instead of mistaking `D:\` for an image
/// directory.
pub fn is_optical_drive_path(path: &Path) -> bool {
    #[cfg(windows)]
    {
        let raw = path.to_string_lossy();
        let trimmed = raw.trim();
        if trimmed.starts_with(r"\\.\") || trimmed.starts_with(r"\\?\") {
            return trimmed.len() > 4;
        }
        let bytes = trimmed.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            let rest = &trimmed[2..];
            if rest.is_empty() || rest == "\\" || rest == "/" {
                #[link(name = "kernel32")]
                extern "system" {
                    fn GetDriveTypeW(root: *const u16) -> u32;
                }
                let letter = bytes[0].to_ascii_uppercase() as u16;
                let root = [letter, b':' as u16, b'\\' as u16, 0];
                // SAFETY: `root` is a NUL-terminated UTF-16 drive root such as "D:\".
                return unsafe { GetDriveTypeW(root.as_ptr()) } == 5;
            }
        }
        false
    }
    #[cfg(target_os = "linux")]
    {
        std::fs::metadata(path).is_ok_and(|meta| !meta.is_file() && !meta.is_dir())
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = path;
        false
    }
}

/// An optical drive holding a CD-DA.
pub struct CddaDrive {
    /// The open device, on Linux.
    #[cfg(target_os = "linux")]
    file: File,
    /// The open Win32 volume handle, on Windows.
    #[cfg(windows)]
    handle: isize,
    /// Whether the Win32 handle was opened with write access for SCSI pass-through.
    #[cfg(windows)]
    has_write_access: bool,
    device: PathBuf,
    /// Requested maximum frames per single OS drive transfer.
    transfer_frames: AtomicU32,
    /// Effective maximum frames per transfer after honoring real OS constraints.
    effective_transfer_frames: AtomicU32,
    /// Real adapter-reported maximum transfer frames, when reported by the OS.
    adapter_limit_frames: Option<u32>,
    /// Driver-enforced limit learned at runtime from a transfer-size rejection (`0` = none).
    learned_driver_limit: AtomicU32,
    /// Total completed OS transfers on this drive handle.
    transfers_issued: AtomicU64,
    /// Number of times transfer size was reduced for a real adapter/driver limit.
    constraint_reductions: AtomicU64,
}

#[cfg(windows)]
// SAFETY: The Win32 optical volume handle is owned exclusively by `CddaDrive`
// and accessed only through `&self` / `&mut self`.
unsafe impl Send for CddaDrive {}

#[cfg(windows)]
impl Drop for CddaDrive {
    fn drop(&mut self) {
        if self.handle != -1 {
            // SAFETY: `self.handle` is a live Win32 handle owned exclusively by `self`.
            unsafe {
                crate::win_kernel::CloseHandle(self.handle as *mut std::ffi::c_void);
            }
        }
    }
}

impl CddaDrive {
    /// The device path this drive was opened from.
    pub fn device(&self) -> &Path {
        &self.device
    }

    /// Configure the maximum number of CD-DA frames transferred per single OS
    /// drive I/O call.
    pub fn set_transfer_frames(&self, transfer_frames: u32) -> io::Result<()> {
        if transfer_frames == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "CD-DA transfer_frames must be at least 1",
            ));
        }
        let previous = self.transfer_frames.swap(transfer_frames, Ordering::Relaxed);
        if previous != transfer_frames {
            self.learned_driver_limit.store(0, Ordering::Relaxed);
            let initial_effective = self
                .adapter_limit_frames
                .filter(|&l| l >= 1 && l < transfer_frames)
                .unwrap_or(transfer_frames);
            self.effective_transfer_frames
                .store(initial_effective, Ordering::Relaxed);
        }
        Ok(())
    }

    /// The currently configured transfer size (in CD-DA frames).
    pub fn transfer_frames(&self) -> u32 {
        self.transfer_frames.load(Ordering::Relaxed).max(1)
    }

    /// Real maximum CD-DA frames per transfer reported by the OS storage
    /// adapter, when available.
    pub fn adapter_max_transfer_frames(&self) -> Option<u32> {
        self.adapter_limit_frames
    }

    /// Measured transfer sizing statistics accumulated on this drive handle.
    pub fn transfer_stats(&self) -> TransferStats {
        TransferStats {
            requested_transfer_frames: self.transfer_frames(),
            effective_transfer_frames: self
                .effective_transfer_frames
                .load(Ordering::Relaxed)
                .max(1),
            adapter_limit_frames: self.adapter_limit_frames,
            transfers_issued: self.transfers_issued.load(Ordering::Relaxed),
            constraint_reductions: self.constraint_reductions.load(Ordering::Relaxed),
        }
    }

    #[cfg(any(target_os = "linux", windows))]
    fn learned_limit(&self) -> Option<u32> {
        let v = self.learned_driver_limit.load(Ordering::Relaxed);
        (v > 0).then_some(v)
    }

    #[cfg(any(target_os = "linux", windows))]
    fn record_transfer_stats(&self, stats: TransferStats) {
        self.effective_transfer_frames
            .store(stats.effective_transfer_frames, Ordering::Relaxed);
        if stats.effective_transfer_frames < stats.requested_transfer_frames {
            let prev = self.learned_driver_limit.load(Ordering::Relaxed);
            if prev == 0 || stats.effective_transfer_frames < prev {
                self.learned_driver_limit
                    .store(stats.effective_transfer_frames, Ordering::Relaxed);
            }
        }
        self.transfers_issued
            .fetch_add(stats.transfers_issued, Ordering::Relaxed);
        self.constraint_reductions
            .fetch_add(stats.constraint_reductions, Ordering::Relaxed);
    }
}

/// The optical drives the platform reports.
///
/// On Linux the kernel names every read-only optical device under
/// `/sys/class/block` with the device type 5, and the matching node in
/// `/dev` is the drive. On Windows the drive letters the platform reports
/// are the drives.
pub fn optical_drives() -> Vec<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        let mut drives: Vec<PathBuf> = Vec::new();
        let Ok(entries) = std::fs::read_dir("/sys/class/block") else {
            return drives;
        };
        for entry in entries.flatten() {
            let is_rom = std::fs::read_to_string(entry.path().join("device/type"))
                .is_ok_and(|kind| kind.trim() == "5");
            if !is_rom {
                continue;
            }
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let device = PathBuf::from("/dev").join(&name);
            if device.exists() && !drives.contains(&device) {
                drives.push(device);
            }
        }
        let cdrom = PathBuf::from("/dev/cdrom");
        if cdrom.exists() && !drives.contains(&cdrom) {
            drives.push(cdrom);
        }
        drives.sort();
        drives
    }
    #[cfg(windows)]
    {
        crate::drives::enumerate_optical_drives()
            .into_iter()
            .map(|drive| drive.root)
            .collect()
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        Vec::new()
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use super::{
        alloc_zeroed_bytes, build_read_cd_text_cdb, cd_text_total_length, execute_chunked_transfer,
        CddaDrive, Msf, TocHeader, TrackAddress, TransferFailure, CDDA_FRAME_BYTES,
        DEFAULT_TRANSFER_FRAMES, LINUX_MAX_TRANSFER_FRAMES,
    };
    use std::io;
    use std::os::fd::AsRawFd;
    use std::path::Path;
    use std::sync::atomic::{AtomicU32, AtomicU64};

    const CDROMREADTOCHDR: usize = 0x5305;
    const CDROMREADTOCENTRY: usize = 0x5306;
    const CDROMREADAUDIO: usize = 0x530e;
    const CDROM_LBA: u8 = 0x01;
    const CDROM_MSF: u8 = 0x02;

    const SG_IO: usize = 0x2285;
    const SG_DXFER_FROM_DEV: i32 = -3;
    const SG_INTERFACE_ID: i32 = b'S' as i32;
    const SG_SENSE_LEN: usize = 32;

    /// `O_NONBLOCK` without pulling in a C dependency.
    const O_NONBLOCK: i32 = 0o4000;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CdromMsf0 {
        minute: u8,
        second: u8,
        frame: u8,
    }

    #[repr(C)]
    union CdromAddr {
        msf: CdromMsf0,
        lba: i32,
    }

    #[repr(C)]
    struct CdromTocEntry {
        cdte_track: u8,
        cdte_adr_ctrl: u8,
        cdte_format: u8,
        cdte_addr: CdromAddr,
        cdte_datamode: u8,
    }

    #[repr(C)]
    struct CdromReadAudio {
        addr: CdromAddr,
        addr_format: u8,
        nframes: i32,
        buf: *mut u8,
    }

    /// The `sg_io_hdr` the `SG_IO` ioctl fills in. The layout is the one the
    /// kernel's SCSI generic layer uses.
    #[repr(C)]
    struct SgIoHdr {
        interface_id: i32,
        dxfer_direction: i32,
        cmd_len: u8,
        mx_sb_len: u8,
        iovec_count: u16,
        dxfer_len: u32,
        dxferp: *mut u8,
        cmdp: *mut u8,
        sbp: *mut u8,
        timeout: u32,
        flags: u32,
        pack_id: i32,
        usr_ptr: *mut std::ffi::c_void,
        status: u8,
        masked_status: u8,
        msg_status: u8,
        sb_len_wr: u8,
        host_status: u16,
        driver_status: u16,
        resid: i32,
        duration: u32,
        info: u32,
    }

    extern "C" {
        fn ioctl(fd: std::ffi::c_int, request: std::ffi::c_ulong, ...) -> std::ffi::c_int;
    }

    /// Turn a frame count back into a Red Book address.
    fn frames_to_msf(frames: u32) -> Msf {
        let total = frames + super::LEAD_IN_FRAMES;
        Msf {
            minute: (total / (60 * 75)) as u8,
            second: ((total / 75) % 60) as u8,
            frame: (total % 75) as u8,
        }
    }

    /// Extract the 4-bit Q-channel control nibble from Linux `cdrom_tocentry`.
    fn linux_toc_control(adr_ctrl: u8) -> u8 {
        #[cfg(target_endian = "little")]
        {
            adr_ctrl & 0x0f
        }
        #[cfg(target_endian = "big")]
        {
            (adr_ctrl >> 4) & 0x0f
        }
    }

    impl CddaDrive {
        /// Open an optical drive for reading. The device is opened read-only
        /// and without blocking on a tray that is open or empty.
        pub fn open(device: &Path) -> io::Result<Self> {
            use std::os::unix::fs::OpenOptionsExt;
            let file = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(O_NONBLOCK)
                .open(device)?;
            Ok(Self {
                file,
                device: device.to_path_buf(),
                transfer_frames: AtomicU32::new(DEFAULT_TRANSFER_FRAMES),
                effective_transfer_frames: AtomicU32::new(DEFAULT_TRANSFER_FRAMES),
                adapter_limit_frames: None,
                learned_driver_limit: AtomicU32::new(0),
                transfers_issued: AtomicU64::new(0),
                constraint_reductions: AtomicU64::new(0),
            })
        }

        /// The first and last track numbers the disc carries.
        pub fn toc_header(&self) -> io::Result<TocHeader> {
            let mut header = [0u8; 2];
            // SAFETY: `header` is a live two-byte `cdrom_tochdr`, which is
            // exactly what CDROMREADTOCHDR fills in.
            let rc = unsafe {
                ioctl(
                    self.file.as_raw_fd(),
                    CDROMREADTOCHDR as std::ffi::c_ulong,
                    header.as_mut_ptr(),
                )
            };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(TocHeader {
                first_track: header[0],
                last_track: header[1],
            })
        }

        /// One track's Red Book address and control nibble.
        pub fn track_address(&self, track: u8) -> io::Result<TrackAddress> {
            let mut entry = CdromTocEntry {
                cdte_track: track,
                cdte_adr_ctrl: 0,
                cdte_format: CDROM_MSF,
                cdte_addr: CdromAddr {
                    msf: CdromMsf0 {
                        minute: 0,
                        second: 0,
                        frame: 0,
                    },
                },
                cdte_datamode: 0,
            };
            // SAFETY: `entry` is a live `cdrom_tocentry` initialized with valid
            // `CDROM_MSF` format; CDROMREADTOCENTRY populates `cdte_addr` per `cdte_format`.
            let rc = unsafe {
                ioctl(
                    self.file.as_raw_fd(),
                    CDROMREADTOCENTRY as std::ffi::c_ulong,
                    &mut entry as *mut CdromTocEntry,
                )
            };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            let control = linux_toc_control(entry.cdte_adr_ctrl);
            let address = if entry.cdte_format == CDROM_LBA {
                // SAFETY: `cdte_format` declared the LBA arm of the union.
                let lba = unsafe { entry.cdte_addr.lba };
                frames_to_msf(lba.max(0) as u32)
            } else {
                // SAFETY: `cdte_format` declared the MSF arm of the union.
                let msf = unsafe { entry.cdte_addr.msf };
                Msf {
                    minute: msf.minute,
                    second: msf.second,
                    frame: msf.frame,
                }
            };
            Ok(TrackAddress {
                track: entry.cdte_track,
                address,
                control,
            })
        }

        /// Read raw 2352-byte audio frames starting at `address` using this
        /// drive's configured `transfer_frames` chunk size.
        pub fn read_audio(
            &self,
            address: Msf,
            frames: u32,
            buf: &mut [u8],
        ) -> io::Result<usize> {
            self.read_audio_with_transfer_frames(address, frames, self.transfer_frames(), buf)
        }

        /// Read raw 2352-byte audio frames starting at `address`, requesting
        /// `transfer_frames` per `CDROMREADAUDIO` ioctl and stepping down only
        /// if the kernel/driver rejects an oversized transfer.
        pub fn read_audio_with_transfer_frames(
            &self,
            address: Msf,
            frames: u32,
            transfer_frames: u32,
            buf: &mut [u8],
        ) -> io::Result<usize> {
            let hw_limit = match self.adapter_limit_frames {
                Some(hw) => Some(hw.min(LINUX_MAX_TRANSFER_FRAMES)),
                None if transfer_frames > LINUX_MAX_TRANSFER_FRAMES => {
                    Some(LINUX_MAX_TRANSFER_FRAMES)
                }
                None => None,
            };
            let learned = if transfer_frames == self.transfer_frames() {
                self.learned_limit()
            } else {
                None
            };
            let (bytes, stats) = execute_chunked_transfer(
                address.frame_number(),
                frames,
                transfer_frames,
                hw_limit,
                learned,
                buf,
                |frame_cursor, chunk, dest| {
                    let mut request = CdromReadAudio {
                        addr: CdromAddr {
                            msf: CdromMsf0 {
                                minute: (frame_cursor / (60 * 75)) as u8,
                                second: ((frame_cursor / 75) % 60) as u8,
                                frame: (frame_cursor % 75) as u8,
                            },
                        },
                        addr_format: CDROM_MSF,
                        nframes: chunk as i32,
                        buf: dest.as_mut_ptr(),
                    };
                    // SAFETY: `request` is a live `cdrom_read_audio` whose buffer
                    // pointer names `chunk * 2352` writable bytes inside `dest`.
                    let rc = unsafe {
                        ioctl(
                            self.file.as_raw_fd(),
                            CDROMREADAUDIO as std::ffi::c_ulong,
                            &mut request as *mut CdromReadAudio,
                        )
                    };
                    if rc < 0 {
                        let err = io::Error::last_os_error();
                        if matches!(err.raw_os_error(), Some(12 | 22)) {
                            return Err(TransferFailure::TransferTooLarge(err));
                        }
                        return Err(TransferFailure::Other(err));
                    }
                    Ok(chunk as usize * CDDA_FRAME_BYTES)
                },
            )?;
            self.record_transfer_stats(stats);
            Ok(bytes)
        }

        fn sg_io_read(&self, cdb: &mut [u8], buffer: &mut [u8]) -> io::Result<usize> {
            let mut sense = [0u8; SG_SENSE_LEN];
            let mut header = SgIoHdr {
                interface_id: SG_INTERFACE_ID,
                dxfer_direction: SG_DXFER_FROM_DEV,
                cmd_len: cdb.len() as u8,
                mx_sb_len: SG_SENSE_LEN as u8,
                iovec_count: 0,
                dxfer_len: buffer.len() as u32,
                dxferp: buffer.as_mut_ptr(),
                cmdp: cdb.as_mut_ptr(),
                sbp: sense.as_mut_ptr(),
                timeout: 10_000,
                flags: 0,
                pack_id: 0,
                usr_ptr: std::ptr::null_mut(),
                status: 0,
                masked_status: 0,
                msg_status: 0,
                sb_len_wr: 0,
                host_status: 0,
                driver_status: 0,
                resid: 0,
                duration: 0,
                info: 0,
            };
            // SAFETY: `header` is a live `sg_io_hdr` whose command, data and
            // sense pointers name live writable buffers of the declared lengths.
            let rc = unsafe {
                ioctl(
                    self.file.as_raw_fd(),
                    SG_IO as std::ffi::c_ulong,
                    &mut header as *mut SgIoHdr,
                )
            };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            if header.status != 0 || header.host_status != 0 || header.driver_status != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "the drive refused READ TOC/PMA/ATIP CD-TEXT (status {}, host {}, driver {}, sense {:02x}/{:02x}/{:02x})",
                        header.status,
                        header.host_status,
                        header.driver_status,
                        sense[2] & 0x0f,
                        sense[12],
                        sense[13]
                    ),
                ));
            }
            Ok(buffer.len().saturating_sub(header.resid.max(0) as usize))
        }

        /// The drive's CD-TEXT pack area, read via MMC `READ TOC/PMA/ATIP`
        /// (`0x43`, format `0x05`) with a two-pass allocation length query.
        pub fn read_cd_text(&self) -> io::Result<Vec<u8>> {
            let mut probe = [0u8; 4];
            let mut probe_cdb = build_read_cd_text_cdb(probe.len() as u16);
            let probe_received = self.sg_io_read(&mut probe_cdb, &mut probe)?;
            let Some(total_len) = cd_text_total_length(&probe[..probe_received]) else {
                return Ok(Vec::new());
            };
            let mut buffer = alloc_zeroed_bytes(total_len, "CD-TEXT response buffer")?;
            let mut cdb = build_read_cd_text_cdb(total_len as u16);
            let received = self.sg_io_read(&mut cdb, &mut buffer)?;
            buffer.truncate(received.min(total_len));
            Ok(buffer)
        }
    }
}

#[cfg(windows)]
mod imp {
    use super::{
        adapter_max_transfer_frames, alloc_zeroed_bytes, build_read_cd_cdda_cdb,
        build_read_cd_text_cdb, cd_text_total_length, execute_chunked_transfer,
        is_scsi_transfer_size_sense, is_windows_transfer_size_error,
        normalize_windows_device_path, parse_windows_cdrom_toc,
        parse_windows_storage_adapter_descriptor, CddaDrive, Msf, TocHeader, TrackAddress,
        TransferFailure, DEFAULT_TRANSFER_FRAMES, LEAD_IN_FRAMES, MMC_TOC_FORMAT_CD_TEXT,
        WIN32_MAX_TRANSFER_FRAMES,
    };
    use std::ffi::OsStr;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::sync::atomic::{AtomicU32, AtomicU64};

    type Handle = isize;
    const INVALID_HANDLE_VALUE: Handle = -1;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const OPEN_EXISTING: u32 = 3;
    const ERROR_ACCESS_DENIED: i32 = 5;

    const IOCTL_CDROM_READ_TOC: u32 = 0x0002_4000;
    const IOCTL_CDROM_RAW_READ: u32 = 0x0002_403E;
    const IOCTL_CDROM_READ_TOC_EX: u32 = 0x0002_4054;
    const IOCTL_SCSI_PASS_THROUGH_DIRECT: u32 = 0x0004_D014;
    const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;

    const STORAGE_ADAPTER_PROPERTY: u32 = 1;
    const PROPERTY_STANDARD_QUERY: u32 = 0;

    const SCSI_IOCTL_DATA_IN: u8 = 1;
    const TRACK_MODE_CDDA: u32 = 2;
    const COOKED_SECTOR_SIZE: i64 = 2048;

    #[repr(C)]
    struct StoragePropertyQuery {
        property_id: u32,
        query_type: u32,
        additional_parameters: [u8; 4],
    }

    #[repr(C)]
    struct SystemInfo {
        oem_id: u32,
        page_size: u32,
        min_app_address: *mut std::ffi::c_void,
        max_app_address: *mut std::ffi::c_void,
        active_processor_mask: usize,
        number_of_processors: u32,
        processor_type: u32,
        allocation_granularity: u32,
        processor_level: u16,
        processor_revision: u16,
    }

    #[repr(C)]
    struct RawReadInfo {
        disk_offset: i64,
        sector_count: u32,
        track_mode: u32,
    }

    #[repr(C)]
    struct CdromReadTocEx {
        format_and_msf: u8,
        session_track: u8,
        reserved2: u8,
        reserved3: u8,
    }

    #[repr(C)]
    struct ScsiPassThroughDirect {
        length: u16,
        scsi_status: u8,
        path_id: u8,
        target_id: u8,
        lun: u8,
        cdb_length: u8,
        sense_info_length: u8,
        data_in: u8,
        data_transfer_length: u32,
        time_out_value: u32,
        data_buffer: *mut std::ffi::c_void,
        sense_info_offset: u32,
        cdb: [u8; 16],
    }

    #[repr(C)]
    struct ScsiPassThroughDirectWithSense {
        spt: ScsiPassThroughDirect,
        sense: [u8; 32],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            sec: *mut std::ffi::c_void,
            disp: u32,
            flags: u32,
            tmpl: Handle,
        ) -> Handle;
        fn DeviceIoControl(
            h: Handle,
            code: u32,
            in_buf: *const u8,
            in_len: u32,
            out_buf: *mut u8,
            out_len: u32,
            returned: *mut u32,
            overlapped: *mut std::ffi::c_void,
        ) -> i32;
        fn GetSystemInfo(info: *mut SystemInfo);
    }

    fn wide(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    fn system_page_size() -> u32 {
        let mut info = SystemInfo {
            oem_id: 0,
            page_size: 0,
            min_app_address: std::ptr::null_mut(),
            max_app_address: std::ptr::null_mut(),
            active_processor_mask: 0,
            number_of_processors: 0,
            processor_type: 0,
            allocation_granularity: 0,
            processor_level: 0,
            processor_revision: 0,
        };
        // SAFETY: `info` is a live writable `SYSTEM_INFO` struct.
        unsafe {
            GetSystemInfo(&mut info);
        }
        if info.page_size > 0 {
            info.page_size
        } else {
            4096
        }
    }

    fn query_adapter_transfer_limit(handle: Handle) -> Option<u32> {
        let query = StoragePropertyQuery {
            property_id: STORAGE_ADAPTER_PROPERTY,
            query_type: PROPERTY_STANDARD_QUERY,
            additional_parameters: [0; 4],
        };
        let mut out = [0u8; 64];
        let mut returned = 0u32;
        // SAFETY: `handle` is an open optical device handle; `query` and `out`
        // remain live across the synchronous `DeviceIoControl` call.
        let ok = unsafe {
            DeviceIoControl(
                handle,
                IOCTL_STORAGE_QUERY_PROPERTY,
                &query as *const StoragePropertyQuery as *const u8,
                std::mem::size_of::<StoragePropertyQuery>() as u32,
                out.as_mut_ptr(),
                out.len() as u32,
                &mut returned,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 {
            return None;
        }
        let valid = (returned as usize).min(out.len());
        let (max_transfer_length, max_physical_pages) =
            parse_windows_storage_adapter_descriptor(&out[..valid])?;
        adapter_max_transfer_frames(max_transfer_length, max_physical_pages, system_page_size())
    }

    impl CddaDrive {
        /// Open a Windows optical drive (`D:\`, `D:`, `\\.\D:`, `\\.\CdRom0`).
        ///
        /// Requests `GENERIC_READ | GENERIC_WRITE` first so SCSI pass-through
        /// fallback commands work when permitted, and falls back to
        /// `GENERIC_READ` when the session lacks write privileges (standard
        /// `IOCTL_CDROM_READ_TOC`, `IOCTL_CDROM_READ_TOC_EX`, and
        /// `IOCTL_CDROM_RAW_READ` require read access only).
        pub fn open(device: &Path) -> io::Result<Self> {
            let volume = normalize_windows_device_path(device).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "{} is not a Windows optical drive path (expected e.g. D:\\ or \\\\.\\D:)",
                        device.display()
                    ),
                )
            })?;
            let w = wide(OsStr::new(&volume));
            // SAFETY: `w` is a NUL-terminated UTF-16 Win32 device path.
            let handle = unsafe {
                CreateFileW(
                    w.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    std::ptr::null_mut(),
                    OPEN_EXISTING,
                    0,
                    0,
                )
            };
            let (handle, has_write_access) = if handle != INVALID_HANDLE_VALUE {
                (handle, true)
            } else {
                let first_err = io::Error::last_os_error();
                if first_err.raw_os_error() != Some(ERROR_ACCESS_DENIED) {
                    return Err(first_err);
                }
                // SAFETY: `w` is a NUL-terminated UTF-16 Win32 device path.
                let ro_handle = unsafe {
                    CreateFileW(
                        w.as_ptr(),
                        GENERIC_READ,
                        FILE_SHARE_READ | FILE_SHARE_WRITE,
                        std::ptr::null_mut(),
                        OPEN_EXISTING,
                        0,
                        0,
                    )
                };
                if ro_handle == INVALID_HANDLE_VALUE {
                    return Err(io::Error::last_os_error());
                }
                (ro_handle, false)
            };
            let adapter_limit_frames = query_adapter_transfer_limit(handle);
            let initial_effective = adapter_limit_frames
                .filter(|&l| l >= 1 && l < DEFAULT_TRANSFER_FRAMES)
                .unwrap_or(DEFAULT_TRANSFER_FRAMES);
            Ok(Self {
                handle,
                has_write_access,
                device: device.to_path_buf(),
                transfer_frames: AtomicU32::new(DEFAULT_TRANSFER_FRAMES),
                effective_transfer_frames: AtomicU32::new(initial_effective),
                adapter_limit_frames,
                learned_driver_limit: AtomicU32::new(0),
                transfers_issued: AtomicU64::new(0),
                constraint_reductions: AtomicU64::new(0),
            })
        }

        fn read_toc_raw(&self) -> io::Result<(TocHeader, Vec<TrackAddress>)> {
            let mut toc = [0u8; 804];
            let mut returned = 0u32;
            // SAFETY: `self.handle` is a valid Win32 optical volume handle and
            // `toc` is a live 804-byte `CDROM_TOC` output buffer.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_CDROM_READ_TOC,
                    std::ptr::null(),
                    0,
                    toc.as_mut_ptr(),
                    toc.len() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            let valid = (returned as usize).min(toc.len());
            parse_windows_cdrom_toc(&toc[..valid])
        }

        fn sptd_read_classified(
            &self,
            cdb: &[u8],
            data: &mut [u8],
            timeout_secs: u32,
        ) -> Result<usize, TransferFailure> {
            if !self.has_write_access {
                return Err(TransferFailure::Other(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "SCSI pass-through requires read/write access to the optical drive",
                )));
            }
            let data_len = u32::try_from(data.len()).map_err(|_| {
                TransferFailure::TransferTooLarge(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "SCSI pass-through transfer length exceeds 32-bit Win32 limit",
                ))
            })?;
            let mut req = ScsiPassThroughDirectWithSense {
                spt: ScsiPassThroughDirect {
                    length: std::mem::size_of::<ScsiPassThroughDirect>() as u16,
                    scsi_status: 0,
                    path_id: 0,
                    target_id: 0,
                    lun: 0,
                    cdb_length: cdb.len() as u8,
                    sense_info_length: 32,
                    data_in: SCSI_IOCTL_DATA_IN,
                    data_transfer_length: data_len,
                    time_out_value: timeout_secs,
                    data_buffer: if data.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        data.as_mut_ptr() as *mut std::ffi::c_void
                    },
                    sense_info_offset: std::mem::size_of::<ScsiPassThroughDirect>() as u32,
                    cdb: [0u8; 16],
                },
                sense: [0u8; 32],
            };
            req.spt.cdb[..cdb.len()].copy_from_slice(cdb);
            let mut returned = 0u32;
            let size = std::mem::size_of::<ScsiPassThroughDirectWithSense>() as u32;
            // SAFETY: `self.handle` is a valid Win32 handle; `req` and `data`
            // remain live across the synchronous `DeviceIoControl` call.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_SCSI_PASS_THROUGH_DIRECT,
                    &req as *const _ as *const u8,
                    size,
                    &mut req as *mut _ as *mut u8,
                    size,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                let err = io::Error::last_os_error();
                if err
                    .raw_os_error()
                    .is_some_and(is_windows_transfer_size_error)
                {
                    return Err(TransferFailure::TransferTooLarge(err));
                }
                return Err(TransferFailure::Other(err));
            }
            if req.spt.scsi_status != 0 {
                let err = io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "SCSI command 0x{:02x} returned status 0x{:02x} (sense {:02x}/{:02x}/{:02x})",
                        cdb[0],
                        req.spt.scsi_status,
                        req.sense[2] & 0x0f,
                        req.sense[12],
                        req.sense[13]
                    ),
                );
                if is_scsi_transfer_size_sense(req.spt.scsi_status, &req.sense) {
                    return Err(TransferFailure::TransferTooLarge(err));
                }
                return Err(TransferFailure::Other(err));
            }
            Ok((req.spt.data_transfer_length as usize).min(data.len()))
        }

        fn sptd_read(&self, cdb: &[u8], data: &mut [u8], timeout_secs: u32) -> io::Result<usize> {
            self.sptd_read_classified(cdb, data, timeout_secs)
                .map_err(|failure| match failure {
                    TransferFailure::TransferTooLarge(err) | TransferFailure::Other(err) => err,
                })
        }

        /// The first and last track numbers the disc carries.
        pub fn toc_header(&self) -> io::Result<TocHeader> {
            let (header, _) = self.read_toc_raw()?;
            Ok(header)
        }

        /// One track's Red Book address and control nibble (including `0xaa` for lead-out).
        pub fn track_address(&self, track: u8) -> io::Result<TrackAddress> {
            let (_, entries) = self.read_toc_raw()?;
            entries.into_iter().find(|e| e.track == track).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("track 0x{track:02x} is not present in the disc TOC"),
                )
            })
        }

        /// Read raw 2352-byte audio frames starting at `address` using this
        /// drive's configured `transfer_frames` chunk size.
        pub fn read_audio(
            &self,
            address: Msf,
            frames: u32,
            buf: &mut [u8],
        ) -> io::Result<usize> {
            self.read_audio_with_transfer_frames(address, frames, self.transfer_frames(), buf)
        }

        /// Read raw 2352-byte audio frames starting at `address`, requesting
        /// `transfer_frames` per OS drive transfer and handling any real
        /// Windows adapter or driver transfer limit without silently ignoring
        /// the user's configuration.
        pub fn read_audio_with_transfer_frames(
            &self,
            address: Msf,
            frames: u32,
            transfer_frames: u32,
            buf: &mut [u8],
        ) -> io::Result<usize> {
            let hw_limit = match self.adapter_limit_frames {
                Some(hw) => Some(hw.min(WIN32_MAX_TRANSFER_FRAMES)),
                None if transfer_frames > WIN32_MAX_TRANSFER_FRAMES => {
                    Some(WIN32_MAX_TRANSFER_FRAMES)
                }
                None => None,
            };
            let learned = if transfer_frames == self.transfer_frames() {
                self.learned_limit()
            } else {
                None
            };
            let (bytes, stats) = execute_chunked_transfer(
                address.frame_number(),
                frames,
                transfer_frames,
                hw_limit,
                learned,
                buf,
                |frame_cursor, chunk, dest| {
                    let chunk_bytes = dest.len();
                    if frame_cursor >= LEAD_IN_FRAMES {
                        let lba = (frame_cursor - LEAD_IN_FRAMES) as i64;
                        let info = RawReadInfo {
                            disk_offset: lba * COOKED_SECTOR_SIZE,
                            sector_count: chunk,
                            track_mode: TRACK_MODE_CDDA,
                        };
                        let mut returned = 0u32;
                        // SAFETY: `self.handle` is a valid optical volume handle;
                        // `info` is a live `RAW_READ_INFO` and `dest` has exact size `chunk * 2352`.
                        let ok = unsafe {
                            DeviceIoControl(
                                self.handle,
                                IOCTL_CDROM_RAW_READ,
                                &info as *const RawReadInfo as *const u8,
                                std::mem::size_of::<RawReadInfo>() as u32,
                                dest.as_mut_ptr(),
                                dest.len() as u32,
                                &mut returned,
                                std::ptr::null_mut(),
                            )
                        };
                        if ok != 0 && returned as usize == chunk_bytes {
                            return Ok(chunk_bytes);
                        }
                        let raw_err = if ok == 0 {
                            io::Error::last_os_error()
                        } else {
                            io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                format!(
                                    "IOCTL_CDROM_RAW_READ returned {returned} bytes, expected {chunk_bytes}"
                                ),
                            )
                        };
                        let raw_is_size_err = ok == 0
                            && raw_err
                                .raw_os_error()
                                .is_some_and(is_windows_transfer_size_error);
                        if self.has_write_access {
                            let signed_lba = frame_cursor as i32 - LEAD_IN_FRAMES as i32;
                            let cdb = build_read_cd_cdda_cdb(signed_lba, chunk)
                                .map_err(TransferFailure::Other)?;
                            match self.sptd_read_classified(&cdb, dest, 30) {
                                Ok(got) => Ok(got),
                                Err(TransferFailure::TransferTooLarge(err)) => {
                                    Err(TransferFailure::TransferTooLarge(err))
                                }
                                Err(TransferFailure::Other(sptd_err)) => {
                                    if raw_is_size_err {
                                        Err(TransferFailure::TransferTooLarge(raw_err))
                                    } else {
                                        Err(TransferFailure::Other(sptd_err))
                                    }
                                }
                            }
                        } else if raw_is_size_err {
                            Err(TransferFailure::TransferTooLarge(raw_err))
                        } else {
                            Err(TransferFailure::Other(raw_err))
                        }
                    } else {
                        let signed_lba = frame_cursor as i32 - LEAD_IN_FRAMES as i32;
                        let cdb = build_read_cd_cdda_cdb(signed_lba, chunk)
                            .map_err(TransferFailure::Other)?;
                        self.sptd_read_classified(&cdb, dest, 30)
                    }
                },
            )?;
            self.record_transfer_stats(stats);
            Ok(bytes)
        }

        fn read_cd_text_ioctl(&self) -> io::Result<Vec<u8>> {
            let query = CdromReadTocEx {
                format_and_msf: MMC_TOC_FORMAT_CD_TEXT,
                session_track: 0,
                reserved2: 0,
                reserved3: 0,
            };
            let mut probe = [0u8; 4];
            let mut returned = 0u32;
            // SAFETY: `self.handle` is a valid Win32 optical volume handle;
            // `query` and `probe` remain live across `DeviceIoControl`.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_CDROM_READ_TOC_EX,
                    &query as *const CdromReadTocEx as *const u8,
                    std::mem::size_of::<CdromReadTocEx>() as u32,
                    probe.as_mut_ptr(),
                    probe.len() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            let Some(total_len) = cd_text_total_length(&probe[..(returned as usize).min(4)]) else {
                return Ok(Vec::new());
            };
            let mut buffer = alloc_zeroed_bytes(total_len, "CD-TEXT ioctl response buffer")?;
            let mut full_returned = 0u32;
            // SAFETY: `buffer` has length `total_len`, matching `out_len`.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_CDROM_READ_TOC_EX,
                    &query as *const CdromReadTocEx as *const u8,
                    std::mem::size_of::<CdromReadTocEx>() as u32,
                    buffer.as_mut_ptr(),
                    buffer.len() as u32,
                    &mut full_returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            buffer.truncate((full_returned as usize).min(total_len));
            Ok(buffer)
        }

        /// The drive's CD-TEXT pack area, read via `IOCTL_CDROM_READ_TOC_EX`
        /// format `0x05` with SCSI `READ TOC/PMA/ATIP` (`0x43`, format `0x05`)
        /// pass-through fallback.
        pub fn read_cd_text(&self) -> io::Result<Vec<u8>> {
            match self.read_cd_text_ioctl() {
                Ok(bytes) => Ok(bytes),
                Err(ioctl_err) => {
                    if !self.has_write_access {
                        return Err(ioctl_err);
                    }
                    let mut probe = [0u8; 4];
                    let probe_cdb = build_read_cd_text_cdb(probe.len() as u16);
                    let probe_received = self.sptd_read(&probe_cdb, &mut probe, 10)?;
                    let Some(total_len) = cd_text_total_length(&probe[..probe_received]) else {
                        return Ok(Vec::new());
                    };
                    let mut buffer = alloc_zeroed_bytes(total_len, "CD-TEXT SCSI response buffer")?;
                    let cdb = build_read_cd_text_cdb(total_len as u16);
                    let received = self.sptd_read(&cdb, &mut buffer, 10)?;
                    buffer.truncate(received.min(total_len));
                    Ok(buffer)
                }
            }
        }
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
mod imp {
    use super::{CddaDrive, Msf, TocHeader, TrackAddress};
    use std::io;
    use std::path::Path;

    impl CddaDrive {
        pub fn open(device: &Path) -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "this platform has no CD-DA drive interface, so {} cannot be read",
                    device.display()
                ),
            ))
        }

        pub fn toc_header(&self) -> io::Result<TocHeader> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this platform has no CD-DA drive interface",
            ))
        }

        pub fn track_address(&self, _track: u8) -> io::Result<TrackAddress> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this platform has no CD-DA drive interface",
            ))
        }

        pub fn read_audio(&self, _address: Msf, _frames: u32, _buf: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this platform has no CD-DA drive interface",
            ))
        }

        pub fn read_audio_with_transfer_frames(
            &self,
            _address: Msf,
            _frames: u32,
            _transfer_frames: u32,
            _buf: &mut [u8],
        ) -> io::Result<usize> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this platform has no CD-DA drive interface",
            ))
        }

        pub fn read_cd_text(&self) -> io::Result<Vec<u8>> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this platform has no CD-DA drive interface",
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_cd_text_cdb_uses_mmc_0x43_format_0x05_and_be_alloc_len() {
        let cdb = build_read_cd_text_cdb(0x0244);
        assert_eq!(cdb[0], 0x43);
        assert_eq!(cdb[1], 0x00);
        assert_eq!(cdb[2], 0x05);
        assert_eq!(cdb[7], 0x02);
        assert_eq!(cdb[8], 0x44);
        assert_eq!(cdb[9], 0x00);
    }

    #[test]
    fn cd_text_header_length_decodes_payload_or_empty() {
        assert_eq!(cd_text_total_length(&[0x00, 0x02, 0x00, 0x00]), None);
        assert_eq!(cd_text_total_length(&[0x00, 0x00, 0x00, 0x00]), None);
        assert_eq!(cd_text_total_length(&[0x00, 0x26, 0x00, 0x00]), Some(0x28));
        assert_eq!(
            cd_text_total_length(&[0xff, 0xff, 0x00, 0x00]),
            Some(u16::MAX as usize)
        );
    }

    #[test]
    fn read_cd_cdda_cdb_encodes_signed_lba_and_frame_count() {
        let cdb = build_read_cd_cdda_cdb(-150, 26).unwrap();
        assert_eq!(cdb[0], 0xbe);
        assert_eq!(cdb[1], 0x04);
        assert_eq!(&cdb[2..6], &(-150i32).to_be_bytes());
        assert_eq!(&cdb[6..9], &[0, 0, 26]);
        assert_eq!(cdb[9], 0x10);
        assert!(build_read_cd_cdda_cdb(0, 0).is_err());
    }

    #[test]
    fn windows_device_path_normalization_handles_drive_roots_and_device_paths() {
        assert_eq!(
            normalize_windows_device_path(Path::new(r"d:\")),
            Some(r"\\.\D:".to_owned())
        );
        assert_eq!(
            normalize_windows_device_path(Path::new("E:")),
            Some(r"\\.\E:".to_owned())
        );
        assert_eq!(
            normalize_windows_device_path(Path::new(r"\\.\CdRom0")),
            Some(r"\\.\CdRom0".to_owned())
        );
        assert_eq!(
            normalize_windows_device_path(Path::new(r"D:\album.cue")),
            None
        );
    }

    #[test]
    fn windows_cdrom_toc_parser_decodes_audio_data_and_leadout_entries() {
        // Header: length = 2 + 3*8 = 26 (0x001a), first=1, last=2
        let mut buf = vec![0x00, 0x1a, 1, 2];
        // Track 1: audio (control=0x00, adr=0x10 -> 0x10), MSF 00:02:00
        buf.extend_from_slice(&[0, 0x10, 1, 0, 0, 0, 2, 0]);
        // Track 2: data (control=0x04, adr=0x10 -> 0x14), MSF 03:15:30
        buf.extend_from_slice(&[0, 0x14, 2, 0, 0, 3, 15, 30]);
        // Lead-out 0xaa: MSF 05:00:00
        buf.extend_from_slice(&[0, 0x14, 0xaa, 0, 0, 5, 0, 0]);

        let (header, entries) = parse_windows_cdrom_toc(&buf).unwrap();
        assert_eq!(
            header,
            TocHeader {
                first_track: 1,
                last_track: 2
            }
        );
        assert_eq!(entries.len(), 3);
        assert!(entries[0].is_audio());
        assert_eq!(
            entries[0].address,
            Msf {
                minute: 0,
                second: 2,
                frame: 0
            }
        );
        assert!(!entries[1].is_audio());
        assert_eq!(entries[1].control, 0x04);
        assert_eq!(entries[2].track, 0xaa);
    }

    #[test]
    fn chunked_transfer_honors_user_transfer_size_above_default_without_hardcoded_cap() {
        let mut observed_chunks: Vec<(u32, u32)> = Vec::new();
        let total_frames = 75u32;
        let mut buf = vec![0u8; total_frames as usize * CDDA_FRAME_BYTES];

        let (bytes, stats) = execute_chunked_transfer(
            150,
            total_frames,
            75,
            None,
            None,
            &mut buf,
            |start, chunk, dest| {
                observed_chunks.push((start, chunk));
                for (i, byte) in dest.iter_mut().enumerate() {
                    *byte = ((start as usize + i) & 0xff) as u8;
                }
                Ok(dest.len())
            },
        )
        .expect("75-frame single transfer succeeds");

        assert_eq!(bytes, 75 * CDDA_FRAME_BYTES);
        assert_eq!(observed_chunks, vec![(150, 75)]);
        assert_eq!(stats.requested_transfer_frames, 75);
        assert_eq!(stats.effective_transfer_frames, 75);
        assert_eq!(stats.adapter_limit_frames, None);
        assert_eq!(stats.transfers_issued, 1);
        assert_eq!(stats.constraint_reductions, 0);
    }

    #[test]
    fn chunked_transfer_handles_real_driver_size_constraint_and_reports_reduction() {
        let mut attempted: Vec<u32> = Vec::new();
        let mut succeeded: Vec<(u32, u32)> = Vec::new();
        let total_frames = 60u32;
        let mut buf = vec![0u8; total_frames as usize * CDDA_FRAME_BYTES];

        // Simulated Windows driver that rejects any transfer > 20 frames with ERROR_INVALID_PARAMETER (87).
        let (bytes, stats) = execute_chunked_transfer(
            150,
            total_frames,
            60,
            None,
            None,
            &mut buf,
            |start, chunk, dest| {
                attempted.push(chunk);
                if chunk > 20 {
                    return Err(TransferFailure::TransferTooLarge(io::Error::from_raw_os_error(87)));
                }
                succeeded.push((start, chunk));
                for f in 0..chunk {
                    let frame_slice =
                        &mut dest[f as usize * CDDA_FRAME_BYTES..(f as usize + 1) * CDDA_FRAME_BYTES];
                    frame_slice.fill(((start + f) & 0xff) as u8);
                }
                Ok(dest.len())
            },
        )
        .expect("step-down transfer succeeds");

        assert_eq!(bytes, 60 * CDDA_FRAME_BYTES);
        // 60 -> rejected -> 30 -> rejected -> 15 -> succeeds (4 chunks of 15 = 60 frames)
        assert_eq!(attempted, vec![60, 30, 15, 15, 15, 15]);
        assert_eq!(succeeded, vec![(150, 15), (165, 15), (180, 15), (195, 15)]);
        assert_eq!(stats.requested_transfer_frames, 60);
        assert_eq!(stats.effective_transfer_frames, 15);
        assert_eq!(stats.transfers_issued, 4);
        assert_eq!(stats.constraint_reductions, 2);
        // Verify data integrity of every frame
        for f in 0..total_frames {
            let expected = ((150 + f) & 0xff) as u8;
            let frame_slice =
                &buf[f as usize * CDDA_FRAME_BYTES..(f as usize + 1) * CDDA_FRAME_BYTES];
            assert!(frame_slice.iter().all(|&b| b == expected));
        }
    }

    #[test]
    fn chunked_transfer_respects_adapter_descriptor_limit_and_surfaces_non_size_errors() {
        // Adapter descriptor with 65536 max transfer length and 17 pages (4096 bytes/page -> 16*4096 = 65536 -> 27 frames)
        let mut desc = [0u8; 32];
        desc[0..4].copy_from_slice(&32u32.to_le_bytes());
        desc[4..8].copy_from_slice(&32u32.to_le_bytes());
        desc[8..12].copy_from_slice(&65536u32.to_le_bytes());
        desc[12..16].copy_from_slice(&17u32.to_le_bytes());
        let (max_len, max_pages) = parse_windows_storage_adapter_descriptor(&desc).unwrap();
        assert_eq!(adapter_max_transfer_frames(max_len, max_pages, 4096), Some(27));

        let mut chunks = Vec::new();
        let mut buf = vec![0u8; 75 * CDDA_FRAME_BYTES];
        let (_, stats) = execute_chunked_transfer(
            150,
            75,
            75,
            Some(27),
            None,
            &mut buf,
            |_, chunk, dest| {
                chunks.push(chunk);
                Ok(dest.len())
            },
        )
        .unwrap();
        assert_eq!(chunks, vec![27, 27, 21]);
        assert_eq!(stats.requested_transfer_frames, 75);
        assert_eq!(stats.effective_transfer_frames, 27);
        assert_eq!(stats.adapter_limit_frames, Some(27));
        assert_eq!(stats.constraint_reductions, 1);

        // Non-size error (e.g. CRC/media read error) must NOT shrink and retry silently.
        let mut non_size_attempts = 0u32;
        let err = execute_chunked_transfer(
            150,
            30,
            30,
            None,
            None,
            &mut buf,
            |_, _, _| {
                non_size_attempts += 1;
                Err(TransferFailure::Other(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unrecoverable disc scratch",
                )))
            },
        )
        .unwrap_err();
        assert_eq!(non_size_attempts, 1);
        assert!(err.to_string().contains("unrecoverable disc scratch"));

        // Zero transfer_frames is rejected immediately.
        assert_eq!(
            execute_chunked_transfer(150, 10, 0, None, None, &mut buf, |_, _, dest| Ok(dest.len()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
    }

    #[test]
    fn windows_error_and_scsi_sense_classifiers_distinguish_size_constraints() {
        assert!(is_windows_transfer_size_error(87)); // ERROR_INVALID_PARAMETER
        assert!(is_windows_transfer_size_error(1450)); // ERROR_NO_SYSTEM_RESOURCES
        assert!(is_windows_transfer_size_error(8)); // ERROR_NOT_ENOUGH_MEMORY
        assert!(!is_windows_transfer_size_error(5)); // ERROR_ACCESS_DENIED
        assert!(!is_windows_transfer_size_error(23)); // ERROR_CRC

        let mut sense_invalid_field = [0u8; 32];
        sense_invalid_field[2] = 0x05; // Illegal Request
        sense_invalid_field[12] = 0x24; // Invalid Field in CDB
        assert!(is_scsi_transfer_size_sense(0x02, &sense_invalid_field));

        let mut sense_medium_error = [0u8; 32];
        sense_medium_error[2] = 0x03; // Medium Error
        sense_medium_error[12] = 0x11; // Unrecovered Read Error
        assert!(!is_scsi_transfer_size_sense(0x02, &sense_medium_error));
    }
}
