//! Safe OS FFI wrappers for optical burner discovery, SCSI MMC-6 media
//! interrogation, sector-level burning, session closure, and read-back
//! verification.
//!
//! All `unsafe` blocks are isolated here with explicit `SAFETY` invariants.
//! Zero external subprocesses are invoked on any platform.

use std::io;
use std::path::PathBuf;

/// Standard optical data sector size (ISO 9660 / UDF / DVD / Blu-ray).
pub const OPTICAL_SECTOR_SIZE: usize = 2048;

/// Hardware tray / media presence state reported by the OS drive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriveTrayState {
    NoInfo,
    NoDisc,
    TrayOpen,
    NotReady,
    DiscPresent,
}

impl DriveTrayState {
    pub fn as_str(self) -> &'static str {
        match self {
            DriveTrayState::NoInfo => "unknown",
            DriveTrayState::NoDisc => "no_disc",
            DriveTrayState::TrayOpen => "tray_open",
            DriveTrayState::NotReady => "not_ready",
            DriveTrayState::DiscPresent => "disc_present",
        }
    }
}

/// Disc recording status reported by SCSI MMC-6 READ DISC INFORMATION (0x51).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscRecordStatus {
    Unknown,
    Blank,
    Appendable,
    Finalized,
    RewritableRandom,
}

impl DiscRecordStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            DiscRecordStatus::Unknown => "unknown",
            DiscRecordStatus::Blank => "blank",
            DiscRecordStatus::Appendable => "appendable",
            DiscRecordStatus::Finalized => "finalized",
            DiscRecordStatus::RewritableRandom => "rewritable",
        }
    }

    pub fn is_writable(self) -> bool {
        matches!(
            self,
            DiscRecordStatus::Blank
                | DiscRecordStatus::Appendable
                | DiscRecordStatus::RewritableRandom
        )
    }
}

/// Hardware write capabilities detected on an optical drive.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BurnerCapabilities {
    pub cd_r: bool,
    pub cd_rw: bool,
    pub dvd_r: bool,
    pub dvd_rw: bool,
    pub dvd_plus_r: bool,
    pub dvd_plus_rw: bool,
    pub bd_r: bool,
    pub bd_re: bool,
}

impl BurnerCapabilities {
    pub fn any_write(&self) -> bool {
        self.cd_r
            || self.cd_rw
            || self.dvd_r
            || self.dvd_rw
            || self.dvd_plus_r
            || self.dvd_plus_rw
            || self.bd_r
            || self.bd_re
    }
}

/// Discovered optical burner device and live media state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpticalBurnerInfo {
    pub device_path: PathBuf,
    pub vendor: String,
    pub model: String,
    pub revision: String,
    pub tray_state: DriveTrayState,
    pub current_profile_code: u16,
    pub current_profile_name: String,
    pub disc_status: DiscRecordStatus,
    pub erasable: bool,
    pub sessions: u16,
    pub next_writable_lba: Option<u32>,
    pub free_sectors: u64,
    pub capabilities: BurnerCapabilities,
    pub accessible: bool,
    pub status_note: String,
}

/// Parameters for a physical optical disc write operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpticalWriteParams {
    /// Multiplier (e.g. 4, 8, 16) or 0 for drive maximum speed.
    pub write_speed_x: u32,
    /// True to finalize/close disc after writing; false keeps multi-session open.
    pub finalize: bool,
    /// True to read back every written sector to verify integrity.
    pub verify_after_burn: bool,
    /// Starting LBA override (None uses the drive's reported Next Writable Address).
    pub start_lba: Option<u32>,
}

/// Result returned by a completed hardware optical burn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpticalBurnReceipt {
    pub device_path: PathBuf,
    pub profile_name: String,
    pub start_lba: u32,
    pub sectors_written: u64,
    pub bytes_written: u64,
    pub finalized: bool,
    pub verified: bool,
    pub verified_sectors: u64,
}

/// Decode a SCSI MMC-6 current profile identifier into a neutral standard name.
pub fn profile_name(code: u16) -> &'static str {
    match code {
        0x0000 => "none",
        0x0008 => "CD-ROM",
        0x0009 => "CD-R",
        0x000A => "CD-RW",
        0x0010 => "DVD-ROM",
        0x0011 => "DVD-R",
        0x0012 => "DVD-RAM",
        0x0013 => "DVD-RW Restricted",
        0x0014 => "DVD-RW Sequential",
        0x0015 => "DVD-R DL",
        0x0016 => "DVD-R DL Jump",
        0x001A => "DVD+RW",
        0x001B => "DVD+R",
        0x002B => "DVD+R DL",
        0x0040 => "BD-ROM",
        0x0041 => "BD-R SRM",
        0x0042 => "BD-R RRM",
        0x0043 => "BD-RE",
        _ => "Unknown Optical",
    }
}

fn profile_is_writable(code: u16) -> bool {
    matches!(
        code,
        0x0009
            | 0x000A
            | 0x0011
            | 0x0012
            | 0x0013
            | 0x0014
            | 0x0015
            | 0x0016
            | 0x001A
            | 0x001B
            | 0x002B
            | 0x0041
            | 0x0042
            | 0x0043
    )
}

fn speed_kbps_for_profile(profile_code: u16, speed_x: u32) -> u16 {
    if speed_x == 0 {
        return 0xFFFF;
    }
    let base: u64 = match profile_code {
        0x0040..=0x0043 => 4496, // BD 1x = 4.496 MB/s
        0x0010..=0x002F => 1385, // DVD 1x = 1.385 MB/s
        _ => 176,                // CD 1x = 176.4 KB/s
    };
    let kbps = base.saturating_mul(u64::from(speed_x));
    kbps.min(0xFFFE) as u16
}

fn apply_profile_capability(caps: &mut BurnerCapabilities, profile: u16) {
    match profile {
        0x0009 => caps.cd_r = true,
        0x000A => caps.cd_rw = true,
        0x0011 | 0x0015 | 0x0016 => caps.dvd_r = true,
        0x0013 | 0x0014 => caps.dvd_rw = true,
        0x001B | 0x002B => caps.dvd_plus_r = true,
        0x001A => caps.dvd_plus_rw = true,
        0x0041 | 0x0042 => caps.bd_r = true,
        0x0043 => caps.bd_re = true,
        _ => {}
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use std::ffi::{c_int, c_uchar, c_uint, c_ulong, c_ushort, c_void};
    use std::fs::{self, File, OpenOptions};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::Path;

    const O_NONBLOCK: c_int = 0o4000;
    const CDROM_DRIVE_STATUS: c_ulong = 0x5326;
    const CDROM_GET_CAPABILITY: c_ulong = 0x5331;
    const CDSL_CURRENT: c_ulong = i32::MAX as c_ulong;

    const CDS_NO_DISC: c_int = 1;
    const CDS_TRAY_OPEN: c_int = 2;
    const CDS_DRIVE_NOT_READY: c_int = 3;
    const CDS_DISC_OK: c_int = 4;

    const CDC_CD_R: c_int = 0x2000;
    const CDC_CD_RW: c_int = 0x4000;
    const CDC_DVD_R: c_int = 0x10000;

    const SG_IO: c_ulong = 0x2285;
    const SG_DXFER_NONE: c_int = -1;
    const SG_DXFER_TO_DEV: c_int = -2;
    const SG_DXFER_FROM_DEV: c_int = -3;

    #[repr(C)]
    struct SgIoHdr {
        interface_id: c_int,
        dxfer_direction: c_int,
        cmd_len: c_uchar,
        mx_sb_len: c_uchar,
        iovec_count: c_ushort,
        dxfer_len: c_uint,
        dxferp: *mut c_void,
        cmdp: *mut c_uchar,
        sbp: *mut c_uchar,
        timeout: c_uint,
        flags: c_uint,
        pack_id: c_int,
        usr_ptr: *mut c_void,
        status: c_uchar,
        masked_status: c_uchar,
        msg_status: c_uchar,
        sb_len_wr: c_uchar,
        host_status: c_ushort,
        driver_status: c_ushort,
        resid: c_int,
        duration: c_uint,
        info: c_uint,
    }

    extern "C" {
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    }

    fn sg_cmd(
        file: &File,
        cdb: &[u8],
        direction: c_int,
        data: &mut [u8],
        timeout_ms: u32,
    ) -> io::Result<()> {
        let mut cmd = cdb.to_vec();
        let mut sense = [0u8; 32];
        let mut hdr = SgIoHdr {
            interface_id: b'S' as c_int,
            dxfer_direction: direction,
            cmd_len: cmd.len() as c_uchar,
            mx_sb_len: sense.len() as c_uchar,
            iovec_count: 0,
            dxfer_len: data.len() as c_uint,
            dxferp: if data.is_empty() {
                std::ptr::null_mut()
            } else {
                data.as_mut_ptr() as *mut c_void
            },
            cmdp: cmd.as_mut_ptr(),
            sbp: sense.as_mut_ptr(),
            timeout: timeout_ms,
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
        // SAFETY: file.as_raw_fd() is an open descriptor owned by `file`. `hdr` is a valid
        // `sg_io_hdr_t` whose `cmdp`, `dxferp`, and `sbp` pointers refer to live slices
        // valid for the entire duration of the ioctl call.
        let rc = unsafe { ioctl(file.as_raw_fd(), SG_IO, &mut hdr as *mut SgIoHdr) };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }
        if hdr.status != 0 || hdr.host_status != 0 || hdr.driver_status != 0 {
            let sk = if hdr.sb_len_wr >= 3 {
                sense[2] & 0x0F
            } else {
                0
            };
            let asc = if hdr.sb_len_wr >= 13 { sense[12] } else { 0 };
            let ascq = if hdr.sb_len_wr >= 14 { sense[13] } else { 0 };
            return Err(io::Error::other(format!(
                "SCSI command 0x{:02X} failed (status=0x{:02X}, host=0x{:04X}, driver=0x{:04X}, sense={:02X}/{:02X}/{:02X})",
                cdb.first().copied().unwrap_or(0),
                hdr.status,
                hdr.host_status,
                hdr.driver_status,
                sk,
                asc,
                ascq
            )));
        }
        Ok(())
    }

    fn read_sysfs_trimmed(path: &Path) -> String {
        fs::read_to_string(path)
            .unwrap_or_default()
            .trim()
            .to_owned()
    }

    fn query_drive_status(file: &File) -> DriveTrayState {
        // SAFETY: file.as_raw_fd() is an open optical block device fd; CDROM_DRIVE_STATUS
        // takes CDSL_CURRENT by value and returns a non-negative CDS_* code or -1.
        let rc = unsafe { ioctl(file.as_raw_fd(), CDROM_DRIVE_STATUS, CDSL_CURRENT) };
        match rc {
            CDS_NO_DISC => DriveTrayState::NoDisc,
            CDS_TRAY_OPEN => DriveTrayState::TrayOpen,
            CDS_DRIVE_NOT_READY => DriveTrayState::NotReady,
            CDS_DISC_OK => DriveTrayState::DiscPresent,
            _ => DriveTrayState::NoInfo,
        }
    }

    fn query_kernel_caps(file: &File, caps: &mut BurnerCapabilities) {
        // SAFETY: file.as_raw_fd() is an open optical block device fd; CDROM_GET_CAPABILITY
        // takes no pointer arguments and returns a bitmask or -1.
        let rc = unsafe { ioctl(file.as_raw_fd(), CDROM_GET_CAPABILITY, 0 as c_ulong) };
        if rc > 0 {
            if rc & CDC_CD_R != 0 {
                caps.cd_r = true;
            }
            if rc & CDC_CD_RW != 0 {
                caps.cd_rw = true;
            }
            if rc & CDC_DVD_R != 0 {
                caps.dvd_r = true;
            }
        }
    }

    fn query_mmc_profile(file: &File, caps: &mut BurnerCapabilities) -> u16 {
        let mut buf = [0u8; 512];
        let cdb = [
            0x46,
            0x00,
            0x00,
            0x00,
            0x00,
            0x00,
            0x00,
            (buf.len() >> 8) as u8,
            buf.len() as u8,
            0x00,
        ];
        if sg_cmd(file, &cdb, SG_DXFER_FROM_DEV, &mut buf, 5_000).is_err() {
            return 0;
        }
        let current = u16::from_be_bytes([buf[6], buf[7]]);
        // Walk feature descriptors starting at byte 8 to collect supported write profiles.
        let total = (u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize + 4)
            .min(buf.len());
        let mut pos = 8usize;
        while pos + 4 <= total {
            let feature = u16::from_be_bytes([buf[pos], buf[pos + 1]]);
            let add_len = buf[pos + 3] as usize;
            let end = (pos + 4 + add_len).min(total);
            if feature == 0x0000 {
                let mut p = pos + 4;
                while p + 4 <= end {
                    let prof = u16::from_be_bytes([buf[p], buf[p + 1]]);
                    apply_profile_capability(caps, prof);
                    p += 4;
                }
            }
            pos = end;
        }
        current
    }

    fn query_disc_info(file: &File) -> Option<(DiscRecordStatus, bool, u16)> {
        let mut buf = [0u8; 34];
        let cdb = [0x51, 0, 0, 0, 0, 0, 0, 0, buf.len() as u8, 0];
        sg_cmd(file, &cdb, SG_DXFER_FROM_DEV, &mut buf, 5_000).ok()?;
        let status = match buf[2] & 0x03 {
            0 => DiscRecordStatus::Blank,
            1 => DiscRecordStatus::Appendable,
            2 => DiscRecordStatus::Finalized,
            3 => DiscRecordStatus::RewritableRandom,
            _ => DiscRecordStatus::Unknown,
        };
        let erasable = (buf[2] & 0x10) != 0;
        let sessions = u16::from(buf[4]) | (u16::from(buf[9]) << 8);
        Some((status, erasable, sessions))
    }

    fn query_track_info(file: &File) -> Option<(Option<u32>, u64)> {
        let mut buf = [0u8; 36];
        // Track number 0xFF requests the invisible/open track for next write.
        let cdb = [0x52, 0x01, 0, 0, 0, 0xFF, 0, 0, buf.len() as u8, 0];
        if sg_cmd(file, &cdb, SG_DXFER_FROM_DEV, &mut buf, 5_000).is_err() {
            // Fallback to track 1 for rewritable random-access media.
            let cdb1 = [0x52, 0x01, 0, 0, 0, 0x01, 0, 0, buf.len() as u8, 0];
            sg_cmd(file, &cdb1, SG_DXFER_FROM_DEV, &mut buf, 5_000).ok()?;
        }
        let nwa_valid = (buf[7] & 0x01) != 0;
        let nwa = if nwa_valid {
            Some(u32::from_be_bytes([buf[12], buf[13], buf[14], buf[15]]))
        } else {
            None
        };
        let free_blocks = u32::from_be_bytes([buf[16], buf[17], buf[18], buf[19]]) as u64;
        Some((nwa, free_blocks))
    }

    pub fn probe_device(device_path: &Path) -> OpticalBurnerInfo {
        let dev_name = device_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let sys_dev = PathBuf::from("/sys/class/block").join(dev_name).join("device");
        let vendor = read_sysfs_trimmed(&sys_dev.join("vendor"));
        let model = read_sysfs_trimmed(&sys_dev.join("model"));
        let revision = read_sysfs_trimmed(&sys_dev.join("rev"));

        let opened = OpenOptions::new()
            .read(true)
            .custom_flags(O_NONBLOCK)
            .open(device_path);
        let file = match opened {
            Ok(f) => f,
            Err(e) => {
                return OpticalBurnerInfo {
                    device_path: device_path.to_path_buf(),
                    vendor,
                    model,
                    revision,
                    tray_state: DriveTrayState::NoInfo,
                    current_profile_code: 0,
                    current_profile_name: "none".to_owned(),
                    disc_status: DiscRecordStatus::Unknown,
                    erasable: false,
                    sessions: 0,
                    next_writable_lba: None,
                    free_sectors: 0,
                    capabilities: BurnerCapabilities::default(),
                    accessible: false,
                    status_note: format!("Cannot open {}: {e}", device_path.display()),
                };
            }
        };

        let tray_state = query_drive_status(&file);
        let mut capabilities = BurnerCapabilities::default();
        query_kernel_caps(&file, &mut capabilities);
        let current_profile_code = query_mmc_profile(&file, &mut capabilities);
        let current_profile_name = profile_name(current_profile_code).to_owned();

        let (disc_status, erasable, sessions) = if tray_state == DriveTrayState::DiscPresent {
            query_disc_info(&file).unwrap_or((DiscRecordStatus::Unknown, false, 0))
        } else {
            (DiscRecordStatus::Unknown, false, 0)
        };
        let (next_writable_lba, free_sectors) = if tray_state == DriveTrayState::DiscPresent {
            query_track_info(&file).unwrap_or((None, 0))
        } else {
            (None, 0)
        };
        let status_note = match tray_state {
            DriveTrayState::NoDisc => "No disc inserted".to_owned(),
            DriveTrayState::TrayOpen => "Drive tray is open".to_owned(),
            DriveTrayState::NotReady => "Optical drive is not ready".to_owned(),
            DriveTrayState::NoInfo => "Unable to query optical drive state".to_owned(),
            DriveTrayState::DiscPresent => {
                if disc_status.is_writable() && profile_is_writable(current_profile_code) {
                    format!(
                        "Writable {current_profile_name} ({}, {free_sectors} free sectors)",
                        disc_status.as_str()
                    )
                } else {
                    format!(
                        "Non-writable {current_profile_name} ({})",
                        disc_status.as_str()
                    )
                }
            }
        };

        OpticalBurnerInfo {
            device_path: device_path.to_path_buf(),
            vendor,
            model,
            revision,
            tray_state,
            current_profile_code,
            current_profile_name,
            disc_status,
            erasable,
            sessions,
            next_writable_lba,
            free_sectors,
            capabilities,
            accessible: true,
            status_note,
        }
    }

    pub fn discover_optical_burners() -> Vec<OpticalBurnerInfo> {
        let mut out = Vec::new();
        let Ok(entries) = fs::read_dir("/sys/class/block") else {
            return out;
        };
        for entry in entries.flatten() {
            let dev_type = read_sysfs_trimmed(&entry.path().join("device/type"));
            if dev_type != "5" {
                continue;
            }
            let dev_path = PathBuf::from("/dev").join(entry.file_name());
            out.push(probe_device(&dev_path));
        }
        out.sort_by(|a, b| a.device_path.cmp(&b.device_path));
        out
    }

    pub fn burn_image_to_device(
        device_path: &Path,
        image_bytes: &[u8],
        params: OpticalWriteParams,
        mut on_progress: impl FnMut(&str, u64, u64),
    ) -> Result<OpticalBurnReceipt, String> {
        if image_bytes.is_empty() {
            return Err("Refusing to burn an empty disc image".to_owned());
        }
        if !device_path.exists() {
            return Err(format!(
                "Optical burner device does not exist: {}",
                device_path.display()
            ));
        }
        let info = probe_device(device_path);
        if !info.accessible {
            return Err(info.status_note);
        }
        if info.tray_state != DriveTrayState::DiscPresent {
            return Err(format!(
                "No writable disc in {}: {}",
                device_path.display(),
                info.status_note
            ));
        }
        if !profile_is_writable(info.current_profile_code) || !info.disc_status.is_writable() {
            return Err(format!(
                "Inserted media in {} is not writable ({}, status: {})",
                device_path.display(),
                info.current_profile_name,
                info.disc_status.as_str()
            ));
        }

        let total_sectors = image_bytes.len().div_ceil(OPTICAL_SECTOR_SIZE) as u64;
        if info.free_sectors > 0 && total_sectors > info.free_sectors {
            return Err(format!(
                "Image requires {total_sectors} sectors but {} has only {} free sectors",
                device_path.display(),
                info.free_sectors
            ));
        }
        let start_lba = params
            .start_lba
            .or(info.next_writable_lba)
            .unwrap_or(0);

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(O_NONBLOCK)
            .open(device_path)
            .map_err(|e| format!("Cannot open {} for writing: {e}", device_path.display()))?;

        // 1. TEST UNIT READY
        sg_cmd(&file, &[0x00, 0, 0, 0, 0, 0], SG_DXFER_NONE, &mut [], 10_000)
            .map_err(|e| format!("Optical drive not ready: {e}"))?;

        // 2. SET CD SPEED
        let write_kbps = speed_kbps_for_profile(info.current_profile_code, params.write_speed_x);
        let speed_cdb = [
            0xBB,
            0x00,
            0xFF,
            0xFF,
            (write_kbps >> 8) as u8,
            write_kbps as u8,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        let _ = sg_cmd(&file, &speed_cdb, SG_DXFER_NONE, &mut [], 10_000);

        // 3. Stream sectors via SCSI WRITE (10) in 32-sector chunks (64 KiB)
        const CHUNK_SECTORS: usize = 32;
        let mut written_sectors = 0u64;
        let mut padded_chunk = vec![0u8; CHUNK_SECTORS * OPTICAL_SECTOR_SIZE];
        while written_sectors < total_sectors {
            let batch = ((total_sectors - written_sectors) as usize).min(CHUNK_SECTORS);
            let byte_start = (written_sectors as usize) * OPTICAL_SECTOR_SIZE;
            let byte_len = batch * OPTICAL_SECTOR_SIZE;
            padded_chunk[..byte_len].fill(0);
            let avail = image_bytes.len().saturating_sub(byte_start).min(byte_len);
            padded_chunk[..avail].copy_from_slice(&image_bytes[byte_start..byte_start + avail]);

            let lba = start_lba.saturating_add(written_sectors as u32);
            let write_cdb = [
                0x2A,
                0x00,
                (lba >> 24) as u8,
                (lba >> 16) as u8,
                (lba >> 8) as u8,
                lba as u8,
                0x00,
                (batch >> 8) as u8,
                batch as u8,
                0x00,
            ];
            sg_cmd(
                &file,
                &write_cdb,
                SG_DXFER_TO_DEV,
                &mut padded_chunk[..byte_len],
                60_000,
            )
            .map_err(|e| format!("Write failed at LBA {lba}: {e}"))?;
            written_sectors += batch as u64;
            on_progress("writing", written_sectors, total_sectors);
        }

        // 4. SYNCHRONIZE CACHE
        on_progress("flushing", total_sectors, total_sectors);
        sg_cmd(
            &file,
            &[0x35, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            SG_DXFER_NONE,
            &mut [],
            120_000,
        )
        .map_err(|e| format!("Synchronize cache failed: {e}"))?;

        // 5. CLOSE TRACK / SESSION / FINALIZE
        if params.finalize {
            on_progress("finalizing", total_sectors, total_sectors);
            // Close track (0x01) then close session/finalize (0x02).
            let _ = sg_cmd(
                &file,
                &[0x5B, 0, 0x01, 0, 0, 0xFF, 0, 0, 0, 0],
                SG_DXFER_NONE,
                &mut [],
                180_000,
            );
            sg_cmd(
                &file,
                &[0x5B, 0, 0x02, 0, 0, 0, 0, 0, 0, 0],
                SG_DXFER_NONE,
                &mut [],
                180_000,
            )
            .map_err(|e| format!("Disc finalization failed: {e}"))?;
        }

        // 6. Optional read-back verification
        let mut verified_sectors = 0u64;
        if params.verify_after_burn {
            let mut read_buf = vec![0u8; CHUNK_SECTORS * OPTICAL_SECTOR_SIZE];
            while verified_sectors < total_sectors {
                let batch = ((total_sectors - verified_sectors) as usize).min(CHUNK_SECTORS);
                let byte_len = batch * OPTICAL_SECTOR_SIZE;
                let lba = start_lba.saturating_add(verified_sectors as u32);
                let read_cdb = [
                    0x28,
                    0x00,
                    (lba >> 24) as u8,
                    (lba >> 16) as u8,
                    (lba >> 8) as u8,
                    lba as u8,
                    0x00,
                    (batch >> 8) as u8,
                    batch as u8,
                    0x00,
                ];
                sg_cmd(
                    &file,
                    &read_cdb,
                    SG_DXFER_FROM_DEV,
                    &mut read_buf[..byte_len],
                    60_000,
                )
                .map_err(|e| format!("Verification read failed at LBA {lba}: {e}"))?;
                let byte_start = (verified_sectors as usize) * OPTICAL_SECTOR_SIZE;
                let avail = image_bytes.len().saturating_sub(byte_start).min(byte_len);
                if read_buf[..avail] != image_bytes[byte_start..byte_start + avail] {
                    return Err(format!(
                        "Verification mismatch at LBA {lba}: burned disc bytes differ from mastered image"
                    ));
                }
                verified_sectors += batch as u64;
                on_progress("verifying", verified_sectors, total_sectors);
            }
        }

        Ok(OpticalBurnReceipt {
            device_path: device_path.to_path_buf(),
            profile_name: info.current_profile_name,
            start_lba,
            sectors_written: written_sectors,
            bytes_written: written_sectors * OPTICAL_SECTOR_SIZE as u64,
            finalized: params.finalize,
            verified: params.verify_after_burn && verified_sectors == total_sectors,
            verified_sectors,
        })
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    type Handle = isize;
    const INVALID_HANDLE_VALUE: Handle = -1;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const OPEN_EXISTING: u32 = 3;
    const IOCTL_SCSI_PASS_THROUGH_DIRECT: u32 = 0x0004_D014;
    const SCSI_IOCTL_DATA_OUT: u8 = 0;
    const SCSI_IOCTL_DATA_IN: u8 = 1;
    const SCSI_IOCTL_DATA_UNSPECIFIED: u8 = 2;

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
        fn CloseHandle(h: Handle) -> i32;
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
    }

    fn wide(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    fn device_volume_name(path: &Path) -> Option<String> {
        let s = path.to_string_lossy();
        if s.starts_with(r"\\.\") {
            return Some(s.into_owned());
        }
        let b = s.as_bytes();
        if b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic() {
            return Some(format!(r"\\.\{}:", b[0].to_ascii_uppercase() as char));
        }
        None
    }

    fn sptd_cmd(
        handle: Handle,
        cdb: &[u8],
        data_in: u8,
        data: &mut [u8],
        timeout_secs: u32,
    ) -> io::Result<()> {
        let mut req = ScsiPassThroughDirectWithSense {
            spt: ScsiPassThroughDirect {
                length: std::mem::size_of::<ScsiPassThroughDirect>() as u16,
                scsi_status: 0,
                path_id: 0,
                target_id: 0,
                lun: 0,
                cdb_length: cdb.len() as u8,
                sense_info_length: 32,
                data_in,
                data_transfer_length: data.len() as u32,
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
        // SAFETY: handle is a valid open Win32 optical device handle; req and data remain live
        // across DeviceIoControl.
        let ok = unsafe {
            DeviceIoControl(
                handle,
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
            return Err(io::Error::last_os_error());
        }
        if req.spt.scsi_status != 0 {
            return Err(io::Error::other(format!(
                "SCSI command 0x{:02X} returned status 0x{:02X} (sense {:02X}/{:02X}/{:02X})",
                cdb[0],
                req.spt.scsi_status,
                req.sense[2] & 0x0F,
                req.sense[12],
                req.sense[13]
            )));
        }
        Ok(())
    }

    pub fn probe_device(device_path: &Path) -> OpticalBurnerInfo {
        let Some(dev) = device_volume_name(device_path) else {
            return OpticalBurnerInfo {
                device_path: device_path.to_path_buf(),
                vendor: String::new(),
                model: String::new(),
                revision: String::new(),
                tray_state: DriveTrayState::NoInfo,
                current_profile_code: 0,
                current_profile_name: "none".to_owned(),
                disc_status: DiscRecordStatus::Unknown,
                erasable: false,
                sessions: 0,
                next_writable_lba: None,
                free_sectors: 0,
                capabilities: BurnerCapabilities::default(),
                accessible: false,
                status_note: "Invalid Windows optical device path".to_owned(),
            };
        };
        let w = wide(OsStr::new(&dev));
        // SAFETY: w is a valid NUL-terminated UTF-16 device path.
        let h = unsafe {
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
        if h == INVALID_HANDLE_VALUE {
            return OpticalBurnerInfo {
                device_path: device_path.to_path_buf(),
                vendor: String::new(),
                model: String::new(),
                revision: String::new(),
                tray_state: DriveTrayState::NoInfo,
                current_profile_code: 0,
                current_profile_name: "none".to_owned(),
                disc_status: DiscRecordStatus::Unknown,
                erasable: false,
                sessions: 0,
                next_writable_lba: None,
                free_sectors: 0,
                capabilities: BurnerCapabilities::default(),
                accessible: false,
                status_note: format!("Cannot open {}: {}", device_path.display(), io::Error::last_os_error()),
            };
        }
        let mut caps = BurnerCapabilities::default();
        let mut cfg = [0u8; 512];
        let profile_code = if sptd_cmd(
            h,
            &[0x46, 0, 0, 0, 0, 0, 0, 2, 0, 0],
            SCSI_IOCTL_DATA_IN,
            &mut cfg,
            10,
        )
        .is_ok()
        {
            u16::from_be_bytes([cfg[6], cfg[7]])
        } else {
            0
        };
        let ready = sptd_cmd(h, &[0x00, 0, 0, 0, 0, 0], SCSI_IOCTL_DATA_UNSPECIFIED, &mut [], 5).is_ok();
        let tray_state = if ready {
            DriveTrayState::DiscPresent
        } else {
            DriveTrayState::NoDisc
        };
        let mut disc_buf = [0u8; 34];
        let (disc_status, erasable, sessions) = if ready
            && sptd_cmd(h, &[0x51, 0, 0, 0, 0, 0, 0, 0, 34, 0], SCSI_IOCTL_DATA_IN, &mut disc_buf, 10).is_ok()
        {
            let st = match disc_buf[2] & 0x03 {
                0 => DiscRecordStatus::Blank,
                1 => DiscRecordStatus::Appendable,
                2 => DiscRecordStatus::Finalized,
                3 => DiscRecordStatus::RewritableRandom,
                _ => DiscRecordStatus::Unknown,
            };
            (st, (disc_buf[2] & 0x10) != 0, u16::from(disc_buf[4]))
        } else {
            (DiscRecordStatus::Unknown, false, 0)
        };
        let mut trk = [0u8; 36];
        let (next_writable_lba, free_sectors) = if ready
            && sptd_cmd(h, &[0x52, 1, 0, 0, 0, 0xFF, 0, 0, 36, 0], SCSI_IOCTL_DATA_IN, &mut trk, 10).is_ok()
        {
            let nwa = if trk[7] & 1 != 0 {
                Some(u32::from_be_bytes([trk[12], trk[13], trk[14], trk[15]]))
            } else {
                None
            };
            let free = u32::from_be_bytes([trk[16], trk[17], trk[18], trk[19]]) as u64;
            (nwa, free)
        } else {
            (None, 0)
        };
        apply_profile_capability(&mut caps, profile_code);
        // SAFETY: h is a valid Win32 handle opened above.
        unsafe { CloseHandle(h) };
        let prof_name = profile_name(profile_code).to_owned();
        OpticalBurnerInfo {
            device_path: device_path.to_path_buf(),
            vendor: String::new(),
            model: String::new(),
            revision: String::new(),
            tray_state,
            current_profile_code: profile_code,
            current_profile_name: prof_name.clone(),
            disc_status,
            erasable,
            sessions,
            next_writable_lba,
            free_sectors,
            capabilities: caps,
            accessible: true,
            status_note: if ready {
                format!("{prof_name} ({})", disc_status.as_str())
            } else {
                "No disc inserted".to_owned()
            },
        }
    }

    pub fn discover_optical_burners() -> Vec<OpticalBurnerInfo> {
        crate::drives::enumerate_optical_drives()
            .into_iter()
            .map(|d| probe_device(&d.root))
            .collect()
    }

    pub fn burn_image_to_device(
        device_path: &Path,
        image_bytes: &[u8],
        params: OpticalWriteParams,
        mut on_progress: impl FnMut(&str, u64, u64),
    ) -> Result<OpticalBurnReceipt, String> {
        if image_bytes.is_empty() {
            return Err("Refusing to burn an empty disc image".to_owned());
        }
        let info = probe_device(device_path);
        if !info.accessible || info.tray_state != DriveTrayState::DiscPresent {
            return Err(format!("No writable disc in {}: {}", device_path.display(), info.status_note));
        }
        if !profile_is_writable(info.current_profile_code) || !info.disc_status.is_writable() {
            return Err(format!(
                "Inserted media in {} is not writable ({})",
                device_path.display(),
                info.current_profile_name
            ));
        }
        let total_sectors = image_bytes.len().div_ceil(OPTICAL_SECTOR_SIZE) as u64;
        if info.free_sectors > 0 && total_sectors > info.free_sectors {
            return Err(format!(
                "Image requires {total_sectors} sectors but {} has only {} free sectors",
                device_path.display(),
                info.free_sectors
            ));
        }
        let start_lba = params.start_lba.or(info.next_writable_lba).unwrap_or(0);
        let dev = device_volume_name(device_path)
            .ok_or_else(|| "Invalid Windows optical device path".to_owned())?;
        let w = wide(OsStr::new(&dev));
        // SAFETY: w is a valid NUL-terminated UTF-16 device path.
        let h = unsafe {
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
        if h == INVALID_HANDLE_VALUE {
            return Err(format!("Cannot open {}: {}", device_path.display(), io::Error::last_os_error()));
        }
        let write_res = (|| -> Result<OpticalBurnReceipt, String> {
            let write_kbps = speed_kbps_for_profile(info.current_profile_code, params.write_speed_x);
            let _ = sptd_cmd(
                h,
                &[0xBB, 0, 0xFF, 0xFF, (write_kbps >> 8) as u8, write_kbps as u8, 0, 0, 0, 0, 0, 0],
                SCSI_IOCTL_DATA_UNSPECIFIED,
                &mut [],
                10,
            );
            const CHUNK_SECTORS: usize = 32;
            let mut written_sectors = 0u64;
            let mut padded = vec![0u8; CHUNK_SECTORS * OPTICAL_SECTOR_SIZE];
            while written_sectors < total_sectors {
                let batch = ((total_sectors - written_sectors) as usize).min(CHUNK_SECTORS);
                let byte_start = (written_sectors as usize) * OPTICAL_SECTOR_SIZE;
                let byte_len = batch * OPTICAL_SECTOR_SIZE;
                padded[..byte_len].fill(0);
                let avail = image_bytes.len().saturating_sub(byte_start).min(byte_len);
                padded[..avail].copy_from_slice(&image_bytes[byte_start..byte_start + avail]);
                let lba = start_lba.saturating_add(written_sectors as u32);
                sptd_cmd(
                    h,
                    &[0x2A, 0, (lba >> 24) as u8, (lba >> 16) as u8, (lba >> 8) as u8, lba as u8, 0, (batch >> 8) as u8, batch as u8, 0],
                    SCSI_IOCTL_DATA_OUT,
                    &mut padded[..byte_len],
                    60,
                )
                .map_err(|e| format!("Write failed at LBA {lba}: {e}"))?;
                written_sectors += batch as u64;
                on_progress("writing", written_sectors, total_sectors);
            }
            sptd_cmd(h, &[0x35, 0, 0, 0, 0, 0, 0, 0, 0, 0], SCSI_IOCTL_DATA_UNSPECIFIED, &mut [], 120)
                .map_err(|e| format!("Synchronize cache failed: {e}"))?;
            if params.finalize {
                let _ = sptd_cmd(h, &[0x5B, 0, 1, 0, 0, 0xFF, 0, 0, 0, 0], SCSI_IOCTL_DATA_UNSPECIFIED, &mut [], 180);
                sptd_cmd(h, &[0x5B, 0, 2, 0, 0, 0, 0, 0, 0, 0], SCSI_IOCTL_DATA_UNSPECIFIED, &mut [], 180)
                    .map_err(|e| format!("Finalization failed: {e}"))?;
            }
            let mut verified_sectors = 0u64;
            if params.verify_after_burn {
                let mut read_buf = vec![0u8; CHUNK_SECTORS * OPTICAL_SECTOR_SIZE];
                while verified_sectors < total_sectors {
                    let batch = ((total_sectors - verified_sectors) as usize).min(CHUNK_SECTORS);
                    let byte_len = batch * OPTICAL_SECTOR_SIZE;
                    let lba = start_lba.saturating_add(verified_sectors as u32);
                    sptd_cmd(
                        h,
                        &[0x28, 0, (lba >> 24) as u8, (lba >> 16) as u8, (lba >> 8) as u8, lba as u8, 0, (batch >> 8) as u8, batch as u8, 0],
                        SCSI_IOCTL_DATA_IN,
                        &mut read_buf[..byte_len],
                        60,
                    )
                    .map_err(|e| format!("Verification read failed at LBA {lba}: {e}"))?;
                    let byte_start = (verified_sectors as usize) * OPTICAL_SECTOR_SIZE;
                    let avail = image_bytes.len().saturating_sub(byte_start).min(byte_len);
                    if read_buf[..avail] != image_bytes[byte_start..byte_start + avail] {
                        return Err(format!("Verification mismatch at LBA {lba}"));
                    }
                    verified_sectors += batch as u64;
                    on_progress("verifying", verified_sectors, total_sectors);
                }
            }
            Ok(OpticalBurnReceipt {
                device_path: device_path.to_path_buf(),
                profile_name: info.current_profile_name,
                start_lba,
                sectors_written: written_sectors,
                bytes_written: written_sectors * OPTICAL_SECTOR_SIZE as u64,
                finalized: params.finalize,
                verified: params.verify_after_burn && verified_sectors == total_sectors,
                verified_sectors,
            })
        })();
        // SAFETY: h is a valid Win32 handle opened above.
        unsafe { CloseHandle(h) };
        write_res
    }
}

/// Discover all physical optical burner devices exposed by the host OS.
pub fn discover_optical_burners() -> Vec<OpticalBurnerInfo> {
    platform::discover_optical_burners()
}

/// Probe a specific optical device path for live tray, media, and write capacity state.
pub fn probe_optical_burner(device_path: &std::path::Path) -> OpticalBurnerInfo {
    platform::probe_device(device_path)
}

/// Dispatch a real sector-level optical write to a physical optical burner device.
/// Returns a clear error without faking a burn if no device or writable media is present.
pub fn burn_image_to_device(
    device_path: &std::path::Path,
    image_bytes: &[u8],
    params: OpticalWriteParams,
    on_progress: impl FnMut(&str, u64, u64),
) -> Result<OpticalBurnReceipt, String> {
    platform::burn_image_to_device(device_path, image_bytes, params, on_progress)
}
