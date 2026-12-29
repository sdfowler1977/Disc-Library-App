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
/// Red Book Audio CD-DA raw PCM sector size (588 stereo 16-bit samples).
pub const CDDA_SECTOR_SIZE: usize = 2352;

/// Track entry for SCSI MMC-6 Session-At-Once (`SEND CUE SHEET`, 0x5D) Audio CD burning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CddaCueTrackEntry {
    pub track_number: u8,
    pub index00_frame: Option<u64>,
    pub index01_frame: u64,
    pub pregap_frames: u64,
}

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
    /// True when Red Book CD-Text R-W subchannel packs were actually transmitted
    /// into the physical CD Lead-In during an Audio CD-DA Session-At-Once burn.
    pub cdtext_written: bool,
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

/// Convert a Red Book frame count into pure binary MMC-6 `(MIN, SEC, FRAME)` bytes
/// (`0..=99`, `0..=59`, `0..=74`) per T10 SCSI MMC-6 §6.33 `SEND CUE SHEET (0x5D)`.
fn frames_to_mmc_msf(frames: u64) -> (u8, u8, u8) {
    let total_secs = frames / 75;
    let ff = (frames % 75) as u8;
    let mm = (total_secs / 60).min(99) as u8;
    let ss = (total_secs % 60) as u8;
    (mm, ss, ff)
}

/// Red Book / MMC-6 Session-At-Once LBA layout for an Audio CD burn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CddaSaoLayout {
    /// Total Track 1 pregap frames (>= 150 per Red Book), starting at LBA -150 (`00:00:00`).
    pub pregap_frames: i32,
    /// Signed LBA where Track 1 pregap begins (always `-150` in Red Book / MMC-6 SAO).
    pub pregap_start_lba: i32,
    /// LBA where BIN audio (`INDEX 01` of Track 1) begins (`(pregap_frames - 150) as u32`).
    pub audio_start_lba: u32,
    /// Physical Lead-In R-W span `(start_lba, sector_count)` ending at LBA `-151` (`-150 - start_lba`).
    pub leadin_rw_span: Option<(i32, usize)>,
    /// Program-area sectors consumed at LBA >= 0 (`audio_start_lba + total_bin_frames`).
    pub program_area_sectors: u64,
}

/// Compute the exact Red Book / MMC-6 SAO LBA layout for Audio CD burning.
///
/// Per IEC 60908 and T10 MMC-6 §6.33, Track 1 `INDEX 00` (`00:00:00`) is always anchored at
/// signed LBA `-150`, physical Lead-In always ends at LBA `-151` (`total_li = -150 - li_lba`),
/// Track 1 pregap spans `[-150, -150 + pregap_frames - 1]`, and Track 1 `INDEX 01` (BIN frame 0)
/// begins at LBA `(pregap_frames - 150)`.
pub fn compute_cdda_sao_layout(
    tracks: &[CddaCueTrackEntry],
    leadin_start_lba: Option<i32>,
    total_bin_frames: u64,
) -> CddaSaoLayout {
    let pregap_frames = tracks
        .first()
        .map_or(150u64, |t| t.pregap_frames.max(150))
        .min(i32::MAX as u64) as i32;
    let pregap_start_lba = -150i32;
    let audio_start_lba = (pregap_frames - 150) as u32;
    let leadin_rw_span = leadin_start_lba
        .filter(|&l| l < -150)
        .map(|li_lba| (li_lba, (-150 - li_lba) as usize));
    let program_area_sectors = u64::from(audio_start_lba).saturating_add(total_bin_frames);
    CddaSaoLayout {
        pregap_frames,
        pregap_start_lba,
        audio_start_lba,
        leadin_rw_span,
        program_area_sectors,
    }
}

/// Profile-specific SCSI MMC-6 `CLOSE TRACK/SESSION (0x5B)` finalization strategy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MmcFinalizePlan {
    /// Random-access rewritable / defect-managed media (`BD-RE`, `BD-R RRM`, `DVD-RAM`,
    /// `DVD-RW Restricted Overwrite`): no open track or session exists; `SYNCHRONIZE CACHE (0x35)`
    /// completes the write.
    SkipSyncOnly,
    /// `DVD+RW`: issue best-effort `CLOSE TRACK/SESSION` (Close Function `0x02`, stop background
    /// format / de-icing) and tolerate drive refusal when background format is idle.
    BestEffortStopFormat([u8; 10]),
    /// Sequential write-once / rewritable media: optional best-effort track close (`0x01`),
    /// followed by a required primary close/finalize CDB and optional fallback finalize CDB.
    CloseRequired {
        optional_close_track: Option<[u8; 10]>,
        primary_close: [u8; 10],
        fallback_close: Option<[u8; 10]>,
    },
}

/// Build the SCSI MMC-6 `CLOSE TRACK/SESSION (0x5B)` finalization plan for `profile_code`.
pub fn build_mmc_finalize_plan(profile_code: u16) -> MmcFinalizePlan {
    let close_cdb = |func: u8, track: u16| -> [u8; 10] {
        [
            0x5B,
            0x00,
            func,
            0x00,
            (track >> 8) as u8,
            track as u8,
            0x00,
            0x00,
            0x00,
            0x00,
        ]
    };
    match profile_code {
        // Random-access media without sequential tracks/sessions: rely on SYNCHRONIZE CACHE (0x35).
        0x0012 | 0x0013 | 0x0042 | 0x0043 => MmcFinalizePlan::SkipSyncOnly,
        // DVD+RW: best-effort stop background format (Close Function 0x02); tolerate idle rejection.
        0x001A => MmcFinalizePlan::BestEffortStopFormat(close_cdb(0x02, 0)),
        // CD-R / CD-RW and DVD-R / DVD-RW Sequential / DVD-R DL: close track then close session/border (0x02).
        0x0009 | 0x000A | 0x0011 | 0x0014 | 0x0015 | 0x0016 => MmcFinalizePlan::CloseRequired {
            optional_close_track: Some(close_cdb(0x01, 0x00FF)),
            primary_close: close_cdb(0x02, 0),
            fallback_close: None,
        },
        // DVD+R / DVD+R DL: Finalize Disc (0x06), falling back to minimal-radius Finalize (0x05).
        0x001B | 0x002B => MmcFinalizePlan::CloseRequired {
            optional_close_track: Some(close_cdb(0x01, 0x00FF)),
            primary_close: close_cdb(0x06, 0),
            fallback_close: Some(close_cdb(0x05, 0)),
        },
        // BD-R SRM: Finalize Disc minimal closure (0x05), falling back to full Finalize Disc (0x06).
        0x0041 => MmcFinalizePlan::CloseRequired {
            optional_close_track: Some(close_cdb(0x01, 0x00FF)),
            primary_close: close_cdb(0x05, 0),
            fallback_close: Some(close_cdb(0x06, 0)),
        },
        // Conservative default for unknown sequential profiles.
        _ => MmcFinalizePlan::CloseRequired {
            optional_close_track: Some(close_cdb(0x01, 0x00FF)),
            primary_close: close_cdb(0x02, 0),
            fallback_close: None,
        },
    }
}

/// Parse vendor, model, and revision ASCII fields from a standard 36-byte SCSI `INQUIRY` (`0x12`) response.
pub fn parse_scsi_inquiry(buf: &[u8]) -> (String, String, String) {
    if buf.len() < 36 {
        return (String::new(), String::new(), String::new());
    }
    let trim_ascii = |slice: &[u8]| -> String {
        String::from_utf8_lossy(slice)
            .chars()
            .filter(|c| !c.is_control())
            .collect::<String>()
            .trim()
            .to_owned()
    };
    (
        trim_ascii(&buf[8..16]),
        trim_ascii(&buf[16..32]),
        trim_ascii(&buf[32..36]),
    )
}

/// Parse a SCSI MMC-6 `GET CONFIGURATION` (`0x46`) response buffer:
/// - extracts the currently active profile code,
/// - populates `caps` from every entry in Feature `0x0000` (Profile List) plus the current profile,
/// - returns `(current_profile_code, supports_cd_mastering_sao_rw)` where the bool indicates
///   Feature `0x002E` advertises both `SAO` (`0x20`) and `R-W` (`0x01`) Lead-In CD-Text writing.
pub fn parse_mmc_get_configuration(buf: &[u8], caps: &mut BurnerCapabilities) -> (u16, bool) {
    if buf.len() < 8 {
        return (0, false);
    }
    let current = u16::from_be_bytes([buf[6], buf[7]]);
    apply_profile_capability(caps, current);
    let total = (u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize)
        .saturating_add(4)
        .min(buf.len());
    let mut pos = 8usize;
    let mut cd_mastering_sao_rw = false;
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
        } else if feature == 0x002E && pos + 5 <= end {
            // MMC-6 Feature 0x002E (CD Mastering) byte 4:
            // bit 5 (0x20) = SAO supported, bit 0 (0x01) = R-W subchannel in Lead-In supported.
            let flags = buf[pos + 4];
            if (flags & 0x20) != 0 && (flags & 0x01) != 0 {
                cd_mastering_sao_rw = true;
            }
        }
        if end <= pos {
            break;
        }
        pos = end;
    }
    (current, cd_mastering_sao_rw)
}

/// Parse `Last Session Lead-in Start Address` (bytes 16..20, MSF `[_, M, S, F]`) from a
/// SCSI MMC-6 `READ DISC INFORMATION` (`0x51`) response into a signed negative Lead-In start LBA.
/// Returns `None` if the drive reports an unset/invalid ATIP address or one not preceding `-150`.
pub fn parse_leadin_start_lba(disc_info_buf: &[u8]) -> Option<i32> {
    if disc_info_buf.len() < 20 {
        return None;
    }
    let m = disc_info_buf[17];
    let s = disc_info_buf[18];
    let f = disc_info_buf[19];
    // Standard ATIP Lead-In start MSF sits in 90:00:00..=99:59:74 (0xFF means unknown/not applicable).
    if !(90..=99).contains(&m) || s >= 60 || f >= 75 {
        return None;
    }
    let abs_frames = (i32::from(m) * 60 + i32::from(s)) * 75 + i32::from(f);
    let signed_lba = abs_frames - 450_150;
    if signed_lba < -150 {
        Some(signed_lba)
    } else {
        None
    }
}

/// Validate a binary Red Book `.cdt` payload (non-empty multiple of 18-byte CD-Text packs).
pub fn validate_cdtext_packs(cdtext_bytes: &[u8]) -> Result<Vec<[u8; 18]>, String> {
    if cdtext_bytes.is_empty() || cdtext_bytes.len() % 18 != 0 {
        return Err(format!(
            "Invalid CD-Text binary size {} (must be a non-empty multiple of 18 bytes)",
            cdtext_bytes.len()
        ));
    }
    let mut packs = Vec::with_capacity(cdtext_bytes.len() / 18);
    for chunk in cdtext_bytes.chunks_exact(18) {
        let mut pack = [0u8; 18];
        pack.copy_from_slice(chunk);
        packs.push(pack);
    }
    Ok(packs)
}

/// Expand one 18-byte CD-Text pack (144 bits) into 24 six-bit R-W subchannel symbols (`0x00..=0x3F`)
/// per IEC 60908 / MMC-6 Packed R-W subchannel encoding (`Data Form = 0x41`).
pub fn encode_cdtext_18_to_rw24(pack18: &[u8; 18]) -> [u8; 24] {
    let mut out = [0u8; 24];
    for g in 0..6 {
        let b0 = pack18[g * 3];
        let b1 = pack18[g * 3 + 1];
        let b2 = pack18[g * 3 + 2];
        out[g * 4] = (b0 >> 2) & 0x3F;
        out[g * 4 + 1] = ((b0 & 0x03) << 4) | ((b1 >> 4) & 0x0F);
        out[g * 4 + 2] = ((b1 & 0x0F) << 2) | ((b2 >> 6) & 0x03);
        out[g * 4 + 3] = b2 & 0x3F;
    }
    out
}

/// Inverse of [`encode_cdtext_18_to_rw24`]: reconstruct an 18-byte CD-Text pack from 24 six-bit R-W symbols.
pub fn decode_cdtext_rw24_to_18(rw24: &[u8; 24]) -> [u8; 18] {
    let mut out = [0u8; 18];
    for g in 0..6 {
        let s0 = rw24[g * 4] & 0x3F;
        let s1 = rw24[g * 4 + 1] & 0x3F;
        let s2 = rw24[g * 4 + 2] & 0x3F;
        let s3 = rw24[g * 4 + 3] & 0x3F;
        out[g * 3] = (s0 << 2) | (s1 >> 4);
        out[g * 3 + 1] = (s1 << 4) | (s2 >> 2);
        out[g * 3 + 2] = (s2 << 6) | s3;
    }
    out
}

/// Build one 96-byte Packed R-W Lead-In subchannel sector (4 × 24-byte CD-Text R-W packs,
/// cycling cleanly through `packs18` for MMC-6 `Data Form = 0x41` Lead-In `WRITE (10)`).
pub fn build_cdtext_leadin_rw_sector(packs18: &[[u8; 18]], sector_index: usize) -> [u8; 96] {
    let mut sector = [0u8; 96];
    if packs18.is_empty() {
        return sector;
    }
    for slot in 0..4 {
        let pack_idx = (sector_index * 4 + slot) % packs18.len();
        let rw24 = encode_cdtext_18_to_rw24(&packs18[pack_idx]);
        sector[slot * 24..(slot + 1) * 24].copy_from_slice(&rw24);
    }
    sector
}

/// Build a SCSI MMC-6 `MODE SELECT (10)` parameter list carrying Write Parameters Mode Page `0x05`
/// for optical data profiles that require it (CD-R, CD-RW, DVD-R, DVD-RW Sequential, DVD-R DL).
/// Returns `None` for profiles that use direct defect-managed writes without Mode Page `0x05`
/// (DVD+R, DVD+RW, DVD+R DL, DVD-RAM, DVD-RW Restricted, BD-R, BD-RE).
pub fn build_mmc_data_mode_page_05(profile_code: u16, finalize: bool) -> Option<[u8; 60]> {
    let (write_type, link_size) = match profile_code {
        // CD-R / CD-RW: Track-At-Once (0x01), Mode 1 2048-byte blocks.
        0x0009 | 0x000A => (0x01u8, 0x00u8),
        // DVD-R / DVD-RW Sequential / DVD-R DL: Incremental (0x00) with 16-sector DVD ECC link size.
        0x0011 | 0x0014 | 0x0015 | 0x0016 => (0x00u8, 0x10u8),
        _ => return None,
    };
    let mut buf = [0u8; 60];
    // 8-byte MODE SELECT (10) header + 52-byte Write Parameters Mode Page (0x05, length 0x32).
    buf[8] = 0x05;
    buf[9] = 0x32;
    buf[10] = 0x40 | (write_type & 0x0F); // BUFE=1 (buffer underrun protection) | Write Type
    buf[11] = if finalize { 0x04 } else { 0xC4 }; // Track Mode=4 (data), Multi-Session=11b when open
    buf[12] = 0x08; // Data Block Type = 8 (Mode 1, 2048 bytes/sector)
    buf[13] = link_size;
    buf[16] = 0x00; // Session Format = CD-ROM / DVD data
    Some(buf)
}

pub fn build_mmc_sao_mode_page_05(finalize: bool) -> [u8; 60] {
    let mut buf = [0u8; 60];
    // 8-byte MODE SELECT (10) parameter list header
    // Followed by 52-byte Write Parameters Mode Page (0x05, length 0x32)
    buf[8] = 0x05;
    buf[9] = 0x32;
    buf[10] = 0x42; // BUFE=1 (buffer underrun protection), write_type=0x02 (Session-At-Once)
    buf[11] = if finalize { 0x00 } else { 0xC0 }; // multi-session bits when leaving disc open
    buf[12] = 0x00; // Data Block Type = 0 (Raw 2352-byte CD-DA)
    buf
}

pub fn build_mmc_sao_cue_sheet(
    tracks: &[CddaCueTrackEntry],
    total_bin_frames: u64,
    has_cdtext: bool,
) -> Vec<u8> {
    let leadin_offset = tracks.first().map_or(150, |t| t.pregap_frames.max(150));
    let mut cue = Vec::with_capacity((tracks.len() * 2 + 2) * 8);
    // Lead-in descriptor (Track 00, Index 00):
    // 0x41 = Drive generates main data, host transmits 96-byte Packed R-W CD-Text Lead-In sectors.
    // 0x01 = Drive generates Lead-In with zero R-W subchannel.
    let leadin_form = if has_cdtext { 0x41 } else { 0x01 };
    cue.extend_from_slice(&[0x01, 0x00, 0x00, leadin_form, 0x00, 0x00, 0x00, 0x00]);

    for (i, tr) in tracks.iter().enumerate() {
        // Per T10 SCSI MMC-6 §6.33 SEND CUE SHEET, TNO and MIN/SEC/FRAME are pure binary (hex), not BCD.
        let tno = tr.track_number;
        if i == 0 {
            // Track 1 pregap starts at 00:00:00 (LBA -150) in SAO disc time
            cue.extend_from_slice(&[0x01, tno, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
        } else if let Some(idx00) = tr.index00_frame {
            let (m, s, f) = frames_to_mmc_msf(leadin_offset + idx00);
            cue.extend_from_slice(&[0x01, tno, 0x00, 0x00, 0x00, m, s, f]);
        }
        let (m, s, f) = frames_to_mmc_msf(leadin_offset + tr.index01_frame);
        cue.extend_from_slice(&[0x01, tno, 0x01, 0x00, 0x00, m, s, f]);
    }

    // Lead-out descriptor (Track 0xAA, Index 01)
    let (lm, ls, lf) = frames_to_mmc_msf(leadin_offset + total_bin_frames);
    cue.extend_from_slice(&[0x01, 0xAA, 0x01, 0x01, 0x00, lm, ls, lf]);
    cue
}

#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use std::ffi::{c_int, c_uchar, c_uint, c_ulong, c_ushort, c_void};
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Seek, SeekFrom};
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

    fn query_mmc_profile(file: &File, caps: &mut BurnerCapabilities) -> (u16, bool) {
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
            return (0, false);
        }
        parse_mmc_get_configuration(&buf, caps)
    }

    fn query_disc_info(file: &File) -> Option<(DiscRecordStatus, bool, u16, Option<i32>)> {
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
        let leadin_start_lba = parse_leadin_start_lba(&buf);
        Some((status, erasable, sessions, leadin_start_lba))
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
        let sys_dev = PathBuf::from("/sys/class/block")
            .join(dev_name)
            .join("device");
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
        let (current_profile_code, _) = query_mmc_profile(&file, &mut capabilities);
        let current_profile_name = profile_name(current_profile_code).to_owned();

        let (disc_status, erasable, sessions, _) = if tray_state == DriveTrayState::DiscPresent {
            query_disc_info(&file).unwrap_or((DiscRecordStatus::Unknown, false, 0, None))
        } else {
            (DiscRecordStatus::Unknown, false, 0, None)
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
        image_path: &Path,
        params: OpticalWriteParams,
        mut on_progress: impl FnMut(&str, u64, u64),
    ) -> Result<OpticalBurnReceipt, String> {
        let mut image_file = File::open(image_path)
            .map_err(|e| format!("Cannot open disc image {}: {e}", image_path.display()))?;
        let image_len = image_file
            .metadata()
            .map_err(|e| format!("Cannot inspect disc image {}: {e}", image_path.display()))?
            .len();
        if image_len == 0 {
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

        let total_sectors = image_len.div_ceil(OPTICAL_SECTOR_SIZE as u64);
        if info.free_sectors > 0 && total_sectors > info.free_sectors {
            return Err(format!(
                "Image requires {total_sectors} sectors but {} has only {} free sectors",
                device_path.display(),
                info.free_sectors
            ));
        }
        let start_lba = params.start_lba.or(info.next_writable_lba).unwrap_or(0);

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(O_NONBLOCK)
            .open(device_path)
            .map_err(|e| format!("Cannot open {} for writing: {e}", device_path.display()))?;

        // 1. TEST UNIT READY
        sg_cmd(
            &file,
            &[0x00, 0, 0, 0, 0, 0],
            SG_DXFER_NONE,
            &mut [],
            10_000,
        )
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

        // 2b. Configure MMC-6 Write Parameters Mode Page 0x05 for sequential CD-R/RW and DVD-R/RW profiles.
        if let Some(mut mode_page) =
            build_mmc_data_mode_page_05(info.current_profile_code, params.finalize)
        {
            let mode_len = mode_page.len() as u16;
            let mode_cdb = [
                0x55,
                0x10,
                0,
                0,
                0,
                0,
                0,
                (mode_len >> 8) as u8,
                mode_len as u8,
                0,
            ];
            sg_cmd(&file, &mode_cdb, SG_DXFER_TO_DEV, &mut mode_page, 15_000).map_err(|e| {
                format!("Configure optical data write parameters (Mode Page 0x05) failed: {e}")
            })?;
        }

        // 3. Stream sectors directly from disk via SCSI WRITE (10) in bounded 32-sector chunks (64 KiB)
        const CHUNK_SECTORS: usize = 32;
        let mut written_sectors = 0u64;
        let mut padded_chunk = vec![0u8; CHUNK_SECTORS * OPTICAL_SECTOR_SIZE];
        while written_sectors < total_sectors {
            let batch = ((total_sectors - written_sectors) as usize).min(CHUNK_SECTORS);
            let byte_start = written_sectors * OPTICAL_SECTOR_SIZE as u64;
            let byte_len = batch * OPTICAL_SECTOR_SIZE;
            padded_chunk[..byte_len].fill(0);
            let avail = image_len.saturating_sub(byte_start).min(byte_len as u64) as usize;
            if avail > 0 {
                image_file
                    .read_exact(&mut padded_chunk[..avail])
                    .map_err(|e| format!("Failed reading disc image at byte {byte_start}: {e}"))?;
            }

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

        // 5. CLOSE TRACK / SESSION / FINALIZE (profile-aware per SCSI MMC-6 §6.4)
        if params.finalize {
            on_progress("finalizing", total_sectors, total_sectors);
            match build_mmc_finalize_plan(info.current_profile_code) {
                MmcFinalizePlan::SkipSyncOnly => {}
                MmcFinalizePlan::BestEffortStopFormat(cdb) => {
                    let _ = sg_cmd(&file, &cdb, SG_DXFER_NONE, &mut [], 180_000);
                }
                MmcFinalizePlan::CloseRequired {
                    optional_close_track,
                    primary_close,
                    fallback_close,
                } => {
                    if let Some(track_cdb) = optional_close_track {
                        let _ = sg_cmd(&file, &track_cdb, SG_DXFER_NONE, &mut [], 180_000);
                    }
                    if let Err(primary_err) =
                        sg_cmd(&file, &primary_close, SG_DXFER_NONE, &mut [], 180_000)
                    {
                        if let Some(fb_cdb) = fallback_close {
                            sg_cmd(&file, &fb_cdb, SG_DXFER_NONE, &mut [], 180_000).map_err(
                                |fb_err| {
                                    format!(
                                        "Disc finalization failed (primary: {primary_err}; fallback: {fb_err})"
                                    )
                                },
                            )?;
                        } else {
                            return Err(format!("Disc finalization failed: {primary_err}"));
                        }
                    }
                }
            }
        }

        // 6. Optional streaming read-back verification (bounded 64 KiB comparison window)
        let mut verified_sectors = 0u64;
        if params.verify_after_burn {
            image_file
                .seek(SeekFrom::Start(0))
                .map_err(|e| format!("Cannot rewind disc image for verification: {e}"))?;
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
                let byte_start = verified_sectors * OPTICAL_SECTOR_SIZE as u64;
                let avail = image_len.saturating_sub(byte_start).min(byte_len as u64) as usize;
                if avail > 0 {
                    image_file
                        .read_exact(&mut padded_chunk[..avail])
                        .map_err(|e| {
                            format!(
                                "Failed reading disc image during verify at byte {byte_start}: {e}"
                            )
                        })?;
                    if read_buf[..avail] != padded_chunk[..avail] {
                        return Err(format!(
                            "Verification mismatch at LBA {lba}: burned disc bytes differ from mastered image"
                        ));
                    }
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
            cdtext_written: false,
        })
    }

    pub fn burn_cdda_to_device(
        device_path: &Path,
        bin_path: &Path,
        tracks: &[CddaCueTrackEntry],
        cdtext_bytes: Option<&[u8]>,
        params: OpticalWriteParams,
        mut on_progress: impl FnMut(&str, u64, u64),
    ) -> Result<OpticalBurnReceipt, String> {
        let mut bin_file = File::open(bin_path)
            .map_err(|e| format!("Cannot open Audio CD BIN {}: {e}", bin_path.display()))?;
        let bin_len = bin_file
            .metadata()
            .map_err(|e| format!("Cannot inspect Audio CD BIN {}: {e}", bin_path.display()))?
            .len();
        if bin_len == 0 || bin_len % CDDA_SECTOR_SIZE as u64 != 0 {
            return Err("Refusing to burn invalid or misaligned CD-DA PCM image".to_owned());
        }
        if tracks.is_empty() || tracks.len() > 99 {
            return Err("Red Book Audio CD burn requires between 1 and 99 tracks".to_owned());
        }
        let cdt_packs = match cdtext_bytes {
            Some(bytes) if !bytes.is_empty() => Some(validate_cdtext_packs(bytes)?),
            _ => None,
        };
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
                "No writable CD-R/CD-RW in {}: {}",
                device_path.display(),
                info.status_note
            ));
        }
        if !matches!(info.current_profile_code, 0x0009 | 0x000A) || !info.disc_status.is_writable()
        {
            return Err(format!(
                "Audio CD-DA burning requires writable CD-R or CD-RW media in {} (found {}, status: {})",
                device_path.display(),
                info.current_profile_name,
                info.disc_status.as_str()
            ));
        }

        let total_frames = bin_len / CDDA_SECTOR_SIZE as u64;
        let prelim_layout = compute_cdda_sao_layout(tracks, None, total_frames);
        if info.free_sectors > 0 && prelim_layout.program_area_sectors > info.free_sectors {
            return Err(format!(
                "Audio CD requires {} program sectors but {} has only {} free sectors",
                prelim_layout.program_area_sectors,
                device_path.display(),
                info.free_sectors
            ));
        }

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(O_NONBLOCK)
            .open(device_path)
            .map_err(|e| {
                format!(
                    "Cannot open {} for Audio CD burn: {e}",
                    device_path.display()
                )
            })?;

        sg_cmd(
            &file,
            &[0x00, 0, 0, 0, 0, 0],
            SG_DXFER_NONE,
            &mut [],
            10_000,
        )
        .map_err(|e| format!("Optical drive not ready: {e}"))?;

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

        // Query Feature 0x002E (SAO + R-W CD-Text Lead-In capability) and ATIP Lead-In start LBA.
        let mut probe_caps = BurnerCapabilities::default();
        let (_, supports_cdtext_rw) = query_mmc_profile(&file, &mut probe_caps);
        let leadin_start_lba = query_disc_info(&file).and_then(|(_, _, _, lba)| lba);
        let layout = compute_cdda_sao_layout(tracks, leadin_start_lba, total_frames);

        // Configure Write Parameters Mode Page (0x05) for SAO Raw 2352-byte CD-DA.
        let mut mode_page = build_mmc_sao_mode_page_05(params.finalize);
        let mode_len = mode_page.len() as u16;
        let mode_cdb = [
            0x55,
            0x10,
            0,
            0,
            0,
            0,
            0,
            (mode_len >> 8) as u8,
            mode_len as u8,
            0,
        ];
        sg_cmd(&file, &mode_cdb, SG_DXFER_TO_DEV, &mut mode_page, 15_000)
            .map_err(|e| format!("Configure CD-DA SAO write mode failed: {e}"))?;

        // Only advertise Lead-In Data Form 0x41 when the drive supports R-W Lead-In CD-Text,
        // reports a valid ATIP Lead-In start LBA (< -150), and accepts SEND CUE SHEET with 0x41.
        let mut cdtext_written = false;
        let send_cue_with_flag = |with_cdtext: bool| -> io::Result<()> {
            let mut cue_sheet = build_mmc_sao_cue_sheet(tracks, total_frames, with_cdtext);
            let cue_len = cue_sheet.len() as u32;
            let cue_cdb = [
                0x5D,
                0,
                0,
                0,
                0,
                0,
                (cue_len >> 16) as u8,
                (cue_len >> 8) as u8,
                cue_len as u8,
                0,
            ];
            sg_cmd(&file, &cue_cdb, SG_DXFER_TO_DEV, &mut cue_sheet, 30_000)
        };

        let mut active_cdtext_leadin: Option<(i32, usize, &[[u8; 18]])> = None;
        if let (Some(packs), true, Some((li_lba, total_li))) = (
            cdt_packs.as_deref(),
            supports_cdtext_rw,
            layout.leadin_rw_span,
        ) {
            if send_cue_with_flag(true).is_ok() {
                active_cdtext_leadin = Some((li_lba, total_li, packs));
            } else {
                send_cue_with_flag(false).map_err(|e| format!("SEND CUE SHEET failed: {e}"))?;
            }
        } else {
            send_cue_with_flag(false).map_err(|e| format!("SEND CUE SHEET failed: {e}"))?;
        }

        // When Data Form 0x41 was accepted, transmit the exact 96-byte Packed R-W CD-Text Lead-In
        // sectors from `li_lba` up to `-151` (`-150 - li_lba` sectors) before Track 1 pregap.
        if let Some((li_lba, total_li, packs)) = active_cdtext_leadin {
            const CDTEXT_CHUNK_SECTORS: usize = 256; // 256 * 96 = 24,576 bytes
            let mut rw_buf = vec![0u8; CDTEXT_CHUNK_SECTORS * 96];
            let mut done = 0usize;
            while done < total_li {
                let batch = (total_li - done).min(CDTEXT_CHUNK_SECTORS);
                for i in 0..batch {
                    let sec = build_cdtext_leadin_rw_sector(packs, done + i);
                    rw_buf[i * 96..(i + 1) * 96].copy_from_slice(&sec);
                }
                let lba_u32 = (li_lba + done as i32) as u32;
                let write_cdb = [
                    0x2A,
                    0x00,
                    (lba_u32 >> 24) as u8,
                    (lba_u32 >> 16) as u8,
                    (lba_u32 >> 8) as u8,
                    lba_u32 as u8,
                    0x00,
                    (batch >> 8) as u8,
                    batch as u8,
                    0x00,
                ];
                sg_cmd(
                    &file,
                    &write_cdb,
                    SG_DXFER_TO_DEV,
                    &mut rw_buf[..batch * 96],
                    60_000,
                )
                .map_err(|e| format!("CD-Text Lead-In R-W write failed at LBA {lba_u32}: {e}"))?;
                done += batch;
                on_progress("writing_cdtext", done as u64, total_li as u64);
            }
            cdtext_written = true;
        }

        // Write Track 1 pregap silence starting at Red Book/MMC-6 LBA -150 (`00:00:00`) for
        // `layout.pregap_frames` frames (splitting cleanly at LBA 0 when pregap > 150).
        const CHUNK_FRAMES: usize = 27; // 27 * 2352 = 63,504 bytes (< 64 KiB)
        let mut zero_buf = vec![0u8; CHUNK_FRAMES * CDDA_SECTOR_SIZE];
        let mut pg_done = 0i32;
        while pg_done < layout.pregap_frames {
            let start_signed = layout.pregap_start_lba + pg_done;
            let max_chunk = if start_signed < 0 {
                ((-start_signed) as usize).min(CHUNK_FRAMES)
            } else {
                CHUNK_FRAMES
            };
            let batch = ((layout.pregap_frames - pg_done) as usize).min(max_chunk);
            let lba_u32 = start_signed as u32;
            let write_cdb = [
                0x2A,
                0x00,
                (lba_u32 >> 24) as u8,
                (lba_u32 >> 16) as u8,
                (lba_u32 >> 8) as u8,
                lba_u32 as u8,
                0x00,
                (batch >> 8) as u8,
                batch as u8,
                0x00,
            ];
            sg_cmd(
                &file,
                &write_cdb,
                SG_DXFER_TO_DEV,
                &mut zero_buf[..batch * CDDA_SECTOR_SIZE],
                60_000,
            )
            .map_err(|e| format!("CD-DA pregap write failed: {e}"))?;
            pg_done += batch as i32;
        }

        // Stream 2352-byte Red Book audio frames directly from disk starting at `layout.audio_start_lba`.
        let mut written_frames = 0u64;
        let mut chunk_buf = vec![0u8; CHUNK_FRAMES * CDDA_SECTOR_SIZE];
        while written_frames < total_frames {
            let batch = ((total_frames - written_frames) as usize).min(CHUNK_FRAMES);
            let byte_len = batch * CDDA_SECTOR_SIZE;
            bin_file
                .read_exact(&mut chunk_buf[..byte_len])
                .map_err(|e| {
                    format!("Failed reading Audio CD BIN at frame {written_frames}: {e}")
                })?;
            let lba = layout.audio_start_lba.saturating_add(written_frames as u32);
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
                &mut chunk_buf[..byte_len],
                60_000,
            )
            .map_err(|e| format!("CD-DA write failed at frame {lba}: {e}"))?;
            written_frames += batch as u64;
            on_progress("writing_cdda", written_frames, total_frames);
        }

        on_progress("flushing", total_frames, total_frames);
        sg_cmd(
            &file,
            &[0x35, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            SG_DXFER_NONE,
            &mut [],
            120_000,
        )
        .map_err(|e| format!("Synchronize cache failed: {e}"))?;

        if params.finalize {
            on_progress("finalizing", total_frames, total_frames);
            sg_cmd(
                &file,
                &[0x5B, 0, 0x02, 0, 0, 0, 0, 0, 0, 0],
                SG_DXFER_NONE,
                &mut [],
                180_000,
            )
            .map_err(|e| format!("Audio CD session finalization failed: {e}"))?;
        }

        let mut verified_frames = 0u64;
        if params.verify_after_burn {
            bin_file
                .seek(SeekFrom::Start(0))
                .map_err(|e| format!("Cannot rewind Audio CD BIN for verification: {e}"))?;
            let mut read_buf = vec![0u8; CHUNK_FRAMES * CDDA_SECTOR_SIZE];
            while verified_frames < total_frames {
                let batch = ((total_frames - verified_frames) as usize).min(CHUNK_FRAMES);
                let byte_len = batch * CDDA_SECTOR_SIZE;
                let lba = layout
                    .audio_start_lba
                    .saturating_add(verified_frames as u32);
                // SCSI MMC-6 READ CD (0xBE): expected sector type 001b (CD-DA = 0x04), main channel user data (0x10).
                let read_cd_cdb = [
                    0xBE,
                    0x04,
                    (lba >> 24) as u8,
                    (lba >> 16) as u8,
                    (lba >> 8) as u8,
                    lba as u8,
                    (batch >> 16) as u8,
                    (batch >> 8) as u8,
                    batch as u8,
                    0x10,
                    0x00,
                    0x00,
                ];
                sg_cmd(
                    &file,
                    &read_cd_cdb,
                    SG_DXFER_FROM_DEV,
                    &mut read_buf[..byte_len],
                    60_000,
                )
                .map_err(|e| format!("Audio CD verification read failed at frame {lba}: {e}"))?;
                bin_file
                    .read_exact(&mut chunk_buf[..byte_len])
                    .map_err(|e| {
                        format!("Failed reading Audio CD BIN during verify at frame {lba}: {e}")
                    })?;
                if read_buf[..byte_len] != chunk_buf[..byte_len] {
                    return Err(format!(
                        "Audio CD verification mismatch at frame {lba}: burned PCM differs from mastered BIN"
                    ));
                }
                verified_frames += batch as u64;
                on_progress("verifying_cdda", verified_frames, total_frames);
            }
        }

        Ok(OpticalBurnReceipt {
            device_path: device_path.to_path_buf(),
            profile_name: info.current_profile_name,
            start_lba: layout.audio_start_lba,
            sectors_written: written_frames,
            bytes_written: written_frames * CDDA_SECTOR_SIZE as u64,
            finalized: params.finalize,
            verified: params.verify_after_burn && verified_frames == total_frames,
            verified_sectors: verified_frames,
            cdtext_written,
        })
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::ffi::OsStr;
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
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
    const FSCTL_LOCK_VOLUME: u32 = 0x0009_0018;
    const FSCTL_UNLOCK_VOLUME: u32 = 0x0009_001C;
    const FSCTL_DISMOUNT_VOLUME: u32 = 0x0009_0020;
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
    use crate::win_kernel::CloseHandle;

    /// RAII guard for a Windows optical volume handle that locks & dismounts the
    /// filesystem before raw SPTD writes and unlocks + closes on drop.
    struct WinVolumeGuard {
        handle: Handle,
        locked: bool,
    }

    impl WinVolumeGuard {
        fn open_for_write(device_path: &Path) -> Result<Self, String> {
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
                return Err(format!(
                    "Cannot open {}: {}",
                    device_path.display(),
                    io::Error::last_os_error()
                ));
            }
            let mut guard = Self {
                handle: h,
                locked: false,
            };
            let mut returned = 0u32;
            // SAFETY: guard.handle is a valid Win32 volume handle; FSCTL_LOCK_VOLUME takes no buffers.
            let lock_ok = unsafe {
                DeviceIoControl(
                    guard.handle,
                    FSCTL_LOCK_VOLUME,
                    std::ptr::null(),
                    0,
                    std::ptr::null_mut(),
                    0,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if lock_ok != 0 {
                guard.locked = true;
                // SAFETY: guard.handle is locked; FSCTL_DISMOUNT_VOLUME takes no buffers.
                let _ = unsafe {
                    DeviceIoControl(
                        guard.handle,
                        FSCTL_DISMOUNT_VOLUME,
                        std::ptr::null(),
                        0,
                        std::ptr::null_mut(),
                        0,
                        &mut returned,
                        std::ptr::null_mut(),
                    )
                };
            } else {
                let err = io::Error::last_os_error();
                if matches!(err.raw_os_error(), Some(5 | 32 | 33)) {
                    return Err(format!(
                        "Cannot lock optical volume {} for burning (drive in use): {err}",
                        device_path.display()
                    ));
                }
            }
            Ok(guard)
        }
    }

    impl Drop for WinVolumeGuard {
        fn drop(&mut self) {
            if self.locked {
                let mut returned = 0u32;
                // SAFETY: self.handle is valid and currently locked.
                unsafe {
                    DeviceIoControl(
                        self.handle,
                        FSCTL_UNLOCK_VOLUME,
                        std::ptr::null(),
                        0,
                        std::ptr::null_mut(),
                        0,
                        &mut returned,
                        std::ptr::null_mut(),
                    );
                }
            }
            // SAFETY: self.handle is closed exactly once on drop.
            unsafe {
                CloseHandle(self.handle as *mut std::ffi::c_void);
            }
        }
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

    fn query_mmc_profile(handle: Handle, caps: &mut BurnerCapabilities) -> (u16, bool) {
        let mut cfg = [0u8; 512];
        if sptd_cmd(
            handle,
            &[
                0x46,
                0,
                0,
                0,
                0,
                0,
                0,
                (cfg.len() >> 8) as u8,
                cfg.len() as u8,
                0,
            ],
            SCSI_IOCTL_DATA_IN,
            &mut cfg,
            10,
        )
        .is_err()
        {
            return (0, false);
        }
        parse_mmc_get_configuration(&cfg, caps)
    }

    fn query_disc_info(handle: Handle) -> Option<(DiscRecordStatus, bool, u16, Option<i32>)> {
        let mut disc_buf = [0u8; 34];
        sptd_cmd(
            handle,
            &[0x51, 0, 0, 0, 0, 0, 0, 0, disc_buf.len() as u8, 0],
            SCSI_IOCTL_DATA_IN,
            &mut disc_buf,
            10,
        )
        .ok()?;
        let st = match disc_buf[2] & 0x03 {
            0 => DiscRecordStatus::Blank,
            1 => DiscRecordStatus::Appendable,
            2 => DiscRecordStatus::Finalized,
            3 => DiscRecordStatus::RewritableRandom,
            _ => DiscRecordStatus::Unknown,
        };
        let erasable = (disc_buf[2] & 0x10) != 0;
        let sessions = u16::from(disc_buf[4]) | (u16::from(disc_buf[9]) << 8);
        let leadin_start_lba = parse_leadin_start_lba(&disc_buf);
        Some((st, erasable, sessions, leadin_start_lba))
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
                status_note: format!(
                    "Cannot open {}: {}",
                    device_path.display(),
                    io::Error::last_os_error()
                ),
            };
        }
        // SCSI INQUIRY (0x12) for vendor / model / revision strings.
        let mut inq = [0u8; 36];
        let (vendor, model, revision) = if sptd_cmd(
            h,
            &[0x12, 0, 0, 0, inq.len() as u8, 0],
            SCSI_IOCTL_DATA_IN,
            &mut inq,
            10,
        )
        .is_ok()
        {
            parse_scsi_inquiry(&inq)
        } else {
            (String::new(), String::new(), String::new())
        };

        let mut caps = BurnerCapabilities::default();
        let (profile_code, _) = query_mmc_profile(h, &mut caps);
        let ready = sptd_cmd(
            h,
            &[0x00, 0, 0, 0, 0, 0],
            SCSI_IOCTL_DATA_UNSPECIFIED,
            &mut [],
            5,
        )
        .is_ok();
        let tray_state = if ready {
            DriveTrayState::DiscPresent
        } else {
            DriveTrayState::NoDisc
        };
        let (disc_status, erasable, sessions, _) = if ready {
            query_disc_info(h).unwrap_or((DiscRecordStatus::Unknown, false, 0, None))
        } else {
            (DiscRecordStatus::Unknown, false, 0, None)
        };
        let mut trk = [0u8; 36];
        let (next_writable_lba, free_sectors) = if ready
            && (sptd_cmd(
                h,
                &[0x52, 1, 0, 0, 0, 0xFF, 0, 0, 36, 0],
                SCSI_IOCTL_DATA_IN,
                &mut trk,
                10,
            )
            .is_ok()
                || sptd_cmd(
                    h,
                    &[0x52, 1, 0, 0, 0, 0x01, 0, 0, 36, 0],
                    SCSI_IOCTL_DATA_IN,
                    &mut trk,
                    10,
                )
                .is_ok())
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
        // SAFETY: h is a valid Win32 handle opened above.
        unsafe { CloseHandle(h as *mut std::ffi::c_void) };
        let prof_name = profile_name(profile_code).to_owned();
        OpticalBurnerInfo {
            device_path: device_path.to_path_buf(),
            vendor,
            model,
            revision,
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
                if disc_status.is_writable() && profile_is_writable(profile_code) {
                    format!(
                        "Writable {prof_name} ({}, {free_sectors} free sectors)",
                        disc_status.as_str()
                    )
                } else {
                    format!("Non-writable {prof_name} ({})", disc_status.as_str())
                }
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
        image_path: &Path,
        params: OpticalWriteParams,
        mut on_progress: impl FnMut(&str, u64, u64),
    ) -> Result<OpticalBurnReceipt, String> {
        let mut image_file = File::open(image_path)
            .map_err(|e| format!("Cannot open disc image {}: {e}", image_path.display()))?;
        let image_len = image_file
            .metadata()
            .map_err(|e| format!("Cannot inspect disc image {}: {e}", image_path.display()))?
            .len();
        if image_len == 0 {
            return Err("Refusing to burn an empty disc image".to_owned());
        }
        let info = probe_device(device_path);
        if !info.accessible || info.tray_state != DriveTrayState::DiscPresent {
            return Err(format!(
                "No writable disc in {}: {}",
                device_path.display(),
                info.status_note
            ));
        }
        if !profile_is_writable(info.current_profile_code) || !info.disc_status.is_writable() {
            return Err(format!(
                "Inserted media in {} is not writable ({})",
                device_path.display(),
                info.current_profile_name
            ));
        }
        let total_sectors = image_len.div_ceil(OPTICAL_SECTOR_SIZE as u64);
        if info.free_sectors > 0 && total_sectors > info.free_sectors {
            return Err(format!(
                "Image requires {total_sectors} sectors but {} has only {} free sectors",
                device_path.display(),
                info.free_sectors
            ));
        }
        let start_lba = params.start_lba.or(info.next_writable_lba).unwrap_or(0);
        let guard = WinVolumeGuard::open_for_write(device_path)?;
        let h = guard.handle;

        let write_kbps = speed_kbps_for_profile(info.current_profile_code, params.write_speed_x);
        let _ = sptd_cmd(
            h,
            &[
                0xBB,
                0,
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
            ],
            SCSI_IOCTL_DATA_UNSPECIFIED,
            &mut [],
            10,
        );

        if let Some(mut mode_page) =
            build_mmc_data_mode_page_05(info.current_profile_code, params.finalize)
        {
            let mode_len = mode_page.len() as u16;
            sptd_cmd(
                h,
                &[
                    0x55,
                    0x10,
                    0,
                    0,
                    0,
                    0,
                    0,
                    (mode_len >> 8) as u8,
                    mode_len as u8,
                    0,
                ],
                SCSI_IOCTL_DATA_OUT,
                &mut mode_page,
                15,
            )
            .map_err(|e| {
                format!("Configure optical data write parameters (Mode Page 0x05) failed: {e}")
            })?;
        }

        const CHUNK_SECTORS: usize = 32;
        let mut written_sectors = 0u64;
        let mut padded = vec![0u8; CHUNK_SECTORS * OPTICAL_SECTOR_SIZE];
        while written_sectors < total_sectors {
            let batch = ((total_sectors - written_sectors) as usize).min(CHUNK_SECTORS);
            let byte_start = written_sectors * OPTICAL_SECTOR_SIZE as u64;
            let byte_len = batch * OPTICAL_SECTOR_SIZE;
            padded[..byte_len].fill(0);
            let avail = image_len.saturating_sub(byte_start).min(byte_len as u64) as usize;
            if avail > 0 {
                image_file
                    .read_exact(&mut padded[..avail])
                    .map_err(|e| format!("Failed reading disc image at byte {byte_start}: {e}"))?;
            }
            let lba = start_lba.saturating_add(written_sectors as u32);
            sptd_cmd(
                h,
                &[
                    0x2A,
                    0,
                    (lba >> 24) as u8,
                    (lba >> 16) as u8,
                    (lba >> 8) as u8,
                    lba as u8,
                    0,
                    (batch >> 8) as u8,
                    batch as u8,
                    0,
                ],
                SCSI_IOCTL_DATA_OUT,
                &mut padded[..byte_len],
                60,
            )
            .map_err(|e| format!("Write failed at LBA {lba}: {e}"))?;
            written_sectors += batch as u64;
            on_progress("writing", written_sectors, total_sectors);
        }
        sptd_cmd(
            h,
            &[0x35, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            SCSI_IOCTL_DATA_UNSPECIFIED,
            &mut [],
            120,
        )
        .map_err(|e| format!("Synchronize cache failed: {e}"))?;
        if params.finalize {
            on_progress("finalizing", total_sectors, total_sectors);
            match build_mmc_finalize_plan(info.current_profile_code) {
                MmcFinalizePlan::SkipSyncOnly => {}
                MmcFinalizePlan::BestEffortStopFormat(cdb) => {
                    let _ = sptd_cmd(h, &cdb, SCSI_IOCTL_DATA_UNSPECIFIED, &mut [], 180);
                }
                MmcFinalizePlan::CloseRequired {
                    optional_close_track,
                    primary_close,
                    fallback_close,
                } => {
                    if let Some(track_cdb) = optional_close_track {
                        let _ = sptd_cmd(h, &track_cdb, SCSI_IOCTL_DATA_UNSPECIFIED, &mut [], 180);
                    }
                    if let Err(primary_err) =
                        sptd_cmd(h, &primary_close, SCSI_IOCTL_DATA_UNSPECIFIED, &mut [], 180)
                    {
                        if let Some(fb_cdb) = fallback_close {
                            sptd_cmd(h, &fb_cdb, SCSI_IOCTL_DATA_UNSPECIFIED, &mut [], 180)
                                .map_err(|fb_err| {
                                    format!(
                                        "Finalization failed (primary: {primary_err}; fallback: {fb_err})"
                                    )
                                })?;
                        } else {
                            return Err(format!("Finalization failed: {primary_err}"));
                        }
                    }
                }
            }
        }
        let mut verified_sectors = 0u64;
        if params.verify_after_burn {
            image_file
                .seek(SeekFrom::Start(0))
                .map_err(|e| format!("Cannot rewind disc image for verification: {e}"))?;
            let mut read_buf = vec![0u8; CHUNK_SECTORS * OPTICAL_SECTOR_SIZE];
            while verified_sectors < total_sectors {
                let batch = ((total_sectors - verified_sectors) as usize).min(CHUNK_SECTORS);
                let byte_len = batch * OPTICAL_SECTOR_SIZE;
                let lba = start_lba.saturating_add(verified_sectors as u32);
                sptd_cmd(
                    h,
                    &[
                        0x28,
                        0,
                        (lba >> 24) as u8,
                        (lba >> 16) as u8,
                        (lba >> 8) as u8,
                        lba as u8,
                        0,
                        (batch >> 8) as u8,
                        batch as u8,
                        0,
                    ],
                    SCSI_IOCTL_DATA_IN,
                    &mut read_buf[..byte_len],
                    60,
                )
                .map_err(|e| format!("Verification read failed at LBA {lba}: {e}"))?;
                let byte_start = verified_sectors * OPTICAL_SECTOR_SIZE as u64;
                let avail = image_len.saturating_sub(byte_start).min(byte_len as u64) as usize;
                if avail > 0 {
                    image_file.read_exact(&mut padded[..avail]).map_err(|e| {
                        format!("Failed reading disc image during verify at byte {byte_start}: {e}")
                    })?;
                    if read_buf[..avail] != padded[..avail] {
                        return Err(format!("Verification mismatch at LBA {lba}"));
                    }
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
            cdtext_written: false,
        })
    }

    pub fn burn_cdda_to_device(
        device_path: &Path,
        bin_path: &Path,
        tracks: &[CddaCueTrackEntry],
        cdtext_bytes: Option<&[u8]>,
        params: OpticalWriteParams,
        mut on_progress: impl FnMut(&str, u64, u64),
    ) -> Result<OpticalBurnReceipt, String> {
        let mut bin_file = File::open(bin_path)
            .map_err(|e| format!("Cannot open Audio CD BIN {}: {e}", bin_path.display()))?;
        let bin_len = bin_file
            .metadata()
            .map_err(|e| format!("Cannot inspect Audio CD BIN {}: {e}", bin_path.display()))?
            .len();
        if bin_len == 0 || bin_len % CDDA_SECTOR_SIZE as u64 != 0 {
            return Err("Refusing to burn invalid or misaligned CD-DA PCM image".to_owned());
        }
        if tracks.is_empty() || tracks.len() > 99 {
            return Err("Red Book Audio CD burn requires between 1 and 99 tracks".to_owned());
        }
        let cdt_packs = match cdtext_bytes {
            Some(bytes) if !bytes.is_empty() => Some(validate_cdtext_packs(bytes)?),
            _ => None,
        };
        let info = probe_device(device_path);
        if !info.accessible || info.tray_state != DriveTrayState::DiscPresent {
            return Err(format!(
                "No writable CD-R/CD-RW in {}: {}",
                device_path.display(),
                info.status_note
            ));
        }
        if !matches!(info.current_profile_code, 0x0009 | 0x000A) || !info.disc_status.is_writable()
        {
            return Err(format!(
                "Audio CD-DA burning requires writable CD-R or CD-RW media in {} (found {})",
                device_path.display(),
                info.current_profile_name
            ));
        }
        let total_frames = bin_len / CDDA_SECTOR_SIZE as u64;
        let prelim_layout = compute_cdda_sao_layout(tracks, None, total_frames);
        if info.free_sectors > 0 && prelim_layout.program_area_sectors > info.free_sectors {
            return Err(format!(
                "Audio CD requires {} program sectors but {} has only {} free sectors",
                prelim_layout.program_area_sectors,
                device_path.display(),
                info.free_sectors
            ));
        }
        let guard = WinVolumeGuard::open_for_write(device_path)?;
        let h = guard.handle;

        let write_kbps = speed_kbps_for_profile(info.current_profile_code, params.write_speed_x);
        let _ = sptd_cmd(
            h,
            &[
                0xBB,
                0,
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
            ],
            SCSI_IOCTL_DATA_UNSPECIFIED,
            &mut [],
            10,
        );

        let mut probe_caps = BurnerCapabilities::default();
        let (_, supports_cdtext_rw) = query_mmc_profile(h, &mut probe_caps);
        let leadin_start_lba = query_disc_info(h).and_then(|(_, _, _, lba)| lba);
        let layout = compute_cdda_sao_layout(tracks, leadin_start_lba, total_frames);

        let mut mode_page = build_mmc_sao_mode_page_05(params.finalize);
        let mode_len = mode_page.len() as u16;
        sptd_cmd(
            h,
            &[
                0x55,
                0x10,
                0,
                0,
                0,
                0,
                0,
                (mode_len >> 8) as u8,
                mode_len as u8,
                0,
            ],
            SCSI_IOCTL_DATA_OUT,
            &mut mode_page,
            15,
        )
        .map_err(|e| format!("Configure CD-DA SAO write mode failed: {e}"))?;

        let mut cdtext_written = false;
        let send_cue_with_flag = |with_cdtext: bool| -> io::Result<()> {
            let mut cue_sheet = build_mmc_sao_cue_sheet(tracks, total_frames, with_cdtext);
            let cue_len = cue_sheet.len() as u32;
            sptd_cmd(
                h,
                &[
                    0x5D,
                    0,
                    0,
                    0,
                    0,
                    0,
                    (cue_len >> 16) as u8,
                    (cue_len >> 8) as u8,
                    cue_len as u8,
                    0,
                ],
                SCSI_IOCTL_DATA_OUT,
                &mut cue_sheet,
                30,
            )
        };

        let mut active_cdtext_leadin: Option<(i32, usize, &[[u8; 18]])> = None;
        if let (Some(packs), true, Some((li_lba, total_li))) = (
            cdt_packs.as_deref(),
            supports_cdtext_rw,
            layout.leadin_rw_span,
        ) {
            if send_cue_with_flag(true).is_ok() {
                active_cdtext_leadin = Some((li_lba, total_li, packs));
            } else {
                send_cue_with_flag(false).map_err(|e| format!("SEND CUE SHEET failed: {e}"))?;
            }
        } else {
            send_cue_with_flag(false).map_err(|e| format!("SEND CUE SHEET failed: {e}"))?;
        }

        if let Some((li_lba, total_li, packs)) = active_cdtext_leadin {
            const CDTEXT_CHUNK_SECTORS: usize = 256;
            let mut rw_buf = vec![0u8; CDTEXT_CHUNK_SECTORS * 96];
            let mut done = 0usize;
            while done < total_li {
                let batch = (total_li - done).min(CDTEXT_CHUNK_SECTORS);
                for i in 0..batch {
                    let sec = build_cdtext_leadin_rw_sector(packs, done + i);
                    rw_buf[i * 96..(i + 1) * 96].copy_from_slice(&sec);
                }
                let lba_u32 = (li_lba + done as i32) as u32;
                sptd_cmd(
                    h,
                    &[
                        0x2A,
                        0,
                        (lba_u32 >> 24) as u8,
                        (lba_u32 >> 16) as u8,
                        (lba_u32 >> 8) as u8,
                        lba_u32 as u8,
                        0,
                        (batch >> 8) as u8,
                        batch as u8,
                        0,
                    ],
                    SCSI_IOCTL_DATA_OUT,
                    &mut rw_buf[..batch * 96],
                    60,
                )
                .map_err(|e| format!("CD-Text Lead-In R-W write failed at LBA {lba_u32}: {e}"))?;
                done += batch;
                on_progress("writing_cdtext", done as u64, total_li as u64);
            }
            cdtext_written = true;
        }

        const CHUNK_FRAMES: usize = 27;
        let mut zero_buf = vec![0u8; CHUNK_FRAMES * CDDA_SECTOR_SIZE];
        let mut pg_done = 0i32;
        while pg_done < layout.pregap_frames {
            let start_signed = layout.pregap_start_lba + pg_done;
            let max_chunk = if start_signed < 0 {
                ((-start_signed) as usize).min(CHUNK_FRAMES)
            } else {
                CHUNK_FRAMES
            };
            let batch = ((layout.pregap_frames - pg_done) as usize).min(max_chunk);
            let lba_u32 = start_signed as u32;
            sptd_cmd(
                h,
                &[
                    0x2A,
                    0,
                    (lba_u32 >> 24) as u8,
                    (lba_u32 >> 16) as u8,
                    (lba_u32 >> 8) as u8,
                    lba_u32 as u8,
                    0,
                    (batch >> 8) as u8,
                    batch as u8,
                    0,
                ],
                SCSI_IOCTL_DATA_OUT,
                &mut zero_buf[..batch * CDDA_SECTOR_SIZE],
                60,
            )
            .map_err(|e| format!("CD-DA pregap write failed: {e}"))?;
            pg_done += batch as i32;
        }

        let mut written_frames = 0u64;
        let mut chunk_buf = vec![0u8; CHUNK_FRAMES * CDDA_SECTOR_SIZE];
        while written_frames < total_frames {
            let batch = ((total_frames - written_frames) as usize).min(CHUNK_FRAMES);
            let byte_len = batch * CDDA_SECTOR_SIZE;
            bin_file
                .read_exact(&mut chunk_buf[..byte_len])
                .map_err(|e| {
                    format!("Failed reading Audio CD BIN at frame {written_frames}: {e}")
                })?;
            let lba = layout.audio_start_lba.saturating_add(written_frames as u32);
            sptd_cmd(
                h,
                &[
                    0x2A,
                    0,
                    (lba >> 24) as u8,
                    (lba >> 16) as u8,
                    (lba >> 8) as u8,
                    lba as u8,
                    0,
                    (batch >> 8) as u8,
                    batch as u8,
                    0,
                ],
                SCSI_IOCTL_DATA_OUT,
                &mut chunk_buf[..byte_len],
                60,
            )
            .map_err(|e| format!("CD-DA write failed at frame {lba}: {e}"))?;
            written_frames += batch as u64;
            on_progress("writing_cdda", written_frames, total_frames);
        }
        sptd_cmd(
            h,
            &[0x35, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            SCSI_IOCTL_DATA_UNSPECIFIED,
            &mut [],
            120,
        )
        .map_err(|e| format!("Synchronize cache failed: {e}"))?;
        if params.finalize {
            sptd_cmd(
                h,
                &[0x5B, 0, 2, 0, 0, 0, 0, 0, 0, 0],
                SCSI_IOCTL_DATA_UNSPECIFIED,
                &mut [],
                180,
            )
            .map_err(|e| format!("Audio CD finalization failed: {e}"))?;
        }
        let mut verified_frames = 0u64;
        if params.verify_after_burn {
            bin_file
                .seek(SeekFrom::Start(0))
                .map_err(|e| format!("Cannot rewind Audio CD BIN for verification: {e}"))?;
            let mut read_buf = vec![0u8; CHUNK_FRAMES * CDDA_SECTOR_SIZE];
            while verified_frames < total_frames {
                let batch = ((total_frames - verified_frames) as usize).min(CHUNK_FRAMES);
                let byte_len = batch * CDDA_SECTOR_SIZE;
                let lba = layout
                    .audio_start_lba
                    .saturating_add(verified_frames as u32);
                sptd_cmd(
                    h,
                    &[
                        0xBE,
                        0x04,
                        (lba >> 24) as u8,
                        (lba >> 16) as u8,
                        (lba >> 8) as u8,
                        lba as u8,
                        (batch >> 16) as u8,
                        (batch >> 8) as u8,
                        batch as u8,
                        0x10,
                        0,
                        0,
                    ],
                    SCSI_IOCTL_DATA_IN,
                    &mut read_buf[..byte_len],
                    60,
                )
                .map_err(|e| format!("Audio CD verification read failed at frame {lba}: {e}"))?;
                bin_file
                    .read_exact(&mut chunk_buf[..byte_len])
                    .map_err(|e| {
                        format!("Failed reading Audio CD BIN during verify at frame {lba}: {e}")
                    })?;
                if read_buf[..byte_len] != chunk_buf[..byte_len] {
                    return Err(format!("Audio CD verification mismatch at frame {lba}"));
                }
                verified_frames += batch as u64;
                on_progress("verifying_cdda", verified_frames, total_frames);
            }
        }
        Ok(OpticalBurnReceipt {
            device_path: device_path.to_path_buf(),
            profile_name: info.current_profile_name,
            start_lba: layout.audio_start_lba,
            sectors_written: written_frames,
            bytes_written: written_frames * CDDA_SECTOR_SIZE as u64,
            finalized: params.finalize,
            verified: params.verify_after_burn && verified_frames == total_frames,
            verified_sectors: verified_frames,
            cdtext_written,
        })
    }
}

/// Optical drive control on hosts without a supported burner transport.
///
/// The product ships Linux (sysfs + SCSI MMC-6) and Windows (SPTD + MMC-6)
/// transports. Every other host reports no burner and refuses a write with a
/// named reason instead of pretending a disc was burned.
#[cfg(not(any(target_os = "linux", windows)))]
mod platform {
    use super::*;
    use std::path::Path;

    const UNSUPPORTED: &str = "Optical disc burning is not supported on this platform";

    pub fn probe_device(device_path: &Path) -> OpticalBurnerInfo {
        OpticalBurnerInfo {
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
            status_note: UNSUPPORTED.to_owned(),
        }
    }

    pub fn discover_optical_burners() -> Vec<OpticalBurnerInfo> {
        Vec::new()
    }

    pub fn burn_image_to_device(
        _device_path: &Path,
        _image_path: &Path,
        _params: OpticalWriteParams,
        _on_progress: impl FnMut(&str, u64, u64),
    ) -> Result<OpticalBurnReceipt, String> {
        Err(UNSUPPORTED.to_owned())
    }

    pub fn burn_cdda_to_device(
        _device_path: &Path,
        _bin_path: &Path,
        _tracks: &[CddaCueTrackEntry],
        _cdtext_bytes: Option<&[u8]>,
        _params: OpticalWriteParams,
        _on_progress: impl FnMut(&str, u64, u64),
    ) -> Result<OpticalBurnReceipt, String> {
        Err(UNSUPPORTED.to_owned())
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

/// Dispatch a real sector-level streaming optical write to a physical optical burner device.
/// Streams bounded 64 KiB buffers directly from `image_path` without loading the image into RAM.
/// Returns a clear error without faking a burn if no device or writable media is present.
pub fn burn_image_to_device(
    device_path: &std::path::Path,
    image_path: &std::path::Path,
    params: OpticalWriteParams,
    on_progress: impl FnMut(&str, u64, u64),
) -> Result<OpticalBurnReceipt, String> {
    platform::burn_image_to_device(device_path, image_path, params, on_progress)
}

/// Dispatch a real streaming Red Book Audio CD-DA Session-At-Once (SAO) burn (2,352-byte PCM frames
/// + MMC-6 `SEND CUE SHEET` + optional Lead-In Packed R-W CD-Text transmission) to a physical CD-R/CD-RW burner device.
pub fn burn_cdda_to_device(
    device_path: &std::path::Path,
    bin_path: &std::path::Path,
    tracks: &[CddaCueTrackEntry],
    cdtext_bytes: Option<&[u8]>,
    params: OpticalWriteParams,
    on_progress: impl FnMut(&str, u64, u64),
) -> Result<OpticalBurnReceipt, String> {
    platform::burn_cdda_to_device(
        device_path,
        bin_path,
        tracks,
        cdtext_bytes,
        params,
        on_progress,
    )
}

/// Return `true` when `a` and `b` refer to the same underlying filesystem entry
/// (including hardlinks, symlinks, or bind-mounted aliases), checking both
/// link metadata and target metadata.
pub fn same_file_identity(a: &std::path::Path, b: &std::path::Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let ids = |p: &std::path::Path| -> [Option<(u64, u64)>; 2] {
            [
                std::fs::metadata(p).ok().map(|m| (m.dev(), m.ino())),
                std::fs::symlink_metadata(p)
                    .ok()
                    .map(|m| (m.dev(), m.ino())),
            ]
        };
        let ia = ids(a);
        let ib = ids(b);
        for ma in ia.into_iter().flatten() {
            for mb in ib.into_iter().flatten() {
                if ma == mb {
                    return true;
                }
            }
        }
        false
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;

        use crate::win_kernel::{ByHandleFileInformation, CloseHandle, GetFileInformationByHandle};

        type Handle = isize;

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
        }

        const INVALID_HANDLE: Handle = -1;
        const SHARE_ALL: u32 = 0x0000_0001 | 0x0000_0002 | 0x0000_0004;
        const OPEN_EXISTING: u32 = 3;
        const FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        const FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

        let query_id = |p: &std::path::Path, flags: u32| -> Option<(u32, u32, u32)> {
            let wide: Vec<u16> = p
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            // SAFETY: `wide` is a valid NUL-terminated UTF-16 path string; `access = 0` requests
            // metadata-only handle access with full sharing and no template/security pointers.
            let h = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    0,
                    SHARE_ALL,
                    std::ptr::null_mut(),
                    OPEN_EXISTING,
                    flags,
                    0,
                )
            };
            if h == INVALID_HANDLE {
                return None;
            }
            let mut info = ByHandleFileInformation::zeroed();
            // SAFETY: `h` is an open Win32 file handle and `info` is a valid writable struct.
            let ok = unsafe { GetFileInformationByHandle(h as *mut std::ffi::c_void, &mut info) };
            // SAFETY: `h` is closed exactly once before returning.
            unsafe { CloseHandle(h as *mut std::ffi::c_void) };
            if ok != 0 {
                Some((
                    info.volume_serial_number,
                    info.file_index_high,
                    info.file_index_low,
                ))
            } else {
                None
            }
        };

        let ia = [
            query_id(a, FLAG_BACKUP_SEMANTICS),
            query_id(a, FLAG_BACKUP_SEMANTICS | FLAG_OPEN_REPARSE_POINT),
        ];
        let ib = [
            query_id(b, FLAG_BACKUP_SEMANTICS),
            query_id(b, FLAG_BACKUP_SEMANTICS | FLAG_OPEN_REPARSE_POINT),
        ];
        for ma in ia.into_iter().flatten() {
            for mb in ib.into_iter().flatten() {
                if ma == mb {
                    return true;
                }
            }
        }
        false
    }
    #[cfg(not(any(unix, windows)))]
    {
        std::fs::canonicalize(a)
            .ok()
            .zip(std::fs::canonicalize(b).ok())
            .is_some_and(|(ca, cb)| ca == cb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scsi_inquiry_parses_vendor_model_revision() {
        let mut buf = [b' '; 36];
        buf[0] = 0x05; // CD/DVD/BD peripheral device type
        buf[8..15].copy_from_slice(b"OPTICAL");
        buf[16..29].copy_from_slice(b"BD-RE WRITER ");
        buf[32..36].copy_from_slice(b"1.04");
        let (v, m, r) = parse_scsi_inquiry(&buf);
        assert_eq!(v, "OPTICAL");
        assert_eq!(m, "BD-RE WRITER");
        assert_eq!(r, "1.04");
        assert_eq!(
            parse_scsi_inquiry(&buf[..10]),
            (String::new(), String::new(), String::new())
        );
    }

    #[test]
    fn mmc_get_configuration_populates_empty_drive_profile_list_and_cd_mastering_rw() {
        // Empty drive: current_profile = 0x0000, Feature 0x0000 lists CD-R/DVD-R/BD-R/BD-RE,
        // Feature 0x002E sets SAO (0x20) + R-W (0x01).
        let mut buf = vec![0u8; 64];
        // Data length = 40 (bytes 4..44)
        buf[0..4].copy_from_slice(&40u32.to_be_bytes());
        // Current profile = 0x0000 (empty tray)
        buf[6..8].copy_from_slice(&0x0000u16.to_be_bytes());
        // Feature 0x0000 (Profile List), add_len = 16 (4 profiles)
        buf[8..10].copy_from_slice(&0x0000u16.to_be_bytes());
        buf[11] = 16;
        buf[12..14].copy_from_slice(&0x0009u16.to_be_bytes()); // CD-R
        buf[16..18].copy_from_slice(&0x0011u16.to_be_bytes()); // DVD-R
        buf[20..22].copy_from_slice(&0x0041u16.to_be_bytes()); // BD-R SRM
        buf[24..26].copy_from_slice(&0x0043u16.to_be_bytes()); // BD-RE
                                                               // Feature 0x002E (CD Mastering), add_len = 4, flags = 0x21 (SAO + R-W)
        buf[28..30].copy_from_slice(&0x002Eu16.to_be_bytes());
        buf[31] = 4;
        buf[32] = 0x21;

        let mut caps = BurnerCapabilities::default();
        let (cur, rw) = parse_mmc_get_configuration(&buf, &mut caps);
        assert_eq!(cur, 0);
        assert!(
            caps.any_write(),
            "empty burner must report write capabilities from Feature 0x0000"
        );
        assert!(caps.cd_r && caps.dvd_r && caps.bd_r && caps.bd_re);
        assert!(!caps.dvd_plus_r);
        assert!(rw, "Feature 0x002E with SAO+R-W must report true");

        // Clearing R-W bit (0x01) must report false.
        buf[32] = 0x20;
        let mut caps2 = BurnerCapabilities::default();
        let (_, rw2) = parse_mmc_get_configuration(&buf, &mut caps2);
        assert!(!rw2, "Feature 0x002E without R-W bit must report false");
    }

    #[test]
    fn leadin_start_lba_parses_atip_msf_and_rejects_invalid() {
        let mut disc = [0u8; 34];
        // ATIP 97:26:66 -> ((97*60 + 26)*75 + 66) - 450150 = 438516 - 450150 = -11634
        disc[17] = 97;
        disc[18] = 26;
        disc[19] = 66;
        assert_eq!(parse_leadin_start_lba(&disc), Some(-11_634));

        // Unset 0xFF MSF must return None
        disc[17] = 0xFF;
        disc[18] = 0xFF;
        disc[19] = 0xFF;
        assert_eq!(parse_leadin_start_lba(&disc), None);
    }

    #[test]
    fn cdtext_18_to_rw24_round_trips_and_packs_96_byte_leadin_sectors() {
        let packs: Vec<[u8; 18]> = (0..5u8)
            .map(|k| {
                let mut p = [0u8; 18];
                for (i, b) in p.iter_mut().enumerate() {
                    *b = k.wrapping_mul(37).wrapping_add((i as u8).wrapping_mul(13));
                }
                p
            })
            .collect();
        for p in &packs {
            let rw24 = encode_cdtext_18_to_rw24(p);
            assert!(
                rw24.iter().all(|&b| b <= 0x3F),
                "R-W symbols must stay in 6-bit range"
            );
            assert_eq!(decode_cdtext_rw24_to_18(&rw24), *p);
        }
        let sec0 = build_cdtext_leadin_rw_sector(&packs, 0);
        let sec1 = build_cdtext_leadin_rw_sector(&packs, 1);
        assert_eq!(
            decode_cdtext_rw24_to_18(sec0[0..24].try_into().unwrap()),
            packs[0]
        );
        assert_eq!(
            decode_cdtext_rw24_to_18(sec0[72..96].try_into().unwrap()),
            packs[3]
        );
        assert_eq!(
            decode_cdtext_rw24_to_18(sec1[0..24].try_into().unwrap()),
            packs[4]
        );
        assert_eq!(
            decode_cdtext_rw24_to_18(sec1[24..48].try_into().unwrap()),
            packs[0]
        );
    }

    #[test]
    fn data_mode_page_05_and_sao_cue_sheet_forms_match_mmc6() {
        let cdr_final = build_mmc_data_mode_page_05(0x0009, true).expect("CD-R Mode Page 0x05");
        assert_eq!(cdr_final[8], 0x05);
        assert_eq!(cdr_final[10], 0x41); // BUFE=1, TAO
        assert_eq!(cdr_final[11], 0x04); // finalized data track
        assert_eq!(cdr_final[12], 0x08); // Mode 1 2048 bytes

        let cdr_open =
            build_mmc_data_mode_page_05(0x0009, false).expect("CD-R open Mode Page 0x05");
        assert_eq!(cdr_open[11], 0xC4); // multi-session open

        let dvdr = build_mmc_data_mode_page_05(0x0011, true).expect("DVD-R Mode Page 0x05");
        assert_eq!(dvdr[10], 0x40); // BUFE=1, Incremental
        assert_eq!(dvdr[13], 0x10); // 16-sector ECC link size

        assert!(build_mmc_data_mode_page_05(0x001B, true).is_none()); // DVD+R
        assert!(build_mmc_data_mode_page_05(0x0041, true).is_none()); // BD-R

        let tracks = [CddaCueTrackEntry {
            track_number: 1,
            index00_frame: None,
            index01_frame: 0,
            pregap_frames: 150,
        }];
        let cue_with = build_mmc_sao_cue_sheet(&tracks, 300, true);
        let cue_without = build_mmc_sao_cue_sheet(&tracks, 300, false);
        assert_eq!(cue_with[3], 0x41);
        assert_eq!(cue_without[3], 0x01);
    }

    #[test]
    fn sao_cue_sheet_encodes_tno_and_msf_in_mmc6_binary_not_bcd() {
        // 14 tracks with timestamps crossing >= 10 tracks, >= 45 seconds, and >= 55 frames.
        // Track 1 pregap = 150 frames (00:02:00).
        let mut tracks = Vec::new();
        for t in 1..=14u8 {
            let idx01 = if t == 1 {
                0
            } else {
                // Step by 46 seconds + 59 frames = 3509 frames per track
                u64::from(t - 1) * 3509
            };
            let idx00 = if t > 1 { Some(idx01 - 75) } else { None };
            tracks.push(CddaCueTrackEntry {
                track_number: t,
                index00_frame: idx00,
                index01_frame: idx01,
                pregap_frames: if t == 1 { 150 } else { 75 },
            });
        }
        // Total BIN frames = 14 * 3509 + 65 = 49191; with 150 pregap -> 49341 frames = 10:57:66.
        let total_bin_frames = 49_191u64;
        let cue = build_mmc_sao_cue_sheet(&tracks, total_bin_frames, false);
        let lines: Vec<&[u8]> = cue.chunks_exact(8).collect();
        assert_eq!(lines[0], &[0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00]);
        // Track 1 INDEX 00 = 00:00:00, INDEX 01 = 00:02:00
        assert_eq!(lines[1], &[0x01, 1, 0x00, 0x00, 0x00, 0, 0, 0]);
        assert_eq!(lines[2], &[0x01, 1, 0x01, 0x00, 0x00, 0, 2, 0]);
        // Track 2 INDEX 00 = 150 + 3434 = 3584 frames = 00:47:59 (binary 0, 47=0x2F, 59=0x3B)
        // Track 2 INDEX 01 = 150 + 3509 = 3659 frames = 00:48:59 (binary 0, 48=0x30, 59=0x3B)
        assert_eq!(lines[3], &[0x01, 2, 0x00, 0x00, 0x00, 0, 47, 59]);
        assert_eq!(lines[4], &[0x01, 2, 0x01, 0x00, 0x00, 0, 48, 59]);
        // Track 10 must use binary TNO 10 (0x0A), NEVER BCD 0x10!
        // Track 10 INDEX 01 = 150 + 9 * 3509 = 31731 frames = 07:03:06
        let t10_idx01 = lines
            .iter()
            .find(|l| l[1] == 10 && l[2] == 1)
            .expect("Track 10 binary TNO 0x0A");
        assert_eq!(*t10_idx01, &[0x01, 0x0A, 0x01, 0x00, 0x00, 7, 3, 6]);
        // Track 12 INDEX 01 = 150 + 11 * 3509 = 38749 frames = 08:36:49
        let t12_idx01 = lines
            .iter()
            .find(|l| l[1] == 12 && l[2] == 1)
            .expect("Track 12 binary TNO 0x0C");
        assert_eq!(*t12_idx01, &[0x01, 0x0C, 0x01, 0x00, 0x00, 8, 36, 49]);
        // Track 14 INDEX 01 = 150 + 13 * 3509 = 45767 frames = 10:10:17 (binary min=0x0A, sec=0x0A, frame=0x11)
        let t14_idx01 = lines
            .iter()
            .find(|l| l[1] == 14 && l[2] == 1)
            .expect("Track 14 binary TNO 0x0E");
        assert_eq!(*t14_idx01, &[0x01, 0x0E, 0x01, 0x00, 0x00, 10, 10, 17]);
        // Lead-out = 150 + 49191 = 49341 frames = 10:57:66 (binary min=10, sec=57, frame=66)
        assert_eq!(
            *lines.last().unwrap(),
            &[0x01, 0xAA, 0x01, 0x01, 0x00, 10, 57, 66]
        );
        // Every non-lead-in/out track line must stay strictly in valid MMC-6 binary bounds.
        for line in &lines[1..lines.len() - 1] {
            assert!(
                (1..=99).contains(&line[1]),
                "binary TNO out of range: {}",
                line[1]
            );
            assert!(line[5] <= 99, "binary MIN out of range: {}", line[5]);
            assert!(line[6] < 60, "binary SEC out of range: {}", line[6]);
            assert!(line[7] < 75, "binary FRAME out of range: {}", line[7]);
        }
    }

    #[test]
    fn cdda_sao_layout_anchors_track1_pregap_at_lba_minus_150() {
        let standard = [CddaCueTrackEntry {
            track_number: 1,
            index00_frame: None,
            index01_frame: 0,
            pregap_frames: 150,
        }];
        let l150 = compute_cdda_sao_layout(&standard, Some(-11_634), 1000);
        assert_eq!(l150.pregap_frames, 150);
        assert_eq!(l150.pregap_start_lba, -150);
        assert_eq!(l150.audio_start_lba, 0);
        assert_eq!(l150.leadin_rw_span, Some((-11_634, 11_484))); // ends at -151
        assert_eq!(l150.program_area_sectors, 1000);

        // Track 1 pregap > 150 (e.g. 300 frames = 4 seconds):
        // Lead-In MUST still end at -151 (11,484 sectors), pregap MUST start at -150,
        // and BIN audio (INDEX 01) MUST start at LBA +150.
        let extended = [CddaCueTrackEntry {
            track_number: 1,
            index00_frame: None,
            index01_frame: 0,
            pregap_frames: 300,
        }];
        let l300 = compute_cdda_sao_layout(&extended, Some(-11_634), 1000);
        assert_eq!(l300.pregap_frames, 300);
        assert_eq!(l300.pregap_start_lba, -150);
        assert_eq!(l300.audio_start_lba, 150);
        assert_eq!(l300.leadin_rw_span, Some((-11_634, 11_484)));
        assert_eq!(l300.program_area_sectors, 1150);

        // CUE sheet Track 1 INDEX 01 must match LBA +150 = Absolute Time 00:04:00.
        let cue300 = build_mmc_sao_cue_sheet(&extended, 1000, false);
        assert_eq!(&cue300[8..16], &[0x01, 1, 0x00, 0x00, 0x00, 0, 0, 0]);
        assert_eq!(&cue300[16..24], &[0x01, 1, 0x01, 0x00, 0x00, 0, 4, 0]);
    }

    #[test]
    fn mmc_finalize_plan_dispatches_every_writable_optical_profile() {
        // Random-access rewritable / defect-managed media skip 0x5B (SYNCHRONIZE CACHE only).
        for prof in [0x0012u16, 0x0013, 0x0042, 0x0043] {
            assert_eq!(
                build_mmc_finalize_plan(prof),
                MmcFinalizePlan::SkipSyncOnly,
                "profile 0x{prof:04X} must skip CLOSE TRACK/SESSION"
            );
        }

        // DVD+RW issues best-effort stop background format (Close Function 0x02).
        match build_mmc_finalize_plan(0x001A) {
            MmcFinalizePlan::BestEffortStopFormat(cdb) => {
                assert_eq!(cdb[0], 0x5B);
                assert_eq!(cdb[2], 0x02);
            }
            other => panic!("DVD+RW expected BestEffortStopFormat, got {other:?}"),
        }

        // CD-R, CD-RW, DVD-R, DVD-RW Seq, DVD-R DL use Close Function 0x02.
        for prof in [0x0009u16, 0x000A, 0x0011, 0x0014, 0x0015, 0x0016] {
            match build_mmc_finalize_plan(prof) {
                MmcFinalizePlan::CloseRequired {
                    optional_close_track: Some(tr),
                    primary_close,
                    fallback_close: None,
                } => {
                    assert_eq!(tr[0], 0x5B);
                    assert_eq!(tr[2], 0x01);
                    assert_eq!(primary_close[0], 0x5B);
                    assert_eq!(primary_close[2], 0x02);
                }
                other => panic!("profile 0x{prof:04X} unexpected finalize plan: {other:?}"),
            }
        }

        // DVD+R / DVD+R DL finalize disc with Close Function 0x06 (fallback 0x05).
        for prof in [0x001Bu16, 0x002B] {
            match build_mmc_finalize_plan(prof) {
                MmcFinalizePlan::CloseRequired {
                    primary_close,
                    fallback_close: Some(fb),
                    ..
                } => {
                    assert_eq!(primary_close[0], 0x5B);
                    assert_eq!(primary_close[2], 0x06);
                    assert_eq!(fb[0], 0x5B);
                    assert_eq!(fb[2], 0x05);
                }
                other => panic!("DVD+R profile 0x{prof:04X} unexpected finalize plan: {other:?}"),
            }
        }

        // BD-R SRM finalizes disc with Close Function 0x05 (fallback 0x06).
        match build_mmc_finalize_plan(0x0041) {
            MmcFinalizePlan::CloseRequired {
                primary_close,
                fallback_close: Some(fb),
                ..
            } => {
                assert_eq!(primary_close[0], 0x5B);
                assert_eq!(primary_close[2], 0x05);
                assert_eq!(fb[0], 0x5B);
                assert_eq!(fb[2], 0x06);
            }
            other => panic!("BD-R SRM unexpected finalize plan: {other:?}"),
        }
    }
}
