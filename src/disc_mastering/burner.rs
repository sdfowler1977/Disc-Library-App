//! Real OS optical burner device discovery and sector-level write dispatch.
//!
//! Uses `disc_os_ffi::optical_burn` (Linux sysfs + SCSI MMC-6 SG_IO / Windows
//! SCSI Pass Through Direct). Never fakes a burn receipt when no writable
//! optical drive or blank/appendable optical media is present.

use super::cdda::{parse_cdda_cue_burn_plan, reject_path_traversal};
use super::iso_udf::{sha256_file, verify_iso_image};
use disc_os_ffi::optical_burn::{
    burn_cdda_to_device, burn_image_to_device, discover_optical_burners, probe_optical_burner,
    OpticalBurnReceipt, OpticalBurnerInfo, OpticalWriteParams,
};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

/// Discover all physical optical burner devices on the host OS.
pub fn list_burners() -> Vec<OpticalBurnerInfo> {
    discover_optical_burners()
}

/// Format an `OpticalBurnerInfo` record as structured JSON.
pub fn burner_to_json(info: &OpticalBurnerInfo) -> Value {
    json!({
        "device": info.device_path.display().to_string(),
        "vendor": info.vendor,
        "model": info.model,
        "revision": info.revision,
        "tray_state": info.tray_state.as_str(),
        "current_profile": info.current_profile_name,
        "current_profile_code": info.current_profile_code,
        "disc_status": info.disc_status.as_str(),
        "writable": info.accessible
            && info.tray_state == disc_os_ffi::optical_burn::DriveTrayState::DiscPresent
            && info.disc_status.is_writable(),
        "erasable": info.erasable,
        "sessions": info.sessions,
        "next_writable_lba": info.next_writable_lba,
        "free_sectors": info.free_sectors,
        "free_bytes": info.free_sectors * 2048,
        "accessible": info.accessible,
        "status_note": info.status_note,
        "capabilities": {
            "cd_r": info.capabilities.cd_r,
            "cd_rw": info.capabilities.cd_rw,
            "dvd_r": info.capabilities.dvd_r,
            "dvd_rw": info.capabilities.dvd_rw,
            "dvd_plus_r": info.capabilities.dvd_plus_r,
            "dvd_plus_rw": info.capabilities.dvd_plus_rw,
            "bd_r": info.capabilities.bd_r,
            "bd_re": info.capabilities.bd_re,
            "any_write": info.capabilities.any_write(),
        }
    })
}

fn resolve_target_burner_device(
    requested_device: Option<&Path>,
    require_cd_media: bool,
) -> Result<PathBuf, String> {
    match requested_device {
        Some(explicit) if !explicit.as_os_str().is_empty() => {
            reject_path_traversal(explicit, "device")?;
            let info = probe_optical_burner(explicit);
            if !explicit.exists() {
                return Err(format!(
                    "Requested optical burner device does not exist: {}",
                    explicit.display()
                ));
            }
            if !info.accessible {
                return Err(info.status_note);
            }
            Ok(explicit.to_path_buf())
        }
        _ => {
            let drives = discover_optical_burners();
            if drives.is_empty() {
                return Err(
                    "No optical burner hardware detected on this host; master to an image file instead or connect a writable optical drive"
                        .to_owned(),
                );
            }
            let writable = drives.iter().find(|d| {
                d.accessible
                    && d.tray_state == disc_os_ffi::optical_burn::DriveTrayState::DiscPresent
                    && d.disc_status.is_writable()
                    && (!require_cd_media || matches!(d.current_profile_code, 0x0009 | 0x000A))
            });
            match writable {
                Some(d) => Ok(d.device_path.clone()),
                None => {
                    let details: Vec<String> = drives
                        .iter()
                        .map(|d| format!("{} ({})", d.device_path.display(), d.status_note))
                        .collect();
                    let kind = if require_cd_media {
                        "writable CD-R/CD-RW disc"
                    } else {
                        "writable optical disc"
                    };
                    Err(format!(
                        "No {kind} is inserted in any detected optical drive: {}",
                        details.join("; ")
                    ))
                }
            }
        }
    }
}

/// Dispatch a real physical Red Book Audio CD-DA Session-At-Once burn of a verified
/// `.cue` + `.bin` (+ optional `.cdt` CD-Text) image to a real CD-R/CD-RW burner device.
pub fn burn_cdda_image(
    cue_path: &Path,
    requested_device: Option<&Path>,
    params: OpticalWriteParams,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<(OpticalBurnReceipt, String, usize), String> {
    reject_path_traversal(cue_path, "cue sheet")?;
    if !cue_path.is_file() {
        return Err(format!(
            "Audio CD CUE sheet to burn does not exist: {}",
            cue_path.display()
        ));
    }
    let (verified, cue_tracks) = parse_cdda_cue_burn_plan(cue_path)?;
    if !verified.verified {
        return Err(format!(
            "Refusing to burn unverified Audio CD CUE sheet {}",
            cue_path.display()
        ));
    }

    let device_path = resolve_target_burner_device(requested_device, true)?;
    let cdt_bytes = match &verified.cdt_path {
        Some(p) => {
            let len = fs::metadata(p)
                .map_err(|e| format!("Cannot inspect Audio CD CD-Text {}: {e}", p.display()))?
                .len();
            if len > 64 * 1024 {
                return Err(format!(
                    "Audio CD CD-Text {} exceeds 64 KiB Red Book maximum ({len} bytes)",
                    p.display()
                ));
            }
            Some(
                fs::read(p)
                    .map_err(|e| format!("Cannot read Audio CD CD-Text {}: {e}", p.display()))?,
            )
        }
        None => None,
    };
    let track_count = cue_tracks.len();
    let receipt = burn_cdda_to_device(
        &device_path,
        &verified.bin_path,
        &cue_tracks,
        cdt_bytes.as_deref(),
        params,
        |stage, done, total| {
            on_progress(stage, done, total);
        },
    )?;
    Ok((receipt, verified.bin_sha256, track_count))
}

/// Dispatch a real physical optical disc burn of a verified `.iso` or `.cue` image to a real
/// optical burner device. Returns an explicit error if the image is invalid,
/// if no burner device is found, or if no writable disc is inserted.
pub fn burn_disc_image(
    image_path: &Path,
    requested_device: Option<&Path>,
    params: OpticalWriteParams,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<(OpticalBurnReceipt, String), String> {
    reject_path_traversal(image_path, "image")?;
    if !image_path.is_file() {
        return Err(format!(
            "Disc image to burn does not exist: {}",
            image_path.display()
        ));
    }
    if image_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("cue"))
    {
        let (receipt, sha, _) = burn_cdda_image(image_path, requested_device, params, on_progress)?;
        return Ok((receipt, sha));
    }

    // Verify image structural validity before touching any optical hardware.
    let verified = verify_iso_image(image_path)?;
    if !verified.verified {
        return Err(format!(
            "Refusing to burn unverified image {}",
            image_path.display()
        ));
    }

    let device_path = resolve_target_burner_device(requested_device, false)?;
    let image_sha = sha256_file(image_path)?;
    let receipt = burn_image_to_device(&device_path, image_path, params, |stage, done, total| {
        on_progress(stage, done, total);
    })?;
    Ok((receipt, image_sha))
}
