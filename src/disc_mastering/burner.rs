//! Real OS optical burner device discovery and sector-level write dispatch.
//!
//! Uses `disc_os_ffi::optical_burn` (Linux sysfs + SCSI MMC-6 SG_IO / Windows
//! SCSI Pass Through Direct). Never fakes a burn receipt when no writable
//! optical drive or blank/appendable optical media is present.

use super::iso_udf::{sha256_file, verify_iso_image};
use disc_os_ffi::optical_burn::{
    burn_image_to_device, discover_optical_burners, probe_optical_burner, OpticalBurnReceipt,
    OpticalBurnerInfo, OpticalWriteParams,
};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;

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

/// Dispatch a real physical optical disc burn of a verified `.iso` image to a real
/// optical burner device. Returns an explicit error if the image is invalid,
/// if no burner device is found, or if no writable disc is inserted.
pub fn burn_disc_image(
    image_path: &Path,
    requested_device: Option<&Path>,
    params: OpticalWriteParams,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<(OpticalBurnReceipt, String), String> {
    if !image_path.is_file() {
        return Err(format!(
            "Disc image to burn does not exist: {}",
            image_path.display()
        ));
    }
    // Verify image structural validity before touching any optical hardware.
    let verified = verify_iso_image(image_path)?;
    if !verified.verified {
        return Err(format!(
            "Refusing to burn unverified image {}",
            image_path.display()
        ));
    }

    let device_path = match requested_device {
        Some(explicit) if !explicit.as_os_str().is_empty() => {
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
            explicit.to_path_buf()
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
            });
            match writable {
                Some(d) => d.device_path.clone(),
                None => {
                    let details: Vec<String> = drives
                        .iter()
                        .map(|d| format!("{} ({})", d.device_path.display(), d.status_note))
                        .collect();
                    return Err(format!(
                        "No writable optical disc is inserted in any detected optical drive: {}",
                        details.join("; ")
                    ));
                }
            }
        }
    };

    let image_bytes = fs::read(image_path)
        .map_err(|e| format!("Cannot read disc image {}: {e}", image_path.display()))?;
    let image_sha = sha256_file(image_path)?;
    let receipt = burn_image_to_device(&device_path, &image_bytes, params, |stage, done, total| {
        on_progress(stage, done, total);
    })?;
    Ok((receipt, image_sha))
}
