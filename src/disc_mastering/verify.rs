//! Unified verification & checksumming for authored optical disc outputs
//! (ISO 9660 / UDF `.iso`, DVD-Video `VIDEO_TS`, Blu-ray `BDMV`, and Audio CD-DA `.cue`+`.bin`).

use super::bdmv_author::{verify_bdmv_dir, VerifiedBdmvReport};
use super::cdda::{reject_path_traversal, verify_cdda_cue, VerifiedCddaReport};
use super::dvd_author::{verify_dvd_video_dir, VerifiedDvdReport};
use super::iso_udf::{verify_iso_image, VerifiedIsoReport};
use serde_json::{json, Value};
use std::path::Path;

/// Result of verifying any supported optical mastering artifact on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifiedOpticalArtifact {
    Iso(VerifiedIsoReport),
    DvdVideo(VerifiedDvdReport),
    Bdmv(VerifiedBdmvReport),
    AudioCdda(VerifiedCddaReport),
}

impl VerifiedOpticalArtifact {
    pub fn to_json(&self) -> Value {
        match self {
            Self::Iso(r) => json!({
                "format": "iso",
                "path": r.image_path.display().to_string(),
                "total_sectors": r.total_sectors,
                "total_bytes": r.total_bytes,
                "sha256": r.image_sha256,
                "has_iso9660_pvd": r.has_iso9660_pvd,
                "has_joliet_svd": r.has_joliet_svd,
                "iso_volume_label": r.iso_volume_label,
                "has_udf_bea01": r.has_udf_bea01,
                "udf_nsr": r.udf_nsr,
                "has_udf_tea01": r.has_udf_tea01,
                "has_udf_avdp": r.has_udf_avdp,
                "has_udf_backup_avdp": r.has_udf_backup_avdp,
                "udf_volume_label": r.udf_volume_label,
                "udf_revision": r.udf_revision,
                "iso_file_count": r.iso_files.len(),
                "joliet_file_count": r.joliet_files.len(),
                "udf_file_count": r.udf_files.len(),
                "session_count": r.session_count,
                "finalized": r.finalized,
                "verified": r.verified,
            }),
            Self::DvdVideo(r) => json!({
                "format": "dvd_video",
                "path": r.video_ts_dir.display().to_string(),
                "vmg_valid": r.vmg_valid,
                "vts_valid": r.vts_valid,
                "bup_matches_ifo": r.bup_matches_ifo,
                "menu_vob_sectors": r.menu_vob_sectors,
                "title_vob_sectors": r.title_vob_sectors,
                "title_count": r.title_count,
                "chapter_count": r.chapter_count,
                "cell_count": r.cell_count,
                "nav_pack_count": r.nav_pack_count,
                "file_sha256": r.file_sha256,
                "verified": r.verified,
            }),
            Self::Bdmv(r) => json!({
                "format": "bdmv",
                "path": r.bdmv_dir.display().to_string(),
                "index_valid": r.index_valid,
                "movie_object_valid": r.movie_object_valid,
                "playlist_valid": r.playlist_valid,
                "clip_info_valid": r.clip_info_valid,
                "backup_matches": r.backup_matches,
                "m2ts_packet_count": r.m2ts_packet_count,
                "pat_pmt_valid": r.pat_pmt_valid,
                "chapter_count": r.chapter_count,
                "file_sha256": r.file_sha256,
                "verified": r.verified,
            }),
            Self::AudioCdda(r) => json!({
                "format": "audio_cd",
                "cue_path": r.cue_path.display().to_string(),
                "bin_path": r.bin_path.display().to_string(),
                "cdt_path": r.cdt_path.as_ref().map(|p| p.display().to_string()),
                "track_count": r.track_count,
                "total_frames": r.total_frames,
                "total_bytes": r.total_bytes,
                "bin_sha256": r.bin_sha256,
                "cue_sha256": r.cue_sha256,
                "cdt_packs_verified": r.cdt_packs_verified,
                "verified": r.verified,
            }),
        }
    }
}

/// Detect and verify any optical disc output (`.iso`, `VIDEO_TS` folder, `BDMV` folder,
/// or Audio CD-DA `.cue` sheet). Rejects unknown/unrecognized files explicitly.
pub fn verify_optical_output(path: &Path) -> Result<VerifiedOpticalArtifact, String> {
    reject_path_traversal(path, "path")?;
    if !path.exists() {
        return Err(format!("Path to verify does not exist: {}", path.display()));
    }
    if path.is_dir() {
        if path.join("VIDEO_TS/VIDEO_TS.IFO").is_file() || path.join("VIDEO_TS.IFO").is_file() {
            return verify_dvd_video_dir(path).map(VerifiedOpticalArtifact::DvdVideo);
        }
        if path.join("BDMV/index.bdmv").is_file() || path.join("index.bdmv").is_file() {
            return verify_bdmv_dir(path).map(VerifiedOpticalArtifact::Bdmv);
        }
        return Err(format!(
            "Directory {} is neither a DVD-Video VIDEO_TS tree nor a Blu-ray BDMV tree",
            path.display()
        ));
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "iso" => verify_iso_image(path).map(VerifiedOpticalArtifact::Iso),
        "cue" => verify_cdda_cue(path).map(VerifiedOpticalArtifact::AudioCdda),
        other => Err(format!(
            "Unsupported optical artifact extension {other:?} at {} (expected .iso, .cue, VIDEO_TS directory, or BDMV directory)",
            path.display()
        )),
    }
}
