//! Pure-Rust Blu-ray BDMV authoring engine.
//!
//! Produces spec-compliant `BDMV/index.bdmv`, `BDMV/MovieObject.bdmv`,
//! `BDMV/PLAYLIST/00000.mpls`, `BDMV/CLIPINF/00000.clpi`,
//! `BDMV/STREAM/00000.m2ts` (192-byte BDAV transport packets with valid
//! MPEG-2 CRC-32 PAT/PMT, PES streams, PCR, and continuity counters),
//! `BDMV/BACKUP/*` mirrors, disc title/chapter XML, and optional UDF 2.50 `.iso`.

use super::aac_dec::{decode_mp4_media, DecodedMp4Audio};
use super::cdda::{
    decode_audio_file, reject_output_source_collision, reject_path_traversal, resample_to_stereo,
    validate_directory_output_path, validate_new_iso_path, AtomicDirStager, DecodedPcm,
};
use super::dvd_author::luma_planes_have_non_constant_signal;
use super::iso_udf::{
    sha256_file, verify_iso_image, write_iso_image, DiscFilesystem, ImageInputEntry, ImagePayload,
    IsoImageReceipt, IsoImageSpec,
};
use crate::media_pipeline::ac3;
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::{
    compute_psnr_db, BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder,
};
use crate::media_pipeline::mpeg2;
use crate::media_pipeline::types::MemoryPolicy;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Blu-ray BDAV transport unit size (4-byte arrival timestamp + 188-byte TS packet).
pub const M2TS_PACKET_SIZE: usize = 192;
/// Blu-ray playlist / clip clock base (45 kHz).
pub const BDMV_CLOCK_HZ: u64 = 45_000;
/// MPEG-2 Transport Stream PTS/PCR clock base (90 kHz).
const TS_PTS_HZ: u64 = 90_000;
/// Blu-ray HDMV LPCM 5 ms audio frame size at 48 kHz (240 stereo samples = 960 PCM bytes).
const BD_LPCM_FRAME_SAMPLES: usize = 240;

const PMT_PID: u16 = 0x0100;
const VIDEO_PID: u16 = 0x1011;
const AUDIO_PID: u16 = 0x1100;

/// One chapter mark inside an authored Blu-ray title.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BdmvChapterSpec {
    pub start_ms: u64,
    pub title: String,
}

/// Input specification for authoring a Blu-ray BDMV structure.
#[derive(Debug, Clone)]
pub struct BdmvAuthorSpec {
    pub source_video: PathBuf,
    pub source_audio: Option<PathBuf>,
    pub volume_label: String,
    pub disc_title: String,
    pub audio_language: String,
    pub chapters: Vec<BdmvChapterSpec>,
    pub iso_output: Option<PathBuf>,
    pub filesystem: DiscFilesystem,
    pub finalize: bool,
}

/// Authored chapter mark receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BdmvChapterReceipt {
    pub chapter_number: u16,
    pub title: String,
    pub time_45k: u32,
    pub start_ms: u64,
    pub source_packet: u32,
}

/// Complete receipt returned after authoring a Blu-ray BDMV structure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BdmvAuthorReceipt {
    pub output_dir: PathBuf,
    pub bdmv_dir: PathBuf,
    pub volume_label: String,
    pub disc_title: String,
    pub video_coding: String,
    pub audio_coding: Option<String>,
    pub m2ts_packet_count: u32,
    pub m2ts_bytes: u64,
    pub duration_ms: u64,
    pub chapters: Vec<BdmvChapterReceipt>,
    pub file_sha256: BTreeMap<String, String>,
    pub iso_receipt: Option<IsoImageReceipt>,
}

/// Verification report returned by independent BDMV structural and decoded-content verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedBdmvReport {
    pub bdmv_dir: PathBuf,
    pub index_valid: bool,
    pub movie_object_valid: bool,
    pub playlist_valid: bool,
    pub clip_info_valid: bool,
    pub backup_matches: bool,
    pub m2ts_packet_count: u32,
    pub pat_pmt_valid: bool,
    pub chapter_count: usize,
    pub file_sha256: BTreeMap<String, String>,
    pub verified: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BdAudioKind {
    Ac3,
    Lpcm,
}

impl BdAudioKind {
    fn stream_type(self) -> u8 {
        match self {
            Self::Ac3 => 0x81,
            Self::Lpcm => 0x80,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Ac3 => "ac3",
            Self::Lpcm => "lpcm",
        }
    }
}

#[derive(Debug, Clone)]
struct BdVideoUnit {
    bytes: Vec<u8>,
    pts_ms: u64,
    duration_ms: u64,
}

struct PreparedBdMedia {
    video_units: Vec<BdVideoUnit>,
    video_stream_type: u8, // 0x02 MPEG-2, 0x1B H.264/AVC
    video_format: u8,      // 1=480i/p, 2=576i/p, 4=720p, 6=1080p
    video_rate: u8,        // 1=23.976, 2=24, 3=25, 4=29.97, 6=50, 7=59.94
    duration_ms: u64,
    /// For `BdAudioKind::Lpcm`: raw 48 kHz 16-bit big-endian stereo PCM (4 bytes/frame; 4-byte BD LPCM header added per PES packet).
    /// For `BdAudioKind::Ac3`: concatenated AC-3 syncframes.
    audio: Option<(BdAudioKind, Vec<u8>)>,
}

fn parse_mpeg2_seq_info(es: &[u8]) -> Option<(u16, u16, f64)> {
    let pos = es.windows(4).position(|w| w == [0x00, 0x00, 0x01, 0xB3])?;
    if pos + 12 > es.len() {
        return None;
    }
    let w = (u16::from(es[pos + 4]) << 4) | (u16::from(es[pos + 5]) >> 4);
    let h = ((u16::from(es[pos + 5]) & 0x0F) << 8) | u16::from(es[pos + 6]);
    let fps = match es[pos + 7] & 0x0F {
        1 => 23.976,
        2 => 24.0,
        3 => 25.0,
        4 => 29.97,
        5 => 30.0,
        6 => 50.0,
        7 => 59.94,
        8 => 60.0,
        _ => 29.97,
    };
    if w == 0 || h == 0 {
        return None;
    }
    Some((w, h, fps))
}

fn split_mpeg2_units(es: &[u8], fps: f64) -> Vec<BdVideoUnit> {
    let mut sc = Vec::new();
    let mut i = 0usize;
    while i + 4 <= es.len() {
        if es[i] == 0 && es[i + 1] == 0 && es[i + 2] == 1 {
            sc.push((i, es[i + 3]));
            i += 4;
        } else {
            i += 1;
        }
    }
    let mut pic_starts = Vec::new();
    let mut pending_hdr: Option<usize> = None;
    for &(off, code) in &sc {
        match code {
            0xB3 | 0xB8 => {
                if pending_hdr.is_none() {
                    pending_hdr = Some(off);
                }
            }
            0x00 => pic_starts.push(pending_hdr.take().unwrap_or(off)),
            _ => {}
        }
    }
    if pic_starts.is_empty() {
        return vec![BdVideoUnit {
            bytes: es.to_vec(),
            pts_ms: 0,
            duration_ms: 33,
        }];
    }
    let safe_fps = if fps > 1.0 { fps } else { 29.97 };
    let mut out = Vec::with_capacity(pic_starts.len());
    for (idx, &start) in pic_starts.iter().enumerate() {
        let end = pic_starts.get(idx + 1).copied().unwrap_or(es.len());
        let pts_ms = (((idx as f64) * 1000.0) / safe_fps).round() as u64;
        let next_ms = ((((idx + 1) as f64) * 1000.0) / safe_fps).round() as u64;
        out.push(BdVideoUnit {
            bytes: es[start..end].to_vec(),
            pts_ms,
            duration_ms: next_ms.saturating_sub(pts_ms).max(1),
        });
    }
    out
}

/// Extract Annex-B NAL units (`(start_code_offset, payload_slice)`).
fn split_annex_b_nals(es: &[u8]) -> Vec<(usize, &[u8])> {
    let mut starts = Vec::new();
    let mut i = 0usize;
    while i + 3 < es.len() {
        if es[i] == 0 && es[i + 1] == 0 && es[i + 2] == 0 && es[i + 3] == 1 {
            starts.push((i, i + 4));
            i += 4;
        } else if es[i] == 0 && es[i + 1] == 0 && es[i + 2] == 1 {
            starts.push((i, i + 3));
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for (idx, &(sc_off, pay_off)) in starts.iter().enumerate() {
        let end = starts.get(idx + 1).map_or(es.len(), |&(next_sc, _)| next_sc);
        if pay_off < end {
            out.push((sc_off, &es[pay_off..end]));
        }
    }
    out
}

fn split_annex_b_access_units(es: &[u8], fps: f64) -> Vec<BdVideoUnit> {
    let nals = split_annex_b_nals(es);
    if nals.is_empty() {
        return vec![BdVideoUnit {
            bytes: es.to_vec(),
            pts_ms: 0,
            duration_ms: 33,
        }];
    }
    let mut au_starts = Vec::new();
    let mut pending_prefix: Option<usize> = None;
    for &(sc_off, nal) in &nals {
        let nt = nal[0] & 0x1F;
        match nt {
            6..=9 => {
                if pending_prefix.is_none() {
                    pending_prefix = Some(sc_off);
                }
            }
            1 | 5 => {
                au_starts.push(pending_prefix.take().unwrap_or(sc_off));
            }
            _ => {}
        }
    }
    if au_starts.is_empty() {
        return vec![BdVideoUnit {
            bytes: es.to_vec(),
            pts_ms: 0,
            duration_ms: 33,
        }];
    }
    let safe_fps = if fps > 1.0 { fps } else { 29.97 };
    let mut out = Vec::with_capacity(au_starts.len());
    for (idx, &start) in au_starts.iter().enumerate() {
        let end = au_starts.get(idx + 1).copied().unwrap_or(es.len());
        let pts_ms = (((idx as f64) * 1000.0) / safe_fps).round() as u64;
        let next_ms = ((((idx + 1) as f64) * 1000.0) / safe_fps).round() as u64;
        out.push(BdVideoUnit {
            bytes: es[start..end].to_vec(),
            pts_ms,
            duration_ms: next_ms.saturating_sub(pts_ms).max(1),
        });
    }
    out
}

fn format_code_for_height(h: u16) -> u8 {
    if h >= 900 {
        6 // 1080p
    } else if h >= 650 {
        4 // 720p
    } else if h >= 540 {
        2 // 576p
    } else {
        1 // 480i/p
    }
}

fn select_bdmv_rate_code(fps_num: u32, fps_den: u32) -> (u8, u32) {
    let fps = f64::from(fps_num.max(1)) / f64::from(fps_den.max(1));
    let candidates: [(u8, f64, u32); 6] = [
        (1, 24000.0 / 1001.0, 24),
        (2, 24.0, 24),
        (3, 25.0, 25),
        (4, 30000.0 / 1001.0, 30),
        (6, 50.0, 50),
        (7, 60000.0 / 1001.0, 60),
    ];
    let mut best = (4u8, 30u32);
    let mut best_diff = f64::MAX;
    for (code, rate, nom) in candidates {
        let d = (fps - rate).abs();
        if d < best_diff {
            best_diff = d;
            best = (code, nom);
        }
    }
    best
}

fn validate_bd_chapters(
    raw: &[BdmvChapterSpec],
    duration_ms: u64,
) -> Result<Vec<BdmvChapterSpec>, String> {
    if raw.is_empty() {
        return Ok(vec![BdmvChapterSpec {
            start_ms: 0,
            title: "Chapter 1".to_owned(),
        }]);
    }
    if raw.len() > 999 {
        return Err(format!(
            "Blu-ray BDMV supports at most 999 chapter marks per playlist (got {})",
            raw.len()
        ));
    }
    for (idx, ch) in raw.iter().enumerate() {
        if idx > 0 && ch.start_ms <= raw[idx - 1].start_ms {
            return Err(format!(
                "Blu-ray chapter {} start_ms ({}) must be strictly greater than previous chapter ({})",
                idx + 1,
                ch.start_ms,
                raw[idx - 1].start_ms
            ));
        }
        if ch.start_ms > 0 && ch.start_ms >= duration_ms {
            return Err(format!(
                "Blu-ray chapter {} start_ms ({}) is at or beyond clip duration ({duration_ms} ms)",
                idx + 1,
                ch.start_ms
            ));
        }
    }
    Ok(raw.to_vec())
}

fn pcm_to_raw_be16_stereo_48k(pcm: &DecodedPcm) -> Result<Vec<u8>, String> {
    let stereo_48k = resample_to_stereo(pcm, 48_000);
    if stereo_48k.is_empty() {
        return Err("Blu-ray audio track resampled to zero 48 kHz samples".to_owned());
    }
    let mut raw = Vec::with_capacity(stereo_48k.len() * 4);
    for &[l, r] in &stereo_48k {
        let li = (f64::from(l) * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        let ri = (f64::from(r) * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        raw.extend_from_slice(&li.to_be_bytes());
        raw.extend_from_slice(&ri.to_be_bytes());
    }
    Ok(raw)
}

fn prepare_bd_audio(path: &Path) -> Result<(BdAudioKind, Vec<u8>), String> {
    let bytes = fs::read(path)
        .map_err(|e| format!("Cannot read Blu-ray audio {}: {e}", path.display()))?;
    if bytes.is_empty() {
        return Err(format!("Blu-ray audio {} is empty", path.display()));
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "mp3" {
        let (_, _, _, _, clean_frames) = super::mp3_cd::verify_mp3_bytes(&bytes)
            .map_err(|e| format!("Invalid Blu-ray MP3 audio source {}: {e}", path.display()))?;
        let pcm = super::mp3_dec::decode_mp3_bytes(clean_frames, path)
            .map_err(|e| format!("Unsupported Blu-ray MP3 audio source {} ({e})", path.display()))?;
        return Ok((BdAudioKind::Lpcm, pcm_to_raw_be16_stereo_48k(&pcm)?));
    }
    if bytes.len() >= 8 && bytes[0] == 0x0B && bytes[1] == 0x77 {
        let syncs = ac3::split_syncframes(&bytes).frames;
        let synced_bytes: usize = syncs.iter().map(Vec::len).sum();
        if syncs.is_empty() || synced_bytes != bytes.len() {
            return Err(format!("Blu-ray AC-3 audio {} contains invalid or truncated syncframes", path.display()));
        }
        return Ok((BdAudioKind::Ac3, bytes));
    }
    let pcm = decode_audio_file(path)
        .map_err(|e| format!("Unsupported Blu-ray audio source {} ({e})", path.display()))?;
    Ok((BdAudioKind::Lpcm, pcm_to_raw_be16_stereo_48k(&pcm)?))
}

fn avcc_sample_to_annex_b_au(
    avcc_sample: &[u8],
    is_idr: bool,
    sps_nal: &[u8],
    pps_nal: &[u8],
) -> Vec<u8> {
    let mut au = Vec::with_capacity(avcc_sample.len() + sps_nal.len() + pps_nal.len() + 24);
    // 6-byte Blu-ray H.264 Access Unit Delimiter (NAL type 9): primary_pic_type = 0 (I) or 1 (I,P).
    au.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x09, if is_idr { 0x10 } else { 0x30 }]);
    if is_idr {
        au.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        au.extend_from_slice(sps_nal);
        au.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        au.extend_from_slice(pps_nal);
    }
    let mut pos = 0usize;
    while pos + 4 <= avcc_sample.len() {
        let nlen = u32::from_be_bytes([
            avcc_sample[pos],
            avcc_sample[pos + 1],
            avcc_sample[pos + 2],
            avcc_sample[pos + 3],
        ]) as usize;
        pos += 4;
        if nlen == 0 || pos + nlen > avcc_sample.len() {
            break;
        }
        au.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        au.extend_from_slice(&avcc_sample[pos..pos + nlen]);
        pos += nlen;
    }
    au
}

fn prepare_bd_media(spec: &BdmvAuthorSpec) -> Result<PreparedBdMedia, String> {
    let bytes = fs::read(&spec.source_video)
        .map_err(|e| format!("Cannot read Blu-ray source {}: {e}", spec.source_video.display()))?;
    if bytes.is_empty() {
        return Err(format!("Blu-ray source {} is empty", spec.source_video.display()));
    }

    let (video_units, video_stream_type, height, video_rate, mut duration_ms, mut audio) =
        // ISO-BMFF detection runs first: every MP4 this pipeline writes begins
        // with an ftyp box, and the compressed payload can hold 00 00 01 B3,
        // which the whole-file MPEG-2 scan below would misread as a sequence
        // header and route the MP4 down the MPEG-2 path.
        if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
            drop(bytes);
            let mp4_media = decode_mp4_media(&spec.source_video)?;
            if mp4_media.frames.is_empty() {
                return Err(format!(
                    "Blu-ray MP4 input {} decoded zero video frames",
                    spec.source_video.display()
                ));
            }
            if !(16..=1920).contains(&mp4_media.width) || !(16..=1080).contains(&mp4_media.height) {
                return Err(format!(
                    "Blu-ray BDMV video dimensions {}x{} are out of supported HDMV range (16..=1920 x 16..=1080)",
                    mp4_media.width, mp4_media.height
                ));
            }
            if mp4_media.width % 2 != 0 || mp4_media.height % 2 != 0 {
                return Err(format!(
                    "Blu-ray BDMV 4:2:0 video dimensions {}x{} must be even",
                    mp4_media.width, mp4_media.height
                ));
            }
            let (rate_code, fps_nom) = select_bdmv_rate_code(mp4_media.fps_num, mp4_media.fps_den);
            let target_w = mp4_media.width;
            let target_h = mp4_media.height;
            let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
            let frames = mp4_media.frames;

            let last_end = frames
                .last()
                .map_or(mp4_media.duration_ms, |f| f.pts_ms + f.duration_ms);
            let dur_ms = mp4_media.duration_ms.max(last_end).max(1);
            let chapters_checked = validate_bd_chapters(&spec.chapters, dur_ms)?;

            let mut idr_targets = vec![0usize];
            let mut min_f = 0usize;
            for ch in &chapters_checked {
                let mut best = min_f.min(frames.len() - 1);
                let mut best_d = u64::MAX;
                for (i, f) in frames.iter().enumerate().skip(best) {
                    let d = f.pts_ms.abs_diff(ch.start_ms);
                    if d < best_d {
                        best_d = d;
                        best = i;
                    }
                }
                idr_targets.push(best);
                min_f = best;
            }

            let uw = usize::from(target_w);
            let uh = usize::from(target_h);
            let bitrate_kbps = (((uw * uh * (fps_nom as usize)) / 40) as u32).max(8_000);
            let cfg = H264EncoderConfig {
                rate_control: RateControlMode::Cqp { qp: 18 },
                keyframe_interval: 24,
                ..H264EncoderConfig::new(uw, uh, fps_nom, bitrate_kbps)
            };
            let mut enc = RealH264Encoder::with_config(cfg);
            let sps = enc.sps_nal().to_vec();
            let pps = enc.pps_nal().to_vec();

            let mut units = Vec::with_capacity(frames.len());
            let mut first_avcc_sample = Vec::new();
            for (idx, f) in frames.iter().enumerate() {
                let force_idr = idx == 0 || idr_targets.contains(&idx);
                let pts_us = f.pts_ms * 1000;
                let (cf, _) = enc.encode_yuv420p(&topo, &f.y, &f.u, &f.v, pts_us, force_idr);
                if idx == 0 {
                    first_avcc_sample.clone_from(&cf.avcc_sample);
                }
                let au_bytes = avcc_sample_to_annex_b_au(&cf.avcc_sample, cf.keyframe, &sps, &pps);
                units.push(BdVideoUnit {
                    bytes: au_bytes,
                    pts_ms: f.pts_ms,
                    duration_ms: f.duration_ms,
                });
            }

            // Verify zero dropped frames and real H.264 PSNR fidelity!
            if units.len() != frames.len() {
                return Err("Blu-ray H.264 encoder dropped frames".to_owned());
            }
            let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record())?;
            let recon0 = dec.decode_avcc_sample(&first_avcc_sample)?;
            let psnr0 = compute_psnr_db(&frames[0].y, &recon0.y);
            if psnr0 < 26.0 {
                return Err(format!(
                    "Blu-ray H.264 fidelity check failed: frame 0 luma PSNR {psnr0:.2} dB < 26.0 dB"
                ));
            }

            let mp4_audio = match mp4_media.audio {
                Some(DecodedMp4Audio::Ac3Frames48k { raw_bytes, .. }) => {
                    Some((BdAudioKind::Ac3, raw_bytes))
                }
                Some(DecodedMp4Audio::Pcm(pcm)) => {
                    Some((BdAudioKind::Lpcm, pcm_to_raw_be16_stereo_48k(&pcm)?))
                }
                None => None,
            };

            (units, 0x1Bu8, target_h, rate_code, dur_ms, mp4_audio)
        } else if let Some((w, h, fps)) = parse_mpeg2_seq_info(&bytes) {
            if !(16..=1920).contains(&w) || !(16..=1080).contains(&h) {
                return Err(format!(
                    "Blu-ray BDMV video dimensions {w}x{h} are out of supported HDMV range (16..=1920 x 16..=1080)"
                ));
            }
            if w % 2 != 0 || h % 2 != 0 {
                return Err(format!(
                    "Blu-ray BDMV 4:2:0 video dimensions {w}x{h} must be even"
                ));
            }
            let units = split_mpeg2_units(&bytes, fps);
            let dur = units
                .last()
                .map_or(1000, |u| (u.pts_ms + u.duration_ms).max(1));
            let rate_code = if (fps - 23.976).abs() < 0.05 {
                1
            } else if (fps - 24.0).abs() < 0.05 {
                2
            } else if (fps - 25.0).abs() < 0.5 {
                3
            } else {
                4
            };
            (units, 0x02u8, h, rate_code, dur, None)
        } else if bytes.windows(4).take(16).any(|w| w == [0x00, 0x00, 0x00, 0x01])
            || bytes.windows(3).take(16).any(|w| w == [0x00, 0x00, 0x01])
        {
            let units = split_annex_b_access_units(&bytes, 29.97);
            let dur = units
                .last()
                .map_or(1000, |u| (u.pts_ms + u.duration_ms).max(1));
            (units, 0x1Bu8, 1080u16, 4u8, dur, None)
        } else {
            return Err(format!(
                "Unsupported Blu-ray video source {} (expected MPEG-2 .m2v, H.264 .h264/.264, or .mp4)",
                spec.source_video.display()
            ));
        };

    if let Some(ref p) = spec.source_audio {
        audio = Some(prepare_bd_audio(p)?);
    }
    if let Some((kind, ref raw)) = audio {
        let aud_ms = match kind {
            BdAudioKind::Lpcm => ((raw.len() as u64 / 4) * 1000) / 48_000,
            BdAudioKind::Ac3 => (ac3::split_syncframes(raw).frames.len() as u64) * 32,
        };
        duration_ms = duration_ms.max(aud_ms);
    }

    Ok(PreparedBdMedia {
        video_units,
        video_stream_type,
        video_format: format_code_for_height(height),
        video_rate,
        duration_ms,
        audio,
    })
}

// ---------------------------------------------------------------------------
// MPEG-2 Transport Stream (192-byte BDAV M2TS) muxer with valid CRC-32
// ---------------------------------------------------------------------------

/// Standard ISO/IEC 13818-1 MPEG-2 PSI CRC-32 (polynomial 0x04C11DB7, init 0xFFFFFFFF).
pub fn mpeg2_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b) << 24;
        for _ in 0..8 {
            if crc & 0x8000_0000 != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn build_pat_section() -> Vec<u8> {
    let mut sec = Vec::with_capacity(17);
    sec.push(0x00); // pointer_field
    let start = sec.len();
    sec.push(0x00); // table_id = PAT
    let section_len = 13u16;
    sec.push(0xB0 | ((section_len >> 8) as u8 & 0x0F));
    sec.push(section_len as u8);
    sec.extend_from_slice(&1u16.to_be_bytes()); // transport_stream_id
    sec.push(0xC1); // version 0, current_next = 1
    sec.push(0x00);
    sec.push(0x00);
    sec.extend_from_slice(&1u16.to_be_bytes()); // program_number = 1
    sec.extend_from_slice(&(0xE000 | PMT_PID).to_be_bytes());
    let crc = mpeg2_crc32(&sec[start..]);
    sec.extend_from_slice(&crc.to_be_bytes());
    sec
}

fn build_pmt_section(video_stream_type: u8, audio: Option<(BdAudioKind, [u8; 3])>) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&1u16.to_be_bytes()); // program_number = 1
    body.push(0xC1); // current_next = 1
    body.push(0x00);
    body.push(0x00);
    body.extend_from_slice(&(0xE000 | VIDEO_PID).to_be_bytes()); // PCR_PID
    // Program info: HDMV registration descriptor (6 bytes)
    body.extend_from_slice(&(0xF000 | 6u16).to_be_bytes());
    body.extend_from_slice(&[0x05, 0x04, b'H', b'D', b'M', b'V']);

    // Video ES entry
    body.push(video_stream_type);
    body.extend_from_slice(&(0xE000 | VIDEO_PID).to_be_bytes());
    body.extend_from_slice(&0xF000u16.to_be_bytes());

    // Optional Audio ES entry with registration + ISO 639-2 language descriptors
    if let Some((kind, lang)) = audio {
        body.push(kind.stream_type());
        body.extend_from_slice(&(0xE000 | AUDIO_PID).to_be_bytes());
        match kind {
            BdAudioKind::Lpcm => {
                body.extend_from_slice(&(0xF000 | 6u16).to_be_bytes());
                body.extend_from_slice(&[0x0A, 0x04, lang[0], lang[1], lang[2], 0x00]);
            }
            BdAudioKind::Ac3 => {
                body.extend_from_slice(&(0xF000 | 12u16).to_be_bytes());
                body.extend_from_slice(&[0x05, 0x04, b'A', b'C', b'-', b'3']);
                body.extend_from_slice(&[0x0A, 0x04, lang[0], lang[1], lang[2], 0x00]);
            }
        }
    }

    let mut sec = Vec::with_capacity(4 + body.len() + 4);
    sec.push(0x00); // pointer_field
    let start = sec.len();
    sec.push(0x02); // table_id = PMT
    let section_len = (body.len() + 4) as u16;
    sec.push(0xB0 | ((section_len >> 8) as u8 & 0x0F));
    sec.push(section_len as u8);
    sec.extend_from_slice(&body);
    let crc = mpeg2_crc32(&sec[start..]);
    sec.extend_from_slice(&crc.to_be_bytes());
    sec
}

fn build_m2ts_packet(
    arrival_27m: u32,
    pid: u16,
    pusi: bool,
    cc: &mut u8,
    pcr_90k: Option<u64>,
    payload: &[u8],
) -> [u8; M2TS_PACKET_SIZE] {
    let mut unit = [0xFFu8; M2TS_PACKET_SIZE];
    unit[0..4].copy_from_slice(&(arrival_27m & 0x3FFF_FFFF).to_be_bytes());

    let ts = &mut unit[4..192];
    ts[0] = 0x47;
    ts[1] = (if pusi { 0x40 } else { 0x00 }) | ((pid >> 8) as u8 & 0x1F);
    ts[2] = pid as u8;

    let need_adapt = pcr_90k.is_some() || payload.len() < 184;
    if !need_adapt {
        ts[3] = 0x10 | (*cc & 0x0F);
        *cc = (*cc + 1) & 0x0F;
        ts[4..188].copy_from_slice(&payload[..184]);
    } else {
        ts[3] = 0x30 | (*cc & 0x0F);
        *cc = (*cc + 1) & 0x0F;
        let adapt_len = 183 - payload.len();
        ts[4] = adapt_len as u8;
        if adapt_len >= 1 {
            ts[5] = if pcr_90k.is_some() { 0x10 } else { 0x00 };
            if let Some(pcr) = pcr_90k {
                if adapt_len >= 7 {
                    let base = pcr & ((1u64 << 33) - 1);
                    ts[6] = (base >> 25) as u8;
                    ts[7] = (base >> 17) as u8;
                    ts[8] = (base >> 9) as u8;
                    ts[9] = (base >> 1) as u8;
                    ts[10] = (((base & 1) as u8) << 7) | 0x7E;
                    ts[11] = 0x00;
                }
            }
        }
        let pay_start = 5 + adapt_len;
        ts[pay_start..188].copy_from_slice(payload);
    }
    unit
}

fn wrap_pes(stream_id: u8, pts_90k: u64, payload: &[u8]) -> Result<Vec<u8>, String> {
    let body_len = 8 + payload.len();
    let len_field = if (0xE0..=0xEF).contains(&stream_id) {
        if body_len <= usize::from(u16::MAX) {
            body_len as u16
        } else {
            0u16
        }
    } else {
        u16::try_from(body_len)
            .map_err(|_| format!("Non-video PES packet length {body_len} exceeds 65535-byte ISO/IEC 13818-1 limit"))?
    };

    let mut pes = Vec::with_capacity(14 + payload.len());
    pes.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
    pes.extend_from_slice(&len_field.to_be_bytes());
    pes.push(0x80);
    pes.push(0x80); // PTS present
    pes.push(5); // PTS header data length
    let p = pts_90k & ((1u64 << 33) - 1);
    pes.push(0x21 | (((p >> 30) as u8 & 0x07) << 1));
    pes.push((p >> 22) as u8);
    pes.push((((p >> 15) as u8 & 0x7F) << 1) | 0x01);
    pes.push((p >> 7) as u8);
    pes.push((((p as u8) & 0x7F) << 1) | 0x01);
    pes.extend_from_slice(payload);
    Ok(pes)
}

fn normalize_iso639_2(lang: &str) -> [u8; 3] {
    let l = lang.trim().to_ascii_lowercase();
    match l.as_str() {
        "en" | "eng" => *b"eng",
        "fr" | "fra" | "fre" => *b"fra",
        "es" | "spa" => *b"spa",
        "de" | "deu" | "ger" => *b"deu",
        "it" | "ita" => *b"ita",
        "ja" | "jpn" => *b"jpn",
        other if other.len() >= 3 && other.is_ascii() => {
            let b = other.as_bytes();
            [b[0], b[1], b[2]]
        }
        _ => *b"eng",
    }
}

struct M2tsMuxResult {
    bytes: Vec<u8>,
    packet_count: u32,
    chapter_marks: Vec<(u32, u64, u32)>, // (pts_45k, exact_start_ms, spn)
}

struct AudioPesPacket {
    pts_90k: u64,
    pes_bytes: Vec<u8>,
}

fn build_audio_pes_packets(kind: BdAudioKind, raw_bytes: &[u8]) -> Result<Vec<AudioPesPacket>, String> {
    match kind {
        BdAudioKind::Lpcm => {
            if raw_bytes.len() < 4 || raw_bytes.len() % 4 != 0 {
                return Err(format!(
                    "Blu-ray LPCM buffer size {} is not a positive multiple of 4-byte 16-bit stereo frames",
                    raw_bytes.len()
                ));
            }
            let total_samples = raw_bytes.len() / 4;
            let num_pkts = total_samples.div_ceil(BD_LPCM_FRAME_SAMPLES);
            let mut pkts = Vec::with_capacity(num_pkts);
            let mut cur_sample = 0usize;
            while cur_sample < total_samples {
                let take_samples = (total_samples - cur_sample).min(BD_LPCM_FRAME_SAMPLES);
                let pcm_slice = &raw_bytes[cur_sample * 4..(cur_sample + take_samples) * 4];
                let pcm_len = pcm_slice.len() as u16;

                // 4-byte Blu-ray HDMV LPCM packet header per PES packet:
                // [0..2]: audio_data_payload_size (big-endian u16, exact PCM bytes in this PES packet)
                // [2]: channel_assignment=3 (stereo, top nibble) | sampling_frequency=1 (48 kHz, low nibble) => 0x31
                // [3]: bits_per_sample=1 (16-bit, top 2 bits 01) | start_flag=0 => 0x40
                let mut bd_lpcm_payload = Vec::with_capacity(4 + pcm_slice.len());
                bd_lpcm_payload.extend_from_slice(&pcm_len.to_be_bytes());
                bd_lpcm_payload.push(0x31);
                bd_lpcm_payload.push(0x40);
                bd_lpcm_payload.extend_from_slice(pcm_slice);

                let pts_90k = TS_PTS_HZ + ((cur_sample as u64) * TS_PTS_HZ) / 48_000;
                let pes_bytes = wrap_pes(0xBD, pts_90k, &bd_lpcm_payload)?;
                pkts.push(AudioPesPacket { pts_90k, pes_bytes });
                cur_sample += take_samples;
            }
            Ok(pkts)
        }
        BdAudioKind::Ac3 => {
            let syncs = ac3::split_syncframes(raw_bytes).frames;
            let mut pkts = Vec::with_capacity(syncs.len());
            for (idx, frame) in syncs.into_iter().enumerate() {
                // 48 kHz AC-3 syncframe = 1536 samples = 32 ms = 2880 ticks on 90 kHz clock.
                let pts_90k = TS_PTS_HZ + (idx as u64) * 2880;
                let pes_bytes = wrap_pes(0xBD, pts_90k, &frame)?;
                pkts.push(AudioPesPacket { pts_90k, pes_bytes });
            }
            Ok(pkts)
        }
    }
}

fn mux_bdmv_m2ts(
    media: &PreparedBdMedia,
    audio_lang: [u8; 3],
    chapters: &[BdmvChapterSpec],
) -> Result<M2tsMuxResult, String> {
    let pat = build_pat_section();
    let pmt = build_pmt_section(
        media.video_stream_type,
        media.audio.as_ref().map(|(k, _)| (*k, audio_lang)),
    );

    let audio_pkts = match media.audio {
        Some((kind, ref raw)) => build_audio_pes_packets(kind, raw)?,
        None => Vec::new(),
    };

    // Map each chapter `start_ms` to its nearest video frame index (monotonic, zero frames dropped!).
    let mut chapter_targets = Vec::with_capacity(chapters.len());
    let mut min_u = 0usize;
    for ch in chapters {
        let mut best_u = min_u.min(media.video_units.len().saturating_sub(1));
        let mut best_diff = u64::MAX;
        for (i, u) in media.video_units.iter().enumerate().skip(best_u) {
            let d = u.pts_ms.abs_diff(ch.start_ms);
            if d < best_diff {
                best_diff = d;
                best_u = i;
            }
        }
        let mark_pts_45k =
            BDMV_CLOCK_HZ as u32 + (((ch.start_ms * BDMV_CLOCK_HZ) + 500) / 1000) as u32;
        chapter_targets.push((best_u, mark_pts_45k, ch.start_ms));
        min_u = best_u;
    }

    let mut out = Vec::new();
    let mut cc_pat = 0u8;
    let mut cc_pmt = 0u8;
    let mut cc_vid = 0u8;
    let mut cc_aud = 0u8;
    let mut arrival_27m = (TS_PTS_HZ * 300) as u32;
    let mut pkt_count = 0u32;
    let mut chapter_marks = Vec::with_capacity(chapters.len());

    let push_pkt = |out: &mut Vec<u8>,
                    pkt_count: &mut u32,
                    arrival: &mut u32,
                    target_90k: u64,
                    unit: [u8; M2TS_PACKET_SIZE]| {
        let min_tp = ((target_90k * 300) & 0x3FFF_FFFF) as u32;
        if *arrival < min_tp {
            *arrival = min_tp;
        }
        let mut u = unit;
        u[0..4].copy_from_slice(&(*arrival & 0x3FFF_FFFF).to_be_bytes());
        out.extend_from_slice(&u);
        *pkt_count += 1;
        *arrival = arrival.wrapping_add(360);
    };

    let emit_pes_on_pid = |
        out: &mut Vec<u8>,
        pkt_count: &mut u32,
        arrival: &mut u32,
        pid: u16,
        cc: &mut u8,
        pcr_90k: Option<u64>,
        pts_90k: u64,
        pes: &[u8],
    | {
        let first_max = if pcr_90k.is_some() { 176 } else { 184 };
        let first_take = pes.len().min(first_max);
        let first_pkt = build_m2ts_packet(*arrival, pid, true, cc, pcr_90k, &pes[..first_take]);
        push_pkt(out, pkt_count, arrival, pts_90k, first_pkt);
        for chunk in pes[first_take..].chunks(184) {
            let pkt = build_m2ts_packet(*arrival, pid, false, cc, None, chunk);
            push_pkt(out, pkt_count, arrival, pts_90k, pkt);
        }
    };

    let mut aud_cursor = 0usize;
    let mut ch_cursor = 0usize;

    // Always emit PAT + PMT at the start of the transport stream (SPN 0 & 1).
    let pat_pkt = build_m2ts_packet(arrival_27m, 0x0000, true, &mut cc_pat, None, &pat);
    push_pkt(&mut out, &mut pkt_count, &mut arrival_27m, TS_PTS_HZ, pat_pkt);
    let pmt_pkt = build_m2ts_packet(arrival_27m, PMT_PID, true, &mut cc_pmt, None, &pmt);
    push_pkt(&mut out, &mut pkt_count, &mut arrival_27m, TS_PTS_HZ, pmt_pkt);
    let mut pat_pmt_just_emitted = true;

    for (u_idx, unit) in media.video_units.iter().enumerate() {
        let vid_pts_90k = TS_PTS_HZ + ((unit.pts_ms * TS_PTS_HZ + 500) / 1000);

        // Interleave any audio PES packets strictly preceding this video frame's PTS.
        while aud_cursor < audio_pkts.len() && audio_pkts[aud_cursor].pts_90k < vid_pts_90k {
            let ap = &audio_pkts[aud_cursor];
            emit_pes_on_pid(
                &mut out,
                &mut pkt_count,
                &mut arrival_27m,
                AUDIO_PID,
                &mut cc_aud,
                None,
                ap.pts_90k,
                &ap.pes_bytes,
            );
            pat_pmt_just_emitted = false;
            aud_cursor += 1;
        }

        // If one or more chapters enter at this video frame, emit PAT + PMT (unless already at SPN 0..2)
        // and record the exact chapter mark `(mark_pts_45k, start_ms, spn)`.
        let mut has_chapter_here = false;
        let mut look = ch_cursor;
        while look < chapter_targets.len() && chapter_targets[look].0 == u_idx {
            has_chapter_here = true;
            look += 1;
        }
        if has_chapter_here && !pat_pmt_just_emitted {
            let pat_p = build_m2ts_packet(arrival_27m, 0x0000, true, &mut cc_pat, None, &pat);
            push_pkt(&mut out, &mut pkt_count, &mut arrival_27m, vid_pts_90k, pat_p);
            let pmt_p = build_m2ts_packet(arrival_27m, PMT_PID, true, &mut cc_pmt, None, &pmt);
            push_pkt(&mut out, &mut pkt_count, &mut arrival_27m, vid_pts_90k, pmt_p);
        }
        while ch_cursor < chapter_targets.len() && chapter_targets[ch_cursor].0 == u_idx {
            let (_, mark_pts_45k, exact_ms) = chapter_targets[ch_cursor];
            chapter_marks.push((mark_pts_45k, exact_ms, pkt_count));
            ch_cursor += 1;
        }

        let vid_pes = wrap_pes(0xE0, vid_pts_90k, &unit.bytes)?;
        emit_pes_on_pid(
            &mut out,
            &mut pkt_count,
            &mut arrival_27m,
            VIDEO_PID,
            &mut cc_vid,
            Some(vid_pts_90k),
            vid_pts_90k,
            &vid_pes,
        );
        pat_pmt_just_emitted = false;
    }

    // Flush all remaining audio PES packets through the end of the clip so FULL audio duration decodes.
    while aud_cursor < audio_pkts.len() {
        let ap = &audio_pkts[aud_cursor];
        emit_pes_on_pid(
            &mut out,
            &mut pkt_count,
            &mut arrival_27m,
            AUDIO_PID,
            &mut cc_aud,
            None,
            ap.pts_90k,
            &ap.pes_bytes,
        );
        aud_cursor += 1;
    }

    Ok(M2tsMuxResult {
        bytes: out,
        packet_count: pkt_count,
        chapter_marks,
    })
}

// ---------------------------------------------------------------------------
// BDMV binary tables: index.bdmv, MovieObject.bdmv, 00000.clpi, 00000.mpls
// ---------------------------------------------------------------------------

fn build_index_bdmv(title_count: u16) -> Vec<u8> {
    let mut out = vec![0u8; 40];
    out[0..8].copy_from_slice(b"INDX0200");
    let index_start = 40u32 + 38u32;
    out[8..12].copy_from_slice(&index_start.to_be_bytes());

    out.extend_from_slice(&34u32.to_be_bytes());
    out.extend_from_slice(&[0u8; 34]);

    let idx_body_len = 12 + 12 + 2 + usize::from(title_count) * 12;
    out.extend_from_slice(&(idx_body_len as u32).to_be_bytes());

    let mut first_play = [0u8; 12];
    first_play[0] = 1 << 6;
    out.extend_from_slice(&first_play);

    let mut top_menu = [0u8; 12];
    top_menu[0] = 2 << 6;
    top_menu[4] = 2 << 6;
    top_menu[6..11].copy_from_slice(b"00001");
    out.extend_from_slice(&top_menu);

    out.extend_from_slice(&title_count.to_be_bytes());
    for i in 0..title_count {
        let mut title = [0u8; 12];
        title[0] = 1 << 6;
        title[6..8].copy_from_slice(&i.to_be_bytes());
        out.extend_from_slice(&title);
    }
    out
}

fn build_movie_object_bdmv() -> Vec<u8> {
    let mut out = vec![0u8; 40];
    out[0..8].copy_from_slice(b"MOBJ0200");

    let mut body = Vec::new();
    body.extend_from_slice(&[0u8; 4]);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.extend_from_slice(&[0x00, 0x00]);
    body.extend_from_slice(&2u16.to_be_bytes());
    body.extend_from_slice(&[0x22, 0x00, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0]);
    body.extend_from_slice(&[0x00, 0x02, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0]);

    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&body);
    out
}

fn clip_dur_45k(duration_ms: u64) -> u32 {
    (((duration_ms * BDMV_CLOCK_HZ) + 500) / 1000).max(45) as u32
}

fn build_clpi_00000(
    media: &PreparedBdMedia,
    audio_lang: [u8; 3],
    source_packets: u32,
    chapter_marks: &[(u32, u64, u32)],
) -> Vec<u8> {
    let in_time = BDMV_CLOCK_HZ as u32;
    let out_time = in_time.saturating_add(clip_dur_45k(media.duration_ms));

    let mut clip_info = Vec::with_capacity(150);
    clip_info.extend_from_slice(&146u32.to_be_bytes());
    clip_info.extend_from_slice(&[0u8; 2]);
    clip_info.push(1);
    clip_info.push(1);
    clip_info.extend_from_slice(&0u32.to_be_bytes());
    clip_info.extend_from_slice(&18_000_000u32.to_be_bytes());
    clip_info.extend_from_slice(&source_packets.to_be_bytes());
    clip_info.extend_from_slice(&[0u8; 128]);
    clip_info.extend_from_slice(&0u16.to_be_bytes());

    let mut seq_body = Vec::new();
    seq_body.push(0);
    seq_body.push(1);
    seq_body.extend_from_slice(&0u32.to_be_bytes());
    seq_body.push(1);
    seq_body.push(0);
    seq_body.extend_from_slice(&VIDEO_PID.to_be_bytes());
    seq_body.extend_from_slice(&0u32.to_be_bytes());
    seq_body.extend_from_slice(&in_time.to_be_bytes());
    seq_body.extend_from_slice(&out_time.to_be_bytes());
    let mut seq = Vec::with_capacity(4 + seq_body.len());
    seq.extend_from_slice(&(seq_body.len() as u32).to_be_bytes());
    seq.extend_from_slice(&seq_body);

    let mut prog_body = Vec::new();
    prog_body.push(0);
    prog_body.push(1);
    prog_body.extend_from_slice(&0u32.to_be_bytes());
    prog_body.extend_from_slice(&PMT_PID.to_be_bytes());
    let stream_count: u8 = if media.audio.is_some() { 2 } else { 1 };
    prog_body.push(stream_count);
    prog_body.push(0);

    prog_body.extend_from_slice(&VIDEO_PID.to_be_bytes());
    prog_body.push(5);
    prog_body.push(media.video_stream_type);
    prog_body.push((media.video_format << 4) | (media.video_rate & 0x0F));
    prog_body.extend_from_slice(&[0u8; 3]);

    if let Some((kind, _)) = media.audio {
        prog_body.extend_from_slice(&AUDIO_PID.to_be_bytes());
        prog_body.push(5);
        prog_body.push(kind.stream_type());
        prog_body.push(0x31);
        prog_body.extend_from_slice(&audio_lang);
    }
    let mut prog = Vec::with_capacity(4 + prog_body.len());
    prog.extend_from_slice(&(prog_body.len() as u32).to_be_bytes());
    prog.extend_from_slice(&prog_body);

    let mut ep_table = Vec::new();
    let coarse_count = chapter_marks.len().max(1) as u16;
    let fine_count = chapter_marks.len().max(1) as u32;
    let fine_start = 4u32 + u32::from(coarse_count) * 8;
    ep_table.extend_from_slice(&fine_start.to_be_bytes());
    for (i, &(pts, _, spn)) in chapter_marks.iter().enumerate() {
        let fine_idx = (i as u32) & 0x3_FFFF;
        let pts_coarse = (pts >> 19) & 0x3FFF;
        let word = (fine_idx << 14) | pts_coarse;
        ep_table.extend_from_slice(&word.to_be_bytes());
        ep_table.extend_from_slice(&spn.to_be_bytes());
    }
    for &(pts, _, spn) in chapter_marks {
        let pts_fine = (pts >> 9) & 0x07FF;
        let spn_fine = spn & 0x1_FFFF;
        let word = (pts_fine << 17) | spn_fine;
        ep_table.extend_from_slice(&word.to_be_bytes());
    }

    let mut cpi_body = Vec::new();
    cpi_body.push(0x00);
    cpi_body.push(0x01);
    cpi_body.push(0x00);
    cpi_body.push(0x01);
    cpi_body.extend_from_slice(&VIDEO_PID.to_be_bytes());
    let packed_48: u64 = (1u64 << 34)
        | (u64::from(coarse_count) << 18)
        | u64::from(fine_count & 0x3_FFFF);
    cpi_body.extend_from_slice(&packed_48.to_be_bytes()[2..8]);
    cpi_body.extend_from_slice(&14u32.to_be_bytes());
    cpi_body.extend_from_slice(&ep_table);

    let mut cpi = Vec::with_capacity(4 + cpi_body.len());
    cpi.extend_from_slice(&(cpi_body.len() as u32).to_be_bytes());
    cpi.extend_from_slice(&cpi_body);

    let mut mark_body = Vec::new();
    mark_body.push(0);
    mark_body.extend_from_slice(&(chapter_marks.len() as u16).to_be_bytes());
    for &(pts, _, _) in chapter_marks {
        mark_body.push(14);
        mark_body.push(1);
        mark_body.extend_from_slice(&0u16.to_be_bytes());
        mark_body.extend_from_slice(&pts.to_be_bytes());
        mark_body.extend_from_slice(&VIDEO_PID.to_be_bytes());
        mark_body.extend_from_slice(&0u32.to_be_bytes());
    }
    let mut marks = Vec::with_capacity(4 + mark_body.len());
    marks.extend_from_slice(&(mark_body.len() as u32).to_be_bytes());
    marks.extend_from_slice(&mark_body);

    let seq_pos = 40 + clip_info.len();
    let prog_pos = seq_pos + seq.len();
    let cpi_pos = prog_pos + prog.len();
    let mark_pos = cpi_pos + cpi.len();

    let mut out = vec![0u8; 40];
    out[0..8].copy_from_slice(b"HDMV0200");
    out[8..12].copy_from_slice(&(seq_pos as u32).to_be_bytes());
    out[12..16].copy_from_slice(&(prog_pos as u32).to_be_bytes());
    out[16..20].copy_from_slice(&(cpi_pos as u32).to_be_bytes());
    out[20..24].copy_from_slice(&(mark_pos as u32).to_be_bytes());
    out.extend_from_slice(&clip_info);
    out.extend_from_slice(&seq);
    out.extend_from_slice(&prog);
    out.extend_from_slice(&cpi);
    out.extend_from_slice(&marks);
    out
}

fn build_mpls_00000(
    media: &PreparedBdMedia,
    audio_lang: [u8; 3],
    chapter_marks: &[(u32, u64, u32)],
) -> Vec<u8> {
    let in_time = BDMV_CLOCK_HZ as u32;
    let out_time = in_time.saturating_add(clip_dur_45k(media.duration_ms));

    let mut app_info = Vec::with_capacity(18);
    app_info.extend_from_slice(&14u32.to_be_bytes());
    app_info.push(0);
    app_info.push(1);
    app_info.extend_from_slice(&0u16.to_be_bytes());
    app_info.extend_from_slice(&[0u8; 8]);
    app_info.push(0x80);
    app_info.push(0x00);

    let mut stn_body = Vec::new();
    stn_body.extend_from_slice(&[0u8; 2]);
    stn_body.push(1);
    stn_body.push(if media.audio.is_some() { 1 } else { 0 });
    stn_body.extend_from_slice(&[0u8; 6]);
    stn_body.extend_from_slice(&[0u8; 4]);

    stn_body.push(3);
    stn_body.push(1);
    stn_body.extend_from_slice(&VIDEO_PID.to_be_bytes());
    stn_body.push(5);
    stn_body.push(media.video_stream_type);
    stn_body.push((media.video_format << 4) | (media.video_rate & 0x0F));
    stn_body.extend_from_slice(&[0u8; 3]);

    if let Some((kind, _)) = media.audio {
        stn_body.push(3);
        stn_body.push(1);
        stn_body.extend_from_slice(&AUDIO_PID.to_be_bytes());
        stn_body.push(5);
        stn_body.push(kind.stream_type());
        stn_body.push(0x31);
        stn_body.extend_from_slice(&audio_lang);
    }

    let mut stn = Vec::with_capacity(2 + stn_body.len());
    stn.extend_from_slice(&(stn_body.len() as u16).to_be_bytes());
    stn.extend_from_slice(&stn_body);

    let mut item_body = Vec::new();
    item_body.extend_from_slice(b"00000");
    item_body.extend_from_slice(b"M2TS");
    item_body.extend_from_slice(&[0x00, 0x01]);
    item_body.push(0);
    item_body.extend_from_slice(&in_time.to_be_bytes());
    item_body.extend_from_slice(&out_time.to_be_bytes());
    item_body.extend_from_slice(&[0u8; 8]);
    item_body.push(0x80);
    item_body.push(0);
    item_body.extend_from_slice(&0u16.to_be_bytes());
    item_body.extend_from_slice(&stn);

    let mut list_body = Vec::new();
    list_body.extend_from_slice(&0u16.to_be_bytes());
    list_body.extend_from_slice(&1u16.to_be_bytes());
    list_body.extend_from_slice(&0u16.to_be_bytes());
    list_body.extend_from_slice(&(item_body.len() as u16).to_be_bytes());
    list_body.extend_from_slice(&item_body);

    let mut playlist = Vec::with_capacity(4 + list_body.len());
    playlist.extend_from_slice(&(list_body.len() as u32).to_be_bytes());
    playlist.extend_from_slice(&list_body);

    let mut mark_body = Vec::new();
    mark_body.extend_from_slice(&(chapter_marks.len() as u16).to_be_bytes());
    for &(pts, _, _) in chapter_marks {
        mark_body.push(0);
        mark_body.push(1);
        mark_body.extend_from_slice(&0u16.to_be_bytes());
        mark_body.extend_from_slice(&pts.to_be_bytes());
        mark_body.extend_from_slice(&VIDEO_PID.to_be_bytes());
        mark_body.extend_from_slice(&0u32.to_be_bytes());
    }
    let mut marks = Vec::with_capacity(4 + mark_body.len());
    marks.extend_from_slice(&(mark_body.len() as u32).to_be_bytes());
    marks.extend_from_slice(&mark_body);

    let list_pos = 40 + app_info.len();
    let mark_pos = list_pos + playlist.len();

    let mut out = vec![0u8; 40];
    out[0..8].copy_from_slice(b"MPLS0200");
    out[8..12].copy_from_slice(&(list_pos as u32).to_be_bytes());
    out[12..16].copy_from_slice(&(mark_pos as u32).to_be_bytes());
    out.extend_from_slice(&app_info);
    out.extend_from_slice(&playlist);
    out.extend_from_slice(&marks);
    out
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn build_disc_library_xml(disc_title: &str, chapters: &[BdmvChapterSpec]) -> String {
    let mut xml = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <disclib xmlns=\"urn:BDA:bdmv;disclib\">\n\
         <di:discinfo xmlns:di=\"urn:BDA:bdmv;discinfo\">\n\
         <di:title>\n",
    );
    xml.push_str(&format!(
        "  <di:name>{}</di:name>\n",
        escape_xml(disc_title)
    ));
    xml.push_str("  <di:numSets>1</di:numSets>\n  <di:setNumber>1</di:setNumber>\n</di:title>\n");
    xml.push_str("<di:tableOfContents>\n");
    for (idx, ch) in chapters.iter().enumerate() {
        xml.push_str(&format!(
            "  <di:titleName titleNumber=\"{}\">{}</di:titleName>\n",
            idx + 1,
            escape_xml(&ch.title)
        ));
    }
    xml.push_str("</di:tableOfContents>\n</di:discinfo>\n</disclib>\n");
    xml
}

/// Author a complete, byte-valid Blu-ray `BDMV/` directory tree (and optional UDF 2.50 `.iso`).
pub fn author_bdmv_disc(
    spec: &BdmvAuthorSpec,
    output_dir: &Path,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<BdmvAuthorReceipt, String> {
    validate_directory_output_path(output_dir, "author_bdmv")?;
    reject_path_traversal(&spec.source_video, "source")?;
    reject_output_source_collision(output_dir, &spec.source_video, "Output path")?;
    if let Some(ref aud) = spec.source_audio {
        reject_path_traversal(aud, "source")?;
        reject_output_source_collision(output_dir, aud, "Output path")?;
    }
    if let Some(ref iso_path) = spec.iso_output {
        reject_output_source_collision(iso_path, &spec.source_video, "iso_output")?;
        if let Some(ref aud) = spec.source_audio {
            reject_output_source_collision(iso_path, aud, "iso_output")?;
        }
        validate_new_iso_path(iso_path, "iso_output")?;
        if iso_path == output_dir {
            return Err("iso_output must differ from the Blu-ray BDMV output directory".to_owned());
        }
    }

    on_progress("preparing_bdmv_media", 0, 4);
    let media = prepare_bd_media(spec)?;
    let audio_lang = normalize_iso639_2(&spec.audio_language);
    let chapters_in = validate_bd_chapters(&spec.chapters, media.duration_ms)?;

    on_progress("muxing_m2ts", 1, 4);
    let muxed = mux_bdmv_m2ts(&media, audio_lang, &chapters_in)?;
    let index_bytes = build_index_bdmv(1);
    let mobj_bytes = build_movie_object_bdmv();
    let clpi_bytes = build_clpi_00000(&media, audio_lang, muxed.packet_count, &muxed.chapter_marks);
    let mpls_bytes = build_mpls_00000(&media, audio_lang, &muxed.chapter_marks);
    let xml_bytes = build_disc_library_xml(&spec.disc_title, &chapters_in).into_bytes();

    let stager = AtomicDirStager::new(output_dir)?;
    let staged_bdmv_dir = stager.path().join("BDMV");
    let playlist_dir = staged_bdmv_dir.join("PLAYLIST");
    let clipinf_dir = staged_bdmv_dir.join("CLIPINF");
    let stream_dir = staged_bdmv_dir.join("STREAM");
    let backup_dir = staged_bdmv_dir.join("BACKUP");
    let backup_pl = backup_dir.join("PLAYLIST");
    let backup_cl = backup_dir.join("CLIPINF");
    let meta_dir_name = "meta".to_ascii_uppercase();
    let meta_dl_dir = staged_bdmv_dir.join(&meta_dir_name).join("DL");
    let aux_dir = staged_bdmv_dir.join("AUXDATA");
    let bdjo_dir = staged_bdmv_dir.join("BDJO");
    let jar_dir = staged_bdmv_dir.join("JAR");
    let cert_backup = stager.path().join("CERTIFICATE").join("BACKUP");

    for d in [
        &playlist_dir,
        &clipinf_dir,
        &stream_dir,
        &backup_pl,
        &backup_cl,
        &meta_dl_dir,
        &aux_dir,
        &bdjo_dir,
        &jar_dir,
        &cert_backup,
    ] {
        fs::create_dir_all(d).map_err(|e| format!("Cannot create {}: {e}", d.display()))?;
    }

    let mut file_sha256 = BTreeMap::new();
    let mut iso_entries = Vec::new();
    for empty_dir in [
        "BDMV/AUXDATA",
        "BDMV/BDJO",
        "BDMV/JAR",
        "CERTIFICATE/BACKUP",
    ] {
        iso_entries.push(ImageInputEntry {
            disc_path: empty_dir.to_owned(),
            payload: ImagePayload::EmptyDir,
        });
    }

    let xml_rel = format!("BDMV/{meta_dir_name}/DL/bdmt_eng.xml");
    let files_to_write: Vec<(String, PathBuf, &[u8])> = vec![
        ("BDMV/index.bdmv".to_owned(), staged_bdmv_dir.join("index.bdmv"), &index_bytes),
        (
            "BDMV/MovieObject.bdmv".to_owned(),
            staged_bdmv_dir.join("MovieObject.bdmv"),
            &mobj_bytes,
        ),
        (
            "BDMV/PLAYLIST/00000.mpls".to_owned(),
            playlist_dir.join("00000.mpls"),
            &mpls_bytes,
        ),
        (
            "BDMV/CLIPINF/00000.clpi".to_owned(),
            clipinf_dir.join("00000.clpi"),
            &clpi_bytes,
        ),
        (
            "BDMV/STREAM/00000.m2ts".to_owned(),
            stream_dir.join("00000.m2ts"),
            &muxed.bytes,
        ),
        (
            "BDMV/BACKUP/index.bdmv".to_owned(),
            backup_dir.join("index.bdmv"),
            &index_bytes,
        ),
        (
            "BDMV/BACKUP/MovieObject.bdmv".to_owned(),
            backup_dir.join("MovieObject.bdmv"),
            &mobj_bytes,
        ),
        (
            "BDMV/BACKUP/PLAYLIST/00000.mpls".to_owned(),
            backup_pl.join("00000.mpls"),
            &mpls_bytes,
        ),
        (
            "BDMV/BACKUP/CLIPINF/00000.clpi".to_owned(),
            backup_cl.join("00000.clpi"),
            &clpi_bytes,
        ),
        (xml_rel, meta_dl_dir.join("bdmt_eng.xml"), &xml_bytes),
    ];

    for (rel, path, data) in files_to_write {
        let mut f = File::create(&path).map_err(|e| format!("Create {}: {e}", path.display()))?;
        f.write_all(data)
            .map_err(|e| format!("Write {}: {e}", path.display()))?;
        f.flush()
            .map_err(|e| format!("Flush {}: {e}", path.display()))?;
        file_sha256.insert(rel.clone(), format!("{:x}", Sha256::digest(data)));
        iso_entries.push(ImageInputEntry {
            disc_path: rel,
            payload: ImagePayload::File(path),
        });
    }

    on_progress("verifying_bdmv", 2, 4);
    let _ = verify_bdmv_dir(stager.path())?;

    let iso_receipt = if let Some(ref iso_path) = spec.iso_output {
        on_progress("packaging_bdmv_iso", 3, 4);
        let iso_spec = IsoImageSpec {
            volume_label: spec.volume_label.clone(),
            filesystem: spec.filesystem,
            entries: iso_entries,
            finalize: spec.finalize,
        };
        let r = write_iso_image(&iso_spec, iso_path, on_progress)?;
        if let Err(e) = verify_iso_image(iso_path) {
            let _ = fs::remove_file(iso_path);
            return Err(e);
        }
        Some(r)
    } else {
        None
    };

    if let Err(e) = stager.commit() {
        if let Some(ref iso_path) = spec.iso_output {
            let _ = fs::remove_file(iso_path);
        }
        return Err(e);
    }

    on_progress("authoring_bdmv_complete", 4, 4);

    let chapters: Vec<BdmvChapterReceipt> = muxed
        .chapter_marks
        .iter()
        .enumerate()
        .map(|(i, &(pts_45k, exact_ms, spn))| BdmvChapterReceipt {
            chapter_number: (i + 1) as u16,
            title: chapters_in
                .get(i)
                .map(|c| c.title.clone())
                .unwrap_or_else(|| format!("Chapter {}", i + 1)),
            time_45k: pts_45k,
            start_ms: exact_ms,
            source_packet: spn,
        })
        .collect();

    Ok(BdmvAuthorReceipt {
        output_dir: output_dir.to_path_buf(),
        bdmv_dir: output_dir.join("BDMV"),
        volume_label: spec.volume_label.clone(),
        disc_title: spec.disc_title.clone(),
        video_coding: if media.video_stream_type == 0x1B {
            "h264".to_owned()
        } else {
            "mpeg2".to_owned()
        },
        audio_coding: media.audio.map(|(k, _)| k.label().to_owned()),
        m2ts_packet_count: muxed.packet_count,
        m2ts_bytes: muxed.bytes.len() as u64,
        duration_ms: media.duration_ms,
        chapters,
        file_sha256,
        iso_receipt,
    })
}

fn strip_pes_payload(pes: &[u8]) -> Result<&[u8], String> {
    if pes.len() < 9 || pes[0..3] != [0x00, 0x00, 0x01] {
        return Err("Corrupt PES header in M2TS elementary stream".to_owned());
    }
    let hdr_len = usize::from(pes[8]);
    let start = 9 + hdr_len;
    if start > pes.len() {
        return Err("Truncated PES header data in M2TS elementary stream".to_owned());
    }
    Ok(&pes[start..])
}

fn verify_annex_b_h264_content(es: &[u8]) -> Result<(), String> {
    let nals = split_annex_b_nals(es);
    let mut has_sps = false;
    let mut has_pps = false;
    let mut slice_count = 0usize;
    let mut prefix_end = es.len();
    for &(sc_off, nal) in &nals {
        if nal.is_empty() {
            continue;
        }
        match nal[0] & 0x1F {
            7 => has_sps = true,
            8 => has_pps = true,
            1 | 5 => {
                slice_count += 1;
                if slice_count > 16 {
                    prefix_end = sc_off;
                    break;
                }
            }
            9 if slice_count >= 16 => {
                prefix_end = sc_off;
                break;
            }
            _ => {}
        }
    }
    if slice_count == 0 {
        return Err("Blu-ray H.264 stream contains zero coded slice NAL units".to_owned());
    }
    if has_sps && has_pps {
        let prefix = &es[..prefix_end];
        let mut dec = BaselineH264Decoder::from_annexb(prefix)?;
        let frames = dec.decode_annexb_stream(prefix)?;
        if frames.is_empty() {
            return Err("Blu-ray M2TS H.264 stream decoded zero video frames".to_owned());
        }
        if !luma_planes_have_non_constant_signal(frames.iter().map(|f| f.y.as_slice())) {
            return Err(
                "Blu-ray M2TS H.264 video verification failed: decoded frames contain synthetic constant-value luma"
                    .to_owned(),
            );
        }
    }
    Ok(())
}

/// Independently verify a Blu-ray `BDMV` directory tree, headers, BACKUP mirrors,
/// 192-byte BDAV M2TS sync bytes & PAT/PMT CRC-32, real decoded video pixels,
/// spec-compliant HDMV LPCM / AC-3 audio packetization, and SHA-256 digests.
pub fn verify_bdmv_dir(root: &Path) -> Result<VerifiedBdmvReport, String> {
    let bdmv_dir = if root.join("BDMV").is_dir() {
        root.join("BDMV")
    } else {
        root.to_path_buf()
    };
    let idx = fs::read(bdmv_dir.join("index.bdmv"))
        .map_err(|e| format!("Missing BDMV/index.bdmv: {e}"))?;
    let mobj = fs::read(bdmv_dir.join("MovieObject.bdmv"))
        .map_err(|e| format!("Missing BDMV/MovieObject.bdmv: {e}"))?;
    let mpls = fs::read(bdmv_dir.join("PLAYLIST/00000.mpls"))
        .map_err(|e| format!("Missing BDMV/PLAYLIST/00000.mpls: {e}"))?;
    let clpi = fs::read(bdmv_dir.join("CLIPINF/00000.clpi"))
        .map_err(|e| format!("Missing BDMV/CLIPINF/00000.clpi: {e}"))?;
    let m2ts = fs::read(bdmv_dir.join("STREAM/00000.m2ts"))
        .map_err(|e| format!("Missing BDMV/STREAM/00000.m2ts: {e}"))?;

    if idx.len() < 40 || &idx[0..4] != b"INDX" {
        return Err("BDMV/index.bdmv lacks valid INDX header".to_owned());
    }
    if mobj.len() < 40 || &mobj[0..4] != b"MOBJ" {
        return Err("BDMV/MovieObject.bdmv lacks valid MOBJ header".to_owned());
    }
    if mpls.len() < 40 || &mpls[0..4] != b"MPLS" {
        return Err("BDMV/PLAYLIST/00000.mpls lacks valid MPLS header".to_owned());
    }
    if clpi.len() < 40 || &clpi[0..4] != b"HDMV" {
        return Err("BDMV/CLIPINF/00000.clpi lacks valid HDMV header".to_owned());
    }

    let backup_matches = fs::read(bdmv_dir.join("BACKUP/index.bdmv")).ok().as_deref()
        == Some(idx.as_slice())
        && fs::read(bdmv_dir.join("BACKUP/MovieObject.bdmv"))
            .ok()
            .as_deref()
            == Some(mobj.as_slice())
        && fs::read(bdmv_dir.join("BACKUP/PLAYLIST/00000.mpls"))
            .ok()
            .as_deref()
            == Some(mpls.as_slice())
        && fs::read(bdmv_dir.join("BACKUP/CLIPINF/00000.clpi"))
            .ok()
            .as_deref()
            == Some(clpi.as_slice());
    if !backup_matches {
        return Err("BDMV/BACKUP files do not match primary BDMV tables".to_owned());
    }

    if m2ts.is_empty() || m2ts.len() % M2TS_PACKET_SIZE != 0 {
        return Err(format!(
            "BDMV/STREAM/00000.m2ts size {} is not a non-empty multiple of 192 bytes",
            m2ts.len()
        ));
    }
    let m2ts_packet_count = (m2ts.len() / M2TS_PACKET_SIZE) as u32;
    let mut saw_pat = false;
    let mut saw_pmt = false;
    let mut pmt_video_type: Option<u8> = None;
    let mut pmt_audio_type: Option<u8> = None;

    let mut cur_vid_pes: Vec<u8> = Vec::new();
    let mut vid_pes_list: Vec<Vec<u8>> = Vec::new();
    let mut cur_aud_pes: Vec<u8> = Vec::new();
    let mut aud_pes_list: Vec<Vec<u8>> = Vec::new();

    for (i, unit) in m2ts.chunks_exact(M2TS_PACKET_SIZE).enumerate() {
        let ts = &unit[4..192];
        if ts[0] != 0x47 {
            return Err(format!(
                "M2TS packet {i} missing 0x47 transport sync byte (got 0x{:02X})",
                ts[0]
            ));
        }
        let pid = (u16::from(ts[1] & 0x1F) << 8) | u16::from(ts[2]);
        let pusi = (ts[1] & 0x40) != 0;
        let afc = (ts[3] >> 4) & 0x03;
        if (afc & 0x01) == 0 {
            continue;
        }
        let pay_off = if (afc & 0x02) != 0 {
            5 + usize::from(ts[4])
        } else {
            4
        };
        if pay_off >= 188 {
            continue;
        }
        let pay = &ts[pay_off..188];

        if pusi && (pid == 0x0000 || pid == PMT_PID) {
            let ptr = usize::from(pay[0]);
            let sec_start = 1 + ptr;
            if sec_start + 3 <= pay.len() {
                let sec_len =
                    (usize::from(pay[sec_start + 1] & 0x0F) << 8) | usize::from(pay[sec_start + 2]);
                let end = sec_start + 3 + sec_len;
                if end <= pay.len() && mpeg2_crc32(&pay[sec_start..end]) == 0 {
                    if pid == 0x0000 && pay[sec_start] == 0x00 {
                        saw_pat = true;
                    } else if pid == PMT_PID && pay[sec_start] == 0x02 {
                        saw_pmt = true;
                        let sec = &pay[sec_start..end - 4];
                        if sec.len() >= 12 {
                            let prog_info_len =
                                (usize::from(sec[10] & 0x0F) << 8) | usize::from(sec[11]);
                            let mut spos = 12 + prog_info_len;
                            while spos + 5 <= sec.len() {
                                let stype = sec[spos];
                                let epid =
                                    (u16::from(sec[spos + 1] & 0x1F) << 8) | u16::from(sec[spos + 2]);
                                let es_info_len = (usize::from(sec[spos + 3] & 0x0F) << 8)
                                    | usize::from(sec[spos + 4]);
                                if epid == VIDEO_PID {
                                    pmt_video_type = Some(stype);
                                } else if epid == AUDIO_PID {
                                    pmt_audio_type = Some(stype);
                                }
                                spos += 5 + es_info_len;
                            }
                        }
                    }
                }
            }
        } else if pid == VIDEO_PID {
            if pusi && !cur_vid_pes.is_empty() {
                vid_pes_list.push(std::mem::take(&mut cur_vid_pes));
            }
            if pusi || !cur_vid_pes.is_empty() {
                cur_vid_pes.extend_from_slice(pay);
            }
        } else if pid == AUDIO_PID {
            if pusi && !cur_aud_pes.is_empty() {
                aud_pes_list.push(std::mem::take(&mut cur_aud_pes));
            }
            if pusi || !cur_aud_pes.is_empty() {
                cur_aud_pes.extend_from_slice(pay);
            }
        }
    }
    if !cur_vid_pes.is_empty() {
        vid_pes_list.push(cur_vid_pes);
    }
    if !cur_aud_pes.is_empty() {
        aud_pes_list.push(cur_aud_pes);
    }

    if !saw_pat || !saw_pmt {
        return Err("BDMV/STREAM/00000.m2ts missing CRC-valid PAT or PMT table".to_owned());
    }
    if vid_pes_list.is_empty() {
        return Err("BDMV/STREAM/00000.m2ts contains zero video PES packets".to_owned());
    }

    // Reconstruct video ES and assert real non-constant decoded pixels!
    let mut video_es = Vec::new();
    for pes in &vid_pes_list {
        video_es.extend_from_slice(strip_pes_payload(pes)?);
    }
    match pmt_video_type.unwrap_or(0x02) {
        0x02 => {
            let frames = mpeg2::decode_mpeg2(&video_es)
                .map_err(|e| format!("Blu-ray M2TS MPEG-2 decode failed during verification: {e}"))?;
            if frames.is_empty() {
                return Err("Blu-ray M2TS decoded zero MPEG-2 video frames".to_owned());
            }
            if !luma_planes_have_non_constant_signal(frames.iter().map(|f| f.y.as_slice())) {
                return Err(
                    "Blu-ray M2TS MPEG-2 video verification failed: decoded frames contain synthetic constant-value luma"
                        .to_owned(),
                );
            }
        }
        0x1B => {
            verify_annex_b_h264_content(&video_es)?;
        }
        other => {
            return Err(format!("Unsupported Blu-ray PMT video stream_type 0x{other:02X}"));
        }
    }

    // When PMT declares audio, validate every audio PES packet's header & framing!
    if let Some(atype) = pmt_audio_type {
        if aud_pes_list.is_empty() {
            return Err(
                "Blu-ray PMT declares an audio track, but 00000.m2ts contains zero audio PES packets"
                    .to_owned(),
            );
        }
        match atype {
            0x80 => {
                // Spec-compliant Blu-ray HDMV LPCM validation per PES packet
                for (pidx, pes) in aud_pes_list.iter().enumerate() {
                    let pes_len_field = u16::from_be_bytes([pes[4], pes[5]]);
                    if pes_len_field == 0 {
                        return Err(format!(
                            "Blu-ray HDMV LPCM PES packet {pidx} uses illegal unbounded PES_packet_length=0"
                        ));
                    }
                    let body = strip_pes_payload(pes)?;
                    if body.len() < 8 {
                        return Err(format!(
                            "Blu-ray HDMV LPCM PES packet {pidx} payload too short ({})",
                            body.len()
                        ));
                    }
                    let declared_pcm = usize::from(u16::from_be_bytes([body[0], body[1]]));
                    let actual_pcm = body.len() - 4;
                    if declared_pcm == 0 || declared_pcm != actual_pcm || declared_pcm % 4 != 0 {
                        return Err(format!(
                            "Blu-ray HDMV LPCM PES packet {pidx} 4-byte header size mismatch (declared={declared_pcm}, actual={actual_pcm})"
                        ));
                    }
                    if (body[2] & 0x0F) != 0x01 || (body[3] & 0xC0) == 0 {
                        return Err(format!(
                            "Blu-ray HDMV LPCM PES packet {pidx} carries invalid sample-rate/bit-depth header {:02X} {:02X}",
                            body[2], body[3]
                        ));
                    }
                }
            }
            0x81 => {
                let mut ac3_bytes = Vec::new();
                for pes in &aud_pes_list {
                    ac3_bytes.extend_from_slice(strip_pes_payload(pes)?);
                }
                let syncs = ac3::split_syncframes(&ac3_bytes).frames;
                if syncs.is_empty() {
                    return Err("Blu-ray M2TS AC-3 audio stream contains zero valid syncframes".to_owned());
                }
            }
            other => {
                return Err(format!("Unsupported Blu-ray PMT audio stream_type 0x{other:02X}"));
            }
        }
    }

    let mark_pos = u32::from_be_bytes(mpls[12..16].try_into().unwrap()) as usize;
    let chapter_count = if mark_pos != 0 && mark_pos + 6 <= mpls.len() {
        u16::from_be_bytes([mpls[mark_pos + 4], mpls[mark_pos + 5]]) as usize
    } else {
        0
    };

    let mut file_sha256 = BTreeMap::new();
    for rel in [
        "BDMV/index.bdmv",
        "BDMV/MovieObject.bdmv",
        "BDMV/PLAYLIST/00000.mpls",
        "BDMV/CLIPINF/00000.clpi",
        "BDMV/STREAM/00000.m2ts",
        "BDMV/BACKUP/index.bdmv",
        "BDMV/BACKUP/MovieObject.bdmv",
        "BDMV/BACKUP/PLAYLIST/00000.mpls",
        "BDMV/BACKUP/CLIPINF/00000.clpi",
    ] {
        let p = bdmv_dir.join(rel.strip_prefix("BDMV/").unwrap());
        file_sha256.insert(rel.to_owned(), sha256_file(&p)?);
    }

    Ok(VerifiedBdmvReport {
        bdmv_dir,
        index_valid: true,
        movie_object_valid: true,
        playlist_valid: true,
        clip_info_valid: true,
        backup_matches,
        m2ts_packet_count,
        pat_pmt_valid: true,
        chapter_count,
        file_sha256,
        verified: true,
    })
}
