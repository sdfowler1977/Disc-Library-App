//! Pure-Rust Blu-ray BDMV authoring engine.
//!
//! Produces spec-compliant `BDMV/index.bdmv`, `BDMV/MovieObject.bdmv`,
//! `BDMV/PLAYLIST/00000.mpls`, `BDMV/CLIPINF/00000.clpi`,
//! `BDMV/STREAM/00000.m2ts` (192-byte BDAV transport packets with valid
//! MPEG-2 CRC-32 PAT/PMT, PES streams, PCR, and continuity counters),
//! `BDMV/BACKUP/*` mirrors, disc title/chapter XML, and optional UDF 2.50 `.iso`.

use super::aac_dec::{open_mp4_media_stream, DecodedMp4Audio};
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
use crate::media_pipeline::scale::{rescale_yuv420p, Resampler};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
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
    pub width: u16,
    pub height: u16,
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

/// Metadata describing the authored Blu-ray stream for CLPI/MPLS table generation.
struct BdStreamMeta {
    width: u16,
    height: u16,
    video_stream_type: u8, // 0x02 MPEG-2, 0x1B H.264/AVC
    video_format: u8,      // BDA Part 3 Table 9-5: 3=480p, 7=576p, 5=720p, 6=1080p
    video_rate: u8,        // 1=23.976, 2=24, 3=25, 4=29.97, 6=50, 7=59.94
    duration_ms: u64,
    audio_kind: Option<BdAudioKind>,
}

/// Returns true iff `(width, height)` is a legal Blu-ray Disc Association (BDA) Part 3 HDMV resolution.
pub fn is_legal_bdmv_resolution(width: u16, height: u16) -> bool {
    matches!(
        (width, height),
        (1920, 1080) | (1440, 1080) | (1280, 720) | (720, 576) | (720, 480)
    )
}

/// Select the legal Blu-ray HDMV raster for an input `(src_w, src_h)` and BDMV rate code.
/// Legal HDMV resolutions pass through unchanged; non-conforming sizes map to the nearest legal
/// HDMV raster (`720x480`, `720x576`, `1280x720`, or `1920x1080`).
pub fn legal_bdmv_target_size(src_w: u16, src_h: u16, rate_code: u8) -> (u16, u16) {
    if is_legal_bdmv_resolution(src_w, src_h) {
        return (src_w, src_h);
    }
    if src_w > 1280 || src_h > 720 {
        (1920, 1080)
    } else if src_w > 720 || src_h > 576 {
        (1280, 720)
    } else if u32::from(src_w) * 9 >= u32::from(src_h) * 15 {
        // Widescreen inputs (e.g. 640x360) conform cleanly to 1280x720 16:9 HDMV.
        (1280, 720)
    } else if rate_code == 3 {
        // 25 fps PAL SD HDMV (720x576).
        (720, 576)
    } else {
        // NTSC SD HDMV (720x480).
        (720, 480)
    }
}

/// Conform a YUV420p frame from `(sw, sh)` to a legal Blu-ray HDMV raster `(dw, dh)`.
/// For HD rasters (`1280x720`, `1920x1080`) with square pixels, preserves aspect ratio using
/// bicubic scaling plus centered studio-black (`Y=16, U=128, V=128`) pillarbox/letterbox padding.
/// For SD rasters (`720x480`, `720x576`), scales cleanly to the standard anamorphic SD raster.
pub(crate) fn conform_frame_to_bdmv_yuv420p(
    topo: &ComputeTopology,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    if sw == dw && sh == dh {
        return (y, u, v);
    }
    if dw <= 720 {
        return rescale_yuv420p(topo, Resampler::Bicubic, &y, &u, &v, sw, sh, dw, dh);
    }
    // Aspect-preserving fit inside (dw, dh) with even dimensions for 4:2:0 chroma alignment.
    let (fit_w, fit_h) = if sw * dh >= sh * dw {
        let h = ((sh * dw + sw / 2) / sw).clamp(2, dh);
        let even_h = (h & !1).max(2).min(dh);
        (dw, even_h)
    } else {
        let w = ((sw * dh + sh / 2) / sh).clamp(2, dw);
        let even_w = (w & !1).max(2).min(dw);
        (even_w, dh)
    };
    let (sy, su, sv) = rescale_yuv420p(topo, Resampler::Bicubic, &y, &u, &v, sw, sh, fit_w, fit_h);
    if fit_w == dw && fit_h == dh {
        return (sy, su, sv);
    }
    let mut out_y = vec![16u8; dw * dh];
    let mut out_u = vec![128u8; (dw / 2) * (dh / 2)];
    let mut out_v = vec![128u8; (dw / 2) * (dh / 2)];
    let x_off = ((dw - fit_w) / 2) & !1;
    let y_off = ((dh - fit_h) / 2) & !1;
    for row in 0..fit_h {
        let dst_off = (y_off + row) * dw + x_off;
        let src_off = row * fit_w;
        out_y[dst_off..dst_off + fit_w].copy_from_slice(&sy[src_off..src_off + fit_w]);
    }
    let cdw = dw / 2;
    let cfw = fit_w / 2;
    let cfh = fit_h / 2;
    let cx_off = x_off / 2;
    let cy_off = y_off / 2;
    for row in 0..cfh {
        let dst_off = (cy_off + row) * cdw + cx_off;
        let src_off = row * cfw;
        out_u[dst_off..dst_off + cfw].copy_from_slice(&su[src_off..src_off + cfw]);
        out_v[dst_off..dst_off + cfw].copy_from_slice(&sv[src_off..src_off + cfw]);
    }
    (out_y, out_u, out_v)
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
        let end = starts
            .get(idx + 1)
            .map_or(es.len(), |&(next_sc, _)| next_sc);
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

/// BDA Part 3 Table 9-5 CLPI `video_format` code for legal HDMV raster heights.
fn format_code_for_height(h: u16) -> u8 {
    match h {
        1080 => 6, // 1080p
        720 => 5,  // 720p
        576 => 7,  // 576p
        480 => 3,  // 480p
        _ if h >= 900 => 6,
        _ if h >= 650 => 5,
        _ if h >= 540 => 7,
        _ => 3,
    }
}

fn clpi_video_format_matches_height(code: u8, height: u16) -> bool {
    match height {
        1080 => matches!(code, 4 | 6), // 1080i or 1080p
        720 => code == 5,              // 720p
        576 => matches!(code, 2 | 7),  // 576i or 576p
        480 => matches!(code, 1 | 3),  // 480i or 480p
        _ => false,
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
    let bytes =
        fs::read(path).map_err(|e| format!("Cannot read Blu-ray audio {}: {e}", path.display()))?;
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
        let pcm = super::mp3_dec::decode_mp3_bytes(clean_frames, path).map_err(|e| {
            format!(
                "Unsupported Blu-ray MP3 audio source {} ({e})",
                path.display()
            )
        })?;
        return Ok((BdAudioKind::Lpcm, pcm_to_raw_be16_stereo_48k(&pcm)?));
    }
    if bytes.len() >= 8 && bytes[0] == 0x0B && bytes[1] == 0x77 {
        let syncs = ac3::split_syncframes(&bytes).frames;
        let synced_bytes: usize = syncs.iter().map(Vec::len).sum();
        if syncs.is_empty() || synced_bytes != bytes.len() {
            return Err(format!(
                "Blu-ray AC-3 audio {} contains invalid or truncated syncframes",
                path.display()
            ));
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
    au.extend_from_slice(&[
        0x00,
        0x00,
        0x00,
        0x01,
        0x09,
        if is_idr { 0x10 } else { 0x30 },
    ]);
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

/// Read up to `max_bytes` from the start of a file for container sniffing without
/// loading multi-gigabyte video inputs into memory.
fn sniff_file_prefix(path: &Path, max_bytes: usize) -> Result<Vec<u8>, String> {
    let mut f = File::open(path)
        .map_err(|e| format!("Cannot read Blu-ray source {}: {e}", path.display()))?;
    let mut buf = vec![0u8; max_bytes];
    let n = f
        .read(&mut buf)
        .map_err(|e| format!("Cannot read Blu-ray source {}: {e}", path.display()))?;
    buf.truncate(n);
    Ok(buf)
}

fn compute_chapter_targets(
    timings_ms: &[u64],
    chapters: &[BdmvChapterSpec],
) -> Vec<(usize, u32, u64)> {
    let mut chapter_targets = Vec::with_capacity(chapters.len());
    let mut min_u = 0usize;
    let last_idx = timings_ms.len().saturating_sub(1);
    for ch in chapters {
        let mut best_u = min_u.min(last_idx);
        let mut best_diff = u64::MAX;
        for (i, &pts_ms) in timings_ms.iter().enumerate().skip(best_u) {
            let d = pts_ms.abs_diff(ch.start_ms);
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
    chapter_targets
}

fn bd_audio_duration_ms(kind: BdAudioKind, raw: &[u8]) -> u64 {
    match kind {
        BdAudioKind::Lpcm => ((raw.len() as u64 / 4) * 1000) / 48_000,
        BdAudioKind::Ac3 => (ac3::split_syncframes(raw).frames.len() as u64) * 32,
    }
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
        u16::try_from(body_len).map_err(|_| {
            format!(
                "Non-video PES packet length {body_len} exceeds 65535-byte ISO/IEC 13818-1 limit"
            )
        })?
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

enum BdAudioCursor {
    Lpcm {
        raw: Vec<u8>,
        total_samples: usize,
        cur_sample: usize,
    },
    Ac3 {
        frames: Vec<Vec<u8>>,
        cur_frame: usize,
    },
}

impl BdAudioCursor {
    fn from_raw(kind: BdAudioKind, raw: Vec<u8>) -> Result<Self, String> {
        match kind {
            BdAudioKind::Lpcm => {
                if raw.len() < 4 || raw.len() % 4 != 0 {
                    return Err(format!(
                        "Blu-ray LPCM buffer size {} is not a positive multiple of 4-byte 16-bit stereo frames",
                        raw.len()
                    ));
                }
                let total_samples = raw.len() / 4;
                Ok(Self::Lpcm {
                    raw,
                    total_samples,
                    cur_sample: 0,
                })
            }
            BdAudioKind::Ac3 => {
                let frames = ac3::split_syncframes(&raw).frames;
                Ok(Self::Ac3 {
                    frames,
                    cur_frame: 0,
                })
            }
        }
    }

    fn kind(&self) -> BdAudioKind {
        match self {
            Self::Lpcm { .. } => BdAudioKind::Lpcm,
            Self::Ac3 { .. } => BdAudioKind::Ac3,
        }
    }

    fn next_pts_90k(&self) -> Option<u64> {
        match self {
            Self::Lpcm {
                total_samples,
                cur_sample,
                ..
            } => {
                if *cur_sample < *total_samples {
                    Some(TS_PTS_HZ + ((*cur_sample as u64) * TS_PTS_HZ) / 48_000)
                } else {
                    None
                }
            }
            Self::Ac3 { frames, cur_frame } => {
                if *cur_frame < frames.len() {
                    Some(TS_PTS_HZ + (*cur_frame as u64) * 2880)
                } else {
                    None
                }
            }
        }
    }

    fn take_next_pes(&mut self) -> Result<Option<(u64, Vec<u8>)>, String> {
        match self {
            Self::Lpcm {
                raw,
                total_samples,
                cur_sample,
            } => {
                if *cur_sample >= *total_samples {
                    return Ok(None);
                }
                let take_samples = (*total_samples - *cur_sample).min(BD_LPCM_FRAME_SAMPLES);
                let pcm_slice = &raw[*cur_sample * 4..(*cur_sample + take_samples) * 4];
                let pcm_len = pcm_slice.len() as u16;
                let mut bd_lpcm_payload = Vec::with_capacity(4 + pcm_slice.len());
                bd_lpcm_payload.extend_from_slice(&pcm_len.to_be_bytes());
                bd_lpcm_payload.push(0x31);
                bd_lpcm_payload.push(0x40);
                bd_lpcm_payload.extend_from_slice(pcm_slice);
                let pts_90k = TS_PTS_HZ + ((*cur_sample as u64) * TS_PTS_HZ) / 48_000;
                *cur_sample += take_samples;
                let pes = wrap_pes(0xBD, pts_90k, &bd_lpcm_payload)?;
                Ok(Some((pts_90k, pes)))
            }
            Self::Ac3 { frames, cur_frame } => {
                if *cur_frame >= frames.len() {
                    return Ok(None);
                }
                let idx = *cur_frame;
                *cur_frame += 1;
                let pts_90k = TS_PTS_HZ + (idx as u64) * 2880;
                let pes = wrap_pes(0xBD, pts_90k, &frames[idx])?;
                Ok(Some((pts_90k, pes)))
            }
        }
    }
}

/// Streaming 192-byte BDAV M2TS muxer writing directly to disk with bounded memory and inline SHA-256.
struct M2tsStreamWriter {
    writer: BufWriter<File>,
    hasher: Sha256,
    pat: Vec<u8>,
    pmt: Vec<u8>,
    cc_pat: u8,
    cc_pmt: u8,
    cc_vid: u8,
    cc_aud: u8,
    arrival_27m: u32,
    pkt_count: u32,
    bytes_written: u64,
    pat_pmt_just_emitted: bool,
    audio: Option<BdAudioCursor>,
}

impl M2tsStreamWriter {
    fn create(
        path: &Path,
        video_stream_type: u8,
        audio_lang: [u8; 3],
        audio: Option<BdAudioCursor>,
    ) -> Result<Self, String> {
        let file = File::create(path).map_err(|e| format!("Create {}: {e}", path.display()))?;
        let pat = build_pat_section();
        let pmt = build_pmt_section(
            video_stream_type,
            audio.as_ref().map(|a| (a.kind(), audio_lang)),
        );
        let mut s = Self {
            writer: BufWriter::with_capacity(256 * 1024, file),
            hasher: Sha256::new(),
            pat,
            pmt,
            cc_pat: 0,
            cc_pmt: 0,
            cc_vid: 0,
            cc_aud: 0,
            arrival_27m: (TS_PTS_HZ * 300) as u32,
            pkt_count: 0,
            bytes_written: 0,
            pat_pmt_just_emitted: false,
            audio,
        };
        // Emit PAT + PMT at SPN 0 & 1.
        let pat_pkt = build_m2ts_packet(s.arrival_27m, 0x0000, true, &mut s.cc_pat, None, &s.pat);
        s.push_pkt(TS_PTS_HZ, pat_pkt)?;
        let pmt_pkt = build_m2ts_packet(s.arrival_27m, PMT_PID, true, &mut s.cc_pmt, None, &s.pmt);
        s.push_pkt(TS_PTS_HZ, pmt_pkt)?;
        s.pat_pmt_just_emitted = true;
        Ok(s)
    }

    fn push_pkt(
        &mut self,
        target_90k: u64,
        mut unit: [u8; M2TS_PACKET_SIZE],
    ) -> Result<(), String> {
        let min_tp = ((target_90k * 300) & 0x3FFF_FFFF) as u32;
        if self.arrival_27m < min_tp {
            self.arrival_27m = min_tp;
        }
        unit[0..4].copy_from_slice(&(self.arrival_27m & 0x3FFF_FFFF).to_be_bytes());
        self.writer
            .write_all(&unit)
            .map_err(|e| format!("Write BDMV M2TS packet failed: {e}"))?;
        self.hasher.update(&unit);
        self.pkt_count = self
            .pkt_count
            .checked_add(1)
            .ok_or_else(|| "BDMV M2TS packet count overflowed 32-bit SPN range".to_owned())?;
        self.bytes_written += M2TS_PACKET_SIZE as u64;
        self.arrival_27m = self.arrival_27m.wrapping_add(360);
        Ok(())
    }

    fn emit_pes_on_pid(
        &mut self,
        pid: u16,
        is_video: bool,
        pcr_90k: Option<u64>,
        pts_90k: u64,
        pes: &[u8],
    ) -> Result<(), String> {
        let first_max = if pcr_90k.is_some() { 176 } else { 184 };
        let first_take = pes.len().min(first_max);
        let first_pkt = {
            let cc = if is_video {
                &mut self.cc_vid
            } else {
                &mut self.cc_aud
            };
            build_m2ts_packet(self.arrival_27m, pid, true, cc, pcr_90k, &pes[..first_take])
        };
        self.push_pkt(pts_90k, first_pkt)?;
        for chunk in pes[first_take..].chunks(184) {
            let pkt = {
                let cc = if is_video {
                    &mut self.cc_vid
                } else {
                    &mut self.cc_aud
                };
                build_m2ts_packet(self.arrival_27m, pid, false, cc, None, chunk)
            };
            self.push_pkt(pts_90k, pkt)?;
        }
        Ok(())
    }

    fn write_video_unit(
        &mut self,
        unit_idx: usize,
        au_bytes: &[u8],
        pts_ms: u64,
        chapter_targets: &[(usize, u32, u64)],
        ch_cursor: &mut usize,
        chapter_marks: &mut Vec<(u32, u64, u32)>,
    ) -> Result<(), String> {
        let vid_pts_90k = TS_PTS_HZ + ((pts_ms * TS_PTS_HZ + 500) / 1000);

        while self
            .audio
            .as_ref()
            .and_then(BdAudioCursor::next_pts_90k)
            .is_some_and(|apts| apts < vid_pts_90k)
        {
            let next_aud = self.audio.as_mut().expect("checked Some").take_next_pes()?;
            if let Some((a_pts, pes)) = next_aud {
                self.emit_pes_on_pid(AUDIO_PID, false, None, a_pts, &pes)?;
                self.pat_pmt_just_emitted = false;
            } else {
                break;
            }
        }

        let has_chapter_here = chapter_targets
            .get(*ch_cursor)
            .is_some_and(|&(idx, _, _)| idx == unit_idx);
        if has_chapter_here && !self.pat_pmt_just_emitted {
            let pat_p = build_m2ts_packet(
                self.arrival_27m,
                0x0000,
                true,
                &mut self.cc_pat,
                None,
                &self.pat,
            );
            self.push_pkt(vid_pts_90k, pat_p)?;
            let pmt_p = build_m2ts_packet(
                self.arrival_27m,
                PMT_PID,
                true,
                &mut self.cc_pmt,
                None,
                &self.pmt,
            );
            self.push_pkt(vid_pts_90k, pmt_p)?;
        }
        while *ch_cursor < chapter_targets.len() && chapter_targets[*ch_cursor].0 == unit_idx {
            let (_, mark_pts_45k, exact_ms) = chapter_targets[*ch_cursor];
            chapter_marks.push((mark_pts_45k, exact_ms, self.pkt_count));
            *ch_cursor += 1;
        }

        let vid_pes = wrap_pes(0xE0, vid_pts_90k, au_bytes)?;
        self.emit_pes_on_pid(VIDEO_PID, true, Some(vid_pts_90k), vid_pts_90k, &vid_pes)?;
        self.pat_pmt_just_emitted = false;
        Ok(())
    }

    fn finish(mut self) -> Result<(u32, u64, String), String> {
        loop {
            let next_aud = match self.audio.as_mut() {
                Some(cursor) => cursor.take_next_pes()?,
                None => None,
            };
            let Some((a_pts, pes)) = next_aud else {
                break;
            };
            self.emit_pes_on_pid(AUDIO_PID, false, None, a_pts, &pes)?;
        }
        self.writer
            .flush()
            .map_err(|e| format!("Flush BDMV M2TS failed: {e}"))?;
        let sha = format!("{:x}", self.hasher.finalize());
        Ok((self.pkt_count, self.bytes_written, sha))
    }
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
    media: &BdStreamMeta,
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
    let stream_count: u8 = if media.audio_kind.is_some() { 2 } else { 1 };
    prog_body.push(stream_count);
    prog_body.push(0);

    prog_body.extend_from_slice(&VIDEO_PID.to_be_bytes());
    prog_body.push(5);
    prog_body.push(media.video_stream_type);
    prog_body.push((media.video_format << 4) | (media.video_rate & 0x0F));
    prog_body.extend_from_slice(&[0u8; 3]);

    if let Some(kind) = media.audio_kind {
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
    let packed_48: u64 =
        (1u64 << 34) | (u64::from(coarse_count) << 18) | u64::from(fine_count & 0x3_FFFF);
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
    media: &BdStreamMeta,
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
    stn_body.push(if media.audio_kind.is_some() { 1 } else { 0 });
    stn_body.extend_from_slice(&[0u8; 6]);
    stn_body.extend_from_slice(&[0u8; 4]);

    stn_body.push(3);
    stn_body.push(1);
    stn_body.extend_from_slice(&VIDEO_PID.to_be_bytes());
    stn_body.push(5);
    stn_body.push(media.video_stream_type);
    stn_body.push((media.video_format << 4) | (media.video_rate & 0x0F));
    stn_body.extend_from_slice(&[0u8; 3]);

    if let Some(kind) = media.audio_kind {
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

/// Author a complete, byte-valid Blu-ray `BDMV/` directory tree (and optional UDF 2.50 `.iso`)
/// using streaming M2TS disk output, bounded R16 frame batches, R20 compute topology, and strict
/// BDA HDMV resolution conformance.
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
    let prefix = sniff_file_prefix(&spec.source_video, 64)?;
    if prefix.is_empty() {
        return Err(format!(
            "Blu-ray source {} is empty",
            spec.source_video.display()
        ));
    }

    let audio_lang = normalize_iso639_2(&spec.audio_language);
    let topo = super::active_compute_topology();

    // Prepare staged BDMV directory tree so 00000.m2ts streams directly to disk with O(batch) RAM.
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

    let m2ts_path = stream_dir.join("00000.m2ts");
    let mut chapter_marks: Vec<(u32, u64, u32)> = Vec::new();
    let (stream_meta, chapters_in, m2ts_packet_count, m2ts_bytes, m2ts_sha256) =
        // ISO-BMFF detection runs first: every MP4 starts with an ftyp box, and compressed
        // payloads can contain 00 00 01 B3, which a whole-file MPEG-2 scan would misread.
        if prefix.len() >= 12 && &prefix[4..8] == b"ftyp" {
            let mut mp4_stream = open_mp4_media_stream(&spec.source_video)?;
            let src_w = mp4_stream.width();
            let src_h = mp4_stream.height();
            if !(16..=1920).contains(&src_w) || !(16..=1080).contains(&src_h) {
                return Err(format!(
                    "Blu-ray BDMV video dimensions {src_w}x{src_h} are out of supported HDMV range (16..=1920 x 16..=1080)"
                ));
            }
            if src_w % 2 != 0 || src_h % 2 != 0 {
                return Err(format!(
                    "Blu-ray BDMV 4:2:0 video dimensions {src_w}x{src_h} must be even"
                ));
            }
            let (rate_code, fps_nom) =
                select_bdmv_rate_code(mp4_stream.fps_num(), mp4_stream.fps_den());
            let (target_w, target_h) = legal_bdmv_target_size(src_w, src_h, rate_code);

            let mut audio_raw = match mp4_stream.take_audio() {
                Some(DecodedMp4Audio::Ac3Frames48k { raw_bytes, .. }) => {
                    Some((BdAudioKind::Ac3, raw_bytes))
                }
                Some(DecodedMp4Audio::Pcm(pcm)) => {
                    Some((BdAudioKind::Lpcm, pcm_to_raw_be16_stereo_48k(&pcm)?))
                }
                None => None,
            };
            if let Some(ref p) = spec.source_audio {
                audio_raw = Some(prepare_bd_audio(p)?);
            }
            let mut dur_ms = mp4_stream.duration_ms().max(1);
            if let Some((kind, ref raw)) = audio_raw {
                dur_ms = dur_ms.max(bd_audio_duration_ms(kind, raw));
            }
            let audio_kind = audio_raw.as_ref().map(|(k, _)| *k);
            let audio_cursor = match audio_raw {
                Some((kind, raw)) => Some(BdAudioCursor::from_raw(kind, raw)?),
                None => None,
            };

            let chapters_checked = validate_bd_chapters(&spec.chapters, dur_ms)?;
            let timings_ms: Vec<u64> = mp4_stream.display_timings().iter().map(|&(p, _)| p).collect();
            let chapter_targets = compute_chapter_targets(&timings_ms, &chapters_checked);
            let mut idr_targets: Vec<usize> = vec![0usize];
            for &(idx, _, _) in &chapter_targets {
                if !idr_targets.contains(&idx) {
                    idr_targets.push(idx);
                }
            }

            let uw = usize::from(target_w);
            let uh = usize::from(target_h);
            let sw = usize::from(src_w);
            let sh = usize::from(src_h);
            let bitrate_kbps = (((uw * uh * (fps_nom as usize)) / 40) as u32).max(8_000);
            let cfg = H264EncoderConfig {
                rate_control: RateControlMode::Cqp { qp: 18 },
                keyframe_interval: 24,
                ..H264EncoderConfig::new(uw, uh, fps_nom, bitrate_kbps)
            };
            let mut enc = RealH264Encoder::with_config(cfg);
            let sps = enc.sps_nal().to_vec();
            let pps = enc.pps_nal().to_vec();

            on_progress("muxing_m2ts", 1, 4);
            let mut muxer = M2tsStreamWriter::create(&m2ts_path, 0x1B, audio_lang, audio_cursor)?;
            let batch_len =
                super::active_streaming_frame_batch_len(target_w, target_h, topo.cpu_cores);
            let expected_frames = mp4_stream.total_frames();
            let mut frame_idx = 0usize;
            let mut ch_cursor = 0usize;

            loop {
                let batch = mp4_stream.next_batch(batch_len)?;
                if batch.is_empty() {
                    break;
                }
                let conformed: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, u64)> =
                    if sw == uw && sh == uh {
                        batch
                            .into_iter()
                            .map(|f| (f.y, f.u, f.v, f.pts_ms))
                            .collect()
                    } else {
                        batch
                            .into_iter()
                            .map(|f| {
                                let (cy, cu, cv) = conform_frame_to_bdmv_yuv420p(
                                    &topo, f.y, f.u, f.v, sw, sh, uw, uh,
                                );
                                (cy, cu, cv, f.pts_ms)
                            })
                            .collect()
                    };

                for (cy, cu, cv, pts_ms) in conformed {
                    let force_idr = frame_idx == 0 || idr_targets.contains(&frame_idx);
                    let pts_us = pts_ms * 1000;
                    let (cf, _) = enc.encode_yuv420p(&topo, &cy, &cu, &cv, pts_us, force_idr);
                    if frame_idx == 0 {
                        let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record())?;
                        let recon0 = dec.decode_avcc_sample(&cf.avcc_sample)?;
                        let psnr0 = compute_psnr_db(&cy, &recon0.y);
                        if psnr0 < 26.0 {
                            return Err(format!(
                                "Blu-ray H.264 fidelity check failed: frame 0 luma PSNR {psnr0:.2} dB < 26.0 dB"
                            ));
                        }
                    }
                    let au_bytes =
                        avcc_sample_to_annex_b_au(&cf.avcc_sample, cf.keyframe, &sps, &pps);
                    muxer.write_video_unit(
                        frame_idx,
                        &au_bytes,
                        pts_ms,
                        &chapter_targets,
                        &mut ch_cursor,
                        &mut chapter_marks,
                    )?;
                    frame_idx += 1;
                }
            }

            if frame_idx != expected_frames {
                return Err(format!(
                    "Blu-ray H.264 encoder frame count mismatch (expected {expected_frames}, encoded {frame_idx})"
                ));
            }
            let (pkt_count, bytes_written, m2ts_sha) = muxer.finish()?;
            let meta = BdStreamMeta {
                width: target_w,
                height: target_h,
                video_stream_type: 0x1B,
                video_format: format_code_for_height(target_h),
                video_rate: rate_code,
                duration_ms: dur_ms,
                audio_kind,
            };
            (meta, chapters_checked, pkt_count, bytes_written, m2ts_sha)
        } else {
            let bytes = fs::read(&spec.source_video).map_err(|e| {
                format!("Cannot read Blu-ray source {}: {e}", spec.source_video.display())
            })?;
            let audio_raw = match spec.source_audio {
                Some(ref p) => Some(prepare_bd_audio(p)?),
                None => None,
            };
            if let Some((src_w, src_h, fps)) = parse_mpeg2_seq_info(&bytes) {
                if !(16..=1920).contains(&src_w) || !(16..=1080).contains(&src_h) {
                    return Err(format!(
                        "Blu-ray BDMV video dimensions {src_w}x{src_h} are out of supported HDMV range (16..=1920 x 16..=1080)"
                    ));
                }
                if src_w % 2 != 0 || src_h % 2 != 0 {
                    return Err(format!(
                        "Blu-ray BDMV 4:2:0 video dimensions {src_w}x{src_h} must be even"
                    ));
                }
                let rate_code = if (fps - 23.976).abs() < 0.05 {
                    1
                } else if (fps - 24.0).abs() < 0.05 {
                    2
                } else if (fps - 25.0).abs() < 0.5 {
                    3
                } else {
                    4
                };
                let fps_nom = match rate_code {
                    1 | 2 => 24u32,
                    3 => 25u32,
                    _ => 30u32,
                };
                if is_legal_bdmv_resolution(src_w, src_h) {
                    let units = split_mpeg2_units(&bytes, fps);
                    let mut dur_ms = units
                        .last()
                        .map_or(1000, |u| (u.pts_ms + u.duration_ms).max(1));
                    if let Some((kind, ref raw)) = audio_raw {
                        dur_ms = dur_ms.max(bd_audio_duration_ms(kind, raw));
                    }
                    let audio_kind = audio_raw.as_ref().map(|(k, _)| *k);
                    let audio_cursor = match audio_raw {
                        Some((kind, raw)) => Some(BdAudioCursor::from_raw(kind, raw)?),
                        None => None,
                    };
                    let chapters_checked = validate_bd_chapters(&spec.chapters, dur_ms)?;
                    let timings_ms: Vec<u64> = units.iter().map(|u| u.pts_ms).collect();
                    let chapter_targets = compute_chapter_targets(&timings_ms, &chapters_checked);

                    on_progress("muxing_m2ts", 1, 4);
                    let mut muxer =
                        M2tsStreamWriter::create(&m2ts_path, 0x02, audio_lang, audio_cursor)?;
                    let mut ch_cursor = 0usize;
                    for (idx, u) in units.iter().enumerate() {
                        muxer.write_video_unit(
                            idx,
                            &u.bytes,
                            u.pts_ms,
                            &chapter_targets,
                            &mut ch_cursor,
                            &mut chapter_marks,
                        )?;
                    }
                    let (pkt_count, bytes_written, m2ts_sha) = muxer.finish()?;
                    let meta = BdStreamMeta {
                        width: src_w,
                        height: src_h,
                        video_stream_type: 0x02,
                        video_format: format_code_for_height(src_h),
                        video_rate: rate_code,
                        duration_ms: dur_ms,
                        audio_kind,
                    };
                    (meta, chapters_checked, pkt_count, bytes_written, m2ts_sha)
                } else {
                    // Non-HDMV MPEG-2 elementary stream: decode, conform to legal HDMV raster, encode H.264.
                    let decoded = mpeg2::decode_mpeg2(&bytes).map_err(|e| {
                        format!(
                            "Cannot decode non-HDMV MPEG-2 ({src_w}x{src_h}) for Blu-ray conformance: {e}"
                        )
                    })?;
                    if decoded.is_empty() {
                        return Err("Blu-ray MPEG-2 source decoded zero video frames".to_owned());
                    }
                    let (target_w, target_h) = legal_bdmv_target_size(src_w, src_h, rate_code);
                    let safe_fps = if fps > 1.0 { fps } else { f64::from(fps_nom) };
                    let timings_ms: Vec<u64> = (0..decoded.len())
                        .map(|i| (((i as f64) * 1000.0) / safe_fps).round() as u64)
                        .collect();
                    let last_dur = (((decoded.len() as f64) * 1000.0) / safe_fps).round() as u64;
                    let mut dur_ms = last_dur.max(1);
                    if let Some((kind, ref raw)) = audio_raw {
                        dur_ms = dur_ms.max(bd_audio_duration_ms(kind, raw));
                    }
                    let audio_kind = audio_raw.as_ref().map(|(k, _)| *k);
                    let audio_cursor = match audio_raw {
                        Some((kind, raw)) => Some(BdAudioCursor::from_raw(kind, raw)?),
                        None => None,
                    };
                    let chapters_checked = validate_bd_chapters(&spec.chapters, dur_ms)?;
                    let chapter_targets = compute_chapter_targets(&timings_ms, &chapters_checked);
                    let mut idr_targets = vec![0usize];
                    for &(idx, _, _) in &chapter_targets {
                        if !idr_targets.contains(&idx) {
                            idr_targets.push(idx);
                        }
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

                    on_progress("muxing_m2ts", 1, 4);
                    let mut muxer =
                        M2tsStreamWriter::create(&m2ts_path, 0x1B, audio_lang, audio_cursor)?;
                    let mut ch_cursor = 0usize;
                    for (idx, f) in decoded.into_iter().enumerate() {
                        let (cy, cu, cv) = conform_frame_to_bdmv_yuv420p(
                            &topo, f.y, f.cb, f.cr, f.width, f.height, uw, uh,
                        );
                        let force_idr = idx == 0 || idr_targets.contains(&idx);
                        let pts_ms = timings_ms[idx];
                        let (cf, _) =
                            enc.encode_yuv420p(&topo, &cy, &cu, &cv, pts_ms * 1000, force_idr);
                        if idx == 0 {
                            let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record())?;
                            let recon0 = dec.decode_avcc_sample(&cf.avcc_sample)?;
                            let psnr0 = compute_psnr_db(&cy, &recon0.y);
                            if psnr0 < 26.0 {
                                return Err(format!(
                                    "Conformed Blu-ray H.264 fidelity check failed: frame 0 luma PSNR {psnr0:.2} dB < 26.0 dB"
                                ));
                            }
                        }
                        let au_bytes =
                            avcc_sample_to_annex_b_au(&cf.avcc_sample, cf.keyframe, &sps, &pps);
                        muxer.write_video_unit(
                            idx,
                            &au_bytes,
                            pts_ms,
                            &chapter_targets,
                            &mut ch_cursor,
                            &mut chapter_marks,
                        )?;
                    }
                    let (pkt_count, bytes_written, m2ts_sha) = muxer.finish()?;
                    let meta = BdStreamMeta {
                        width: target_w,
                        height: target_h,
                        video_stream_type: 0x1B,
                        video_format: format_code_for_height(target_h),
                        video_rate: rate_code,
                        duration_ms: dur_ms,
                        audio_kind,
                    };
                    (meta, chapters_checked, pkt_count, bytes_written, m2ts_sha)
                }
            } else if bytes.windows(4).take(16).any(|w| w == [0x00, 0x00, 0x00, 0x01])
                || bytes.windows(3).take(16).any(|w| w == [0x00, 0x00, 0x01])
            {
                let mut dec = BaselineH264Decoder::from_annexb(&bytes)?;
                let decoded = dec.decode_annexb_stream(&bytes)?;
                let first = decoded
                    .first()
                    .ok_or_else(|| "Blu-ray Annex-B H.264 source decoded zero video frames".to_owned())?;
                let src_w = first.width as u16;
                let src_h = first.height as u16;
                if !(16..=1920).contains(&src_w) || !(16..=1080).contains(&src_h) {
                    return Err(format!(
                        "Blu-ray BDMV video dimensions {src_w}x{src_h} are out of supported HDMV range (16..=1920 x 16..=1080)"
                    ));
                }
                if src_w % 2 != 0 || src_h % 2 != 0 {
                    return Err(format!(
                        "Blu-ray BDMV 4:2:0 video dimensions {src_w}x{src_h} must be even"
                    ));
                }
                let rate_code = 4u8;
                let fps_nom = 30u32;
                if is_legal_bdmv_resolution(src_w, src_h) {
                    drop(decoded);
                    let units = split_annex_b_access_units(&bytes, 29.97);
                    let mut dur_ms = units
                        .last()
                        .map_or(1000, |u| (u.pts_ms + u.duration_ms).max(1));
                    if let Some((kind, ref raw)) = audio_raw {
                        dur_ms = dur_ms.max(bd_audio_duration_ms(kind, raw));
                    }
                    let audio_kind = audio_raw.as_ref().map(|(k, _)| *k);
                    let audio_cursor = match audio_raw {
                        Some((kind, raw)) => Some(BdAudioCursor::from_raw(kind, raw)?),
                        None => None,
                    };
                    let chapters_checked = validate_bd_chapters(&spec.chapters, dur_ms)?;
                    let timings_ms: Vec<u64> = units.iter().map(|u| u.pts_ms).collect();
                    let chapter_targets = compute_chapter_targets(&timings_ms, &chapters_checked);

                    on_progress("muxing_m2ts", 1, 4);
                    let mut muxer =
                        M2tsStreamWriter::create(&m2ts_path, 0x1B, audio_lang, audio_cursor)?;
                    let mut ch_cursor = 0usize;
                    for (idx, u) in units.iter().enumerate() {
                        muxer.write_video_unit(
                            idx,
                            &u.bytes,
                            u.pts_ms,
                            &chapter_targets,
                            &mut ch_cursor,
                            &mut chapter_marks,
                        )?;
                    }
                    let (pkt_count, bytes_written, m2ts_sha) = muxer.finish()?;
                    let meta = BdStreamMeta {
                        width: src_w,
                        height: src_h,
                        video_stream_type: 0x1B,
                        video_format: format_code_for_height(src_h),
                        video_rate: rate_code,
                        duration_ms: dur_ms,
                        audio_kind,
                    };
                    (meta, chapters_checked, pkt_count, bytes_written, m2ts_sha)
                } else {
                    let (target_w, target_h) = legal_bdmv_target_size(src_w, src_h, rate_code);
                    let timings_ms: Vec<u64> = (0..decoded.len())
                        .map(|i| (((i as f64) * 1000.0) / 29.97).round() as u64)
                        .collect();
                    let mut dur_ms = ((((decoded.len() as f64) * 1000.0) / 29.97).round() as u64).max(1);
                    if let Some((kind, ref raw)) = audio_raw {
                        dur_ms = dur_ms.max(bd_audio_duration_ms(kind, raw));
                    }
                    let audio_kind = audio_raw.as_ref().map(|(k, _)| *k);
                    let audio_cursor = match audio_raw {
                        Some((kind, raw)) => Some(BdAudioCursor::from_raw(kind, raw)?),
                        None => None,
                    };
                    let chapters_checked = validate_bd_chapters(&spec.chapters, dur_ms)?;
                    let chapter_targets = compute_chapter_targets(&timings_ms, &chapters_checked);
                    let mut idr_targets = vec![0usize];
                    for &(idx, _, _) in &chapter_targets {
                        if !idr_targets.contains(&idx) {
                            idr_targets.push(idx);
                        }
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

                    on_progress("muxing_m2ts", 1, 4);
                    let mut muxer =
                        M2tsStreamWriter::create(&m2ts_path, 0x1B, audio_lang, audio_cursor)?;
                    let mut ch_cursor = 0usize;
                    for (idx, f) in decoded.into_iter().enumerate() {
                        let (cy, cu, cv) = conform_frame_to_bdmv_yuv420p(
                            &topo, f.y, f.u, f.v, f.width, f.height, uw, uh,
                        );
                        let force_idr = idx == 0 || idr_targets.contains(&idx);
                        let pts_ms = timings_ms[idx];
                        let (cf, _) =
                            enc.encode_yuv420p(&topo, &cy, &cu, &cv, pts_ms * 1000, force_idr);
                        if idx == 0 {
                            let mut dec0 = BaselineH264Decoder::from_avcc(&enc.avcc_record())?;
                            let recon0 = dec0.decode_avcc_sample(&cf.avcc_sample)?;
                            let psnr0 = compute_psnr_db(&cy, &recon0.y);
                            if psnr0 < 26.0 {
                                return Err(format!(
                                    "Conformed Blu-ray H.264 fidelity check failed: frame 0 luma PSNR {psnr0:.2} dB < 26.0 dB"
                                ));
                            }
                        }
                        let au_bytes =
                            avcc_sample_to_annex_b_au(&cf.avcc_sample, cf.keyframe, &sps, &pps);
                        muxer.write_video_unit(
                            idx,
                            &au_bytes,
                            pts_ms,
                            &chapter_targets,
                            &mut ch_cursor,
                            &mut chapter_marks,
                        )?;
                    }
                    let (pkt_count, bytes_written, m2ts_sha) = muxer.finish()?;
                    let meta = BdStreamMeta {
                        width: target_w,
                        height: target_h,
                        video_stream_type: 0x1B,
                        video_format: format_code_for_height(target_h),
                        video_rate: rate_code,
                        duration_ms: dur_ms,
                        audio_kind,
                    };
                    (meta, chapters_checked, pkt_count, bytes_written, m2ts_sha)
                }
            } else {
                return Err(format!(
                    "Unsupported Blu-ray video source {} (expected MPEG-2 .m2v, H.264 .h264/.264, or .mp4)",
                    spec.source_video.display()
                ));
            }
        };

    let index_bytes = build_index_bdmv(1);
    let mobj_bytes = build_movie_object_bdmv();
    let clpi_bytes = build_clpi_00000(&stream_meta, audio_lang, m2ts_packet_count, &chapter_marks);
    let mpls_bytes = build_mpls_00000(&stream_meta, audio_lang, &chapter_marks);
    let xml_bytes = build_disc_library_xml(&spec.disc_title, &chapters_in).into_bytes();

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
        (
            "BDMV/index.bdmv".to_owned(),
            staged_bdmv_dir.join("index.bdmv"),
            &index_bytes,
        ),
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
    file_sha256.insert("BDMV/STREAM/00000.m2ts".to_owned(), m2ts_sha256);
    iso_entries.push(ImageInputEntry {
        disc_path: "BDMV/STREAM/00000.m2ts".to_owned(),
        payload: ImagePayload::File(m2ts_path),
    });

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

    let chapters: Vec<BdmvChapterReceipt> = chapter_marks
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
        width: stream_meta.width,
        height: stream_meta.height,
        video_coding: if stream_meta.video_stream_type == 0x1B {
            "h264".to_owned()
        } else {
            "mpeg2".to_owned()
        },
        audio_coding: stream_meta.audio_kind.map(|k| k.label().to_owned()),
        m2ts_packet_count,
        m2ts_bytes,
        duration_ms: stream_meta.duration_ms,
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

fn verify_annex_b_h264_content(es: &[u8]) -> Result<(u16, u16), String> {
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
    if !has_sps || !has_pps {
        return Err("Blu-ray H.264 stream missing SPS/PPS parameter sets".to_owned());
    }
    let prefix = &es[..prefix_end];
    let mut dec = BaselineH264Decoder::from_annexb(prefix)?;
    let frames = dec.decode_annexb_stream(prefix)?;
    if frames.is_empty() {
        return Err("Blu-ray M2TS H.264 stream decoded zero video frames".to_owned());
    }
    let w = frames[0].width as u16;
    let h = frames[0].height as u16;
    if !is_legal_bdmv_resolution(w, h) {
        return Err(format!(
            "Blu-ray M2TS H.264 video resolution {w}x{h} is not a legal HDMV resolution (expected 1920x1080, 1440x1080, 1280x720, 720x576, or 720x480)"
        ));
    }
    if !luma_planes_have_non_constant_signal(frames.iter().map(|f| f.y.as_slice())) {
        return Err(
            "Blu-ray M2TS H.264 video verification failed: decoded frames contain synthetic constant-value luma"
                .to_owned(),
        );
    }
    Ok((w, h))
}

fn parse_clpi_video_format_code(clpi: &[u8]) -> Option<u8> {
    if clpi.len() < 24 {
        return None;
    }
    let prog_pos = u32::from_be_bytes(clpi[12..16].try_into().ok()?) as usize;
    if prog_pos + 16 > clpi.len() {
        return None;
    }
    let prog_len = u32::from_be_bytes(clpi[prog_pos..prog_pos + 4].try_into().ok()?) as usize;
    let end = (prog_pos + 4 + prog_len).min(clpi.len());
    // ProgramInfo body: [0]=reserved, [1]=num_programs, [2..6]=spn, [6..8]=pmt_pid, [8]=num_streams, [9]=num_groups
    let body_start = prog_pos + 4;
    if body_start + 10 > end {
        return None;
    }
    let stream_count = usize::from(clpi[body_start + 8]);
    let mut pos = body_start + 10;
    for _ in 0..stream_count {
        if pos + 3 > end {
            break;
        }
        let pid = u16::from_be_bytes([clpi[pos], clpi[pos + 1]]);
        let info_len = usize::from(clpi[pos + 2]);
        if pos + 3 + info_len > end {
            break;
        }
        if pid == VIDEO_PID && info_len >= 2 {
            return Some((clpi[pos + 4] >> 4) & 0x0F);
        }
        pos += 3 + info_len;
    }
    None
}

fn validate_bd_lpcm_pes(pidx: usize, pes: &[u8]) -> Result<(), String> {
    if pes.len() < 6 {
        return Err(format!("Blu-ray HDMV LPCM PES packet {pidx} is truncated"));
    }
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
    Ok(())
}

/// Independently verify a Blu-ray `BDMV` directory tree, headers, BACKUP mirrors,
/// 192-byte BDAV M2TS sync bytes & PAT/PMT CRC-32, real decoded HDMV video pixels & dimensions,
/// spec-compliant HDMV LPCM / AC-3 audio packetization, and SHA-256 digests using bounded streaming I/O.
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
    let m2ts_path = bdmv_dir.join("STREAM/00000.m2ts");
    let m2ts_file =
        File::open(&m2ts_path).map_err(|e| format!("Missing BDMV/STREAM/00000.m2ts: {e}"))?;
    let m2ts_len = m2ts_file
        .metadata()
        .map_err(|e| format!("Cannot inspect BDMV/STREAM/00000.m2ts: {e}"))?
        .len();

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

    if m2ts_len == 0 || m2ts_len % M2TS_PACKET_SIZE as u64 != 0 {
        return Err(format!(
            "BDMV/STREAM/00000.m2ts size {m2ts_len} is not a non-empty multiple of 192 bytes"
        ));
    }
    let m2ts_packet_count = u32::try_from(m2ts_len / M2TS_PACKET_SIZE as u64)
        .map_err(|_| "BDMV/STREAM/00000.m2ts packet count exceeds 32-bit SPN range".to_owned())?;

    // Bounded verification decode windows (never buffer multi-GB M2TS payloads in RAM).
    const MAX_VERIFY_VIDEO_PES: usize = 16;
    const MAX_VERIFY_VIDEO_ES_BYTES: usize = 16 * 1024 * 1024;
    const MAX_VERIFY_AC3_BYTES: usize = 4 * 1024 * 1024;
    const READ_PACKETS_PER_CHUNK: usize = 341; // 341 * 192 = 65,472 bytes (~64 KiB)

    let mut reader = BufReader::with_capacity(256 * 1024, m2ts_file);
    let mut chunk_buf = vec![0u8; READ_PACKETS_PER_CHUNK * M2TS_PACKET_SIZE];
    let mut m2ts_hasher = Sha256::new();

    let mut saw_pat = false;
    let mut saw_pmt = false;
    let mut pmt_video_type: Option<u8> = None;
    let mut pmt_audio_type: Option<u8> = None;

    let mut video_pes_seen = 0usize;
    let mut cur_vid_pes: Vec<u8> = Vec::new();
    let mut video_es_window: Vec<u8> = Vec::new();
    let mut audio_pes_seen = 0usize;
    let mut cur_aud_pes: Vec<u8> = Vec::new();
    let mut ac3_window: Vec<u8> = Vec::new();

    let flush_video_pes =
        |pes: &mut Vec<u8>, seen: &mut usize, es_window: &mut Vec<u8>| -> Result<(), String> {
            if pes.is_empty() {
                return Ok(());
            }
            let body = strip_pes_payload(pes)?;
            if *seen < MAX_VERIFY_VIDEO_PES
                && es_window.len() + body.len() <= MAX_VERIFY_VIDEO_ES_BYTES
            {
                es_window.extend_from_slice(body);
            }
            *seen += 1;
            pes.clear();
            Ok(())
        };

    let flush_audio_pes = |pes: &mut Vec<u8>,
                           seen: &mut usize,
                           pmt_aud: Option<u8>,
                           ac3_buf: &mut Vec<u8>|
     -> Result<(), String> {
        if pes.is_empty() {
            return Ok(());
        }
        let idx = *seen;
        match pmt_aud {
            Some(0x80) => validate_bd_lpcm_pes(idx, pes)?,
            Some(0x81) => {
                let body = strip_pes_payload(pes)?;
                if ac3_buf.len() + body.len() <= MAX_VERIFY_AC3_BYTES {
                    ac3_buf.extend_from_slice(body);
                }
            }
            _ => {
                let _ = strip_pes_payload(pes)?;
            }
        }
        *seen += 1;
        pes.clear();
        Ok(())
    };

    let mut pkt_idx = 0u64;
    let mut remaining = m2ts_len;
    while remaining > 0 {
        let want = (remaining as usize).min(chunk_buf.len());
        reader
            .read_exact(&mut chunk_buf[..want])
            .map_err(|e| format!("Failed reading BDMV/STREAM/00000.m2ts: {e}"))?;
        m2ts_hasher.update(&chunk_buf[..want]);
        remaining -= want as u64;

        for unit in chunk_buf[..want].chunks_exact(M2TS_PACKET_SIZE) {
            let ts = &unit[4..192];
            if ts[0] != 0x47 {
                return Err(format!(
                    "M2TS packet {pkt_idx} missing 0x47 transport sync byte (got 0x{:02X})",
                    ts[0]
                ));
            }
            let pid = (u16::from(ts[1] & 0x1F) << 8) | u16::from(ts[2]);
            let pusi = (ts[1] & 0x40) != 0;
            let afc = (ts[3] >> 4) & 0x03;
            pkt_idx += 1;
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
                    let sec_len = (usize::from(pay[sec_start + 1] & 0x0F) << 8)
                        | usize::from(pay[sec_start + 2]);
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
                                    let epid = (u16::from(sec[spos + 1] & 0x1F) << 8)
                                        | u16::from(sec[spos + 2]);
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
                if pusi {
                    flush_video_pes(&mut cur_vid_pes, &mut video_pes_seen, &mut video_es_window)?;
                }
                if (pusi || !cur_vid_pes.is_empty())
                    && video_pes_seen < MAX_VERIFY_VIDEO_PES
                    && cur_vid_pes.len() < MAX_VERIFY_VIDEO_ES_BYTES
                {
                    cur_vid_pes.extend_from_slice(pay);
                } else if pusi {
                    video_pes_seen += 1;
                }
            } else if pid == AUDIO_PID {
                if pusi {
                    flush_audio_pes(
                        &mut cur_aud_pes,
                        &mut audio_pes_seen,
                        pmt_audio_type,
                        &mut ac3_window,
                    )?;
                }
                if (pusi || !cur_aud_pes.is_empty()) && cur_aud_pes.len() < 128 * 1024 {
                    cur_aud_pes.extend_from_slice(pay);
                }
            }
        }
    }
    flush_video_pes(&mut cur_vid_pes, &mut video_pes_seen, &mut video_es_window)?;
    flush_audio_pes(
        &mut cur_aud_pes,
        &mut audio_pes_seen,
        pmt_audio_type,
        &mut ac3_window,
    )?;

    if !saw_pat || !saw_pmt {
        return Err("BDMV/STREAM/00000.m2ts missing CRC-valid PAT or PMT table".to_owned());
    }
    if video_pes_seen == 0 || video_es_window.is_empty() {
        return Err("BDMV/STREAM/00000.m2ts contains zero video PES packets".to_owned());
    }

    // Decode bounded video window and enforce legal HDMV resolution, CLPI parity, and non-constant signal.
    let (decoded_w, decoded_h) = match pmt_video_type.unwrap_or(0x02) {
        0x02 => {
            let frames = mpeg2::decode_mpeg2(&video_es_window).map_err(|e| {
                format!("Blu-ray M2TS MPEG-2 decode failed during verification: {e}")
            })?;
            if frames.is_empty() {
                return Err("Blu-ray M2TS decoded zero MPEG-2 video frames".to_owned());
            }
            let w = frames[0].width as u16;
            let h = frames[0].height as u16;
            if !is_legal_bdmv_resolution(w, h) {
                return Err(format!(
                    "Blu-ray M2TS MPEG-2 video resolution {w}x{h} is not a legal HDMV resolution (expected 1920x1080, 1440x1080, 1280x720, 720x576, or 720x480)"
                ));
            }
            if !luma_planes_have_non_constant_signal(frames.iter().map(|f| f.y.as_slice())) {
                return Err(
                    "Blu-ray M2TS MPEG-2 video verification failed: decoded frames contain synthetic constant-value luma"
                        .to_owned(),
                );
            }
            (w, h)
        }
        0x1B => verify_annex_b_h264_content(&video_es_window)?,
        other => {
            return Err(format!(
                "Unsupported Blu-ray PMT video stream_type 0x{other:02X}"
            ));
        }
    };
    let _ = decoded_w;
    if let Some(clpi_fmt) = parse_clpi_video_format_code(&clpi) {
        if !clpi_video_format_matches_height(clpi_fmt, decoded_h) {
            return Err(format!(
                "BDMV/CLIPINF/00000.clpi video_format code {clpi_fmt} does not match decoded HDMV height {decoded_h}"
            ));
        }
    }

    if let Some(atype) = pmt_audio_type {
        if audio_pes_seen == 0 {
            return Err(
                "Blu-ray PMT declares an audio track, but 00000.m2ts contains zero audio PES packets"
                    .to_owned(),
            );
        }
        match atype {
            0x80 => {} // Validated on the fly for every LPCM PES packet above.
            0x81 => {
                let syncs = ac3::split_syncframes(&ac3_window).frames;
                if syncs.is_empty() {
                    return Err(
                        "Blu-ray M2TS AC-3 audio stream contains zero valid syncframes".to_owned(),
                    );
                }
            }
            other => {
                return Err(format!(
                    "Unsupported Blu-ray PMT audio stream_type 0x{other:02X}"
                ));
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
        "BDMV/BACKUP/index.bdmv",
        "BDMV/BACKUP/MovieObject.bdmv",
        "BDMV/BACKUP/PLAYLIST/00000.mpls",
        "BDMV/BACKUP/CLIPINF/00000.clpi",
    ] {
        let p = bdmv_dir.join(rel.strip_prefix("BDMV/").unwrap());
        file_sha256.insert(rel.to_owned(), sha256_file(&p)?);
    }
    file_sha256.insert(
        "BDMV/STREAM/00000.m2ts".to_owned(),
        format!("{:x}", m2ts_hasher.finalize()),
    );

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdmv_resolution_matrix_and_conformance_targets() {
        for (w, h) in [
            (1920, 1080),
            (1440, 1080),
            (1280, 720),
            (720, 576),
            (720, 480),
        ] {
            assert!(is_legal_bdmv_resolution(w, h), "{w}x{h} must be legal HDMV");
            assert_eq!(legal_bdmv_target_size(w, h, 4), (w, h));
        }
        for (w, h) in [(640, 360), (854, 480), (1600, 900), (320, 240), (64, 48)] {
            assert!(
                !is_legal_bdmv_resolution(w, h),
                "{w}x{h} must NOT be legal HDMV"
            );
        }
        assert_eq!(legal_bdmv_target_size(640, 360, 4), (1280, 720));
        assert_eq!(legal_bdmv_target_size(854, 480, 4), (1280, 720));
        assert_eq!(legal_bdmv_target_size(1600, 900, 4), (1920, 1080));
        assert_eq!(legal_bdmv_target_size(320, 240, 3), (720, 576));
        assert_eq!(legal_bdmv_target_size(320, 240, 4), (720, 480));

        assert!(clpi_video_format_matches_height(
            format_code_for_height(1080),
            1080
        ));
        assert!(clpi_video_format_matches_height(
            format_code_for_height(720),
            720
        ));
        assert!(clpi_video_format_matches_height(
            format_code_for_height(576),
            576
        ));
        assert!(clpi_video_format_matches_height(
            format_code_for_height(480),
            480
        ));
        assert!(!clpi_video_format_matches_height(
            format_code_for_height(720),
            1080
        ));
    }
}
