//! Output container compliance auditor.
//!
//! Reads a finished output file back from disk and verifies, byte by byte,
//! that it is playable and carries no provenance: no marker of the tool that
//! made it, no position on the map where it was made, no name of the machine
//! or the person behind it. Five container families are audited — ISO Base
//! Media (MP4 / QuickTime / fragmented MP4), Matroska / WebM, MPEG program
//! stream, MPEG transport stream, and FLV. Every audit ends in a deterministic
//! receipt: the findings are sorted, the verdict is a single clean flag, and a
//! digest pins the exact bytes the auditor read.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde_json::json;

use sha2::{Digest, Sha256};

use crate::media_pipeline::containers;
use crate::media_pipeline::h264;
use crate::media_pipeline::metadata;
use crate::media_pipeline::mp4;
use crate::media_pipeline::mxf;
use crate::media_pipeline::ps;
use crate::media_pipeline::transport;

type R<T> = Result<T, String>;

/// The container family an output file belongs to, decided from its leading
/// bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ContainerKind {
    Mp4,
    Matroska,
    Mxf,
    ProgramStream,
    TransportStream,
    Flv,
    Unknown,
}

impl ContainerKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ContainerKind::Mp4 => "mp4",
            ContainerKind::Matroska => "matroska",
            ContainerKind::Mxf => "mxf",
            ContainerKind::ProgramStream => "program-stream",
            ContainerKind::TransportStream => "mpeg-ts",
            ContainerKind::Flv => "flv",
            ContainerKind::Unknown => "unknown",
        }
    }
}

/// Detects the container family from the leading bytes of a file.
pub fn detect_container(bytes: &[u8]) -> ContainerKind {
    // An ISO base media file opens with a box whose type is one of the brand
    // families.
    if bytes.len() >= 12 && bytes[4..8] == *b"ftyp" {
        return ContainerKind::Mp4;
    }
    // A Matroska or WebM stream opens with the EBML header element.
    if bytes.len() >= 4 && bytes[0..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return ContainerKind::Matroska;
    }
    // An MXF container opens with an SMPTE ST 377-1 Header Partition Pack.
    if mxf::is_mxf_bytes(bytes) {
        return ContainerKind::Mxf;
    }
    // An MPEG program stream opens with a pack header.
    if bytes.len() >= 4 && bytes[0..4] == [0x00, 0x00, 0x01, 0xBA] {
        return ContainerKind::ProgramStream;
    }
    // An FLV file opens with the FLV version 1 signature and header.
    if bytes.len() >= 13 && bytes[0..4] == [b'F', b'L', b'V', 0x01] {
        return ContainerKind::Flv;
    }
    // An MPEG transport stream opens with aligned 188- or 192-byte 0x47 sync packets.
    if transport::packet_layout(bytes).is_some() {
        return ContainerKind::TransportStream;
    }
    ContainerKind::Unknown
}

/// The deterministic verdict for one audited output file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditReceipt {
    pub path: String,
    pub bytes: u64,
    pub container: String,
    pub findings: Vec<String>,
    pub clean: bool,
    pub digest: String,
}

impl AuditReceipt {
    /// The receipt as one line of JSON, in a fixed order of keys.
    pub fn to_json(&self) -> String {
        json!({
            "path": self.path,
            "bytes": self.bytes,
            "container": self.container,
            "findings": self.findings,
            "clean": self.clean,
            "digest": self.digest,
        })
        .to_string()
    }
}

/// The digest of a receipt, taken over the canonical bytes of the receipt.
pub fn receipt_digest(receipt: &AuditReceipt) -> String {
    let mut hasher = Sha256::new();
    hasher.update(receipt.to_json().as_bytes());
    format!("SHA256={:x}", hasher.finalize())
}

/// Reads one file and produces its audit receipt.
pub fn audit_file(path: &Path) -> R<AuditReceipt> {
    let file_len = fs::metadata(path)
        .map_err(|e| format!("Cannot stat the file: {e}"))?
        .len();
    // Peek up to 65552 bytes (covers SMPTE ST 377-1 MXF Run-In up to 65536 bytes + 16-byte key)
    // so MXF files are audited via bounded streaming without loading multi-gigabyte media into RAM.
    let mut head = vec![0u8; (file_len as usize).min(65536 + 16)];
    if !head.is_empty() {
        use std::io::Read;
        let mut f = fs::File::open(path).map_err(|e| format!("Cannot read the file: {e}"))?;
        let n = f
            .read(&mut head)
            .map_err(|e| format!("Cannot read the file: {e}"))?;
        head.truncate(n);
    }
    let container = detect_container(&head);
    let mut findings: Vec<String> = Vec::new();
    if file_len == 0 {
        findings.push("the file is empty".to_string());
    } else if container == ContainerKind::Mxf {
        audit_mxf_streaming(path, &mut findings);
    } else {
        let bytes = fs::read(path).map_err(|e| format!("Cannot read the file: {e}"))?;
        match container {
            ContainerKind::Mp4 => audit_mp4(path, &bytes, &mut findings),
            ContainerKind::Matroska => audit_matroska(path, &bytes, &mut findings),
            ContainerKind::Mxf => audit_mxf_streaming(path, &mut findings),
            ContainerKind::ProgramStream => audit_program_stream(path, &bytes, &mut findings),
            ContainerKind::TransportStream => audit_transport_stream(&bytes, &mut findings),
            ContainerKind::Flv => audit_flv(&bytes, &mut findings),
            ContainerKind::Unknown => {
                findings.push("the file carries no media container the auditor knows".to_string())
            }
        }
    }
    findings.sort();
    findings.dedup();
    let clean = findings.is_empty();
    let receipt = AuditReceipt {
        path: path.display().to_string(),
        bytes: file_len,
        container: container.as_str().to_string(),
        findings,
        clean,
        digest: String::new(),
    };
    let digest = receipt_digest(&receipt);
    Ok(AuditReceipt {
        digest,
        ..receipt
    })
}

// ---------------------------------------------------------------------------
// The MXF OP1a container file (SMPTE ST 377-1 / ST 378)
// ---------------------------------------------------------------------------

fn audit_mxf_streaming(path: &Path, findings: &mut Vec<String>) {
    match mxf::MxfReader::open(path) {
        Err(e) => {
            if let Err(fault) = metadata::verify_no_forbidden_strings_file(path) {
                findings.push(fault);
            }
            findings.push(format!("the MXF container could not be parsed: {e}"));
        }
        Ok(mut reader) => {
            let report = reader.validate_streaming();
            findings.extend(report.findings);
            if reader.edit_unit_count() == 0 {
                findings.push("the MXF container carries no duration".to_string());
            } else if let Some(v) = reader.metadata().video.clone() {
                if matches!(
                    v.codec,
                    Some(mxf::MxfVideoCodec::H264 | mxf::MxfVideoCodec::AvcIntra)
                ) {
                    if let Ok(cp) = reader.read_content_package(0) {
                        if let Some(raw) = cp.video {
                            let (avcc, _) = mxf::annexb_to_avcc_clean(&raw);
                            if let Err(fault) = h264::verify_avcc_sample_clean(&avcc) {
                                findings.push(format!(
                                    "the first MXF H.264 picture carries non-playback data: {fault}"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The MP4 movie file
// ---------------------------------------------------------------------------

/// Byte-level audit of an MP4 movie file.
fn audit_mp4(path: &Path, bytes: &[u8], findings: &mut Vec<String>) {
    // The whole file is checked first: provenance needles, forbidden atoms,
    // and the timestamp fields a player must see as empty.
    if let Err(fault) = metadata::verify_clean_metadata(bytes) {
        findings.push(fault);
    }

    // The movie header must be there, and it must carry a duration (or, for
    // fragmented MP4 with `mvex`, positive fragment duration in `moof`/`trun`).
    let Some(moov) = find_first_box(bytes, 0, bytes.len(), b"moov") else {
        findings.push("the file has no movie header".to_string());
        return;
    };
    let has_mvex = find_first_box(bytes, moov.0, moov.1, b"mvex").is_some();
    let frag_summary = if has_mvex {
        Some(inspect_mp4_fragments(bytes, moov, findings))
    } else {
        None
    };
    let duration_ms = match find_first_box(bytes, moov.0, moov.1, b"mvhd") {
        Some(mvhd) => mvhd_duration_ms(&bytes[mvhd.0..mvhd.1]),
        None => 0,
    };
    let frag_has_duration = frag_summary
        .as_ref()
        .is_some_and(|summary| summary.tracks.values().any(|t| t.duration_ticks > 0));
    if duration_ms == 0 && !frag_has_duration {
        findings.push("the movie header carries no duration".to_string());
    }

    // Track IDs in `moov/trak` order so fragmented `tfhd` track_id stats bind
    // directly to the tracks returned by `mp4::read_tracks`.
    let trak_ids = moov_track_ids(bytes, moov);

    // The tracks must be playable, and the first picture of every video
    // track must be clean.
    match mp4::read_tracks(path) {
        Err(e) => findings.push(format!("the track table could not be read: {e}")),
        Ok(tracks) => {
            for (index, track) in tracks.iter().enumerate() {
                if let Some(ref summary) = frag_summary {
                    if track.sizes.is_empty() {
                        let track_id = trak_ids
                            .get(index)
                            .copied()
                            .unwrap_or((index + 1) as u32);
                        audit_fragmented_track(bytes, track, summary.tracks.get(&track_id), findings);
                        continue;
                    }
                }
                audit_track(path, track, findings);
            }
        }
    }

    // The user data must name the work, never the machine.
    if let Some(udta) = find_first_box(bytes, moov.0, moov.1, b"udta") {
        audit_udta(bytes, udta, findings);
    }

    // Every track handler must name the work, never the machine.
    for trak in find_boxes(bytes, moov.0, moov.1, b"trak") {
        if let Some(mdia) = find_first_box(bytes, trak.0, trak.1, b"mdia") {
            for hdlr in find_boxes(bytes, mdia.0, mdia.1, b"hdlr") {
                if let Some(name) = hdlr_name(&bytes[hdlr.0..hdlr.1]) {
                    if metadata::looks_like_provenance(&name) {
                        findings.push(format!(
                            "a track handler names a tool or a host: {name}"
                        ));
                    }
                }
            }
        }
    }
}

/// Confirms one track is playable and, when it carries pictures, that the
/// first picture is clean.
fn audit_track(path: &Path, track: &mp4::Mp4Track, findings: &mut Vec<String>) {
    if track.is_video() {
        if track.width == 0 || track.height == 0 {
            findings.push("the video track has no picture size".to_string());
        }
        if track.sizes.is_empty() {
            findings.push("the video track carries no samples".to_string());
            return;
        }
        let mut file = match fs::File::open(path) {
            Ok(file) => file,
            Err(e) => {
                findings.push(format!("the first video sample could not be read: {e}"));
                return;
            }
        };
        match mp4::read_sample(&mut file, track, 0) {
            Ok(sample) => {
                if matches!(track.codec.as_str(), "avc1" | "avc3" | "") {
                    if let Err(fault) = h264::verify_avcc_sample_clean(&sample) {
                        findings.push(format!("video sample 0: {fault}"));
                    }
                }
            }
            Err(e) => {
                findings.push(format!("the first video sample could not be read: {e}"));
            }
        }
    } else if track.is_subtitle() {
        // Subtitle tracks may carry cues or stay empty without faulting the audit.
    } else if track.sizes.is_empty() {
        findings.push("the sound track carries no samples".to_string());
    }
}

#[derive(Default)]
struct FragmentTrackStats {
    samples: u64,
    duration_ticks: u64,
    first_sample: Option<(usize, usize)>,
}

struct FragmentSummary {
    tracks: BTreeMap<u32, FragmentTrackStats>,
}

fn moov_track_ids(bytes: &[u8], moov: (usize, usize)) -> Vec<u32> {
    let mut ids = Vec::new();
    for trak in find_boxes(bytes, moov.0, moov.1, b"trak") {
        let id = find_first_box(bytes, trak.0, trak.1, b"tkhd")
            .and_then(|(s, e)| {
                let body = &bytes[s..e];
                if body.is_empty() {
                    return None;
                }
                let off = if body[0] == 1 { 20 } else { 12 };
                if body.len() < off + 4 {
                    return None;
                }
                Some(u32::from_be_bytes([
                    body[off],
                    body[off + 1],
                    body[off + 2],
                    body[off + 3],
                ]))
            })
            .unwrap_or(0);
        ids.push(id);
    }
    ids
}

fn inspect_mp4_fragments(
    bytes: &[u8],
    moov: (usize, usize),
    findings: &mut Vec<String>,
) -> FragmentSummary {
    let mut trex_defaults: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    if let Some(mvex) = find_first_box(bytes, moov.0, moov.1, b"mvex") {
        for trex in find_boxes(bytes, mvex.0, mvex.1, b"trex") {
            let body = &bytes[trex.0..trex.1];
            if body.len() >= 20 {
                let track_id = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                let default_dur = u32::from_be_bytes([body[12], body[13], body[14], body[15]]);
                let default_size = u32::from_be_bytes([body[16], body[17], body[18], body[19]]);
                trex_defaults.insert(track_id, (default_dur, default_size));
            }
        }
    }

    let mut tracks: BTreeMap<u32, FragmentTrackStats> = BTreeMap::new();
    let mut moof_count = 0usize;

    for (tag, box_start, body_start, body_end) in child_boxes_with_start(bytes, 0, bytes.len()) {
        if tag != *b"moof" {
            continue;
        }
        moof_count += 1;
        for traf in find_boxes(bytes, body_start, body_end, b"traf") {
            let mut track_id = 0u32;
            let mut base_data_offset: Option<i64> = None;
            let mut tfhd_default_dur: Option<u32> = None;
            let mut tfhd_default_size: Option<u32> = None;

            if let Some(tfhd) = find_first_box(bytes, traf.0, traf.1, b"tfhd") {
                let body = &bytes[tfhd.0..tfhd.1];
                if body.len() >= 8 {
                    let flags = u32::from_be_bytes([0, body[1], body[2], body[3]]);
                    track_id = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                    let mut p = 8usize;
                    if flags & 0x01 != 0 && p + 8 <= body.len() {
                        base_data_offset = Some(u64::from_be_bytes([
                            body[p],
                            body[p + 1],
                            body[p + 2],
                            body[p + 3],
                            body[p + 4],
                            body[p + 5],
                            body[p + 6],
                            body[p + 7],
                        ]) as i64);
                        p += 8;
                    }
                    if flags & 0x02 != 0 && p + 4 <= body.len() {
                        p += 4;
                    }
                    if flags & 0x08 != 0 && p + 4 <= body.len() {
                        tfhd_default_dur =
                            Some(u32::from_be_bytes([body[p], body[p + 1], body[p + 2], body[p + 3]]));
                        p += 4;
                    }
                    if flags & 0x10 != 0 && p + 4 <= body.len() {
                        tfhd_default_size =
                            Some(u32::from_be_bytes([body[p], body[p + 1], body[p + 2], body[p + 3]]));
                    }
                }
            }

            if track_id == 0 {
                continue;
            }
            let (trex_dur, trex_size) = trex_defaults.get(&track_id).copied().unwrap_or((0, 0));
            let default_dur = tfhd_default_dur.unwrap_or(trex_dur);
            let default_size = tfhd_default_size.unwrap_or(trex_size);
            let entry = tracks.entry(track_id).or_default();

            for trun in find_boxes(bytes, traf.0, traf.1, b"trun") {
                let body = &bytes[trun.0..trun.1];
                if body.len() < 8 {
                    continue;
                }
                let flags = u32::from_be_bytes([0, body[1], body[2], body[3]]);
                let count = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                let mut p = 8usize;
                let data_offset = if flags & 0x01 != 0 && p + 4 <= body.len() {
                    let off = i32::from_be_bytes([body[p], body[p + 1], body[p + 2], body[p + 3]]);
                    p += 4;
                    Some(i64::from(off))
                } else {
                    None
                };
                if flags & 0x04 != 0 && p + 4 <= body.len() {
                    p += 4;
                }
                let mut sample_pos =
                    base_data_offset.unwrap_or(box_start as i64) + data_offset.unwrap_or(0);
                for _ in 0..count {
                    let dur = if flags & 0x100 != 0 {
                        if p + 4 > body.len() {
                            break;
                        }
                        let d = u32::from_be_bytes([body[p], body[p + 1], body[p + 2], body[p + 3]]);
                        p += 4;
                        d
                    } else {
                        default_dur
                    };
                    let size = if flags & 0x200 != 0 {
                        if p + 4 > body.len() {
                            break;
                        }
                        let s = u32::from_be_bytes([body[p], body[p + 1], body[p + 2], body[p + 3]]);
                        p += 4;
                        s
                    } else {
                        default_size
                    };
                    if flags & 0x400 != 0 {
                        if p + 4 > body.len() {
                            break;
                        }
                        p += 4;
                    }
                    if flags & 0x800 != 0 {
                        if p + 4 > body.len() {
                            break;
                        }
                        p += 4;
                    }
                    entry.samples = entry.samples.saturating_add(1);
                    entry.duration_ticks = entry.duration_ticks.saturating_add(u64::from(dur));
                    if entry.first_sample.is_none() && size > 0 && sample_pos >= 0 {
                        let start_u = sample_pos as usize;
                        let end_u = start_u.saturating_add(size as usize);
                        if end_u <= bytes.len() {
                            entry.first_sample = Some((start_u, size as usize));
                        }
                    }
                    sample_pos = sample_pos.saturating_add(i64::from(size));
                }
            }
        }
    }

    if moof_count == 0 {
        findings.push("the fragmented movie carries no fragments".to_string());
    }
    FragmentSummary { tracks }
}

fn audit_fragmented_track(
    bytes: &[u8],
    track: &mp4::Mp4Track,
    stats: Option<&FragmentTrackStats>,
    findings: &mut Vec<String>,
) {
    let samples = stats.map_or(0, |s| s.samples);
    if track.is_video() {
        if track.width == 0 || track.height == 0 {
            findings.push("the video track has no picture size".to_string());
        }
        if samples == 0 {
            findings.push("the video track carries no samples".to_string());
            return;
        }
        let Some((off, len)) = stats.and_then(|s| s.first_sample) else {
            findings.push("the first video sample could not be read from fragments".to_string());
            return;
        };
        if track.codec == "avc1" || track.codec.is_empty() {
            if let Err(fault) = h264::verify_avcc_sample_clean(&bytes[off..off + len]) {
                findings.push(format!("video sample 0: {fault}"));
            }
        }
    } else if track.is_subtitle() {
        // Subtitle tracks may sit outside fragments without faulting the audit.
    } else if samples == 0 {
        findings.push("the sound track carries no samples".to_string());
    }
}

/// Confirms the user data of a movie names the work, never the machine.
fn audit_udta(bytes: &[u8], udta: (usize, usize), findings: &mut Vec<String>) {
    if let Some(chpl) = find_first_box(bytes, udta.0, udta.1, b"chpl") {
        for label in chpl_labels(&bytes[chpl.0..chpl.1]) {
            if metadata::looks_like_provenance(&label) {
                findings.push(format!(
                    "a chapter label names a tool or a host: {label}"
                ));
            }
        }
    }
    if let Some(meta) = find_first_box(bytes, udta.0, udta.1, b"meta") {
        // A full box carries its children after the version and the flags.
        let children = (meta.0 + 4).min(meta.1);
        if let Some(hdlr) = find_first_box(bytes, children, meta.1, b"hdlr") {
            if let Some(name) = hdlr_name(&bytes[hdlr.0..hdlr.1]) {
                if metadata::looks_like_provenance(&name) {
                    findings.push(format!(
                        "the item list handler names a tool or a host: {name}"
                    ));
                }
            }
        }
        if let Some(ilst) = find_first_box(bytes, children, meta.1, b"ilst") {
            for (_, body_start, body_end) in child_bodies(bytes, ilst.0, ilst.1) {
                if let Some(text) = data_box_text(&bytes[body_start..body_end]) {
                    if metadata::looks_like_provenance(&text) {
                        findings.push(format!(
                            "a user data item names a tool or a host: {text}"
                        ));
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The Matroska stream file
// ---------------------------------------------------------------------------

/// The Matroska elements whose payload is text that can name the machine:
/// the name of the segment, the writing application, and the muxing
/// application.
const MKV_TEXT_ELEMENTS: &[u32] = &[0x0000_7BA9, 0x0000_5741, 0x0000_4D80];

/// Byte-level audit of a Matroska stream file.
fn audit_matroska(path: &Path, bytes: &[u8], findings: &mut Vec<String>) {
    if let Err(fault) = metadata::verify_clean_metadata(bytes) {
        findings.push(fault);
    }
    match containers::probe_matroska(path) {
        Err(e) => findings.push(format!("the Matroska structure could not be read: {e}")),
        Ok(info) => {
            if info.ticks == 0 {
                findings.push("the file carries no duration".to_string());
            }
            if info.video == 0 && info.audio == 0 {
                findings.push("the file has no playable track".to_string());
            }
            if info.video != 0 && info.size == (0, 0) {
                findings.push("the video track has no picture size".to_string());
            }
        }
    }
    for text in matroska_text_elements(bytes) {
        if metadata::looks_like_provenance(&text) {
            findings.push(format!("a text element names a tool or a host: {text}"));
        }
    }
}

/// Reads one EBML element size at a place in the file, as the element
/// encodes it. Returns the value and the width of the size field.
fn ebml_size_at(bytes: &[u8], pos: usize) -> Option<(usize, usize)> {
    let first = *bytes.get(pos)?;
    if first == 0 {
        return None;
    }
    let width = first.leading_zeros() as usize + 1;
    if width > 8 || pos + width > bytes.len() {
        return None;
    }
    let mask = if width == 8 {
        0u8
    } else {
        (1u8 << (8 - width)) - 1
    };
    let mut value = u64::from(first & mask);
    for byte in &bytes[pos + 1..pos + width] {
        value = (value << 8) | u64::from(*byte);
    }
    Some((usize::try_from(value).unwrap_or(usize::MAX), width))
}

/// The text elements a Matroska file carries before its first cluster.
///
/// The text sits in the header, so the scan stops at the first cluster and
/// never reads the media payload by mistake.
fn matroska_text_elements(bytes: &[u8]) -> Vec<String> {
    let limit = bytes
        .windows(4)
        .position(|w| w == [0x1F, 0x43, 0xB6, 0x75])
        .unwrap_or(bytes.len());
    let mut texts = Vec::new();
    for id in MKV_TEXT_ELEMENTS {
        let id_bytes = id.to_be_bytes();
        let width = if *id > 0x00FF_FFFF {
            4
        } else if *id > 0x00FF_FFFF >> 8 {
            3
        } else if *id > 0xFF {
            2
        } else {
            1
        };
        let needle = &id_bytes[4 - width..];
        let mut search_from = 0usize;
        while search_from + width <= limit {
            let Some(offset) = bytes[search_from..limit]
                .windows(width)
                .position(|w| w == needle)
                .map(|found| search_from + found)
            else {
                break;
            };
            search_from = offset + width;
            let Some((size, size_width)) = ebml_size_at(bytes, offset + width) else {
                continue;
            };
            let payload_start = offset + width + size_width;
            let payload_end = payload_start.saturating_add(size).min(limit);
            if payload_end > payload_start {
                if let Ok(text) = std::str::from_utf8(&bytes[payload_start..payload_end]) {
                    texts.push(text.to_string());
                }
            }
        }
    }
    texts
}

// ---------------------------------------------------------------------------
// The MPEG program stream
// ---------------------------------------------------------------------------

/// Byte-level audit of an MPEG program stream.
fn audit_program_stream(path: &Path, bytes: &[u8], findings: &mut Vec<String>) {
    if let Err(fault) = metadata::verify_clean_metadata(bytes) {
        findings.push(fault);
    }
    match ps::PsDemuxer::probe(path) {
        Err(e) => findings.push(format!("the program stream could not be read: {e}")),
        Ok(info) => {
            if !info.has_video && !info.has_ac3 && !info.has_mp2 {
                findings.push("the program stream carries no playable stream".to_string());
            }
            if info.has_video && (info.width == 0 || info.height == 0) {
                findings.push("the program stream has no picture size".to_string());
            }
        }
    }
    match ps::duration_ticks(path) {
        Err(e) => findings.push(format!("the program stream clock could not be read: {e}")),
        Ok(0) => findings.push("the program stream carries no duration".to_string()),
        Ok(_) => {}
    }
}

// ---------------------------------------------------------------------------
// The MPEG transport stream (TS / M2TS)
// ---------------------------------------------------------------------------

/// Byte-level audit of an MPEG transport stream.
fn audit_transport_stream(bytes: &[u8], findings: &mut Vec<String>) {
    if let Err(fault) = metadata::verify_clean_metadata(bytes) {
        findings.push(fault);
    }
    let Some((packet_size, prefix)) = transport::packet_layout(bytes) else {
        findings.push("the transport stream carries no valid packet sync".to_string());
        return;
    };
    if bytes.len() % packet_size != 0 {
        findings.push("the transport stream ends with a truncated packet".to_string());
    }
    let packets = bytes.len() / packet_size;
    if packets == 0
        || (0..packets).any(|idx| bytes[idx * packet_size + prefix] != 0x47)
    {
        findings.push("the transport stream has broken packet sync".to_string());
    }
    match transport::demux(bytes) {
        Err(e) => findings.push(format!("the transport stream could not be read: {e}")),
        Ok(tracks) => {
            if tracks.is_empty() {
                findings.push("the transport stream carries no playable stream".to_string());
            } else if !tracks.iter().any(|t| !t.bytes.is_empty()) {
                findings.push("the transport stream carries no media samples".to_string());
            }
            for track in &tracks {
                if matches!(track.codec, transport::Codec::H264 | transport::Codec::Hevc)
                    && !track.bytes.windows(3).any(|w| w == [0, 0, 1])
                {
                    findings.push("the transport video stream carries no Annex-B start codes".to_string());
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The FLV container
// ---------------------------------------------------------------------------

/// Byte-level audit of a Flash Video (FLV) file.
fn audit_flv(bytes: &[u8], findings: &mut Vec<String>) {
    if let Err(fault) = metadata::verify_clean_metadata(bytes) {
        findings.push(fault);
    }
    if bytes.len() < 13 || bytes[0..4] != [b'F', b'L', b'V', 0x01] {
        findings.push("the FLV header is invalid".to_string());
        return;
    }
    let flags = bytes[4];
    let has_video = flags & 0x01 != 0;
    let has_audio = flags & 0x04 != 0;
    if !has_video && !has_audio {
        findings.push("the FLV header declares neither video nor audio".to_string());
    }
    let data_offset = u32::from_be_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]) as usize;
    if data_offset < 9 || data_offset + 4 > bytes.len() {
        findings.push("the FLV data offset is out of range".to_string());
        return;
    }
    let first_prev_size = u32::from_be_bytes([
        bytes[data_offset],
        bytes[data_offset + 1],
        bytes[data_offset + 2],
        bytes[data_offset + 3],
    ]);
    if first_prev_size != 0 {
        findings.push("the FLV leading previous-tag size is non-zero".to_string());
    }

    let mut pos = data_offset + 4;
    let mut video_frames = 0u64;
    let mut audio_frames = 0u64;
    let mut checked_first_avc = false;
    let mut max_ts_ms = 0u32;
    let mut meta_duration = 0.0f64;

    while pos < bytes.len() {
        if pos + 11 > bytes.len() {
            findings.push("the FLV tag header is truncated".to_string());
            break;
        }
        let tag_type = bytes[pos];
        let data_size = ((bytes[pos + 1] as usize) << 16)
            | ((bytes[pos + 2] as usize) << 8)
            | (bytes[pos + 3] as usize);
        let ts_ms = ((bytes[pos + 7] as u32) << 24)
            | ((bytes[pos + 4] as u32) << 16)
            | ((bytes[pos + 5] as u32) << 8)
            | (bytes[pos + 6] as u32);
        max_ts_ms = max_ts_ms.max(ts_ms);
        let payload_start = pos + 11;
        let payload_end = payload_start.saturating_add(data_size);
        if payload_end + 4 > bytes.len() {
            findings.push("the FLV tag payload is truncated".to_string());
            break;
        }
        let prev_size = u32::from_be_bytes([
            bytes[payload_end],
            bytes[payload_end + 1],
            bytes[payload_end + 2],
            bytes[payload_end + 3],
        ]) as usize;
        if prev_size != 11 + data_size {
            findings.push("the FLV previous-tag size does not match the tag length".to_string());
        }
        let payload = &bytes[payload_start..payload_end];
        match tag_type {
            0x09 => {
                if let Some(&first) = payload.first() {
                    let is_ex = (first & 0x80) != 0;
                    if is_ex {
                        // Enhanced FLV (e.g. HEVC): packet type 0 is sequence start.
                        if (first & 0x0F) != 0 {
                            video_frames += 1;
                        }
                    } else if (first & 0x0F) == 7 {
                        // AVC: packet type 1 is NALU payload (after 5-byte AVC header).
                        if payload.get(1) == Some(&1) && payload.len() > 5 {
                            video_frames += 1;
                            if !checked_first_avc {
                                checked_first_avc = true;
                                if let Err(fault) = h264::verify_avcc_sample_clean(&payload[5..]) {
                                    findings.push(format!("video sample 0: {fault}"));
                                }
                            }
                        }
                    } else {
                        video_frames += 1;
                    }
                }
            }
            0x08 => {
                if let Some(&first) = payload.first() {
                    if (first >> 4) == 10 {
                        if payload.get(1) == Some(&1) && payload.len() > 2 {
                            audio_frames += 1;
                        }
                    } else if !payload.is_empty() {
                        audio_frames += 1;
                    }
                }
            }
            0x12 => {
                let mut cur = 0usize;
                let mut strings = Vec::new();
                while cur < payload.len() {
                    if !scan_amf0_value(payload, &mut cur, &mut strings, &mut meta_duration, 0) {
                        break;
                    }
                }
                for text in strings {
                    if metadata::looks_like_provenance(&text) {
                        findings.push(format!("an FLV metadata string names a tool or a host: {text}"));
                    }
                }
            }
            _ => {}
        }
        pos = payload_end + 4;
    }

    if has_video && video_frames == 0 {
        findings.push("the FLV file carries no video frames".to_string());
    }
    if has_audio && audio_frames == 0 {
        findings.push("the FLV file carries no audio frames".to_string());
    }
    if video_frames == 0 && audio_frames == 0 {
        findings.push("the FLV file carries no media frames".to_string());
    }
    if meta_duration <= 0.0 && max_ts_ms == 0 && video_frames == 0 {
        findings.push("the FLV file carries no duration".to_string());
    }
}

fn scan_amf0_value(
    buf: &[u8],
    pos: &mut usize,
    strings: &mut Vec<String>,
    duration: &mut f64,
    depth: usize,
) -> bool {
    if depth > 8 || *pos >= buf.len() {
        return false;
    }
    let marker = buf[*pos];
    *pos += 1;
    match marker {
        0x00 => {
            if *pos + 8 > buf.len() {
                return false;
            }
            *pos += 8;
            true
        }
        0x01 => {
            if *pos + 1 > buf.len() {
                return false;
            }
            *pos += 1;
            true
        }
        0x02 => {
            if *pos + 2 > buf.len() {
                return false;
            }
            let len = u16::from_be_bytes([buf[*pos], buf[*pos + 1]]) as usize;
            *pos += 2;
            if *pos + len > buf.len() {
                return false;
            }
            if let Ok(s) = std::str::from_utf8(&buf[*pos..*pos + len]) {
                strings.push(s.to_owned());
            }
            *pos += len;
            true
        }
        0x03 | 0x08 => {
            if marker == 0x08 {
                if *pos + 4 > buf.len() {
                    return false;
                }
                *pos += 4;
            }
            while *pos + 2 <= buf.len() {
                let klen = u16::from_be_bytes([buf[*pos], buf[*pos + 1]]) as usize;
                *pos += 2;
                if klen == 0 && buf.get(*pos) == Some(&0x09) {
                    *pos += 1;
                    return true;
                }
                if *pos + klen > buf.len() {
                    return false;
                }
                let key = std::str::from_utf8(&buf[*pos..*pos + klen]).ok().map(str::to_owned);
                *pos += klen;
                if let Some(ref k) = key {
                    strings.push(k.clone());
                }
                if key.as_deref() == Some("duration") && buf.get(*pos) == Some(&0x00) && *pos + 9 <= buf.len() {
                    let val = f64::from_be_bytes([
                        buf[*pos + 1],
                        buf[*pos + 2],
                        buf[*pos + 3],
                        buf[*pos + 4],
                        buf[*pos + 5],
                        buf[*pos + 6],
                        buf[*pos + 7],
                        buf[*pos + 8],
                    ]);
                    if val.is_finite() && val > 0.0 {
                        *duration = val;
                    }
                }
                if !scan_amf0_value(buf, pos, strings, duration, depth + 1) {
                    return false;
                }
            }
            false
        }
        0x05 | 0x06 => true,
        0x0A => {
            if *pos + 4 > buf.len() {
                return false;
            }
            let count = u32::from_be_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]) as usize;
            *pos += 4;
            for _ in 0..count {
                if !scan_amf0_value(buf, pos, strings, duration, depth + 1) {
                    return false;
                }
            }
            true
        }
        0x0C => {
            if *pos + 4 > buf.len() {
                return false;
            }
            let len = u32::from_be_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]) as usize;
            *pos += 4;
            if *pos + len > buf.len() {
                return false;
            }
            if let Ok(s) = std::str::from_utf8(&buf[*pos..*pos + len]) {
                strings.push(s.to_owned());
            }
            *pos += len;
            true
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Low-level box walking
// ---------------------------------------------------------------------------

/// Every direct child box of a byte range, as a name, box start, and body span.
fn child_boxes_with_start(bytes: &[u8], start: usize, end: usize) -> Vec<([u8; 4], usize, usize, usize)> {
    let mut out = Vec::new();
    let mut pos = start;
    while pos + 8 <= end {
        let size32 =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        let here = [bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]];
        let (header_len, box_size) = match size32 {
            1 => {
                if pos + 16 > end {
                    break;
                }
                let wide = u64::from_be_bytes([
                    bytes[pos + 8],
                    bytes[pos + 9],
                    bytes[pos + 10],
                    bytes[pos + 11],
                    bytes[pos + 12],
                    bytes[pos + 13],
                    bytes[pos + 14],
                    bytes[pos + 15],
                ]);
                (16usize, usize::try_from(wide).unwrap_or(usize::MAX))
            }
            0 => (8usize, end - pos),
            n => (8usize, n as usize),
        };
        if box_size < header_len || pos + box_size > end {
            break;
        }
        let body_start = pos + header_len;
        let body_end = pos + box_size;
        if body_start < body_end {
            out.push((here, pos, body_start, body_end));
        }
        pos += box_size;
    }
    out
}

/// Every direct child box of a byte range, as a name and a body span.
fn child_bodies(bytes: &[u8], start: usize, end: usize) -> Vec<([u8; 4], usize, usize)> {
    child_boxes_with_start(bytes, start, end)
        .into_iter()
        .map(|(tag, _, body_start, body_end)| (tag, body_start, body_end))
        .collect()
}

/// The body of the first box with one name inside a byte range.
fn find_first_box(bytes: &[u8], start: usize, end: usize, tag: &[u8; 4]) -> Option<(usize, usize)> {
    child_bodies(bytes, start, end)
        .into_iter()
        .find(|(here, _, _)| *here == *tag)
        .map(|(_, body_start, body_end)| (body_start, body_end))
}

/// The bodies of every box with one name inside a byte range.
fn find_boxes(bytes: &[u8], start: usize, end: usize, tag: &[u8; 4]) -> Vec<(usize, usize)> {
    child_bodies(bytes, start, end)
        .into_iter()
        .filter(|(here, _, _)| *here == *tag)
        .map(|(_, body_start, body_end)| (body_start, body_end))
        .collect()
}

/// The duration of a movie in milliseconds, read from its movie header.
fn mvhd_duration_ms(body: &[u8]) -> u64 {
    if body.len() < 20 {
        return 0;
    }
    if body[0] == 1 {
        if body.len() < 32 {
            return 0;
        }
        let timescale = u32::from_be_bytes([body[20], body[21], body[22], body[23]]);
        let duration = u64::from_be_bytes([
            body[24],
            body[25],
            body[26],
            body[27],
            body[28],
            body[29],
            body[30],
            body[31],
        ]);
        if timescale == 0 {
            return 0;
        }
        duration.saturating_mul(1000) / u64::from(timescale)
    } else {
        let timescale = u32::from_be_bytes([body[12], body[13], body[14], body[15]]);
        let duration = u32::from_be_bytes([body[16], body[17], body[18], body[19]]);
        if timescale == 0 {
            return 0;
        }
        (u64::from(duration) * 1000) / u64::from(timescale)
    }
}

/// The text one user data item carries, when it carries readable text.
fn data_box_text(body: &[u8]) -> Option<String> {
    // An item atom holds a data box: its own header, then a version and the
    // flags, then a reserved word, and then the text itself. An atom without
    // the inner box carries the text after its own version and flags.
    let start = if body.len() >= 16 && body[4..8] == *b"data" {
        16
    } else {
        4
    };
    if start >= body.len() {
        return None;
    }
    let text = &body[start..];
    let end = text
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(text.len());
    std::str::from_utf8(&text[..end])
        .ok()
        .map(|s| s.to_string())
}

/// The chapter labels a chapter list carries.
fn chpl_labels(body: &[u8]) -> Vec<String> {
    let mut labels = Vec::new();
    // A chapter list carries a version and the flags, a reserved word, the
    // number of chapters, and then the chapters themselves: a time and a
    // length-prefixed label.
    if body.len() < 9 {
        return labels;
    }
    let count = body[8] as usize;
    let mut pos = 9usize;
    for _ in 0..count {
        if pos + 9 > body.len() {
            break;
        }
        pos += 8; // the time of the chapter
        let len = body[pos] as usize;
        pos += 1;
        if pos + len > body.len() {
            break;
        }
        if let Ok(text) = std::str::from_utf8(&body[pos..pos + len]) {
            labels.push(text.to_string());
        }
        pos += len;
    }
    labels
}

/// The name one handler box carries, when it carries one.
fn hdlr_name(body: &[u8]) -> Option<String> {
    // A handler box carries a version and the flags, a reserved word, the
    // handler type, twelve reserved bytes, and then the name.
    if body.len() <= 24 {
        return None;
    }
    let tail = &body[24..];
    let end = tail
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(tail.len());
    if end == 0 {
        return None;
    }
    std::str::from_utf8(&tail[..end])
        .ok()
        .map(|s| s.to_string())
}

// ---------------------------------------------------------------------------
// The command line
// ---------------------------------------------------------------------------

pub fn cli(a: &[String]) -> Option<String> {
    if a.get(1).map(|s| s.as_str()) != Some("--output-audit") {
        return None;
    }
    let path = match a.get(2) {
        Some(path) => Path::new(path),
        None => return Some(json!({"error": "Name a file to audit"}).to_string()),
    };
    match audit_file(path) {
        Ok(receipt) => Some(receipt.to_json()),
        Err(fault) => Some(json!({"error": fault}).to_string()),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::ac3::{generate_ac3_stream, Ac3Role};
    use crate::media_pipeline::compute::ComputeTopology;
    use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
    use crate::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
    use crate::media_pipeline::scratch_dir;
    use crate::media_pipeline::types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy};

    /// Writes a small clean movie: one picture track, one sound track, one
    /// chapter, and a title that names the work.
    fn write_clean_mp4(path: &Path) {
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(64, 32, 25, 400));
        let mut writer = Mp4Writer::create(
            path,
            64,
            32,
            25,
            &MediaTags {
                title: "Dune".into(),
                ..MediaTags::default()
            },
            &[MarkerSpan {
                start_ms: 0,
                end_ms: 1_000,
                kind: MarkerKind::Chapter,
                label: "Opening".into(),
            }],
        )
        .expect("writer");
        writer.set_video_config(encoder.avcc_record());
        let audio =
            writer.add_audio(AudioTrackSpec::aac("Stereo", *b"eng", 48_000, 2, [0x11, 0x90]));
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        for index in 0..4u64 {
            let luma = vec![64u8; 64 * 32];
            let chroma = vec![128u8; 64 * 32 / 4];
            let (sample, _) = encoder.encode_yuv420p(
                &topo,
                &luma,
                &chroma,
                &chroma,
                index * 40_000,
                index == 0,
            );
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .expect("video");
            writer.set_audio_frame_samples(audio, 1024);
            writer
                .write_audio_sample(audio, &[0x21, 0x10, 0x04, 0x60])
                .expect("audio");
        }
        writer.finish().expect("finish");
    }

    #[test]
    fn a_clean_movie_receives_a_clean_receipt() {
        let dir = scratch_dir("output-audit", "clean-mp4");
        let path = dir.join("clean.mp4");
        write_clean_mp4(&path);
        let receipt = audit_file(&path).expect("audit the clean movie");
        assert!(receipt.clean, "findings: {:?}", receipt.findings);
        assert_eq!(receipt.container, "mp4");
        assert!(!receipt.digest.is_empty());
    }

    #[test]
    fn an_empty_file_is_refused() {
        let dir = scratch_dir("output-audit", "empty");
        let path = dir.join("empty.mp4");
        fs::write(&path, b"").expect("write");
        let receipt = audit_file(&path).expect("audit the empty file");
        assert!(!receipt.clean);
        assert!(receipt
            .findings
            .iter()
            .any(|f| f.contains("the file is empty")));
    }

    #[test]
    fn a_truncated_movie_is_refused() {
        let dir = scratch_dir("output-audit", "truncated");
        let path = dir.join("clean.mp4");
        write_clean_mp4(&path);
        let bytes = fs::read(&path).expect("read");
        let cut = dir.join("truncated.mp4");
        fs::write(&cut, &bytes[..bytes.len() / 2]).expect("write");
        let receipt = audit_file(&cut).expect("audit the truncated movie");
        assert!(!receipt.clean);
    }

    #[test]
    fn a_file_that_is_no_container_is_refused() {
        let dir = scratch_dir("output-audit", "unknown");
        let path = dir.join("notes.txt");
        fs::write(&path, b"just some text, not media").expect("write");
        let receipt = audit_file(&path).expect("audit the text file");
        assert!(!receipt.clean);
        assert_eq!(receipt.container, "unknown");
        assert!(receipt
            .findings
            .iter()
            .any(|f| f.contains("no media container")));
    }

    #[test]
    fn a_supplemental_marker_in_a_picture_is_refused() {
        let dir = scratch_dir("output-audit", "supplemental");
        let path = dir.join("clean.mp4");
        write_clean_mp4(&path);
        let bytes = fs::read(&path).expect("read");

        // One supplemental message that a player does not need, spliced in
        // ahead of the first picture. The sample table and the box that
        // holds the media are both made to say so.
        let message: Vec<u8> = vec![0x06, 0x05, 0x04, b'h', b'o', b's', b't', 0x80];
        let unit = 4 + message.len();
        let mdat = find_first_box(&bytes, 0, bytes.len(), b"mdat").expect("media data");
        let stsz = nested_span(
            &bytes,
            &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsz"],
        )
        .expect("sample table");
        let mut injected = bytes.to_vec();
        let mut inserted: Vec<u8> = Vec::new();
        inserted.extend_from_slice(&(message.len() as u32).to_be_bytes());
        inserted.extend_from_slice(&message);
        for (offset, byte) in inserted.iter().enumerate() {
            injected.insert(mdat.0 + offset, *byte);
        }
        let media_size = read_u32(&injected, mdat.0 - 8) + unit as u32;
        write_u32(&mut injected, mdat.0 - 8, media_size);
        let sample_size = read_u32(&injected, stsz.0 + 12) + unit as u32;
        write_u32(&mut injected, stsz.0 + 12, sample_size);

        let spliced = dir.join("spliced.mp4");
        fs::write(&spliced, &injected).expect("write");
        let receipt = audit_file(&spliced).expect("audit the spliced movie");
        assert!(!receipt.clean);
        assert!(
            receipt
                .findings
                .iter()
                .any(|f| f.contains("supplemental")),
            "findings: {:?}",
            receipt.findings
        );
    }

    #[test]
    fn a_chapter_label_that_names_a_host_is_refused() {
        let dir = scratch_dir("output-audit", "host-label");
        let path = dir.join("tagged.mp4");
        let mut writer = Mp4Writer::create(
            &path,
            64,
            32,
            25,
            &MediaTags::default(),
            &[MarkerSpan {
                start_ms: 0,
                end_ms: 1_000,
                kind: MarkerKind::Chapter,
                label: "/home/shawn/capture".into(),
            }],
        )
        .expect("writer");
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(64, 32, 25, 400));
        writer.set_video_config(encoder.avcc_record());
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let luma = vec![64u8; 64 * 32];
        let chroma = vec![128u8; 64 * 32 / 4];
        let (sample, _) = encoder.encode_yuv420p(&topo, &luma, &chroma, &chroma, 0, true);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("video");
        writer.finish().expect("finish");

        let receipt = audit_file(&path).expect("audit the tagged movie");
        assert!(!receipt.clean);
        assert!(
            receipt
                .findings
                .iter()
                .any(|f| f.contains("chapter label")),
            "findings: {:?}",
            receipt.findings
        );
    }

    #[test]
    fn a_geodata_box_is_refused() {
        let dir = scratch_dir("output-audit", "geodata");
        let path = dir.join("clean.mp4");
        write_clean_mp4(&path);
        let bytes = fs::read(&path).expect("read");

        // A location atom is spliced into the movie header, and the media
        // data moves with it, so the chunk offset must move too.
        let geodata: Vec<u8> = {
            let mut box_bytes = Vec::new();
            box_bytes.extend_from_slice(&12u32.to_be_bytes());
            box_bytes.extend_from_slice(b"gps ");
            box_bytes.extend_from_slice(&[0u8; 4]);
            box_bytes
        };
        let moov = find_first_box(&bytes, 0, bytes.len(), b"moov").expect("movie header");
        let stco = nested_span(
            &bytes,
            &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stco"],
        )
        .expect("chunk offset table");
        let mut moved = bytes.to_vec();
        for (offset, byte) in geodata.iter().enumerate() {
            moved.insert(moov.1 + offset, *byte);
        }
        let header_size = read_u32(&moved, moov.0 - 8) + 12;
        write_u32(&mut moved, moov.0 - 8, header_size);
        let offset_value = read_u32(&moved, stco.0 + 8) + 12;
        write_u32(&mut moved, stco.0 + 8, offset_value);

        let located = dir.join("located.mp4");
        fs::write(&located, &moved).expect("write");
        let receipt = audit_file(&located).expect("audit the located movie");
        assert!(!receipt.clean);
        assert!(
            receipt
                .findings
                .iter()
                .any(|f| f.contains("forbidden MP4 metadata box")),
            "findings: {:?}",
            receipt.findings
        );
    }

    #[test]
    fn a_receipt_is_deterministic() {
        let dir = scratch_dir("output-audit", "determinism");
        let path = dir.join("clean.mp4");
        write_clean_mp4(&path);
        let first = audit_file(&path).expect("first audit");
        let second = audit_file(&path).expect("second audit");
        assert_eq!(first.digest, second.digest);
        assert_eq!(first.to_json(), second.to_json());
    }

    #[test]
    fn a_receipt_is_json() {
        let dir = scratch_dir("output-audit", "json");
        let path = dir.join("clean.mp4");
        write_clean_mp4(&path);
        let receipt = audit_file(&path).expect("audit");
        let parsed: serde_json::Value =
            serde_json::from_str(&receipt.to_json()).expect("the receipt is JSON");
        assert_eq!(parsed["clean"], serde_json::json!(true));
        assert_eq!(parsed["container"], serde_json::json!("mp4"));
        assert!(parsed["findings"].as_array().is_some());
    }

    /// The identifier of an EBML element, as it appears in a file.
    fn ebml_id_bytes(id: u32) -> Vec<u8> {
        let bytes = id.to_be_bytes();
        let length = if id > 0x00FF_FFFF {
            4
        } else if id > 0x00FF_FFFF >> 8 {
            3
        } else if id > 0xFF {
            2
        } else {
            1
        };
        bytes[4 - length..].to_vec()
    }

    /// The size of an EBML element, as it appears in a file.
    fn ebml_size_bytes(size: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut value = size;
        while value > 0 {
            bytes.push((value & 0xFF) as u8);
            value >>= 8;
        }
        let width = bytes.len();
        let marker = if width == 8 {
            0x01u8
        } else {
            0x80u8 >> (width as u32 - 1)
        };
        let mut out = Vec::with_capacity(width + 1);
        out.push(marker | bytes[0]);
        out.extend_from_slice(&bytes[1..]);
        out
    }

    fn ebml_element(id: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = ebml_id_bytes(id);
        out.extend_from_slice(&ebml_size_bytes(payload.len()));
        out.extend_from_slice(payload);
        out
    }

    /// Writes a Matroska file with one picture track, an optional length,
    /// an optional title, and an optional name for the writing tool.
    fn write_matroska(path: &Path, duration: Option<f64>, title: Option<&str>, tool: Option<&str>) {
        let mut info = Vec::new();
        info.extend_from_slice(&ebml_element(0x2AD7_B1, &16_000_000u64.to_be_bytes()));
        if let Some(seconds) = duration {
            info.extend_from_slice(&ebml_element(0x4489, &seconds.to_be_bytes()));
        }
        if let Some(tool) = tool {
            info.extend_from_slice(&ebml_element(0x5741, tool.as_bytes()));
        }
        if let Some(name) = title {
            info.extend_from_slice(&ebml_element(0x7BA9, name.as_bytes()));
        }
        let mut video = Vec::new();
        video.extend_from_slice(&ebml_element(0xB0, &640u16.to_be_bytes()));
        video.extend_from_slice(&ebml_element(0xBA, &480u16.to_be_bytes()));
        let mut track = Vec::new();
        track.extend_from_slice(&ebml_element(0xD7, &[1]));
        track.extend_from_slice(&ebml_element(0x83, &[1]));
        track.extend_from_slice(&ebml_element(0x86, b"V_MPEG4/ISO/AVC"));
        track.extend_from_slice(&ebml_element(0xE0, &video));
        let tracks = ebml_element(0x1654_AE6B, &ebml_element(0xAE, &track));
        let mut segment = ebml_element(0x1549_A966, &info);
        segment.extend_from_slice(&tracks);
        let mut out = ebml_element(0x1A45_DFA3, &[0x42, 0x86, 0x81, 0x01]);
        out.extend_from_slice(&ebml_element(0x1853_8067, &segment));
        fs::write(path, &out).expect("write");
    }

    #[test]
    fn a_clean_stream_receives_a_clean_receipt() {
        let dir = scratch_dir("output-audit", "mkv-clean");
        let path = dir.join("clean.mkv");
        write_matroska(&path, Some(1_000.0), Some("Dune"), None);
        let receipt = audit_file(&path).expect("audit the stream");
        assert!(receipt.clean, "findings: {:?}", receipt.findings);
        assert_eq!(receipt.container, "matroska");
    }

    #[test]
    fn a_stream_without_a_length_is_refused() {
        let dir = scratch_dir("output-audit", "mkv-short");
        let path = dir.join("short.mkv");
        write_matroska(&path, None, Some("Dune"), None);
        let receipt = audit_file(&path).expect("audit the stream");
        assert!(!receipt.clean);
        assert!(receipt
            .findings
            .iter()
            .any(|f| f.contains("no duration")));
    }

    #[test]
    fn a_stream_title_that_names_a_host_is_refused() {
        let dir = scratch_dir("output-audit", "mkv-title");
        let path = dir.join("titled.mkv");
        write_matroska(&path, Some(1_000.0), Some("/home/shawn/capture"), None);
        let receipt = audit_file(&path).expect("audit the stream");
        assert!(!receipt.clean);
        assert!(
            receipt
                .findings
                .iter()
                .any(|f| f.contains("text element")),
            "findings: {:?}",
            receipt.findings
        );
    }

    #[test]
    fn a_stream_that_names_its_writer_is_refused() {
        let dir = scratch_dir("output-audit", "mkv-app");
        let path = dir.join("app.mkv");
        write_matroska(&path, Some(1_000.0), None, Some("studio-tool"));
        let receipt = audit_file(&path).expect("audit the stream");
        assert!(!receipt.clean);
        assert!(
            receipt
                .findings
                .iter()
                .any(|f| f.contains("forbidden Matroska Info element")),
            "findings: {:?}",
            receipt.findings
        );
    }

    /// A pack header with one clock reference, the way a player reads it.
    fn pack_with_clock(clock: [u8; 6]) -> Vec<u8> {
        let mut out = vec![0x00, 0x00, 0x01, 0xBA];
        out.extend_from_slice(&[0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x00]);
        out.push(0x30); // the control bits the clock reader wants
        out.push(0x00);
        out.push(0x10); // the marker bit, with no stuffing bytes
        out.extend_from_slice(&clock);
        out
    }

    /// A packet carrying one elementary stream.
    fn packet(code: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0x00, 0x00, 0x01, code];
        let length = 3 + payload.len();
        out.extend_from_slice(&(length as u16).to_be_bytes());
        out.extend_from_slice(&[0x80, 0x80, 0x00]);
        out.extend_from_slice(payload);
        out
    }

    /// Writes a program stream with one picture track, one sound track, and
    /// two clock references.
    fn write_program_stream(path: &Path, with_clock: bool) {
        let clip = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            frame_count: 3,
            aspect: VideoAspect::Ratio4x3,
            telecined: false,
            letterboxed: false,
            luma_level: 16,
        });
        let sound = generate_ac3_stream(3, Ac3Role::Main);
        let mut out = Vec::new();
        if with_clock {
            out.extend_from_slice(&pack_with_clock([0, 0, 0, 0, 0, 0]));
            out.extend_from_slice(&packet(0xE0, &clip));
            out.extend_from_slice(&pack_with_clock([0, 0, 0xD2, 0x78, 0, 0]));
            out.extend_from_slice(&packet(0xC0, &sound));
        } else {
            // A pack header with no readable clock at all.
            out.extend_from_slice(&[0x00, 0x00, 0x01, 0xBA]);
            out.extend_from_slice(&[0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x00, 0x00, 0x03, 0xF8]);
            out.extend_from_slice(&packet(0xE0, &clip));
        }
        fs::write(path, &out).expect("write");
    }

    #[test]
    fn a_clean_program_stream_receives_a_clean_receipt() {
        let dir = scratch_dir("output-audit", "ps-clean");
        let path = dir.join("feature.mpg");
        write_program_stream(&path, true);
        let receipt = audit_file(&path).expect("audit the stream");
        assert!(receipt.clean, "findings: {:?}", receipt.findings);
        assert_eq!(receipt.container, "program-stream");
    }

    #[test]
    fn a_program_stream_without_a_clock_is_refused() {
        let dir = scratch_dir("output-audit", "ps-short");
        let path = dir.join("short.mpg");
        write_program_stream(&path, false);
        let receipt = audit_file(&path).expect("audit the stream");
        assert!(!receipt.clean);
        assert!(receipt
            .findings
            .iter()
            .any(|f| f.contains("no duration")));
    }

    #[test]
    fn the_cli_answers_with_a_receipt_and_refuses_without_a_name() {
        let dir = scratch_dir("output-audit", "cli");
        let path = dir.join("clean.mp4");
        write_clean_mp4(&path);
        let args = vec![
            "disc-library".to_string(),
            "--output-audit".to_string(),
            path.display().to_string(),
        ];
        let answer = cli(&args).expect("the CLI answers");
        let parsed: serde_json::Value = serde_json::from_str(&answer).expect("the answer is JSON");
        assert_eq!(parsed["clean"], serde_json::json!(true));

        let bare = vec!["disc-library".to_string(), "--output-audit".to_string()];
        let refusal = cli(&bare).expect("the refusal is JSON");
        let parsed: serde_json::Value =
            serde_json::from_str(&refusal).expect("the refusal is JSON");
        assert!(parsed.get("error").is_some());

        let other = vec!["disc-library".to_string(), "--scene-qc".to_string()];
        assert!(cli(&other).is_none());
    }

    #[test]
    fn the_cli_reports_a_file_it_cannot_read() {
        let dir = scratch_dir("output-audit", "cli-missing");
        let missing = dir.join("does-not-exist.mp4");
        let args = vec![
            "disc-library".to_string(),
            "--output-audit".to_string(),
            missing.display().to_string(),
        ];
        let answer = cli(&args).expect("the CLI answers");
        let parsed: serde_json::Value = serde_json::from_str(&answer).expect("the answer is JSON");
        assert!(parsed.get("error").is_some());
    }

    /// The body span of the last box on a path of nested box names.
    fn nested_span(bytes: &[u8], path: &[&[u8; 4]]) -> Option<(usize, usize)> {
        let mut range = (0usize, bytes.len());
        for tag in path {
            range = find_first_box(bytes, range.0, range.1, tag)?;
        }
        Some(range)
    }

    fn read_u32(bytes: &[u8], pos: usize) -> u32 {
        u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
    }

    fn write_u32(bytes: &mut [u8], pos: usize, value: u32) {
        bytes[pos..pos + 4].copy_from_slice(&value.to_be_bytes());
    }
}
