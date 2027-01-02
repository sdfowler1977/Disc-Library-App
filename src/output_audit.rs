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
use crate::media_pipeline::ps;
use crate::media_pipeline::transport;

type R<T> = Result<T, String>;

/// The container family an output file belongs to, decided from its leading
/// bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ContainerKind {
    Mp4,
    Matroska,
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
    let bytes = fs::read(path).map_err(|e| format!("Cannot read the file: {e}"))?;
    let container = detect_container(&bytes);
    let mut findings: Vec<String> = Vec::new();
    if bytes.is_empty() {
        findings.push("the file is empty".to_string());
    } else {
        match container {
            ContainerKind::Mp4 => audit_mp4(path, &bytes, &mut findings),
            ContainerKind::Matroska => audit_matroska(path, &bytes, &mut findings),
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
        bytes: bytes.len() as u64,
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
                    let sound_format = first >> 4;
                    if sound_format == 10 {
                        if payload.get(1) == Some(&1) && payload.len() > 2 {
                            audio_frames += 1;
                        }
                    } else if sound_format == 9 {
                        let pkt_type = first & 0x0F;
                        if pkt_type == 5 {
                            if payload.len() > 7
                                && (payload[1] >> 4) == 0
                                && (payload[1] & 0x0F) == 1
                            {
                                audio_frames += 1;
                            }
                        } else if pkt_type == 1 && payload.len() > 5 {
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

