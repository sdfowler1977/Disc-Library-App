// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Replace edited audio at the original Matroska block timestamps. Keep the
//! other blocks (including their lacing, references and durations) verbatim.
use super::{check_cancel, R};
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::{metadata, mkv};
use std::collections::{BTreeMap, VecDeque};
use std::io::{Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::AtomicBool;

const SEGMENT: u32 = 0x18538067;
const TRACKS: u32 = 0x1654ae6b;
const INFO: u32 = 0x1549a966;
const CLUSTER: u32 = 0x1f43b675;
const CUES: u32 = 0x1c53bb6b;

struct Element<'a> {
    id: u32,
    raw: &'a [u8],
    body: &'a [u8],
}

fn next<'a>(data: &mut &'a [u8]) -> R<Option<Element<'a>>> {
    if data.is_empty() {
        return Ok(None);
    }
    let (id, pos) = mkv::read_vint_id(data, 0).ok_or("Invalid Matroska element")?;
    let (size, start) = mkv::read_vint_size(data, pos).ok_or("Invalid Matroska size")?;
    let end = match size {
        Some(n) => start
            .checked_add(usize::try_from(n).map_err(|_| "Oversize element")?)
            .ok_or("Matroska element length overflow")?,
        None if matches!(id, CLUSTER | SEGMENT) => {
            mkv::find_unknown_ebml_end(id, data, start, data.len())
        }
        None => return Err("Unknown Matroska element length".into()),
    };
    let body = data.get(start..end).ok_or("Truncated Matroska element")?;
    let raw = &data[..end];
    *data = &data[end..];
    Ok(Some(Element { id, raw, body }))
}

fn child(mut data: &[u8], id: u32) -> R<&[u8]> {
    while let Some(e) = next(&mut data)? {
        if e.id == id {
            return Ok(e.body);
        }
    }
    Err(format!("Missing Matroska element {id:x}"))
}

fn uint(data: &[u8]) -> R<u64> {
    if data.is_empty() || data.len() > 8 {
        return Err("Invalid Matroska integer".into());
    }
    Ok(data.iter().fold(0u64, |v, &b| v << 8 | u64::from(b)))
}

// A definite eight-byte size keeps patched parent elements independent of
// changes in the widths of their children's size fields.
fn append(out: &mut Vec<u8>, id: u32, body: &[u8]) {
    out.extend(&id.to_be_bytes()[(id.leading_zeros() / 8) as usize..]);
    out.extend((0x0100_0000_0000_0000u64 | body.len() as u64).to_be_bytes());
    out.extend(body);
}

struct Edit<'a> {
    track: &'a Soundtrack,
    header: &'a mkv::MkvDemuxTrack,
    origin: Option<u64>,
    boundaries: VecDeque<usize>,
}

// Decoded FLAC frames need not end on a millisecond boundary. Use the
// block size in the validated packet header, including its short last block.
fn flac_frames(packet: &[u8]) -> R<usize> {
    let header = packet.get(..5).ok_or("Short FLAC packet")?;
    let extra = 4 + header[4].leading_ones().max(1) as usize;
    let code = header[2] >> 4;
    match code {
        1 => Ok(192),
        2..=5 => Ok(576 << (code - 2)),
        6 => Ok(usize::from(*packet.get(extra).ok_or("Short FLAC block size")?) + 1),
        7 => {
            let bytes = packet
                .get(extra..extra + 2)
                .ok_or("Short FLAC block size")?;
            Ok(usize::from(u16::from_be_bytes([bytes[0], bytes[1]])) + 1)
        }
        8..=15 => Ok(256 << (code - 8)),
        _ => Err("Missing FLAC block size".into()),
    }
}

// For fixed-size packets use the decoded frame count, including laces. For
// variable sizes, round absolute time from the first packet, never individual
// durations. The last boundary is the exact decoded sample count.
impl Edit<'_> {
    fn index(&mut self, block: &mkv::MkvStreamBlock<'_>) -> R<()> {
        let first = *self.origin.get_or_insert(block.pts_ms);
        let t = self.track;
        let frames = match self.header.codec_id.as_str() {
            "A_PCM/FLOAT/IEEE" | "A_PCM/INT/LIT" | "A_PCM/INT/BIG" => {
                let bytes = block.frames.iter().map(|f| f.len()).sum::<usize>();
                let width = usize::from(self.header.bit_depth / 8) * t.channels;
                if width == 0 || bytes % width != 0 {
                    return Err("Invalid PCM packet width".into());
                }
                bytes / width
            }
            "A_AAC" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG2/LC" => block.frames.len() * 1024,
            "A_FLAC" => block
                .frames
                .iter()
                .try_fold(0, |n, frame| flac_frames(frame).map(|len| n + len))?,
            _ => {
                let elapsed = block
                    .pts_ms
                    .checked_sub(first)
                    .ok_or("Non-monotonic audio timestamps")?;
                let frame = (u128::from(elapsed) * u128::from(t.sample_rate) + 500) / 1000;
                self.boundaries
                    .push_back(usize::try_from(frame).map_err(|_| "Audio time overflow")?);
                return Ok(());
            }
        };
        if self.boundaries.is_empty() {
            self.boundaries.push_back(0);
        }
        self.boundaries.push_back(
            self.boundaries
                .back()
                .unwrap()
                .checked_add(frames)
                .ok_or("Packet length overflow")?,
        );
        Ok(())
    }

    fn packet(&mut self, block: &[u8], width: usize) -> R<Vec<u8>> {
        let start = self
            .boundaries
            .pop_front()
            .ok_or("Unexpected audio packet")?;
        let end = self
            .boundaries
            .front()
            .copied()
            .unwrap_or_else(|| self.track.frames());
        if end <= start || end > self.track.frames() {
            return Err("Audio packet outside decoded track".into());
        }
        let mut pcm = block
            .get(..width + 3)
            .ok_or("Truncated Matroska block")?
            .to_vec();
        pcm[width + 2] &= !0x06; // Coalesce each lace into one PCM packet.
        let channels = self.track.channels;
        for v in &self.track.samples[start * channels..end * channels] {
            pcm.extend(v.to_le_bytes());
        }
        Ok(pcm)
    }
}

fn track_entry(mut data: &[u8], edits: &BTreeMap<u64, Edit<'_>>) -> R<Vec<u8>> {
    let edit = edits.get(&uint(child(data, 0xd7)?)?);
    let mut out = Vec::new();
    while let Some(e) = next(&mut data)? {
        match (e.id, edit) {
            (0xbf | 0xec, _) => {}
            (0x536e, _) if metadata::looks_like_provenance(&String::from_utf8_lossy(e.body)) => {}
            (0x86, Some(_)) => append(&mut out, e.id, b"A_PCM/FLOAT/IEEE"),
            (0x63a2 | 0x56aa | 0x56bb | 0x23e383 | 0x258688 | 0x6d80, Some(_)) => {}
            (0xe1, Some(edit)) => {
                let mut audio = Vec::new();
                append(
                    &mut audio,
                    0xb5,
                    &f64::from(edit.track.sample_rate).to_be_bytes(),
                );
                append(
                    &mut audio,
                    0x9f,
                    &(edit.track.channels as u64).to_be_bytes(),
                );
                append(&mut audio, 0x6264, &[32]);
                let mut fields = e.body;
                while let Some(field) = next(&mut fields)? {
                    if !matches!(field.id, 0xb5 | 0x78b5 | 0x9f | 0x6264 | 0xbf) {
                        audio.extend(field.raw);
                    }
                }
                append(&mut out, e.id, &audio);
            }
            _ => out.extend(e.raw),
        }
    }
    Ok(out)
}

fn rewrite(
    parent: u32,
    mut data: &[u8],
    edits: &mut BTreeMap<u64, Edit<'_>>,
    offsets: &BTreeMap<u64, u64>,
    cancel: Option<&AtomicBool>,
) -> R<Vec<u8>> {
    let mut out = Vec::new();
    while let Some(e) = next(&mut data)? {
        check_cancel(cancel)?;
        match (parent, e.id) {
            (_, 0xbf | 0xec) | (CLUSTER, 0xa7 | 0xab) => {} // Obsolete checksums, padding and offsets.
            (INFO, 0x4d80 | 0x5741) => append(&mut out, e.id, b""),
            (INFO, 0x4461 | 0x73a4 | 0x7384 | 0x3c83ab | 0x3e83bb) => {}
            (TRACKS, 0xae) => append(&mut out, e.id, &track_entry(e.body, edits)?),
            (CLUSTER, 0xa3 | 0xa0) => {
                let block = if e.id == 0xa0 {
                    child(e.body, 0xa1)?
                } else {
                    e.body
                };
                let (track, width) = mkv::read_vint_size(block, 0).ok_or("Missing block track")?;
                let number = track.unwrap_or((1u64 << (7 * width)) - 1);
                if let Some(edit) = edits.get_mut(&number) {
                    let pcm = edit.packet(block, width)?;
                    if e.id == 0xa0 {
                        let mut group = Vec::new();
                        append(&mut group, 0xa1, &pcm);
                        let mut children = e.body;
                        while let Some(g) = next(&mut children)? {
                            if matches!(g.id, 0x9b | 0x75a2) {
                                group.extend(g.raw);
                            }
                        }
                        append(&mut out, e.id, &group);
                    } else {
                        append(&mut out, e.id, &pcm);
                    }
                } else {
                    out.extend(e.raw);
                }
            }
            (CUES, 0xbb) | (0xbb, 0xb7) => append(
                &mut out,
                e.id,
                &rewrite(e.id, e.body, edits, offsets, cancel)?,
            ),
            (0xb7, 0xf1) => {
                let position = offsets
                    .get(&uint(e.body)?)
                    .ok_or("Invalid Matroska cue position")?;
                append(&mut out, e.id, &position.to_be_bytes());
            }
            (0xb7, 0xf0 | 0xea) => {} // Seek by cluster and timestamp after packet sizes change.
            _ => out.extend(e.raw),
        }
    }
    Ok(out)
}

pub(super) fn write(
    source: &Path,
    output: &Path,
    meta: &mkv::MkvMetadata,
    tracks: &[Soundtrack],
    selected: Option<usize>,
    bypass: bool,
    cancel: Option<&AtomicBool>,
) -> R<()> {
    let headers: Vec<_> = meta.tracks.iter().filter(|t| t.track_type == 2).collect();
    if headers.len() != tracks.len() {
        return Err("Matroska audio track count changed".into());
    }
    let mut edits = BTreeMap::new();
    for (i, (header, track)) in headers.into_iter().zip(tracks).enumerate() {
        if !bypass && selected.is_none_or(|n| n == i) {
            edits.insert(
                header.track_number,
                Edit {
                    track,
                    header,
                    origin: None,
                    boundaries: VecDeque::new(),
                },
            );
        }
    }
    if !edits.is_empty() {
        mkv::stream_mkv_blocks(source, |_, block| {
            check_cancel(cancel)?;
            if let Some(edit) = edits.get_mut(&block.track_number) {
                edit.index(block)?;
            }
            Ok(true)
        })?;
    }
    let bytes = crate::conversion_resources::read(source)?;
    let mut top = bytes.as_slice();
    let mut out = std::fs::File::create_new(output).map_err(|e| e.to_string())?;
    let write = |f: &mut std::fs::File, data: &[u8]| crate::conversion_resources::write(f, data);
    let pos = |f: &mut std::fs::File| f.stream_position().map_err(|e| e.to_string());
    while let Some(e) = next(&mut top)? {
        if e.id == 0x1a45dfa3 {
            write(&mut out, e.raw)?;
        }
        if e.id != SEGMENT {
            continue;
        }
        write(&mut out, &SEGMENT.to_be_bytes())?;
        let patch = pos(&mut out)?;
        write(&mut out, &[0; 8])?;
        let mut body = e.body;
        let mut offsets = BTreeMap::new();
        let mut cues = None;
        while !body.is_empty() {
            check_cancel(cancel)?;
            let old = (e.body.len() - body.len()) as u64;
            let Some(item) = next(&mut body)? else { break };
            match item.id {
                INFO | TRACKS | CLUSTER => {
                    if item.id == CLUSTER {
                        offsets.insert(old, pos(&mut out)? - patch - 8);
                    }
                    let inner = rewrite(item.id, item.body, &mut edits, &offsets, cancel)?;
                    let mut outer = Vec::new();
                    append(&mut outer, item.id, &inner);
                    write(&mut out, &outer)?;
                }
                0x1043a770 | 0x1941a469 => write(&mut out, item.raw)?, // Chapters and playback attachments.
                CUES => cues = Some(item.body),
                _ => {}
            }
        }
        if let Some(cues) = cues {
            let mut table = Vec::new();
            append(
                &mut table,
                CUES,
                &rewrite(CUES, cues, &mut edits, &offsets, cancel)?,
            );
            write(&mut out, &table)?;
        }
        let end = pos(&mut out)?;
        out.seek(SeekFrom::Start(patch))
            .map_err(|e| e.to_string())?;
        write(
            &mut out,
            &((end - patch - 8) | 0x0100_0000_0000_0000).to_be_bytes(),
        )?;
        out.seek(SeekFrom::Start(end)).map_err(|e| e.to_string())?;
    }
    for edit in edits.values() {
        if edit.origin.is_none()
            || edit.boundaries.len() > 1
            || !edit.boundaries.iter().all(|&n| n == edit.track.frames())
        {
            return Err("Incomplete Matroska soundtrack".into());
        }
    }
    Ok(())
}
