//! Preserve the original timecodes, track flags, picture metadata and
//! companion streams. For a changed compressed track, replace just its
//! codec description and block contents, then relocate the seek indexes.

use super::*;
use crate::media_pipeline::mkv::{self, MkvBlockSpan, MkvStreamIndex};
use std::collections::BTreeMap;

struct Replacement {
    samples: Vec<f32>,
    blocks: std::vec::IntoIter<std::ops::Range<usize>>,
    _lease: BudgetLease,
}

fn packets(
    track: &mkv::MkvDemuxTrack,
    blocks: &[&MkvBlockSpan],
    mut starts: Vec<usize>,
    samples: usize,
) -> R<std::vec::IntoIter<std::ops::Range<usize>>> {
    if blocks.is_empty() {
        return Err("Missing Matroska audio blocks".into());
    }
    // For decoders that return a complete track, split on the original
    // block clock. Prefer the exact codec frame count when it is known.
    if starts.is_empty() {
        let rate = u64::from(track.sample_rate);
        let channels = usize::from(track.channels);
        // Exact codec frame lengths per ATSC A/52 (AC-3: 6*256 = 1536),
        // ISO/IEC 11172-3 (MPEG-1 Layer I: 384; Layer II/III: 1152), and
        // ISO/IEC 13818-3 (MPEG-2 Layer III at <= 24 kHz: 576).
        let fixed = match track.codec_id.as_str() {
            "A_AC3" => Some(1536),
            "A_MPEG/L1" => Some(384),
            "A_MPEG/L3" if rate <= 24000 => Some(576),
            "A_MPEG/L2" | "A_MPEG/L3" => Some(1152),
            _ => None,
        };
        let fixed = fixed.filter(|&n: &usize| {
            blocks.iter().all(|b| !b.laced)
                && blocks
                    .len()
                    .checked_mul(n)
                    .and_then(|v| v.checked_mul(channels))
                    == Some(samples)
        });
        for (i, block) in blocks.iter().enumerate() {
            let offset = block
                .pts_ms
                .checked_sub(blocks[0].pts_ms)
                .ok_or("Nonmonotonic Matroska audio timestamps")?;
            let frame = fixed.map_or_else(
                || (offset.saturating_mul(rate).saturating_add(500) / 1000) as usize,
                |n| i * n,
            );
            starts.push(frame.saturating_mul(channels));
        }
    }
    if starts.len() != blocks.len() || starts.first() != Some(&0) {
        return Err("Matroska packet count changed during decode".into());
    }
    starts.push(samples);
    if starts.windows(2).any(|p| p[0] >= p[1]) {
        return Err("Cannot align decoded audio to the Matroska block clock".into());
    }
    Ok(starts
        .windows(2)
        .map(|p| p[0]..p[1])
        .collect::<Vec<_>>()
        .into_iter())
}

fn raw(track: &mkv::MkvDemuxTrack, blocks: &[&MkvBlockSpan]) -> Option<pcm::Track> {
    if blocks.iter().any(|b| b.laced)
        || !matches!(
            track.codec_id.as_str(),
            "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE"
        )
    {
        return None;
    }
    Some(pcm::Track {
        rate: track.sample_rate,
        channels: track.channels as usize,
        bits: track.bit_depth,
        valid: track.bit_depth,
        float: track.codec_id == "A_PCM/FLOAT/IEEE",
        big: track.codec_id == "A_PCM/INT/BIG",
        spans: blocks
            .iter()
            .map(|b| (b.payload_offset, b.payload_len as u64))
            .collect(),
    })
}

pub(super) fn process(job: &mut Job<'_>) -> R<()> {
    let index = mkv::index_mkv_media(job.source)?;
    let video = index.tracks.iter().any(|t| t.track_type == 1);
    if !video
        && matches!(
            job.stage.map(extension).transpose()?.as_deref(),
            Some("wav" | "wave" | "flac" | "aif" | "aiff" | "aifc" | "alac" | "mov")
        )
    {
        return job.audio();
    }
    job.require_container(if video { &["mkv"] } else { &["mka", "mkv"] })?;
    let audio = index.tracks.iter().filter(|t| t.track_type == 2);
    job.select(audio.clone().count(), video)?;
    let mut changes = BTreeMap::new();
    let mut direct = Vec::new();
    for (number, track) in audio.enumerate() {
        if !job.selected(number) {
            continue;
        }
        check(job.stop)?;
        let id = track.track_number;
        let blocks: Vec<_> = index
            .blocks
            .iter()
            .filter(|b| b.track_number == id)
            .collect();
        if raw(track, &blocks).is_some() {
            direct.push((number, track));
            continue;
        }
        let (mut sound, starts) =
            crate::legacy_footage::matroska_soundtrack_blocks(job.source, number)?;
        if sound.channels != track.channels as usize || sound.sample_rate != track.sample_rate {
            return Err("Decoded sound does not match its Matroska track".into());
        }
        // Reserve decoded f32 samples (4 B) plus f64 working buffer (8 B);
        // `job.repair` separately reserves `audio_declipping::peak_workspace_bytes`.
        let lease = BudgetLease::reserve(
            "Matroska audio",
            (sound.samples.len() as u64)
                .saturating_mul((std::mem::size_of::<f32>() + std::mem::size_of::<f64>()) as u64),
            false,
        )?;
        let mut pcm = sound
            .samples
            .iter()
            .copied()
            .map(f64::from)
            .collect::<Vec<_>>();
        if job.repair(
            number,
            &mut pcm,
            sound.channels,
            sound.sample_rate,
            sound.source_pcm_bits,
        )? && job.stage.is_some()
        {
            for (dst, v) in sound.samples.iter_mut().zip(pcm) {
                *dst = v as f32;
            }
            let blocks = packets(track, &blocks, starts, sound.samples.len())?;
            changes.insert(
                id,
                Replacement {
                    samples: sound.samples,
                    blocks,
                    _lease: lease,
                },
            );
        }
    }
    let mut relocated = None;
    let mut input = File::open(job.source).msg()?;
    let mut destination = None;
    if let Some(output) = job.stage {
        if changes.is_empty() {
            destination = Some(job.copy_source(output)?);
        } else {
            let mut out = File::create_new(output).msg()?;
            rewrite(job, &index, &mut changes, &mut input, &mut out)?;
            let written = mkv::index_mkv_media(output)?;
            if index.blocks.len() != written.blocks.len()
                || index.tracks.len() != written.tracks.len()
                || index.duration_ms != written.duration_ms
                || index.blocks.iter().zip(&written.blocks).any(|(a, b)| {
                    (a.track_number, a.pts_ms, a.duration_ms, a.keyframe)
                        != (b.track_number, b.pts_ms, b.duration_ms, b.keyframe)
                })
            {
                return Err("Matroska timing or layout changed during declipping".into());
            }
            for (number, track) in written
                .tracks
                .iter()
                .filter(|t| t.track_type == 2)
                .enumerate()
            {
                if let Some(change) = changes.get(&track.track_number) {
                    check(job.stop)?;
                    let (restored, _) =
                        crate::legacy_footage::matroska_soundtrack_blocks(output, number)?;
                    if restored.samples != change.samples {
                        return Err("Matroska audio did not round trip".into());
                    }
                }
            }
            input = File::open(output).msg()?;
            relocated = Some(written);
            destination = Some(out);
        }
    }
    let current = relocated.as_ref().unwrap_or(&index);
    for (number, track) in direct {
        let blocks: Vec<_> = current
            .blocks
            .iter()
            .filter(|b| b.track_number == track.track_number)
            .collect();
        raw(track, &blocks)
            .ok_or("Matroska PCM layout changed")?
            .process(job, number, &mut input, destination.as_mut())?;
    }
    job.reports.sort_by_key(|report| report["track"].as_u64());
    Ok(())
}

const SEGMENT: u32 = 0x18538067;
const TRACKS: u32 = 0x1654AE6B;
const CLUSTER: u32 = 0x1F43B675;
const SEEK: u32 = 0x114D9B74;
const CUES: u32 = 0x1C53BB6B;

struct Remux<'a, 'b> {
    job: &'a Job<'b>,
    src: &'a mut File,
    out: &'a mut File,
    index: &'a MkvStreamIndex,
    changes: &'a mut BTreeMap<u64, Replacement>,
    entry: usize,
    segment: (u64, u64),
    positions: BTreeMap<u64, u64>,
    references: Vec<(u64, u64)>,
}

fn rewrite(
    job: &Job<'_>,
    index: &MkvStreamIndex,
    changes: &mut BTreeMap<u64, Replacement>,
    src: &mut File,
    out: &mut File,
) -> R<()> {
    let size = src.metadata().msg()?.len();
    let mut writer = Remux {
        job,
        src,
        out,
        index,
        changes,
        entry: 0,
        segment: (0, 0),
        positions: BTreeMap::new(),
        references: Vec::new(),
    };
    writer.children(0, 0, size, None)?;
    if writer.entry != index.tracks.len() || writer.changes.values().any(|r| r.blocks.len() != 0) {
        return Err("Incomplete Matroska stream".into());
    }
    for (offset, old) in writer.references {
        let pos = writer
            .positions
            .get(&old)
            .ok_or("Invalid Matroska seek reference")?;
        writer.out.seek(SeekFrom::Start(offset)).msg()?;
        writer.out.write_all(&pos.to_be_bytes()).msg()?;
    }
    Ok(())
}

impl Remux<'_, '_> {
    // The nesting follows only the specific master elements below, so a
    // malformed file cannot induce unbounded recursion. Copy unknown data.
    fn children(&mut self, parent: u32, mut pos: u64, limit: u64, selected: Option<u64>) -> R<()> {
        while pos < limit {
            check(self.job.stop)?;
            let mut head = [0; 12];
            let len = (limit - pos).min(head.len() as u64) as usize;
            self.src.seek(SeekFrom::Start(pos)).msg()?;
            self.src.read_exact(&mut head[..len]).msg()?;
            let (id, n) = mkv::read_vint_id(&head[..len], 0).ok_or("Invalid Matroska element")?;
            let (size, header) =
                mkv::read_vint_size(&head[..len], n).ok_or("Invalid Matroska size")?;
            let data = pos + header as u64;
            let end = match size {
                Some(bytes) if bytes <= limit - data => data + bytes,
                None if id == SEGMENT => limit,
                _ => return Err("Indeterminate Matroska element boundary".into()),
            };
            if parent == SEGMENT {
                self.positions.insert(
                    pos - self.segment.0,
                    self.out.stream_position().msg()? - self.segment.1,
                );
            }
            let mut selected = selected;
            if (parent, id) == (TRACKS, 0xAE) {
                let number = self
                    .index
                    .tracks
                    .get(self.entry)
                    .ok_or("Extra Matroska track")?
                    .track_number;
                self.entry += 1;
                selected = self.changes.contains_key(&number).then_some(number);
            }
            match (parent, id) {
                // Relative positions and previous sizes are optional hints.
                // CRCs are only dropped on elements whose contents changed.
                (_, 0xBF) | (CLUSTER, 0xA7 | 0xAB) | (0xB7, 0xF0) => {}
                (0xAE, 0x63A2 | 0x23314F | 0x56BB) | (0xE1, 0x6264) => {}
                (0xAE, 0x86) => self.out.write_all(b"\x86\x90A_PCM/FLOAT/IEEE").msg()?,
                (0xAE, 0x6D80) => {
                    return Err("Encoded Matroska track headers cannot be replaced".into())
                }
                (0x4DBB, 0x53AC) | (0xB7, 0xF1) | (0xDB, 0x97) => {
                    let len =
                        usize::try_from(end - data).map_err(|_| "Invalid Matroska seek size")?;
                    if !(1..=8).contains(&len) {
                        return Err("Invalid Matroska seek size".into());
                    }
                    let mut value = [0; 8];
                    self.src.seek(SeekFrom::Start(data)).msg()?;
                    self.src.read_exact(&mut value[8 - len..]).msg()?;
                    self.out.write_all(&head[..n]).msg()?;
                    self.out.write_all(&[0x88]).msg()?;
                    self.references
                        .push((self.out.stream_position().msg()?, u64::from_be_bytes(value)));
                    self.out.write_all(&[0; 8]).msg()?;
                }
                (CLUSTER, 0xA3) | (0xA0, 0xA1) if self.block(id, data, end)? => {}
                (0, SEGMENT)
                | (SEGMENT, TRACKS | CLUSTER | CUES | SEEK)
                | (SEEK, 0x4DBB)
                | (CUES, 0xBB)
                | (0xBB, 0xB7)
                | (0xB7, 0xDB)
                | (CLUSTER, 0xA0)
                | (0xAE, 0xE1)
                | (TRACKS, 0xAE)
                    if id != 0xAE || selected.is_some() =>
                {
                    self.out.write_all(&head[..n]).msg()?;
                    self.out.write_all(&[0; 8]).msg()?;
                    let start = self.out.stream_position().msg()?;
                    if id == SEGMENT {
                        self.segment = (data, start);
                    }
                    self.children(id, data, end, selected)?;
                    if id == 0xE1 {
                        self.out.write_all(&[0x62, 0x64, 0x81, 32]).msg()?;
                    }
                    let after = self.out.stream_position().msg()?;
                    self.out.seek(SeekFrom::Start(start - 8)).msg()?;
                    self.size(after - start)?;
                    self.out.seek(SeekFrom::Start(after)).msg()?;
                }
                _ => {
                    self.src.seek(SeekFrom::Start(pos)).msg()?;
                    self.job.copy(self.src, self.out, end - pos)?;
                }
            }
            pos = end;
        }
        Ok(())
    }

    fn size(&mut self, size: u64) -> R<()> {
        // RFC 8794 (EBML): an 8-octet VINT reserves all-ones (2^56 - 1) for
        // unknown size, so the maximum finite element data size is 2^56 - 2.
        if size >= (1u64 << 56) - 1 {
            return Err("Matroska element too large".into());
        }
        self.out.write_all(&(size | 1 << 56).to_be_bytes()).msg()
    }

    fn block(&mut self, id: u32, data: u64, end: u64) -> R<bool> {
        let i = self
            .index
            .blocks
            .binary_search_by_key(&data, |b| b.block_offset)
            .map_err(|_| "Missing Matroska block index")?;
        let block = &self.index.blocks[i];
        let Some(change) = self.changes.get_mut(&block.track_number) else {
            return Ok(false);
        };
        let range = change.blocks.next().ok_or("Extra Matroska audio packet")?;
        let header = block.payload_offset - data;
        // RFC 9559 (Matroska): unlaced Block/SimpleBlock header is TrackNumber
        // VINT (1-8 B) + 2-byte relative timestamp + 1-byte flags = at most 11 B.
        if header == 0 || header > 11 || header > end - data {
            return Err("Invalid Matroska block header".into());
        }
        let mut bytes = [0; 11];
        let hdr = &mut bytes[..header as usize];
        self.src.seek(SeekFrom::Start(data)).msg()?;
        self.src.read_exact(hdr).msg()?;
        hdr[header as usize - 1] &= !6; // One PCM payload replaces all laces.
        self.out.write_all(&[id as u8]).msg()?;
        self.size(header + range.len() as u64 * 4)?;
        self.out.write_all(hdr).msg()?;
        let mut buffer = [0; 16384];
        for samples in self.changes[&block.track_number].samples[range].chunks(buffer.len() / 4) {
            check(self.job.stop)?;
            for (chunk, sample) in buffer.chunks_exact_mut(4).zip(samples) {
                chunk.copy_from_slice(&sample.to_le_bytes());
            }
            self.out.write_all(&buffer[..samples.len() * 4]).msg()?;
        }
        Ok(true)
    }
}
