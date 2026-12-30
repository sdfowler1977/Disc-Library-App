//! A soundtrack edit keeps all other sample offsets and the original movie
//! clocks. Only the selected sound table changes. PCM needs no table change.
use super::*;
use crate::media_pipeline::{
    aac::{AacEncoder, AacPcmStream},
    mp4::{self, AudioTrackSpec},
};
use disc_library::audio_codecs::alac::AlacStreamEncoder;
use std::io::{Seek, SeekFrom};

pub(super) struct Movie {
    tracks: mp4::BudgetedMp4Tracks,
    selected: usize,
    index: usize,
    sound: crate::audio_mastering::Soundtrack,
}

pub(super) fn load(
    source: &Path,
    file: &mut File,
    index: usize,
    output: Option<&Path>,
    cancel: &AtomicBool,
) -> R<Option<Input>> {
    let yolo = memory_budget::effective_config().mode.is_yolo();
    let tracks = mp4::read_tracks_budgeted(source, yolo)?;
    let all = tracks.tracks();
    let video = all.iter().any(|t| t.is_video());
    let count = all.iter().filter(|t| t.is_audio()).count();
    let (selected, t) = all
        .iter()
        .enumerate()
        .filter(|(_, t)| t.is_audio())
        .nth(index)
        .ok_or_else(|| format!("Movie audio track {index} does not exist"))?;
    let format = AudioFormat::from_path(source);
    if let Some(out) = output {
        if format.is_none() || AudioFormat::from_path(out) != format {
            if !video && count == 1 {
                return Ok(None);
            }
            return Err(
                "Use the same movie container to preserve pictures, tracks and timing".into(),
            );
        }
    }
    let len = file.metadata().map_err(io)?.len();
    let atoms = mp4::scan_top_level_atoms(file, len)?;
    if atoms.iter().any(|a| &a.tag == b"moof") {
        return Err("A fragmented soundtrack needs a continuous sample table".into());
    }
    let mut ranges: Vec<(u64, usize)> = Vec::new();
    for (&pos, &size) in t.offsets.iter().zip(&t.sizes) {
        let end = pos
            .checked_add(u64::from(size))
            .ok_or("Movie sample offset overflow")?;
        if !atoms
            .iter()
            .any(|a| &a.tag == b"mdat" && pos >= a.pos + a.header_len && end <= a.pos + a.size)
        {
            return Err("Audio packet outside movie data".into());
        }
        if let Some((start, bytes)) = ranges.last_mut() {
            if pos == *start + *bytes as u64 {
                *bytes = bytes
                    .checked_add(size as usize)
                    .ok_or("Audio packet too large")?;
                continue;
            }
        }
        ranges.push((pos, size as usize));
    }
    // Do not patch shared bytes (including malicious overlapping offset tables).
    ranges.sort_unstable();
    if ranges.windows(2).any(|w| w[0].0 + w[0].1 as u64 > w[1].0) {
        return Err("Overlapping audio samples".into());
    }
    for other in all
        .iter()
        .enumerate()
        .filter_map(|(i, t)| (i != selected).then_some(t))
    {
        for (&pos, &size) in other.offsets.iter().zip(&other.sizes) {
            let at = ranges.partition_point(|&(start, n)| start + n as u64 <= pos);
            if ranges
                .get(at)
                .is_some_and(|&(start, _)| start < pos.saturating_add(size as u64))
            {
                return Err("The selected audio shares bytes with another movie track".into());
            }
        }
    }
    if let Some(pcm) = t.pcm {
        if !t.offsets.is_sorted() {
            return Err("Out-of-order PCM packets".into());
        }
        let layout = pcm::Layout {
            format: format.map_or("mov", |f| f.extension()),
            channels: t.channels as usize,
            bits: pcm.depth.bits(),
            padding: 0,
            floating: matches!(pcm.depth, mp4::PcmDepth::Float32 | mp4::PcmDepth::Float64),
            big_endian: pcm.order == mp4::PcmOrder::Big,
            spans: ranges,
        };
        return layout
            .load(file, t.sample_rate, count, video, cancel)
            .map(Some);
    }
    let rate = t.sample_rate;
    if t.timescale == 0 || t.duration_ticks == 0 || rate == 0 {
        return Err("Invalid movie audio clock".into());
    }
    let frames = usize::try_from(
        (u128::from(t.duration_ticks) * u128::from(rate) + u128::from(t.timescale / 2))
            / u128::from(t.timescale),
    )
    .map_err(|_| "Audio duration too large")?;
    let bytes = t.sizes.iter().map(|&n| n as u64).sum::<u64>();
    let lease = reserve(
        frames,
        bytes.saturating_add((frames as u64).saturating_mul(t.channels as u64 * 8)),
    )?;
    checkpoint(cancel)?;
    let mut sound = audio_io::decode_movie_audio(source, file, vec![t])?.remove(0);
    if sound.sample_rate != rate
        || sound.frames() < frames
        || sound.frames() - frames >= t.sample_delta.max(1) as usize
    {
        return Err("Decoded movie audio does not match its sample clock".into());
    }
    sound.samples.truncate(frames * sound.channels);
    Ok(Some(Input {
        rate,
        channels: sound.channels,
        tracks: count,
        video,
        frames: pairs(&sound)?,
        kind: Source::Movie(Movie {
            tracks,
            selected,
            index,
            sound,
        }),
        _lease: lease,
    }))
}

/// Walk only the chosen trak/mdia/minf/stbl path. The rest of moov, including
/// edit lists, subtitles, rotation, colour data and chapter tables, stays intact.
fn replace_table(mut moov: Vec<u8>, index: usize, table: &[u8]) -> R<Vec<u8>> {
    let (mut start, mut end) = (0, moov.len());
    let mut parents = Vec::new();
    for tag in [b"trak", b"mdia", b"minf", b"stbl"] {
        let body = &moov[start..end];
        let mut matches = mp4::boxes(body).into_iter().filter(|(id, (a, b))| {
            id == tag
                && (tag != b"trak"
                    || mp4::find_box(&body[*a..*b], b"mdia")
                        .and_then(|m| mp4::find_box(m, b"hdlr"))
                        .and_then(|h| h.get(8..12))
                        == Some(b"soun"))
        });
        let (_, (a, b)) = matches
            .nth(if tag == b"trak" { index } else { 0 })
            .ok_or("Missing audio sample table")?;
        let header = start + a - 8;
        if &moov[header + 4..header + 8] != tag {
            return Err("Unsupported extended sound table header".into());
        }
        if tag == b"stbl" {
            moov.splice(header..start + b, table.iter().copied());
            break;
        }
        parents.push((header, moov.len() - (b - a + 8)));
        end = start + b;
        start += a;
    }
    for (pos, outside) in parents {
        let size =
            u32::try_from(moov.len() - outside).map_err(|_| "Movie track header too large")?;
        moov[pos..pos + 4].copy_from_slice(&size.to_be_bytes());
    }
    Ok(moov)
}

impl Movie {
    pub fn write(
        &mut self,
        source: &Path,
        stage: &Path,
        pair: &[Frame],
        unchanged: bool,
        bitrate: u32,
        cancel: &AtomicBool,
    ) -> R<()> {
        let mut file = copy_media(source, stage, cancel)?;
        if unchanged && bitrate == 0 {
            return Ok(());
        }
        let t = &self.tracks.tracks()[self.selected];
        let len = file.metadata().map_err(io)?.len();
        let atoms = mp4::scan_top_level_atoms(&mut file, len)?;
        let old = atoms
            .iter()
            .find(|a| &a.tag == b"moov")
            .ok_or("Missing movie header")?;
        let moov = mp4::top_level_box(source, b"moov")?;
        let sound = &mut self.sound;
        for (frame, &[l, r]) in sound.samples.chunks_exact_mut(sound.channels).zip(pair) {
            frame[0] = l as f32;
            frame[1] = r as f32;
        }
        // Retire the old sample payload without disturbing any offsets.
        let zeros = [0; 65536];
        for (i, (&pos, &size)) in t.offsets.iter().zip(&t.sizes).enumerate() {
            if i % 256 == 0 {
                checkpoint(cancel)?;
            }
            file.seek(SeekFrom::Start(pos)).map_err(io)?;
            let mut left = size as usize;
            while left > 0 {
                let n = left.min(zeros.len());
                file.write_all(&zeros[..n]).map_err(io)?;
                left -= n;
            }
        }
        if old.pos + old.size == len {
            file.set_len(old.pos).map_err(io)?;
        } else {
            file.seek(SeekFrom::Start(old.pos + 4)).map_err(io)?;
            file.write_all(b"free").map_err(io)?;
            file.seek(SeekFrom::Start(old.pos + old.header_len))
                .map_err(io)?;
            let mut left = moov.len();
            while left > 0 {
                let n = left.min(zeros.len());
                file.write_all(&zeros[..n]).map_err(io)?;
                left -= n;
            }
            if let Some(last) = atoms.last() {
                file.seek(SeekFrom::Start(last.pos)).map_err(io)?;
                let mut size = [0; 4];
                file.read_exact(&mut size).map_err(io)?;
                if size == [0; 4] {
                    file.seek(SeekFrom::Start(last.pos)).map_err(io)?;
                    file.write_all(
                        &u32::try_from(last.size)
                            .map_err(|_| "Open-ended movie box too large")?
                            .to_be_bytes(),
                    )
                    .map_err(io)?;
                }
            }
        }
        let data = file.seek(SeekFrom::End(0)).map_err(io)?;
        file.write_all(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0")
            .map_err(io)?;
        let (mut sizes, mut durations) = (Vec::new(), Vec::new());
        let mut total = 0usize;
        let mut ticks = 0u64;
        let rate = sound.sample_rate;
        let channels = sound.channels;
        let mut emit = |packet: Vec<u8>, n: usize| -> R<()> {
            checkpoint(cancel)?;
            total += n.min(pair.len() - total);
            let boundary = ((total as u128 * u128::from(t.timescale) + u128::from(rate / 2))
                / u128::from(rate)) as u64;
            let delta = u32::try_from(boundary - ticks).map_err(|_| "Audio packet too long")?;
            if delta == 0 {
                return Err("The audio clock cannot represent the packet length".into());
            }
            ticks = boundary;
            durations.push(delta);
            sizes.push(u32::try_from(packet.len()).map_err(|_| "Audio packet too large")?);
            file.write_all(&packet).map_err(io)
        };
        let spec = if bitrate == 0 {
            let mut enc = AlacStreamEncoder::new(rate, channels)?;
            for block in sound.samples.chunks(channels * 4096) {
                for (p, n) in enc.push_f32(block)? {
                    emit(p, n as usize)?;
                }
            }
            if let Some((p, n)) = enc.finish()? {
                emit(p, n as usize)?;
            }
            AudioTrackSpec::alac(
                &t.name,
                t.language,
                rate,
                channels as u16,
                enc.magic_cookie(),
            )
        } else {
            AudioFormat::Mp4.validate_bitrate_kbps(bitrate, Some(channels), true)?;
            if AacEncoder::nearest_sample_rate(rate) != rate || !matches!(channels, 1..=6 | 8) {
                return Err("Use lossless audio for this channel count or sample rate".into());
            }
            let mut enc = AacPcmStream::new(AacEncoder::new(rate, channels as u16, bitrate));
            // The overlap transform delays the signal by one access unit.
            // Keep the existing edit list and packet clock by discarding
            // that priming unit and draining the final overlap, including
            // for short and exactly block-aligned tracks.
            let mut priming = true;
            let mut encode =
                |packets: Vec<crate::media_pipeline::aac::EncodedAudioFrame>| -> R<()> {
                    for packet in packets {
                        if priming {
                            priming = false;
                        } else {
                            emit(packet.data, 1024)?;
                        }
                    }
                    Ok(())
                };
            for block in sound.samples.chunks(channels * 4096) {
                encode(enc.push_f32(block))?;
            }
            encode(enc.finish())?;
            encode(enc.push(&vec![0; 1024 * channels]))?;
            AudioTrackSpec::aac(
                &t.name,
                t.language,
                rate,
                channels as u16,
                enc.audio_specific_config(),
            )
        };
        if total != pair.len() || ticks != t.duration_ticks {
            return Err("Soundtrack duration changed".into());
        }
        let yolo = memory_budget::effective_config().mode.is_yolo();
        let table =
            mp4::audio_sample_table(&spec, bitrate * 1000, data + 16, &durations, &sizes, yolo)?;
        let body = replace_table(moov, self.index, &table)?;
        let end = file.stream_position().map_err(io)?;
        file.seek(SeekFrom::Start(data + 8)).map_err(io)?;
        file.write_all(&(end - data).to_be_bytes()).map_err(io)?;
        file.seek(SeekFrom::Start(end)).map_err(io)?;
        file.write_all(
            &u32::try_from(body.len() + 8)
                .map_err(|_| "Movie header too large")?
                .to_be_bytes(),
        )
        .map_err(io)?;
        file.write_all(b"moov").map_err(io)?;
        file.write_all(&body).map_err(io)?;
        drop(file);
        let read = mp4::read_tracks_budgeted(stage, yolo)?;
        let restored = read
            .tracks()
            .get(self.selected)
            .ok_or("Missing output soundtrack")?;
        if read.tracks().len() != self.tracks.tracks().len()
            || restored.duration_ticks != t.duration_ticks
            || restored.sizes != sizes
            || restored.offsets.first() != Some(&(data + 16))
        {
            return Err("Invalid replacement soundtrack table".into());
        }
        Ok(())
    }
}
