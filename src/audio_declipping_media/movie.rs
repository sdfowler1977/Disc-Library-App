//! Movie audio stays in physical track order. Compressed picture packets
//! never enter a picture decoder or encoder.

use super::*;
use crate::media_pipeline::{mkv, mp4};
use disc_library::audio_codecs::PcmTrack;

fn packet_format(track: &mp4::Mp4Track) -> Option<pcm::Track> {
    let (bits, float, big) = match track.pcm {
        Some(format) => (
            format.depth.bits(),
            matches!(
                format.depth,
                mp4::PcmDepth::Float32 | mp4::PcmDepth::Float64
            ),
            format.order == mp4::PcmOrder::Big,
        ),
        None if track.codec == "in32" => (32, false, !track.pcm_little_endian),
        None => return None,
    };
    Some(pcm::Track {
        rate: track.sample_rate,
        channels: track.channels as usize,
        bits,
        valid: bits,
        float,
        big,
        spans: track
            .offsets
            .iter()
            .copied()
            .zip(track.sizes.iter().map(|&n| u64::from(n)))
            .collect(),
    })
}

pub(super) fn iso(job: &mut Job<'_>) -> R<()> {
    let original =
        mp4::read_tracks_budgeted(job.source, memory_budget::effective_config().mode.is_yolo())?;
    let tracks = original.tracks();
    let video = tracks.iter().any(mp4::Mp4Track::is_video);
    let audio = tracks
        .iter()
        .enumerate()
        .filter(|(_, t)| t.is_audio())
        .collect::<Vec<_>>();
    job.select(audio.len(), video)?;
    if !video && matches!(job.stage.map(extension).transpose()?.as_deref(),
        Some("wav" | "wave" | "flac" | "aif" | "aiff" | "aifc" | "mka")) {
        return job.audio();
    }
    let brand = mp4::top_level_box(job.source, b"ftyp").unwrap_or_default();
    if brand.starts_with(b"qt  ") {
        job.require_container(&["mov"])?;
    } else if video {
        job.require_container(&["mp4", "m4v", "mov"])?;
    } else {
        job.require_container(&["m4a", "m4b", "alac", "mp4", "mov"])?;
    }
    let mut src = File::open(job.source).msg()?;
    let mut replacements = Vec::new();
    let mut leases = Vec::new();
    for (index, &(id, tr)) in audio.iter().enumerate() {
        if !job.selected(index) || tr.pcm.is_some() || tr.codec == "in32" {
            continue;
        }
        check(job.stop)?;
        if tr.timescale == 0 || tr.channels == 0 || tr.sample_rate == 0 {
            return Err("Incomplete movie audio format".into());
        }
        let frames = (u128::from(tr.duration_ticks) * u128::from(tr.sample_rate)
            + u128::from(tr.timescale / 2))
            / u128::from(tr.timescale);
        let samples = usize::try_from(frames * u128::from(tr.channels))
            .map_err(|_| "Movie audio too long")?;
        leases.push(BudgetLease::reserve(
            "Movie audio",
            (samples as u64).saturating_mul(24),
            false,
        )?);
        let mut decoded = audio_io::decode_movie_audio(job.source, &mut src, vec![tr])?
            .pop()
            .ok_or("Missing movie audio")?;
        let packet_frames = decoded.frames().div_ceil(tr.sizes.len().max(1));
        if decoded.sample_rate != tr.sample_rate
            || decoded.channels != tr.channels as usize
            || decoded.samples.len() < samples
            || decoded.frames().saturating_sub(frames as usize) >= packet_frames
        {
            return Err("Decoded audio does not cover the declared movie timeline".into());
        }
        // Codec padding beyond the final stts entry is not presentation time.
        decoded.samples.truncate(samples);
        let mut pcm: Vec<_> = decoded.samples.iter().map(|&v| f64::from(v)).collect();
        let changed = job.repair(index, &mut pcm, decoded.channels, decoded.sample_rate, None)?;
        if changed && job.stage.is_some() {
            for (v, x) in decoded.samples.iter_mut().zip(pcm) {
                *v = x as f32;
            }
            replacements.push((
                id,
                PcmTrack {
                    sample_rate: decoded.sample_rate,
                    channels: decoded.channels,
                    samples: decoded.samples,
                    language: tr.language,
                    name: tr.name.clone(),
                },
            ));
        }
    }
    let mut remuxed = None;
    let mut destination = None;
    if let Some(path) = job.stage {
        if replacements.is_empty() {
            destination = Some(job.copy_source(path)?);
        } else {
            mp4::soundtrack::replace(job.source, path, tracks, &replacements, || check(job.stop))?;
            let written = mp4::read_tracks(path)?;
            if written.len() != tracks.len()
                || written.iter().zip(tracks).any(|(a, b)| {
                    a.handler != b.handler
                        || a.duration_ticks != b.duration_ticks
                        || a.timescale != b.timescale
                        || a.start_delay_ticks != b.start_delay_ticks
                        || a.media_start != b.media_start
                        || a.language != b.language
                        || a.enabled != b.enabled
                        || a.channels != b.channels
                        || a.sample_rate != b.sample_rate
                        || (b.is_video()
                            && (a.width != b.width
                                || a.height != b.height
                                || a.sample_durations != b.sample_durations
                                || a.composition_offsets != b.composition_offsets
                                || a.sizes != b.sizes
                                || a.avcc_record != b.avcc_record))
                })
            {
                return Err("Movie timing or track layout changed during declipping".into());
            }
            src = File::open(path).msg()?;
            for (id, sound) in &replacements {
                check(job.stop)?;
                let decoded = audio_io::decode_movie_audio(path, &mut src, vec![&written[*id]])?;
                if decoded[0].samples.len() != sound.samples.len()
                    || decoded[0]
                        .samples
                        .iter()
                        .zip(&sound.samples)
                        .any(|(a, b)| !a.is_finite() || (a - b).abs() > 2.0 / 8388608.)
                {
                    return Err("Lossless movie audio did not round trip".into());
                }
            }
            remuxed = Some(written);
            destination = Some(File::options().write(true).open(path).msg()?);
        }
    }
    // With mixed audio codecs the PCM samples are still at their original
    // precision, but their byte offsets now refer to the repacked file.
    for (index, &(id, tr)) in audio.iter().enumerate() {
        if job.selected(index) {
            let current = remuxed.as_ref().map_or(tr, |all| &all[id]);
            if let Some(format) = packet_format(current) {
                format.process(job, index, &mut src, destination.as_mut())?;
            }
        }
    }
    job.reports.sort_by_key(|report| report["track"].as_u64());
    Ok(())
}

pub(super) fn matroska(job: &mut Job<'_>) -> R<()> {
    let index = mkv::index_mkv_media(job.source)?;
    let video = index.tracks.iter().any(|t| t.track_type == 1);
    if !video && matches!(job.stage.map(extension).transpose()?.as_deref(),
        Some("wav" | "wave" | "flac" | "aif" | "aiff" | "aifc" | "alac" | "mov")) {
        return job.audio();
    }
    job.require_container(if video { &["mkv"] } else { &["mka", "mkv"] })?;
    let mut raw = Vec::new();
    for track in index.tracks.iter().filter(|t| t.track_type == 2) {
        let mut spans = Vec::new();
        for block in index
            .blocks
            .iter()
            .filter(|b| b.track_number == track.track_number)
        {
            if block.laced
                || !matches!(
                    track.codec_id.as_str(),
                    "A_PCM/INT/LIT" | "A_PCM/INT/BIG" | "A_PCM/FLOAT/IEEE"
                )
            {
                return compressed_matroska(job, &index);
            }
            spans.push((block.payload_offset, block.payload_len as u64));
        }
        raw.push(pcm::Track {
            rate: track.sample_rate,
            channels: track.channels as usize,
            bits: track.bit_depth,
            valid: track.bit_depth,
            float: track.codec_id == "A_PCM/FLOAT/IEEE",
            big: track.codec_id == "A_PCM/INT/BIG",
            spans,
        });
    }
    pcm::process(job, &raw, video)
}

fn compressed_matroska(job: &mut Job<'_>, index: &mkv::MkvStreamIndex) -> R<()> {
    let meta = mkv::read_mkv_metadata(job.source)?;
    let tracks = crate::legacy_footage::read_matroska_audio_tracks_in_order(job.source)?;
    job.select(tracks.len(), meta.tracks.iter().any(|t| t.track_type == 1))?;
    let mut specs = Vec::new();
    let mut replacements = Vec::new();
    let mut leases = Vec::new();
    let mut number = 0;
    for tr in &meta.tracks {
        check(job.stop)?;
        let mut codec_id = tr.codec_id.clone();
        let mut codec_private = tr.codec_private.clone();
        let mut default_track = true;
        let kind = match tr.track_type {
            1 => mkv::MkvTrackKind::Video {
                width: tr.width,
                height: tr.height,
                default_duration_ns: tr.default_duration_ns,
                colour: Default::default(),
                bits_per_channel: tr.bit_depth.try_into().unwrap_or_default(),
            },
            17 => mkv::MkvTrackKind::Subtitle,
            2 => {
                let (sound, default) = tracks.get(number).ok_or("Missing Matroska audio track")?;
                default_track = *default;
                if job.selected(number) {
                    leases.push(BudgetLease::reserve(
                        "Matroska audio",
                        sound.samples.len() as u64 * 16,
                        false,
                    )?);
                    let mut pcm: Vec<_> = sound.samples.iter().copied().map(f64::from).collect();
                    if job.repair(number, &mut pcm, sound.channels, sound.sample_rate, None)? {
                        codec_id = "A_PCM/FLOAT/IEEE".into();
                        codec_private.clear();
                        let start = index
                            .blocks
                            .iter()
                            .find(|b| b.track_number == tr.track_number)
                            .ok_or("Missing Matroska audio packets")?
                            .pts_ms;
                        replacements.push((
                            tr.track_number,
                            start,
                            pcm,
                            sound.channels,
                            sound.sample_rate,
                            0usize,
                        ));
                    }
                }
                number += 1;
                mkv::MkvTrackKind::Audio {
                    sample_rate: sound.sample_rate,
                    channels: sound
                        .channels
                        .try_into()
                        .map_err(|_| "Invalid channel count")?,
                }
            }
            _ => return Err("Cannot preserve an unsupported Matroska track".into()),
        };
        specs.push(mkv::MkvTrackSpec {
            track_number: tr.track_number,
            codec_id,
            codec_private,
            language: tr.language,
            name: tr.name.clone(),
            default_track,
            kind,
        });
    }
    if number != tracks.len() {
        return Err("Ambiguous Matroska track order".into());
    }
    let Some(output) = job.stage else {
        return Ok(());
    };
    if replacements.is_empty() {
        job.copy_source(output)?;
        return Ok(());
    }
    let mut writer = mkv::MkvWriter::create_with_tags_and_attachments(
        output,
        meta.title.as_deref().unwrap_or_default(),
        &specs,
        &meta.tags,
        &meta.attachments,
    )?;
    mkv::stream_mkv_blocks(job.source, |_, block| {
        check(job.stop)?;
        if let Some((_, start, samples, channels, rate, pos)) =
            replacements.iter_mut().find(|r| r.0 == block.track_number)
        {
            // Replace the time covered by this block up to the following
            // packet. Write on the original stream's sample clock.
            let timestamp = *start + (*pos / *channels) as u64 * 1000 / u64::from(*rate);
            let mut end = *pos;
            if timestamp <= block.pts_ms {
                let frames = (block.pts_ms - start.to_owned() + block.duration_ms.unwrap_or(1))
                    .saturating_mul(u64::from(*rate))
                    .div_ceil(1000);
                end = samples
                    .len()
                    .min((frames as usize).saturating_mul(*channels));
            }
            if end > *pos {
                let bytes: Vec<_> = samples[*pos..end]
                    .iter()
                    .flat_map(|v| (*v as f32).to_le_bytes())
                    .collect();
                writer.write_block(block.track_number, timestamp, true, &bytes)?;
                *pos = end;
            }
        } else {
            if block.frames.len() != 1 {
                return Err("Cannot preserve a laced companion track".into());
            }
            writer.write_block_with_duration(
                block.track_number,
                block.pts_ms,
                block.duration_ms,
                block.keyframe,
                block.frames[0],
            )?;
        }
        Ok(true)
    })?;
    for (id, start, samples, channels, rate, pos) in replacements {
        if pos < samples.len() {
            let timestamp = start + (pos / channels) as u64 * 1000 / u64::from(rate);
            let bytes: Vec<_> = samples[pos..]
                .iter()
                .flat_map(|v| (*v as f32).to_le_bytes())
                .collect();
            writer.write_block(id, timestamp, true, &bytes)?;
        }
    }
    writer.finish_with_chapters(
        (meta.duration_ms > 0).then_some(meta.duration_ms),
        &meta.chapters,
    )?;
    let sounds: Vec<_> = tracks.into_iter().map(|(sound, _)| sound).collect();
    job.verify_audio(output, &sounds)
}
