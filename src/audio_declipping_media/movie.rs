//! Movie audio stays in physical track order. Compressed picture packets
//! never enter a picture decoder or encoder.

use super::*;
use crate::media_pipeline::mp4;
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
    if !video
        && matches!(
            job.stage.map(extension).transpose()?.as_deref(),
            Some("wav" | "wave" | "flac" | "aif" | "aiff" | "aifc" | "mka")
        )
    {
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
        // Reserve decoded f32 samples (4 B), f64 working buffer (8 B), and
        // lossless ALAC replacement/encode buffer (12 B) = 24 bytes/sample;
        // `job.repair` separately reserves `audio_declipping::peak_workspace_bytes`.
        leases.push(BudgetLease::reserve(
            "Movie audio",
            (samples as u64).saturating_mul(
                (std::mem::size_of::<f32>() + std::mem::size_of::<f64>() + 12) as u64,
            ),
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
        // Trim codec encoder padding beyond the ISO/IEC 14496-12 stts
        // presentation timeline (`duration_ticks * sample_rate / timescale`).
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
                        // 2 LSBs of 24-bit signed integer ALAC PCM (1 LSB = 2^-23 = 1/8388608).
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
