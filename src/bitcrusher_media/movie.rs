// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::*;
use crate::media_pipeline::mp4::{
    self, soundtrack::Replacement, AudioTrackSpec, Mp4Brand, PcmDepth,
};
use disc_library::audio_codecs::alac::AlacStreamEncoder;

pub(super) fn render(
    session: &Session,
    output: Option<&Path>,
    format: Option<AudioFormat>,
    report: &mut Report,
) -> R<()> {
    let request = session.request;
    let yolo = session.policy.mode.is_yolo();
    let moov = mp4::top_level_box_budgeted(request.source, b"moov", yolo)?;
    let parsed = mp4::tracks_from_header_budgeted(moov.as_slice(), yolo)?;
    let tracks = parsed.tracks();
    let has_video = tracks.iter().any(|t| t.is_video());
    if has_video && format.is_some_and(|f| !f.supports_video()) {
        return Err("Choose a movie output to retain the video".into());
    }
    if !matches!(
        format,
        None | Some(AudioFormat::Mp4 | AudioFormat::Mov | AudioFormat::M4a | AudioFormat::Alac)
    ) {
        if has_video {
            return Err("Use MP4 or MOV to retain the movie tracks and timing".into());
        }
        return session.media(output, format, report);
    }
    if output.is_some() && request.bitrate_kbps != 0 {
        return Err("Movie soundtrack replacement is lossless. Omit bitrate_kbps.".into());
    }
    report.audio_tracks = tracks.iter().filter(|t| t.is_audio()).count();
    session.check_tracks(report.audio_tracks)?;
    let mut file = File::open(request.source).map_err(|e| e.to_string())?;
    let mut replacements: Vec<Option<Replacement>> = (0..tracks.len()).map(|_| None).collect();
    let mut leases = Vec::new();
    for (index, (slot, track)) in tracks
        .iter()
        .enumerate()
        .filter(|(_, t)| t.is_audio())
        .enumerate()
    {
        if !session.selected(index) {
            continue;
        }
        session.check()?;
        if track.timescale == 0 || track.duration_ticks == 0 {
            return Err("Invalid movie audio clock".into());
        }
        let frame_count = |rate: u32| {
            let ticks = u128::from(track.duration_ticks) * u128::from(rate);
            usize::try_from((ticks + u128::from(track.timescale / 2)) / u128::from(track.timescale))
                .map_err(|_| "Movie audio length overflow")
        };
        let frames = frame_count(if track.sample_rate == 0 {
            track.timescale
        } else {
            track.sample_rate
        })?;
        let samples = (frames as u64).saturating_mul(u64::from(track.channels.max(1)));
        let input_bytes = track.sizes.iter().map(|&s| u64::from(s)).sum::<u64>();
        leases.push(session.reserve(samples.saturating_mul(24).saturating_add(input_bytes))?);
        let mut sound = if track.pcm.is_some() {
            let exact = track.read_pcm_samples_f64(&mut file)?;
            let mut pcm = Soundtrack::new(
                track.sample_rate,
                usize::from(track.channels),
                exact.iter().map(|&v| v as f32).collect(),
            );
            pcm.language = track.language;
            pcm.name = track.name.clone();
            pcm.source_f64_samples = Some(exact);
            pcm
        } else {
            audio_io::decode_movie_audio(request.source, &mut file, vec![track])?
                .pop()
                .ok_or("No decodable movie audio")?
        };
        let count = frame_count(sound.sample_rate)?;
        if sound.frames() < count {
            return Err("Movie audio is shorter than its time table".into());
        }
        // The last compressed access unit can contain codec padding:
        // ISO/IEC 14496-3 AAC-LC = 1024, ATSC A/52 AC-3 = 1536,
        // ISO/IEC 11172-3 MPEG Layer II/III = 1152 samples per frame.
        let unit = match track.codec.as_str() {
            "mp4a" => 1024,
            "ac-3" => 1536,
            ".mp2" | ".mp3" => 1152,
            _ => 1,
        };
        if sound.frames() - count >= unit {
            return Err("Movie audio length disagrees with its timing table".into());
        }
        sound.samples.truncate(count * sound.channels);
        if let Some(plane) = &mut sound.source_f64_samples {
            plane.truncate(count * sound.channels);
        }
        session.track(index, &mut sound, report)?;
        if output.is_some() && !session.bypass(format) {
            let block = report.tracks.last().unwrap().buffer_frames;
            replacements[slot] = Some(encode(
                session,
                sound,
                block,
                format == Some(AudioFormat::Mov),
            )?);
        }
    }
    if let Some(path) = output {
        if session.bypass(format) {
            session.copy_source(path)?;
        } else {
            let brand = match format {
                Some(AudioFormat::Mov) => Mp4Brand::QuickTime,
                Some(AudioFormat::M4a | AudioFormat::Alac) => Mp4Brand::M4a,
                _ => Mp4Brand::Isom,
            };
            mp4::soundtrack::write(
                request.source,
                path,
                brand,
                moov.as_slice(),
                tracks,
                &replacements,
                || session.cancelled(),
            )?;
        }
        let verified = mp4::read_tracks_budgeted(path, yolo)?;
        if verified.tracks().len() != tracks.len() {
            return Err("Movie lost tracks".into());
        }
        for (old, new) in tracks.iter().zip(verified.tracks()) {
            if old.handler != new.handler
                || old.timescale != new.timescale
                || old.duration_ticks != new.duration_ticks
                || old.media_start != new.media_start
                || old.edit_delay_ticks != new.edit_delay_ticks
                || old.language != new.language
                || old.enabled != new.enabled
                || old.name != new.name
                || old.width != new.width
                || old.height != new.height
                || (old.is_audio()
                    && (old.sample_rate != new.sample_rate || old.channels != new.channels))
                || (old.is_video()
                    && (old.sizes != new.sizes
                        || old.composition_offsets != new.composition_offsets
                        || old.sample_durations != new.sample_durations
                        || old.avcc_record != new.avcc_record))
            {
                return Err("Movie playback metadata changed".into());
            }
        }
        report.video_preserved = has_video;
    }
    Ok(())
}

fn encode(session: &Session, track: Soundtrack, block: usize, mov: bool) -> R<Replacement> {
    let rate = track.sample_rate;
    let channels = u16::try_from(track.channels).map_err(|_| "Invalid movie channel count")?;
    let mut packets = Vec::new();
    let spec = if mov {
        // ISO/IEC 14496-12 stsz stores per-sample byte counts as u32 (max u32::MAX bytes;
        // 8 bytes/sample for IEEE 754 binary64 PCM).
        let count = block.min(u32::MAX as usize / (track.channels * 8)) * track.channels;
        let depth = if let Some(exact) = track.source_f64_samples {
            for part in exact.chunks(count) {
                session.check()?;
                packets.push((
                    part.iter().flat_map(|x| x.to_be_bytes()).collect(),
                    (part.len() / track.channels) as u32,
                ));
            }
            PcmDepth::Float64
        } else {
            for part in track.samples.chunks(count) {
                session.check()?;
                packets.push((
                    part.iter().flat_map(|x| x.to_be_bytes()).collect(),
                    (part.len() / track.channels) as u32,
                ));
            }
            PcmDepth::Float32
        };
        AudioTrackSpec::pcm(track.name, track.language, rate, channels, depth)
    } else {
        let mut encoder = AlacStreamEncoder::new(rate, track.channels)?;
        for part in track.samples.chunks(block * track.channels) {
            session.check()?;
            packets.extend(encoder.push_f32(part)?);
        }
        packets.extend(encoder.finish()?);
        AudioTrackSpec::alac(
            track.name,
            track.language,
            rate,
            channels,
            encoder.magic_cookie(),
        )
    };
    Ok(Replacement {
        spec,
        packets,
        bitrate_bps: 0,
    })
}
