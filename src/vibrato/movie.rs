use super::{Render, R};
use crate::audio_io;
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::aac::AacEncoder;
use crate::media_pipeline::mp4::{
    self,
    sample_edits::soundtrack::{self, Replacement},
    AudioTrackSpec, Mp4Brand, Mp4Track,
};
use disc_library::audio_codecs::{alac, AudioFormat, PcmTrack};
use serde_json::Value;
use std::fs::File;
use std::path::Path;

pub(super) fn encode(
    track: Soundtrack,
    original: Option<&Mp4Track>,
    bitrate: u32,
) -> R<Replacement> {
    let rate = track.sample_rate;
    let channels = u16::try_from(track.channels).map_err(|_| "Movie channel count overflow")?;
    let clean = audio_io::clean_track_name(&track.name);
    let name = original.map_or(clean.as_str(), |t| t.name.as_str());
    let lang = original.map_or(track.language, |t| t.language);
    if bitrate != 0 {
        if AacEncoder::nearest_sample_rate(rate) != rate || !matches!(channels, 1..=6 | 8) {
            return Err(
                "The requested bitrate requires an AAC sample rate and channel layout".into(),
            );
        }
        let encoder = AacEncoder::new(rate, channels, bitrate);
        let spec = AudioTrackSpec::aac(name, lang, rate, channels, encoder.audio_specific_config());
        // The encoder emits a window of priming and a padded final access unit.
        // The replacement starts on the original clock and ends at its last tick.
        let packets = encoder
            .encode_pcm_f32(&track.samples, 0)
            .into_iter()
            .skip(1)
            .zip((0..track.frames()).step_by(1024))
            .map(|(frame, start)| (frame.data, (track.frames() - start).min(1024) as u32))
            .collect();
        return Ok(Replacement { spec, packets });
    }
    if let (Some(pcm), Some(samples)) = (original.and_then(|t| t.pcm), track.source_f64_samples) {
        let spec = AudioTrackSpec::pcm(name, lang, rate, channels, pcm.depth);
        return Replacement::pcm(spec, &samples);
    }
    let (cookie, packets) =
        alac::encode_alac_packets(&PcmTrack::new(rate, track.channels, track.samples))?;
    let spec = AudioTrackSpec::alac(name, lang, rate, channels, cookie);
    Ok(Replacement { spec, packets })
}

pub(super) fn render(
    render: &Render,
    source: &Path,
    output: &Path,
    format: AudioFormat,
    bitrate: u32,
    footprint: u64,
) -> R<(Vec<Value>, bool)> {
    let tracks = mp4::read_tracks(source)?;
    let audio = tracks.iter().filter(|t| t.is_audio()).count();
    if audio == 0 || render.track > audio {
        return Err(format!(
            "Source has {audio} audio tracks, cannot process selection {}",
            render.track
        ));
    }
    let video = tracks.iter().any(|t| t.is_video());
    let brand = if format == AudioFormat::Mov {
        Mp4Brand::QuickTime
    } else {
        Mp4Brand::Isom
    };
    let mut reports = Vec::new();
    let mut reader = File::open(source).map_err(|e| e.to_string())?;
    let file = File::create_new(output).map_err(|e| e.to_string())?;
    soundtrack::write(
        source,
        file,
        brand,
        &tracks,
        |number, original| {
            let rate = original.sample_rate;
            let channels = usize::from(original.channels);
            if original.timescale == 0 || channels == 0 || rate == 0 {
                return Err("Invalid movie audio clock or layout".into());
            }
            let frames = usize::try_from(
                (u128::from(original.duration_ticks) * u128::from(rate)
                    + u128::from(original.timescale) / 2)
                    / u128::from(original.timescale),
            )
            .map_err(|_| "Movie audio duration overflow")?;
            if render.track != 0 && number != render.track {
                reports.push(render.report(number, rate, channels, frames, 0));
                return Ok(None);
            }
            format.validate_bitrate_kbps(bitrate, Some(channels), bitrate != 0)?;
            let fixed = footprint.saturating_add(
                (frames as u64)
                    .saturating_mul(channels as u64)
                    .saturating_mul(24),
            );
            render.job.ensure(fixed)?;
            let mut track = if original.pcm.is_some() {
                let exact = original.read_pcm_samples_f64(&mut reader)?;
                let mut tr =
                    Soundtrack::new(rate, channels, exact.iter().map(|&s| s as f32).collect());
                tr.source_f64_samples = Some(exact);
                tr
            } else {
                audio_io::decode_movie_audio(source, &mut reader, vec![original])?.remove(0)
            };
            if track.sample_rate != rate
                || track.channels != channels
                || frames == 0
                || track.frames() < frames
            {
                return Err(format!(
                    "Audio track {number} does not match its sample clock or layout"
                ));
            }
            track.samples.truncate(frames * channels);
            if let Some(samples) = &mut track.source_f64_samples {
                samples.truncate(track.samples.len());
            }
            let latency = render.apply(&mut track, fixed)?;
            reports.push(render.report(number, rate, channels, frames, latency));
            render.check()?;
            if latency == 0 && bitrate == 0 {
                return Ok(None);
            }
            encode(track, Some(original), bitrate).map(Some)
        },
        || render.check(),
    )?;
    render.check()?;
    audio_io::verify_output_file(output, format, video, audio)?;
    Ok((reports, video))
}
