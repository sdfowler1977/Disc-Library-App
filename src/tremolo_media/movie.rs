//! Keep the movie's original clocks, edit lists and non-audio samples.
//! Only selected soundtracks need decoding. PCM retains its precision and
//! compressed sources default to lossless delivery to avoid new codec delay.

use super::*;
use crate::media_pipeline::{
    aac::AacEncoder,
    mp4::{
        self,
        sample_edits::{copy_with_audio, SoundtrackPackets},
        AudioTrackSpec, Mp4Brand, Mp4Track,
    },
};
use disc_library::audio_codecs::{alac, PcmTrack};

fn frames(track: &Mp4Track) -> R<u64> {
    if track.timescale == 0 || track.sample_rate == 0 || track.channels == 0 {
        return Err("Invalid audio stream clock or layout".into());
    }
    let rate = u128::from(track.sample_rate);
    let scale = u128::from(track.timescale);
    u64::try_from((u128::from(track.duration_ticks) * rate + scale / 2) / scale)
        .map_err(|_| "Audio duration overflow".into())
}

fn encode(job: &Render, original: &Mp4Track, mut audio: Soundtrack) -> R<SoundtrackPackets> {
    let rate = audio.sample_rate;
    let channels = u16::try_from(audio.channels).map_err(|_| "Too many audio channels")?;
    let lang = audio.language;
    if job.bitrate != 0 {
        job.format
            .validate_bitrate_kbps(job.bitrate, Some(audio.channels), true)?;
        if !matches!(channels, 1..=6 | 8) || AacEncoder::nearest_sample_rate(rate) != rate {
            return Err("AAC cannot retain this layout or sample rate. Use automatic bitrate for lossless audio".into());
        }
        let enc = AacEncoder::new(rate, channels, job.bitrate);
        let spec = AudioTrackSpec::aac(
            audio.name,
            lang,
            rate,
            channels,
            enc.audio_specific_config(),
        );
        // The first overlap block is encoder priming. The flush block carries
        // the last audible input samples and belongs on the original clock.
        let packets = enc
            .encode_pcm_f32(&audio.samples, 0)
            .into_iter()
            .skip(1)
            .map(|frame| (frame.data, 1024))
            .collect();
        return Ok(SoundtrackPackets { spec, packets });
    }
    if let Some(pcm) = original
        .pcm
        .filter(|_| matches!(job.format, AudioFormat::Mov | AudioFormat::Mp4))
    {
        let values = audio
            .source_f64_samples
            .take()
            .unwrap_or_else(|| audio.samples.into_iter().map(f64::from).collect());
        let spec = AudioTrackSpec::pcm(audio.name, lang, rate, channels, pcm.depth);
        return SoundtrackPackets::pcm(spec, &values, job.block(usize::from(channels)));
    }
    let track = PcmTrack::new(rate, audio.channels, audio.samples);
    let (cookie, packets) = alac::encode_alac_packets(&track)?;
    let spec = AudioTrackSpec::alac(audio.name, lang, rate, channels, cookie);
    Ok(SoundtrackPackets { spec, packets })
}

pub(super) fn render(job: &Render, source: &Path, stage: &Path) -> R<(Vec<Value>, bool)> {
    let yolo = memory_budget::effective_config().mode.is_yolo();
    let original = mp4::read_tracks_budgeted(source, yolo)?;
    let tracks = original.tracks();
    let video = tracks.iter().any(Mp4Track::is_video);
    if video && !job.format.supports_video() {
        return Err("Choose MP4 or MOV to preserve the video".into());
    }
    let sound = tracks.iter().filter(|t| t.is_audio());
    job.check_tracks(sound.clone().count())?;
    let mut file = File::open(source).map_err(|e| e.to_string())?;
    let mut replacements = Vec::new();
    let mut report = Vec::new();
    let mut leases = Vec::new();
    for (index, t) in sound.enumerate() {
        job.check()?;
        let count = frames(t)?;
        if count == 0 || t.sizes.is_empty() {
            return Err(format!("Audio track {index} is empty"));
        }
        let selected = job.selected(index);
        if !selected || (job.effect.bypass() && job.bitrate == 0 && job.format != AudioFormat::Alac)
        {
            if selected {
                Tremolo::new(job.effect, t.sample_rate, usize::from(t.channels), 0)?;
            }
            report.push(
                json!({"track":index,"selected":selected,"sample_rate":t.sample_rate,
                "input_channels":t.channels,"channels":t.channels,"frames":count,
                "workers_used":0,"name":t.name,"language":String::from_utf8_lossy(&t.language)}),
            );
            replacements.push(None);
            continue;
        }
        let estimate = count
            .saturating_mul(u64::from(t.channels.max(2)))
            .saturating_mul(32);
        let mut lease = BudgetLease::reserve("audio_tremolo.movie", estimate, yolo)?;
        let mut track = if t.pcm.is_some() {
            let samples = t.read_pcm_samples_f64(&mut file)?;
            let mut sound = Soundtrack::new(
                t.sample_rate,
                usize::from(t.channels),
                samples.iter().map(|&v| v as f32).collect(),
            );
            sound.source_f64_samples = Some(samples);
            sound.name.clone_from(&t.name);
            sound.language = t.language;
            sound
        } else {
            audio_io::decode_movie_audio(source, &mut file, vec![t])?
                .pop()
                .ok_or("No soundtrack")?
        };
        // A final compressed packet can extend beyond its declared duration.
        if t.sample_rate == track.sample_rate && (track.frames() as u64) > count {
            let n = count as usize * track.channels;
            track.samples.truncate(n);
            if let Some(exact) = &mut track.source_f64_samples {
                exact.truncate(n);
            }
        }
        report.push(job.apply(index, &mut track)?);
        job.check()?;
        let packets = encode(job, t, track)?;
        let bytes = packets.packets.iter().map(|(p, _)| p.len() as u64).sum();
        lease.resize("audio_tremolo.movie", bytes, yolo)?;
        leases.push(lease);
        replacements.push(Some(packets));
    }
    let brand = match job.format {
        AudioFormat::Mov => Mp4Brand::QuickTime,
        AudioFormat::Mp4 => Mp4Brand::Isom,
        _ => Mp4Brand::M4a,
    };
    job.check()?;
    let target = File::create_new(stage).map_err(|e| e.to_string())?;
    copy_with_audio(source, target, tracks, replacements, brand, &|| job.check())?;
    job.check()?;
    let delivered = mp4::read_tracks_budgeted(stage, yolo)?;
    if tracks.len() != delivered.tracks().len() {
        return Err("Movie lost a track during sound processing".into());
    }
    for (a, b) in tracks.iter().zip(delivered.tracks()) {
        if a.handler != b.handler
            || a.timescale != b.timescale
            || a.duration_ticks != b.duration_ticks
            || a.enabled != b.enabled
            || a.language != b.language
            || a.media_start != b.media_start
            || a.edit_delay_ticks != b.edit_delay_ticks
            || (!a.is_audio()
                && (a.width != b.width
                    || a.height != b.height
                    || a.codec != b.codec
                    || a.sample_durations != b.sample_durations
                    || a.composition_offsets != b.composition_offsets))
        {
            return Err("Movie timing, stream layout or playback metadata changed".into());
        }
    }
    Ok((report, video))
}
