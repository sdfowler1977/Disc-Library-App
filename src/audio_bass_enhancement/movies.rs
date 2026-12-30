//! The clocks and track identities belong to the source. Decode only the
//! selected sound and pass the other streams through the container editor.

use super::{check_cancel, Render, R};
use crate::audio_io;
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::{
    aac::AacEncoder,
    mkv,
    mp4::{self, sample_edits::AudioSamples, AudioTrackSpec},
};
use disc_library::audio_codecs::{alac, flac, AudioFormat, PcmTrack};
use std::{fs::File, path::Path};

fn pcm(sound: Soundtrack) -> PcmTrack {
    PcmTrack {
        sample_rate: sound.sample_rate,
        channels: sound.channels,
        samples: sound.samples,
        language: sound.language,
        name: sound.name,
    }
}

impl Render<'_> {
    fn packets(&self, sound: Soundtrack) -> R<AudioSamples> {
        let rate = sound.sample_rate;
        let channels = u16::try_from(sound.channels).map_err(|_| "Too many audio channels")?;
        if self.bitrate == 0 {
            let sound = pcm(sound);
            let (cookie, packets) = alac::encode_alac_packets(&sound)?;
            let spec = AudioTrackSpec::alac(sound.name, sound.language, rate, channels, cookie);
            return Ok(AudioSamples::Packets(spec, packets));
        }
        AudioFormat::Aac.validate_bitrate_kbps(self.bitrate, Some(sound.channels), true)?;
        if AacEncoder::nearest_sample_rate(rate) != rate || !matches!(channels, 1..=6 | 8) {
            return Err("This track requires lossless audio. Omit bitrate_kbps".into());
        }
        let encoder = AacEncoder::new(rate, channels, self.bitrate);
        // The first AAC frame primes the overlap buffer. The sample editor
        // hides this frame from playback and retains the final partial frame.
        let mut remaining = sound
            .frames()
            .checked_add(1024)
            .ok_or("AAC duration overflow")?;
        let spec = AudioTrackSpec::aac(
            sound.name,
            sound.language,
            rate,
            channels,
            encoder.audio_specific_config(),
        );
        let packets = encoder
            .encode_pcm_f32(&sound.samples, 0)
            .into_iter()
            .map(|packet| {
                let count = remaining.min(1024);
                remaining -= count;
                (packet.data, count as u32)
            })
            .collect();
        Ok(AudioSamples::Packets(spec, packets))
    }

    pub(super) fn movie(
        &mut self,
        source: &Path,
        dest: Option<&Path>,
        fmt: Option<AudioFormat>,
        tracks: &[mp4::Mp4Track],
    ) -> R<()> {
        self.video = tracks.iter().any(|t| t.is_video());
        if self.video && !matches!(fmt, None | Some(AudioFormat::Mp4 | AudioFormat::Mov)) {
            return Err("Choose an MP4 or MOV output to preserve the video".into());
        }
        self.check_tracks(tracks.iter().filter(|t| t.is_audio()).count())?;
        let mut replacements = Vec::new();
        let mut input = File::open(source).map_err(|e| e.to_string())?;
        for (index, track) in tracks.iter().enumerate() {
            check_cancel(self.cancel)?;
            let audio_index = tracks[..index].iter().filter(|t| t.is_audio()).count();
            if !track.is_audio() || !self.selected(audio_index) {
                replacements.push(None);
                continue;
            }
            if track.pcm.is_some() && self.bitrate == 0 {
                let mut samples = track.read_pcm_samples_f64(&mut input)?;
                self.process(
                    audio_index,
                    &mut samples,
                    usize::from(track.channels),
                    track.sample_rate,
                )?;
                replacements.push(Some(AudioSamples::Pcm(samples)));
            } else {
                let mut sound =
                    audio_io::decode_movie_audio(source, &mut input, vec![track])?.remove(0);
                // Container timing can exclude padding at the end of the
                // final compressed packet. Keep the original edit list.
                if track.timescale == sound.sample_rate && track.duration_ticks > 0 {
                    let frames = usize::try_from(track.duration_ticks)
                        .map_err(|_| "Invalid movie length")?;
                    sound
                        .samples
                        .truncate(frames.saturating_mul(sound.channels));
                    if self.preview && track.media_start > 0 {
                        let skip = usize::try_from(track.media_start)
                            .ok()
                            .and_then(|v| v.checked_mul(sound.channels))
                            .filter(|&v| v < sound.samples.len())
                            .ok_or("Invalid audio edit")?;
                        sound.samples.drain(..skip);
                    }
                }
                self.sound(audio_index, &mut sound)?;
                if !self.preview {
                    replacements.push(Some(self.packets(sound)?));
                }
            }
        }
        if let Some(output) = dest {
            let file =
                disc_os_ffi::fs::create_exclusive_output(output).map_err(|e| e.to_string())?;
            mp4::sample_edits::replace_soundtracks(source, file, tracks, replacements, || {
                check_cancel(self.cancel)
            })?;
            let actual = mp4::read_tracks(output)?;
            if actual.len() != tracks.len()
                || tracks.iter().zip(&actual).any(|(a, b)| {
                    a.handler != b.handler
                        || a.timescale != b.timescale
                        || a.duration_ticks.checked_sub(a.media_start)
                            != b.duration_ticks.checked_sub(b.media_start)
                        || a.language != b.language
                        || a.enabled != b.enabled
                        || ((!a.is_audio() || self.bitrate == 0) && a.media_start != b.media_start)
                        || a.edit_delay_ticks != b.edit_delay_ticks
                        || a.channels != b.channels
                        || a.width != b.width
                        || a.height != b.height
                        || (a.is_video()
                            && (a.composition_offsets != b.composition_offsets
                                || a.sample_durations != b.sample_durations
                                || a.sync_samples != b.sync_samples
                                || a.avcc_record != b.avcc_record))
                })
            {
                return Err("Movie track layout or timing changed".into());
            }
        }
        Ok(())
    }

    pub(super) fn matroska(
        &mut self,
        source: &Path,
        dest: Option<&Path>,
        fmt: Option<AudioFormat>,
        meta: mkv::MkvMetadata,
    ) -> R<()> {
        self.video = meta.tracks.iter().any(|t| t.track_type == 1);
        if !matches!(fmt, None | Some(AudioFormat::Mkv)) {
            return Err("Choose a Matroska output to preserve the video".into());
        }
        let tracks: Vec<_> = meta.tracks.iter().filter(|t| t.track_type == 2).collect();
        self.check_tracks(tracks.len())?;
        let mut replacement = std::collections::BTreeMap::new();
        let mut bytes = crate::conversion_resources::read(source)?;
        for (index, track) in tracks.iter().enumerate() {
            check_cancel(self.cancel)?;
            if !self.selected(index) {
                continue;
            }
            if matches!(
                track.codec_id.as_str(),
                "A_PCM/FLOAT/IEEE" | "A_PCM/INT/LIT" | "A_PCM/INT/BIG"
            ) {
                self.matroska_pcm(index, track, &mut bytes)?;
                continue;
            }
            let mut lengths = Vec::new();
            let (mut sound, _, _, _) = crate::legacy_footage::read_matroska_audio_track_inner(
                source,
                index,
                Some(self.job.schedule.memory_bytes),
                false,
                (!self.preview).then_some(&mut lengths),
            )?;
            self.resident = self.resident.max(sound.samples.len() as u64 * 24);
            self.sound(index, &mut sound)?;
            if !self.preview {
                let pcm = pcm(sound);
                // The source clock is attached to blocks of one or more
                // packets. Keep every boundary, even when the codec changes.
                let sizes: Vec<_> = lengths.iter().copied().filter(|&n| n > 0).collect();
                let (private, encoded) = flac::encode_flac_packets_with_lengths(&pcm, &sizes)?;
                let mut encoded = encoded.into_iter();
                let mut packets = Vec::with_capacity(lengths.len());
                for n in lengths {
                    packets.push(if n == 0 {
                        None // preroll that produced no PCM
                    } else {
                        Some(encoded.next().ok_or("Missing lossless packet")?.0)
                    });
                }
                replacement.insert(
                    track.track_number,
                    mkv::soundtrack::Track {
                        rate: pcm.sample_rate,
                        channels: pcm.channels,
                        private,
                        packets,
                    },
                );
            }
        }
        if let Some(output) = dest {
            let file =
                disc_os_ffi::fs::create_exclusive_output(output).map_err(|e| e.to_string())?;
            mkv::soundtrack::replace(&bytes, file, meta.timestamp_scale, replacement, || {
                check_cancel(self.cancel)
            })?;
            let actual = mkv::read_mkv_metadata(output)?;
            if meta.duration_ms != actual.duration_ms
                || meta.tracks.len() != actual.tracks.len()
                || meta.tracks.iter().zip(&actual.tracks).any(|(a, b)| {
                    a.track_number != b.track_number
                        || a.track_type != b.track_type
                        || a.width != b.width
                        || a.height != b.height
                        || a.language != b.language
                        || a.channels != b.channels
                        || (a.track_type == 1 && a.codec_private != b.codec_private)
                })
            {
                return Err("Matroska playback metadata changed".into());
            }
        }
        Ok(())
    }
}
