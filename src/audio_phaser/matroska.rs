//! Matroska packet editing. Keep the container's physical track order, cue
//! timing and picture packets. PCM, FLAC, ALAC and AAC follow each input
//! block timestamp, including any gaps. Each track owns its filter history.
use super::*;
use crate::media_pipeline::{
    aac_lc,
    mkv::{self, MkvDemuxTrack, MkvWriter},
};
use disc_library::audio_codecs::{alac::AlacStreamDecoder, flac::FlacPacketDecoder};
use std::collections::BTreeMap;

enum Decoder {
    Pcm,
    Flac(FlacPacketDecoder),
    Alac(AlacStreamDecoder),
    Aac(aac_lc::AacLcStreamDecoder),
    // Some decoders need adjacent packets, e.g. for a bit reservoir.
    Continuous {
        audio: Soundtrack,
        start: Option<u64>,
        _lease: DispatchLease,
    },
}

struct Stream {
    decoder: Decoder,
    filter: Phaser,
    _lease: DispatchLease,
    frames: u64,
    wide: bool,
}

impl Stream {
    fn new(job: &Render<'_>, source: &Path, index: usize, t: &MkvDemuxTrack) -> R<Self> {
        let ch = usize::from(t.channels);
        let rate = t.sample_rate;
        let (filter, lease) = job.processor(rate, ch, None)?;
        let layout = |r, c| {
            if (r, c) != (rate, ch) {
                Err("Audio codec and Matroska track layout differ")
            } else {
                Ok(())
            }
        };
        let decoder = match t.codec_id.as_str() {
            "A_PCM/INT/LIT" | "A_PCM/INT/BIG" if matches!(t.bit_depth, 8 | 16 | 24 | 32) => {
                Decoder::Pcm
            }
            "A_PCM/FLOAT/IEEE" if matches!(t.bit_depth, 32 | 64) => Decoder::Pcm,
            "A_FLAC" => {
                let d = FlacPacketDecoder::from_header(&t.codec_private)?;
                layout(d.sample_rate(), d.channels())?;
                Decoder::Flac(d)
            }
            "A_ALAC" => {
                let d = AlacStreamDecoder::new(&t.codec_private)?;
                layout(d.sample_rate(), d.channels())?;
                Decoder::Alac(d)
            }
            "A_AAC" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG2/LC" => {
                if !t.codec_private.is_empty() {
                    let (r, c) = aac_lc::validate_aac_lc_config(&t.codec_private)?;
                    layout(r, if c == 0 { ch } else { c as usize })?;
                }
                Decoder::Aac(aac_lc::AacLcStreamDecoder::new(ch, rate)?)
            }
            _ => {
                let (audio, _, _, peak) =
                    crate::legacy_footage::read_matroska_audio_track_with_peak(
                        source,
                        index,
                        Some(job.policy.system_ceiling()),
                        false,
                    )?;
                layout(audio.sample_rate, audio.channels)?;
                Decoder::Continuous {
                    audio,
                    start: None,
                    _lease: job.reserve(peak)?,
                }
            }
        };
        Ok(Self {
            wide: matches!(decoder, Decoder::Pcm) && t.bit_depth > 24,
            decoder,
            filter,
            _lease: lease,
            frames: 0,
        })
    }

    fn emit(
        &mut self,
        job: &Render<'_>,
        writer: &mut MkvWriter,
        t: &MkvDemuxTrack,
        block: Option<&mkv::MkvStreamBlock<'_>>,
    ) -> R<()> {
        let channels = usize::from(t.channels);
        let mut samples = Vec::new();
        let pts;
        let mut duration = None;
        if let Decoder::Continuous { audio, start, .. } = &mut self.decoder {
            let origin = match block {
                Some(b) => *start.get_or_insert(b.pts_ms),
                None => start.ok_or("Missing Matroska audio data")?,
            };
            let offset = self.frames as usize;
            let end = if let Some(b) = block {
                let elapsed = b.pts_ms.saturating_sub(origin);
                (elapsed.saturating_mul(u64::from(t.sample_rate)) / 1000).min(audio.frames() as u64)
                    as usize
            } else {
                audio.frames()
            };
            if end <= offset {
                return Ok(());
            }
            pts = origin.saturating_add(self.frames * 1000 / u64::from(t.sample_rate));
            samples.extend(
                audio.samples[offset * channels..end * channels]
                    .iter()
                    .map(|&v| f64::from(v)),
            );
        } else {
            let Some(b) = block else { return Ok(()) };
            pts = b.pts_ms;
            duration = b.duration_ms;
            let mut decoded = Vec::new();
            for packet in &b.frames {
                check(job.stop)?;
                match &mut self.decoder {
                    Decoder::Pcm => {
                        let stride = (t.bit_depth / 8) as usize;
                        if !packet.len().is_multiple_of(stride * channels) {
                            return Err("Incomplete Matroska PCM frame".into());
                        }
                        for bytes in packet.chunks_exact(stride) {
                            let value = if t.codec_id == "A_PCM/INT/BIG" {
                                let mut word = [0u8; 4];
                                word[..stride].copy_from_slice(bytes);
                                word[..stride].reverse();
                                wave::decode(&word[..stride], false)
                            } else {
                                wave::decode(bytes, t.codec_id == "A_PCM/FLOAT/IEEE")
                            };
                            samples.push(value);
                        }
                    }
                    Decoder::Flac(d) => {
                        d.decode_packet_bounded(packet, &mut decoded, usize::MAX)?;
                    }
                    Decoder::Alac(d) => {
                        d.decode_packet_with_limit(
                            packet,
                            &mut decoded,
                            Some(job.policy.system_ceiling()),
                        )?;
                    }
                    Decoder::Aac(d) => d.decode_frame(packet, &mut decoded)?,
                    Decoder::Continuous { .. } => unreachable!(),
                }
            }
            samples.extend(decoded.into_iter().map(f64::from));
        }
        if samples.is_empty() {
            return Err("Empty Matroska sound block".into());
        }
        let mut bytes = Vec::new();
        for part in samples.chunks_mut(job.block_frames(channels) * channels) {
            self.filter.process(part, &job.schedule, job.stop)?;
            for &sample in part.iter() {
                if self.wide {
                    bytes.extend(sample.to_le_bytes());
                } else {
                    let v = sample as f32;
                    if !v.is_finite() {
                        return Err("Audio exceeds floating point range".into());
                    }
                    bytes.extend(v.to_le_bytes());
                }
            }
        }
        self.frames += (samples.len() / channels) as u64;
        writer.write_block_with_duration(t.track_number, pts, duration, true, &bytes)
    }
}

impl Render<'_> {
    pub(super) fn matroska(&self, source: &Path, staged: &Path) -> R<(Vec<Value>, bool)> {
        let meta = mkv::read_mkv_metadata(source)?;
        let audio: Vec<_> = meta.tracks.iter().filter(|t| t.track_type == 2).collect();
        self.validate_tracks(audio.len())?;
        let tracks: BTreeMap<_, _> = meta.tracks.iter().map(|t| (t.track_number, t)).collect();
        if tracks.len() != meta.tracks.len() {
            return Err("Duplicate Matroska track number".into());
        }
        let mut streams = BTreeMap::new();
        let mut depths = BTreeMap::new();
        for (index, t) in audio.iter().enumerate() {
            check(self.stop)?;
            if self.selected(index) && self.config.mix != 0.0 {
                let stream = Stream::new(self, source, index, t)?;
                depths.insert(t.track_number, if stream.wide { 64 } else { 32 });
                streams.insert(t.track_number, stream);
            }
        }
        let mut writer =
            MkvWriter::for_soundtracks(source, File::create_new(staged).msg()?, &depths)?;
        let mut seen = std::collections::BTreeSet::new();
        mkv::stream_mkv_blocks(source, |_, b| {
            check(self.stop)?;
            let t = *tracks
                .get(&b.track_number)
                .ok_or("Unknown Matroska track")?;
            seen.insert(b.track_number);
            if let Some(s) = streams.get_mut(&b.track_number) {
                s.emit(self, &mut writer, t, Some(b))?;
            } else {
                for (i, packet) in b.frames.iter().enumerate() {
                    let offset = |n: usize| {
                        b.duration_ms.map_or_else(
                            || t.default_duration_ns.saturating_mul(n as u64) / 1_000_000,
                            |d| d.saturating_mul(n as u64) / b.frames.len() as u64,
                        )
                    };
                    let dur = b.duration_ms.map(|_| offset(i + 1) - offset(i));
                    writer.write_block_with_duration(
                        b.track_number,
                        b.pts_ms.saturating_add(offset(i)),
                        dur,
                        b.keyframe,
                        packet,
                    )?;
                }
            }
            Ok(true)
        })?;
        let mut report = Vec::new();
        for (index, t) in audio.iter().enumerate() {
            if !seen.contains(&t.track_number) {
                return Err("Missing Matroska audio data".into());
            }
            if let Some(stream) = streams.get_mut(&t.track_number) {
                stream.emit(self, &mut writer, t, None)?;
                if stream.frames == 0
                    || matches!(&stream.decoder, Decoder::Flac(d) if d.total_samples() != 0 && d.total_samples() != stream.frames)
                {
                    return Err("Incomplete Matroska audio".into());
                }
                report.push(self.describe(
                    index,
                    t.sample_rate,
                    usize::from(t.channels),
                    stream.frames,
                ));
            } else {
                report.push(json!({"track":index, "sample_rate":t.sample_rate, "channels":t.channels, "processed":false}));
            }
        }
        writer.finish_with_chapters(
            (meta.duration_ms > 0).then_some(meta.duration_ms),
            &meta.chapters,
        )?;
        let written = mkv::read_mkv_metadata(staged)?;
        if meta.tracks.len() != written.tracks.len()
            || meta.tracks.iter().zip(&written.tracks).any(|(a, b)| {
                (
                    a.track_number,
                    a.track_type,
                    a.language,
                    a.width,
                    a.height,
                    a.sample_rate,
                    a.channels,
                ) != (
                    b.track_number,
                    b.track_type,
                    b.language,
                    b.width,
                    b.height,
                    b.sample_rate,
                    b.channels,
                )
            })
        {
            return Err("Matroska playback layout changed during export".into());
        }
        Ok((report, meta.tracks.iter().any(|t| t.track_type == 1)))
    }
}
