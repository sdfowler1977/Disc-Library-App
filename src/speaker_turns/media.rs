use super::{check, Stop, Turn};
use crate::audio_mastering::Soundtrack;
use crate::{audio_io, legacy_footage, media_pipeline::mp4, memory_budget, spectral_audio_editor};
use std::fs::File;
use std::io::{Read, Write};
use std::ops::Range;
use std::path::Path;

pub(super) struct Recording {
    pub audio: Soundtrack,
    pub video: bool,
    pub delay: usize,
    pub trim: usize,
    /// Preserve the precise PCM representation, channel map, cue points and
    /// playback metadata of a WAVE input, including extended and RF64 files.
    wave: Option<(Vec<u8>, Range<usize>)>,
    _lease: memory_budget::BudgetLease,
}

fn sample_time(ticks: u64, scale: u32, rate: u32) -> Result<usize, String> {
    if ticks == 0 {
        return Ok(0);
    }
    if scale == 0 {
        return Err("Invalid audio time base".into());
    }
    usize::try_from(
        (u128::from(ticks) * u128::from(rate) + u128::from(scale / 2)) / u128::from(scale),
    )
    .map_err(|_| "Audio time exceeds the sample clock".into())
}

impl Recording {
    pub fn open(path: &Path, index: usize, export: bool, stop: Stop<'_>) -> Result<Self, String> {
        audio_io::refuse_parent_dir_segments(path, "source")?;
        let mut file =
            File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
        let meta = file.metadata().map_err(|e| e.to_string())?;
        if !meta.is_file() {
            return Err("The source must be an audio or video file".into());
        }
        let mut head = [0u8; 12];
        file.read_exact(&mut head)
            .map_err(|e| format!("Invalid media {}: {e}", path.display()))?;
        let policy = memory_budget::shared_system_policy();
        let yolo = policy.mode.is_yolo();
        let mut lease = memory_budget::BudgetLease::empty();
        let mut trim = 0;
        let mut delay = 0;
        let mut wave = None;
        let missing = || format!("Soundtrack {index} does not exist");
        let (audio, video) = if matches!(&head[0..4], b"RIFF" | b"RF64") && &head[8..] == b"WAVE" {
            if index != 0 {
                return Err(missing());
            }
            lease.resize("speaker_diarization", meta.len().saturating_mul(5), yolo)?;
            let raw = crate::conversion_resources::read(path)?;
            let (track, payload) = crate::audio_mastering::decode_wave_payload(&raw)?;
            if export {
                wave = Some((raw, payload));
            }
            (track, false)
        } else if matches!(
            &head[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"wide" | b"skip" | b"free"
        ) {
            // Skip picture payloads. Only the chosen audio stream must decode.
            let movie = mp4::read_tracks_budgeted(path, yolo)?;
            let tracks = movie.tracks();
            let selected = tracks
                .iter()
                .filter(|t| &t.handler == b"soun")
                .nth(index)
                .ok_or_else(missing)?;
            let frames = sample_time(
                selected.duration_ticks,
                selected.timescale,
                selected.sample_rate,
            )?;
            let compressed = selected.sizes.iter().map(|n| u64::from(*n)).sum::<u64>();
            lease.resize(
                "speaker_diarization",
                compressed.saturating_add(
                    (frames as u64)
                        .saturating_mul(u64::from(selected.channels))
                        .saturating_mul(12),
                ),
                yolo,
            )?;
            let mut decoded = audio_io::decode_movie_audio(path, &mut file, vec![selected])?;
            let track = decoded.pop().ok_or_else(missing)?;
            trim = sample_time(selected.media_start, selected.timescale, track.sample_rate)?;
            delay = sample_time(
                selected.start_delay_ticks,
                selected.start_delay_timescale,
                track.sample_rate,
            )?;
            (track, tracks.iter().any(|t| t.is_video()))
        } else if head.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
            let mut stream = legacy_footage::matroska_stream::Stream::open(path, yolo)?;
            let video = stream.video().is_ok();
            let (number, codec_delay) = stream
                .audio()
                .nth(index)
                .map(|t| (t.number, t.codec_delay))
                .ok_or_else(missing)?;
            let pts = loop {
                check(stop)?;
                let packet = stream.next_audio()?.ok_or("Empty soundtrack")?;
                if packet.track == number {
                    break packet.pts_ns;
                }
            };
            drop(stream);
            let (track, _, _, _) = legacy_footage::read_matroska_audio_track_inner(
                path,
                index,
                Some(policy.system_ceiling()),
                false,
                None,
            )?;
            let start = pts - i128::from(codec_delay);
            let ticks =
                u64::try_from(start.unsigned_abs()).map_err(|_| "Soundtrack time overflow")?;
            let frames = sample_time(ticks, 1_000_000_000, track.sample_rate)?;
            if start < 0 {
                trim = frames;
            } else {
                delay = frames;
            }
            (track, video)
        } else {
            let (_, estimate) = crate::conversion_resources::audio_footprint(path);
            lease.resize("speaker_diarization", estimate, yolo)?;
            let (program, _) = audio_io::read_media_container_order(path)?;
            let video = program.has_video();
            (
                program.audio.into_iter().nth(index).ok_or_else(missing)?,
                video,
            )
        };
        check(stop)?;
        if trim >= audio.frames()
            || audio.channels == 0
            || audio.sample_rate == 0
            || audio
                .source_f64_samples
                .as_ref()
                .is_some_and(|v| v.len() != audio.samples.len() || v.iter().any(|x| !x.is_finite()))
        {
            return Err("Empty or invalid soundtrack".into());
        }
        let pcm = (audio.samples.capacity() as u64)
            .saturating_mul(4)
            .saturating_add(
                audio
                    .source_f64_samples
                    .as_ref()
                    .map_or(0, |v| v.capacity() as u64 * 8),
            );
        let raw = wave
            .as_ref()
            .map_or(0, |(bytes, _)| bytes.capacity() as u64);
        lease.resize("speaker_diarization", pcm.saturating_add(raw), yolo)?;
        delay
            .checked_add(audio.frames() - trim)
            .ok_or("Soundtrack duration overflow")?;
        Ok(Self {
            audio,
            video,
            trim,
            delay,
            wave,
            _lease: lease,
        })
    }

    pub fn frames(&self) -> usize {
        self.delay + (self.audio.frames() - self.trim)
    }

    pub fn write(
        &self,
        mut file: File,
        id: usize,
        turns: &[Turn],
        stop: Stop<'_>,
    ) -> Result<(), String> {
        let track = &self.audio;
        let (header, payload, trailer, stride) = if let Some((raw, span)) = &self.wave {
            if span.len() % track.frames() != 0 {
                return Err("Wave payload is not frame-aligned".into());
            }
            (
                raw[..span.start].to_vec(),
                Some(&raw[span.clone()]),
                &raw[span.end..],
                span.len() / track.frames(),
            )
        } else {
            let bits = if track.source_f64_samples.is_some() {
                64
            } else {
                32
            };
            let (header, _, _) = spectral_audio_editor::float_wave_header(
                track.sample_rate,
                track.channels,
                self.frames() as u64,
                u64::MAX,
                bits,
            )?;
            (
                header,
                None,
                &[][..],
                track.channels * usize::from(bits / 8),
            )
        };
        let silence = if stride == track.channels { 128 } else { 0 };
        let io = |e: std::io::Error| format!("Cannot write speaker {id}: {e}");
        file.write_all(&header).map_err(io)?;
        let mut buffer = Vec::new();
        let mut spans = turns.iter().filter(|t| t.speakers.contains(&id)).peekable();
        let chunk = (memory_budget::shared_io_chunk_bytes().unwrap_or(64 << 10) / stride).max(1);
        let mut start = 0;
        while start < self.frames() {
            check(stop)?;
            let end = start.saturating_add(chunk).min(self.frames());
            let len = (end - start)
                .checked_mul(stride)
                .ok_or("Wave buffer overflow")?;
            buffer.clear();
            buffer
                .try_reserve_exact(len)
                .map_err(|_| "Cannot allocate speaker samples")?;
            buffer.resize(len, silence);
            while let Some(t) = spans.peek() {
                if t.start >= end {
                    break;
                }
                let a = start.max(t.start);
                let b = end.min(t.end);
                let dst = &mut buffer[(a - start) * stride..(b - start) * stride];
                if let Some(bytes) = payload {
                    dst.copy_from_slice(&bytes[a * stride..b * stride]);
                } else {
                    let range = (a - self.delay + self.trim) * track.channels
                        ..(b - self.delay + self.trim) * track.channels;
                    if let Some(exact) = &track.source_f64_samples {
                        for (out, x) in dst.chunks_exact_mut(8).zip(&exact[range]) {
                            out.copy_from_slice(&x.to_le_bytes());
                        }
                    } else {
                        for (out, x) in dst.chunks_exact_mut(4).zip(&track.samples[range]) {
                            out.copy_from_slice(&x.to_le_bytes());
                        }
                    }
                }
                if t.end > end {
                    break;
                }
                spans.next();
            }
            file.write_all(&buffer).map_err(io)?;
            start = end;
        }
        file.write_all(trailer)
            .and_then(|_| file.sync_all())
            .map_err(io)
    }
}
