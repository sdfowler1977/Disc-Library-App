//! The movie clock is the detection sample rate. Picture clocks may be
//! multiplied to represent sub-frame edits while keeping every original PTS.
use super::detection::{scan, Analysis, Span};
use super::{check, io, scan_pcm, Options, R};
use crate::media_pipeline::mp4::{
    self,
    sample_edits::{self, PresentationWindow, SampleEntry, TrackEdit},
    Mp4Track,
};
use crate::memory_budget::BudgetLease;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::AtomicBool;

fn scale(n: u64, from: u32, to: u32) -> R<u64> {
    if from == 0 || to == 0 {
        return Err("Invalid media timescale".into());
    }
    u64::try_from((u128::from(n) * u128::from(to) + u128::from(from / 2)) / u128::from(from))
        .map_err(|_| "Media clock overflow".into())
}

struct Clock {
    /// Decode ticks, including one sentinel for the decode end.
    ticks: Vec<u64>,
    /// Presentation interval in detection frames.
    active: Span,
    min_offset: i64,
    max_offset: i64,
}

impl Clock {
    fn new(t: &Mp4Track, length: Option<u64>, rate: u32, file_len: u64) -> R<Self> {
        if t.sizes.is_empty()
            || t.sample_durations.len() != t.sizes.len()
            || t.offsets.len() != t.sizes.len()
            || (!t.composition_offsets.is_empty() && t.composition_offsets.len() != t.sizes.len())
        {
            return Err("Incomplete movie sample tables".into());
        }
        let mut ticks = Vec::new();
        ticks
            .try_reserve_exact(t.sizes.len() + 1)
            .map_err(|e| e.to_string())?;
        ticks.push(0u64);
        let mut end = 0i128;
        for (i, &duration) in t.sample_durations.iter().enumerate() {
            if duration == 0
                || t.offsets[i]
                    .checked_add(u64::from(t.sizes[i]))
                    .is_none_or(|e| e > file_len)
            {
                return Err("Invalid movie sample duration or extent".into());
            }
            let next = ticks[i]
                .checked_add(u64::from(duration))
                .ok_or("Movie clock overflow")?;
            ticks.push(next);
            end = end.max(
                i128::from(next) + i128::from(t.composition_offsets.get(i).copied().unwrap_or(0)),
            );
        }
        let start = scale(t.edit_delay_ticks, t.movie_timescale, rate)?;
        let media_end = u64::try_from(end).map_err(|_| "Movie duration overflow")?;
        let mut duration = scale(media_end.saturating_sub(t.media_start), t.timescale, rate)?;
        if let Some(length) = length {
            duration = duration.min(scale(length, t.movie_timescale, rate)?);
        }
        Ok(Self {
            ticks,
            active: start..start.checked_add(duration).ok_or("Movie delay overflow")?,
            min_offset: t.composition_offsets.iter().copied().min().unwrap_or(0),
            max_offset: t.composition_offsets.iter().copied().max().unwrap_or(0),
        })
    }

    /// Smallest contiguous decode range covering the requested PTS interval.
    fn samples(&self, t: &Mp4Track, range: &Span) -> R<std::ops::Range<usize>> {
        let lo = self
            .ticks
            .partition_point(|&d| {
                i128::from(d) + i128::from(self.max_offset) <= i128::from(range.start)
            })
            .saturating_sub(1);
        let hi = self
            .ticks
            .partition_point(|&d| {
                i128::from(d) + i128::from(self.min_offset) < i128::from(range.end)
            })
            .min(t.sizes.len());
        let overlaps = |&i: &usize| {
            let offset = i128::from(t.composition_offsets.get(i).copied().unwrap_or(0));
            i128::from(self.ticks[i]) + offset < i128::from(range.end)
                && i128::from(self.ticks[i + 1]) + offset > i128::from(range.start)
        };
        let first = (lo..hi)
            .find(overlaps)
            .ok_or("Interval has no presented sample")?;
        let last = (first..hi).rfind(overlaps).unwrap();
        Ok(first..last + 1)
    }

    fn edit(&self, file: &mut File, t: &Mp4Track, span: &Span, rate: u32) -> R<(TrackEdit, u64)> {
        let start = self.active.start.max(span.start);
        let end = self.active.end.min(span.end);
        let mut edit = TrackEdit {
            samples: Vec::new(),
            media_start: 0,
            delay_movie: 0,
        };
        if start >= end {
            return Ok((edit, 0));
        }
        let media = |n| {
            scale(n - self.active.start, rate, t.timescale)?
                .checked_add(t.media_start)
                .ok_or_else(|| "Track time overflow".to_owned())
        };
        let window = media(start)?..media(end)?;
        let mut samples = self.samples(t, &window)?;
        if t.is_video() && !t.sync_samples.is_empty() {
            // The samples before the first visible picture are decoder
            // preroll. The edit list hides them without changing their PTS.
            let n = t
                .sync_samples
                .partition_point(|&i| i as usize <= samples.start + 1);
            samples.start = t
                .sync_samples
                .get(..n)
                .and_then(|v| v.last())
                .and_then(|i| i.checked_sub(1))
                .ok_or("No preceding video sync sample")? as usize;
        } else if t.codec == "mp4a" {
            // Overlap-add needs the preceding transform block.
            samples.start = samples.start.saturating_sub(1);
        }
        edit.delay_movie = start - span.start;
        // Only a one-tick-per-frame, unshifted packet can be physically
        // sliced by decode time. Other tracks use presentation edits.
        let pcm = t.pcm.filter(|_| {
            t.timescale == t.sample_rate && self.min_offset == 0 && self.max_offset == 0
        });
        if pcm.is_none() {
            edit.media_start = window
                .start
                .checked_sub(self.ticks[samples.start])
                .ok_or("Invalid composition time at cut")?;
        }
        edit.samples
            .try_reserve_exact(samples.len())
            .map_err(|e| e.to_string())?;
        for i in samples {
            if let Some(fmt) = pcm {
                let stride = usize::from(t.channels) * usize::from(fmt.depth.bits() / 8);
                if u64::from(t.sample_durations[i]) * stride as u64 != u64::from(t.sizes[i]) {
                    return Err("PCM packet does not match its duration".into());
                }
                let a = window.start.saturating_sub(self.ticks[i]) as usize;
                let b = (self.ticks[i + 1].min(window.end) - self.ticks[i]) as usize;
                if a != 0 || b != t.sample_durations[i] as usize {
                    let packet = mp4::read_sample(file, t, i)?;
                    edit.samples.push(SampleEntry::Synthetic {
                        data: packet[a * stride..b * stride].to_vec(),
                        duration: (b - a) as u32,
                    });
                    continue;
                }
            }
            edit.samples.push(SampleEntry::Copy {
                index: i,
                duration: None,
            });
        }
        Ok((edit, end - start))
    }
}

pub(super) struct Movie {
    tracks: mp4::BudgetedMp4Tracks,
    clocks: Vec<Clock>,
    _index: BudgetLease,
    selected: usize,
    pub rate: u32,
    pub channels: usize,
    pub frames: u64,
    pub geometry: Option<(u32, u32)>,
}

impl Movie {
    /// Only split a pause between two recorded sections. If the audio starts
    /// late or ends early, keep the unscored video with the adjacent section.
    pub fn cut_gaps<'a>(&self, gaps: &'a [Span]) -> &'a [Span] {
        let active = &self.clocks[self.selected].active;
        let mut cuts = gaps;
        if active.start > 0 && cuts.first().is_some_and(|g| g.start == active.start) {
            cuts = &cuts[1..];
        }
        if active.end < self.frames && cuts.last().is_some_and(|g| g.end == active.end) {
            cuts = &cuts[..cuts.len() - 1];
        }
        cuts
    }

    pub fn open(source: &Path, audio_track: usize, len: u64) -> R<Self> {
        let moov = mp4::top_level_box_budgeted(source, b"moov", false)?;
        let mut tracks = mp4::tracks_from_header_budgeted(moov.as_slice(), false)?;
        let lengths = sample_edits::presentation_lengths(moov.as_slice())?;
        if tracks.len() != lengths.len() || mp4::find_box(moov.as_slice(), b"mvex").is_some() {
            return Err("Expected a finalized movie with complete tracks".into());
        }
        let selected = tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| t.is_audio())
            .nth(audio_track - 1)
            .ok_or_else(|| format!("No audio track {audio_track} in movie"))?
            .0;
        let audio = &tracks[selected];
        let rate = audio.sample_rate;
        let channels = usize::from(audio.channels);
        if rate == 0 || channels == 0 || audio.composition_offsets.iter().any(|&n| n != 0) {
            return Err("Invalid or non-contiguous detection audio clock".into());
        }
        sample_edits::align_presentation_clocks(&mut tracks, rate)?;
        let index = BudgetLease::reserve(
            "silence clocks",
            tracks.iter().map(|t| (t.sizes.len() as u64 + 1) * 8).sum(),
            false,
        )?;
        let clocks = tracks
            .iter()
            .zip(lengths)
            .map(|(t, length)| Clock::new(t, length, rate, len))
            .collect::<R<Vec<_>>>()?;
        let geometry = tracks
            .iter()
            .find(|t| t.is_video())
            .map(|t| (t.width, t.height));
        let frames = tracks
            .iter()
            .zip(&clocks)
            .filter(|(t, _)| t.is_video() || t.is_audio())
            .map(|(_, c)| c.active.end)
            .max()
            .unwrap_or(0);
        if clocks[selected].active.is_empty() {
            return Err("Empty detection audio track".into());
        }
        Ok(Self {
            tracks,
            clocks,
            selected,
            rate,
            channels,
            frames,
            geometry,
            _index: index,
        })
    }

    pub fn analyze(&self, source: &Path, options: &Options, cancel: &AtomicBool) -> R<Analysis> {
        let t = &self.tracks[self.selected];
        let clock = &self.clocks[self.selected];
        let count = clock.active.end - clock.active.start;
        let skip = scale(t.media_start, t.timescale, self.rate)?;
        let mut analysis = if let Some(fmt) = t.pcm.filter(|_| t.timescale == self.rate) {
            scan(count, self.rate, options, cancel, |range, d| {
                let mut file = File::open(source).map_err(io)?;
                let span = range.start + skip..range.end + skip;
                let mut buffer = Vec::new();
                let mut values = Vec::new();
                for i in clock.samples(t, &span)? {
                    check(cancel)?;
                    mp4::read_sample_into(&mut file, t, i, &mut buffer)?;
                    values.clear();
                    fmt.decode_f64(&buffer, self.channels, &mut values)?;
                    if values.len() / self.channels != t.sample_durations[i] as usize {
                        return Err("Invalid PCM packet timing".into());
                    }
                    let a = span.start.saturating_sub(clock.ticks[i]) as usize;
                    let b = (clock.ticks[i + 1].min(span.end) - clock.ticks[i]) as usize;
                    for f in
                        values[a * self.channels..b * self.channels].chunks_exact(self.channels)
                    {
                        d.frame(f.iter().copied())?;
                    }
                }
                Ok(())
            })?
        } else {
            let mut file = File::open(source).map_err(io)?;
            let estimated = scale(t.duration_ticks, t.timescale, self.rate)?
                .saturating_mul(self.channels as u64)
                .saturating_mul(4);
            let _lease = BudgetLease::reserve("silence movie audio", estimated, false)?;
            let samples = if t.codec == "mp4a" {
                use crate::media_pipeline::aac_lc::{validate_aac_lc_config, AacLcStreamDecoder};
                let (rate, ch) = validate_aac_lc_config(t.aac_config())?;
                if rate != self.rate || usize::from(ch) != self.channels {
                    return Err("AAC configuration disagrees with the track".into());
                }
                let mut decoder = AacLcStreamDecoder::new(self.channels, rate)?;
                let mut packet = Vec::new();
                let mut pcm = Vec::new();
                pcm.try_reserve_exact(estimated as usize / 4)
                    .map_err(|e| e.to_string())?;
                for i in 0..t.sizes.len() {
                    check(cancel)?;
                    mp4::read_sample_into(&mut file, t, i, &mut packet)?;
                    decoder.decode_frame(&packet, &mut pcm)?;
                }
                pcm
            } else {
                let sound =
                    crate::audio_io::decode_movie_audio(source, &mut file, vec![t])?.remove(0);
                if sound.sample_rate != self.rate || sound.channels != self.channels {
                    return Err("Decoded audio format disagrees with the movie".into());
                }
                sound.samples
            };
            if skip + count > (samples.len() / self.channels) as u64 {
                return Err("Decoded audio shorter than its presentation".into());
            }
            let offset = skip as usize * self.channels;
            scan_pcm(
                &samples[offset..offset + count as usize * self.channels],
                self.rate,
                self.channels,
                options,
                cancel,
            )?
        };
        // Unrecorded lead-in or tail is not evidence of silence. Preserve
        // video there, and apply cuts on the actual movie presentation clock.
        for g in &mut analysis.gaps {
            g.start += clock.active.start;
            g.end += clock.active.start;
        }
        Ok(analysis)
    }

    pub fn write(
        &self,
        source: &Path,
        path: &Path,
        file: File,
        span: &Span,
        cancel: &AtomicBool,
    ) -> R<()> {
        let mut reader = File::open(source).map_err(io)?;
        let mut edits = Vec::new();
        let mut durations = Vec::new();
        for (track, clock) in self.tracks.iter().zip(&self.clocks) {
            check(cancel)?;
            let (edit, duration) = clock.edit(&mut reader, track, span, self.rate)?;
            durations.push(duration);
            edits.push(edit);
        }
        let retained = self
            .tracks
            .iter()
            .zip(&edits)
            .filter(|(_, e)| !e.samples.is_empty());
        if !retained.clone().any(|(t, _)| t.is_audio())
            || (self.geometry.is_some() && !retained.clone().any(|(t, _)| t.is_video()))
        {
            return Err("Segment lacks overlapping audio or video".into());
        }
        sample_edits::copy_window(
            source,
            file,
            &self.tracks,
            &edits,
            PresentationWindow {
                clock: self.rate,
                durations: &durations,
                check: &|| check(cancel),
            },
        )?;
        check(cancel)?;
        let counts = retained.map(|(_, e)| e.samples.len()).collect::<Vec<_>>();
        sample_edits::verify_copied_movie(path, &counts)
    }
}
