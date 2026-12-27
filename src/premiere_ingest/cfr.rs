//! Picture timing: what the source really runs at, and how it lines up on a
//! constant frame rate.
//!
//! The container tables decide the answer. A file whose pictures all last
//! the same time is a constant frame rate file, and a file whose pictures
//! last different times is a variable frame rate file, whatever the nominal
//! rate in its header claims.

use crate::media_pipeline::mp4::{read_tracks, Mp4Track, PresentationTimeline};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::Path;

use super::legacy_source::{analyze_legacy, detect_ingest_kind, IngestSourceKind};
use super::mkv_source::MkvIndex;
use super::R;

/// A frame rate as an exact fraction of frames per second.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameRate {
    /// Frames per second, numerator.
    pub num: u32,
    /// Frames per second, denominator.
    pub den: u32,
}

impl FrameRate {
    /// A whole number of frames per second.
    pub const fn whole(fps: u32) -> Self {
        Self { num: fps, den: 1 }
    }

    /// Build a rate from a numerator and a denominator, reducing the pair.
    pub fn new(num: u32, den: u32) -> Self {
        let den = den.max(1);
        let divisor = gcd(num.max(1), den);
        Self {
            num: num.max(1) / divisor,
            den: den / divisor,
        }
    }

    /// Read a frame rate from the usual spellings.
    ///
    /// Plain numbers, the decimal forms editors use (`23.976`, `29.97`,
    /// `59.94`) and explicit fractions (`24000/1001`) are all accepted.
    pub fn parse(raw: &str) -> Option<Self> {
        let text = raw.trim().to_ascii_lowercase();
        if text.is_empty() {
            return None;
        }
        if let Some((num, den)) = text.split_once('/') {
            let num = num.trim().parse::<u32>().ok()?;
            let den = den.trim().parse::<u32>().ok()?;
            if num == 0 || den == 0 {
                return None;
            }
            return Some(Self::new(num, den));
        }
        match text.as_str() {
            "23.976" | "23.98" => return Some(Self::new(24_000, 1_001)),
            "29.97" => return Some(Self::new(30_000, 1_001)),
            "59.94" => return Some(Self::new(60_000, 1_001)),
            _ => {}
        }
        let fps = text.parse::<f64>().ok()?;
        if !(1.0..=480.0).contains(&fps) {
            return None;
        }
        // The decimal forms are the NTSC rates, not rounded frame counts, and
        // any other decimal is kept as the exact fraction it names.
        if (fps - 24_000.0 / 1_001.0).abs() < 0.005 {
            return Some(Self::new(24_000, 1_001));
        }
        if (fps - 30_000.0 / 1_001.0).abs() < 0.005 {
            return Some(Self::new(30_000, 1_001));
        }
        if (fps - 60_000.0 / 1_001.0).abs() < 0.005 {
            return Some(Self::new(60_000, 1_001));
        }
        if (fps - fps.round()).abs() < 1e-9 {
            return Some(Self::new(fps.round() as u32, 1));
        }
        let thousandths = (fps * 1_000.0).round() as u32;
        if thousandths == 0 {
            return None;
        }
        Some(Self::new(thousandths, 1_000))
    }

    /// The frames per second as a decimal, for reports.
    pub fn as_f64(self) -> f64 {
        f64::from(self.num) / f64::from(self.den)
    }

    /// The nearest whole number of frames per second, at least one.
    ///
    /// Used for 1-second GOP keyframe cadence (24 for 23.976, 30 for 29.97,
    /// 60 for 59.94) while exact timing stays in `(num, den)`.
    pub fn rounded_fps(self) -> u32 {
        let num = u64::from(self.num.max(1));
        let den = u64::from(self.den.max(1));
        ((num + den / 2) / den).max(1) as u32
    }

    /// The length of one frame in milliseconds, rounded to the nearest
    /// millisecond.
    pub fn frame_duration_ms(self) -> u64 {
        ((1_000u64 * u64::from(self.den) + u64::from(self.num) / 2) / u64::from(self.num)).max(1)
    }

    /// The canonical spelling of the rate, such as `24` or `24000/1001`.
    pub fn key(self) -> String {
        if self.den == 1 {
            self.num.to_string()
        } else {
            format!("{}/{}", self.num, self.den)
        }
    }
}

/// The greatest common divisor of two numbers.
fn gcd(a: u32, b: u32) -> u32 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a.max(1)
}

/// One sound track of the source.
#[derive(Debug, Clone)]
pub struct AudioTrackInfo {
    /// The track name as the container carries it.
    pub name: String,
    /// The language code, such as `eng`.
    pub language: String,
    /// The sound codec, such as `aac` or `ac-3`.
    pub codec: String,
    /// The sample rate in hertz.
    pub sample_rate: u32,
    /// The channel count.
    pub channels: u16,
    /// Exact start delay numerator in `start_delay_timescale` ticks.
    pub start_delay_ticks: u64,
    /// Clock (ticks per second) for `start_delay_ticks`.
    pub start_delay_timescale: u32,
    /// How far the sound starts after the first picture, in milliseconds.
    pub start_delay_ms: u64,
}

impl AudioTrackInfo {
    /// The track as a report entry.
    pub fn to_value(&self) -> Value {
        json!({
            "name": self.name,
            "language": self.language,
            "codec": self.codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "start_delay_ms": self.start_delay_ms,
        })
    }
}

/// What the source's own tables say about its timing.
#[derive(Debug, Clone)]
pub struct SourceTiming {
    /// The container the source is stored in.
    pub container: String,
    /// The coded picture width.
    pub width: u32,
    /// The coded picture height.
    pub height: u32,
    /// The number of pictures in the source.
    pub frames: usize,
    /// True when the pictures do not all last the same time.
    pub variable_frame_rate: bool,
    /// The rate the container's header claims.
    pub nominal_rate: FrameRate,
    /// The rate the pictures actually average.
    pub average_rate: FrameRate,
    /// The length of one picture in milliseconds.
    pub frame_duration_ms: u64,
    /// How many different picture lengths the source holds.
    pub distinct_frame_durations: usize,
    /// The shortest picture in milliseconds.
    pub shortest_frame_ms: u64,
    /// The longest picture in milliseconds.
    pub longest_frame_ms: u64,
    /// The length of the whole source in milliseconds.
    pub duration_ms: u64,
    /// Exact start delay numerator for the picture track in `start_delay_timescale` ticks.
    pub start_delay_ticks: u64,
    /// Clock (ticks per second) for `start_delay_ticks`.
    pub start_delay_timescale: u32,
    /// How far the first picture starts after the beginning, in milliseconds.
    pub start_delay_ms: u64,
    /// The sound tracks of the source.
    pub audio_tracks: Vec<AudioTrackInfo>,
    /// The clock the picture times are counted in.
    pub tick_timescale: u32,
    /// The presentation time of every picture, in the picture clock.
    pub tick_pts: Vec<u64>,
    /// How long every picture lasts, in the picture clock.
    pub tick_durations: Vec<u64>,
}

/// The frame rates the lock offers and the panel lists.
pub const FRAME_RATES: &[&str] = &[
    "23.976", "24", "25", "29.97", "30", "48", "50", "59.94", "60", "120",
];

/// Read a frame rate the lock offers, or explain why it cannot be read.
///
/// The rates the panel offers are the rates a request may name, so the
/// command line, the served surface and the panel all accept the same set.
pub fn resolve_rate(raw: &str) -> R<FrameRate> {
    let rate = FrameRate::parse(raw)
        .ok_or_else(|| format!("premiere_ingest: {raw:?} is not a frame rate"))?;
    let offered = FRAME_RATES
        .iter()
        .filter_map(|entry| FrameRate::parse(entry))
        .any(|entry| entry == rate);
    if !offered {
        return Err(format!(
            "premiere_ingest: frame_rate must be one of the frame rates the panel offers: {}",
            FRAME_RATES.join(", ")
        ));
    }
    Ok(rate)
}

/// The frame rates the lock accepts.
pub fn frame_rate_catalog() -> Value {
    json!(FRAME_RATES)
}

/// Read the timing of a source file.
///
/// The picture times come from the container's own tables, so the answer
/// costs no decoding.
pub fn analyze_source(path: &Path) -> R<SourceTiming> {
    let kind = detect_ingest_kind(path)?;
    match kind {
        IngestSourceKind::Mp4 => analyze_mp4(path, &read_tracks(path)?).map(|(timing, _)| timing),
        IngestSourceKind::Matroska => analyze_matroska(path),
        legacy => analyze_legacy(path, legacy),
    }
}

/// Read the timing of a QuickTime or MP4 source.
pub(super) fn analyze_mp4(
    path: &Path,
    tracks: &[Mp4Track],
) -> R<(SourceTiming, PresentationTimeline)> {
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or_else(|| format!("premiere_ingest: {} holds no picture track", path.display()))?;

    let timescale = video.timescale;
    if timescale == 0 {
        return Err("premiere_ingest: the picture track has no clock".into());
    }
    let timeline = video.presentation_timeline()?;
    let total_ticks = timeline.duration_ticks;
    let tick_pts: Vec<_> = timeline.samples.iter().map(|sample| sample.pts).collect();
    let tick_durations: Vec<_> = timeline
        .samples
        .iter()
        .map(|sample| sample.duration)
        .collect();
    let distinct: BTreeSet<_> = tick_durations.iter().copied().collect();
    let milliseconds = |ticks: u64| {
        let scale = u128::from(timescale);
        ((u128::from(ticks) * 1000 + scale / 2) / scale) as u64
    };
    let durations_ms: Vec<_> = tick_durations.iter().copied().map(milliseconds).collect();
    let duration_ms = milliseconds(total_ticks).max(1);

    let frames = tick_pts.len();
    let nominal_rate = FrameRate::new(timescale, video.sample_delta.max(1));
    let average_rate = if total_ticks > 0 && frames > 0 {
        FrameRate::new(timescale.saturating_mul(frames as u32), total_ticks as u32)
    } else {
        nominal_rate
    };

    let mut audio_tracks = Vec::new();
    for track in tracks.iter().filter(|track| track.is_audio()) {
        audio_tracks.push(AudioTrackInfo {
            name: track.name.clone(),
            language: String::from_utf8_lossy(&track.language).to_string(),
            codec: track.codec.clone(),
            sample_rate: track.sample_rate,
            channels: track.channels,
            start_delay_ticks: track.start_delay_ticks,
            start_delay_timescale: track.start_delay_timescale,
            start_delay_ms: track.start_delay_ms,
        });
    }

    let timing = SourceTiming {
        container: "quicktime/mp4".to_owned(),
        width: video.width,
        height: video.height,
        frames,
        variable_frame_rate: distinct.len() > 1,
        nominal_rate,
        average_rate,
        frame_duration_ms: durations_ms.first().copied().unwrap_or(0),
        distinct_frame_durations: distinct.len(),
        shortest_frame_ms: durations_ms.iter().copied().min().unwrap_or(0),
        longest_frame_ms: durations_ms.iter().copied().max().unwrap_or(0),
        duration_ms,
        start_delay_ticks: video.start_delay_ticks,
        start_delay_timescale: video.start_delay_timescale,
        start_delay_ms: video.start_delay_ms,
        audio_tracks,
        tick_timescale: timescale,
        tick_pts,
        tick_durations,
    };
    Ok((timing, timeline))
}

/// Read the timing of a Matroska source via streaming EBML indexing.
fn analyze_matroska(path: &Path) -> R<SourceTiming> {
    let index = MkvIndex::open(path)?;
    analyze_matroska_index(path, &index)
}

/// Read the timing of an already-indexed Matroska source.
pub(super) fn analyze_matroska_index(path: &Path, index: &MkvIndex) -> R<SourceTiming> {
    let video = index
        .video_track()
        .ok_or_else(|| format!("premiere_ingest: {} holds no picture track", path.display()))?;
    let mut blocks: Vec<_> = index.track_frames(video.track_number).iter().collect();
    blocks.sort_by_key(|block| block.pts_ns);

    let first_ns = blocks.first().map(|block| block.pts_ns).unwrap_or(0);
    let default_dur_ns = if video.default_duration_ns > 0 {
        video.default_duration_ns
    } else {
        40_000_000
    };
    let mut tick_pts = Vec::with_capacity(blocks.len());
    let mut tick_durations = Vec::with_capacity(blocks.len());
    let mut durations_ms = Vec::with_capacity(blocks.len());
    // Express picture ticks in microseconds (timescale 1_000_000) so sub-ms
    // Matroska timestamp scales (such as NTSC 41.708 ms) stay accurate without
    // overflowing u64 or mis-scaling `plan_constant_rate`.
    for (idx, block) in blocks.iter().enumerate() {
        let dur_ns = block
            .duration_ns
            .filter(|&d| d > 0)
            .or_else(|| {
                blocks
                    .get(idx + 1)
                    .map(|next| next.pts_ns.saturating_sub(block.pts_ns))
                    .filter(|&d| d > 0)
            })
            .or_else(|| {
                if idx + 1 == blocks.len() {
                    index
                        .duration_ns
                        .checked_sub(block.pts_ns)
                        .filter(|&d| d > 0)
                } else {
                    None
                }
            })
            .unwrap_or(default_dur_ns);
        let rel_us = (block.pts_ns.saturating_sub(first_ns) + 500) / 1_000;
        let dur_us = ((dur_ns + 500) / 1_000).max(1);
        let dur_ms = ((dur_ns + 500_000) / 1_000_000).max(1);
        tick_pts.push(rel_us);
        tick_durations.push(dur_us);
        durations_ms.push(dur_ms);
    }
    let distinct: BTreeSet<u64> = tick_durations.iter().copied().collect();
    let total_ticks_us = tick_pts
        .last()
        .zip(tick_durations.last())
        .map(|(&p, &d)| p + d)
        .unwrap_or(0);
    let duration_ms = ((total_ticks_us + 500) / 1_000)
        .max((index.duration_ns + 500_000) / 1_000_000)
        .max(1);

    let mut audio_tracks = Vec::new();
    for track in index.audio_tracks() {
        let first_audio_ns = index
            .track_frames(track.track_number)
            .iter()
            .map(|f| f.pts_ns)
            .min()
            .unwrap_or(0);
        audio_tracks.push(AudioTrackInfo {
            name: track.name.clone(),
            language: String::from_utf8_lossy(&track.language).to_string(),
            codec: track.codec_id.clone(),
            sample_rate: track.sample_rate,
            channels: track.channels,
            start_delay_ticks: first_audio_ns,
            start_delay_timescale: 1_000_000_000,
            start_delay_ms: (first_audio_ns + 500_000) / 1_000_000,
        });
    }

    let frames = tick_pts.len();
    let nominal_rate = if video.default_duration_ns > 0 {
        FrameRate::new(1_000_000_000, video.default_duration_ns as u32)
    } else if total_ticks_us > 0 && frames > 0 {
        FrameRate::new(
            (frames as u64).saturating_mul(1_000_000).min(u64::from(u32::MAX)) as u32,
            total_ticks_us.min(u64::from(u32::MAX)).max(1) as u32,
        )
    } else {
        FrameRate::whole(24)
    };
    let average_rate = if total_ticks_us > 0 && frames > 0 {
        FrameRate::new(
            (frames as u64).saturating_mul(1_000_000).min(u64::from(u32::MAX)) as u32,
            total_ticks_us.min(u64::from(u32::MAX)).max(1) as u32,
        )
    } else {
        nominal_rate
    };

    Ok(SourceTiming {
        container: "matroska".to_owned(),
        width: video.width,
        height: video.height,
        frames,
        variable_frame_rate: distinct.len() > 1,
        nominal_rate,
        average_rate,
        frame_duration_ms: durations_ms.first().copied().unwrap_or(0),
        distinct_frame_durations: distinct.len(),
        shortest_frame_ms: durations_ms.iter().copied().min().unwrap_or(0),
        longest_frame_ms: durations_ms.iter().copied().max().unwrap_or(0),
        duration_ms,
        start_delay_ticks: first_ns,
        start_delay_timescale: 1_000_000_000,
        start_delay_ms: (first_ns + 500_000) / 1_000_000,
        audio_tracks,
        tick_timescale: 1_000_000,
        tick_pts,
        tick_durations,
    })
}

/// How the source's pictures land on a constant frame rate.
#[derive(Debug, Clone)]
pub struct RatePlan {
    /// The number of pictures in the source.
    pub source_frames: usize,
    /// The number of pictures the locked file holds.
    pub output_frames: usize,
    /// How many source pictures are shown more than once.
    pub duplicated_frames: usize,
    /// How many source pictures are not shown at all.
    pub dropped_frames: usize,
    /// The length of the locked file in milliseconds.
    pub output_duration_ms: u64,
    /// The source picture every output picture comes from.
    pub mapping: Vec<usize>,
    /// What the lock does, in words.
    pub note: String,
}

/// Lock the source's pictures onto a constant frame rate.
///
/// Pictures that last longer than the target frame are held for another
/// frame, and pictures that last less than the target frame are left out.
/// The sound is untouched, so it stays lined up with the picture.
pub fn plan_constant_rate(timing: &SourceTiming, rate: FrameRate) -> R<RatePlan> {
    if timing.frames == 0 {
        return Err("premiere_ingest: the source holds no pictures".to_owned());
    }
    let source_timescale = u128::from(timing.tick_timescale.max(1));
    let rate_num = u128::from(rate.num.max(1));
    let rate_den = u128::from(rate.den.max(1));

    // The locked file runs until the last source picture has been shown.
    let end_tick = timing
        .tick_pts
        .last()
        .zip(timing.tick_durations.last())
        .map(|(pts, dur)| u128::from(pts + dur))
        .unwrap_or(0);
    let output_frames = ((end_tick * rate_num + source_timescale * rate_den - 1)
        / (source_timescale * rate_den))
        .max(1) as usize;

    let mut mapping = Vec::with_capacity(output_frames);
    let mut index = 0usize;
    for step in 0..output_frames {
        // The source picture on screen at the moment this output picture
        // starts, compared in exact fractions of a second.
        let moment = step as u128 * rate_den * source_timescale;
        while index + 1 < timing.tick_pts.len()
            && u128::from(timing.tick_pts[index + 1]) * rate_num <= moment
        {
            index += 1;
        }
        mapping.push(index);
    }

    let used: BTreeSet<usize> = mapping.iter().copied().collect();
    let duplicated = output_frames - used.len();
    let dropped = timing.frames - used.len();
    let output_duration_ms =
        ((output_frames as u128 * rate_den * 1_000 + rate_num - 1) / rate_num) as u64;

    let note = if timing.variable_frame_rate {
        format!(
            "The source holds {} different picture lengths; locking it to {} fps holds {} pictures, repeats {} and leaves {} out.",
            timing.distinct_frame_durations,
            rate.key(),
            output_frames,
            duplicated,
            dropped
        )
    } else if duplicated == 0 && dropped == 0 {
        format!(
            "The source already runs at {} fps; the lock changes nothing.",
            timing.average_rate.key()
        )
    } else {
        format!(
            "The source runs at {} fps; locking it to {} fps holds {} pictures, repeats {} and leaves {} out.",
            timing.average_rate.key(),
            rate.key(),
            output_frames,
            duplicated,
            dropped
        )
    };

    Ok(RatePlan {
        source_frames: timing.frames,
        output_frames,
        duplicated_frames: duplicated,
        dropped_frames: dropped,
        output_duration_ms,
        mapping,
        note,
    })
}
