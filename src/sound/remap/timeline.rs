//! Presentation boundaries for one edit. The last boundary is the end of
//! the last picture, including its own duration. It is never another picture.
use super::{reduce_ratio, Options, TimedPacket, VideoContainer};
use crate::footage::PrecisionHeader;
use disc_library::time_remap::{Direction, FrameSample, RampLayout, RampSegment, SourceMoment};
use std::borrow::Cow;
use std::ops::Range;

const NS: u64 = 1_000_000_000;

#[derive(Clone, Copy, Debug)]
pub(super) struct FrameRate(u32, u32);

impl FrameRate {
    pub(super) fn new((n, d): (u32, u32)) -> Result<Self, String> {
        if n == 0 || d == 0 || u64::from(n) > NS * u64::from(d) {
            return Err("Invalid frame rate for the nanosecond presentation clock".into());
        }
        let (n, d) = reduce_ratio(n, d);
        Ok(Self(n, d))
    }

    fn boundary(self, index: usize) -> Result<u64, String> {
        let ticks = index as u128 * u128::from(self.1) * u128::from(NS);
        u64::try_from((ticks + u128::from(self.0 / 2)) / u128::from(self.0))
            .map_err(|_| "Output duration overflow".into())
    }

    fn seconds(self, index: usize) -> f64 {
        index as f64 * f64::from(self.1) / f64::from(self.0)
    }

    fn count(self, end_ns: u64) -> Result<usize, String> {
        // Count only starts whose rounded cumulative timestamp precedes
        // the end. A rounded 1001/30000 boundary must not add a picture.
        let numerator = (u128::from(end_ns) * 2 - 1) * u128::from(self.0);
        let denominator = 2 * u128::from(NS) * u128::from(self.1);
        usize::try_from(numerator.div_ceil(denominator))
            .map_err(|_| "Output duration overflow".into())
    }

    fn average(count: usize, end_ns: u64) -> Result<Self, String> {
        // Only encoders need this nominal rate. Muxing uses actual boundaries.
        let mut n = count as u128 * u128::from(NS);
        let mut d = u128::from(end_ns);
        let (mut a, mut b) = (n, d);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        n /= a;
        d /= a;
        let scale = n.max(d).div_ceil(u128::from(u32::MAX));
        let n = ((n + scale / 2) / scale) as u32;
        let d = ((d + scale / 2) / scale) as u32;
        Self::new((n, d))
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Timing {
    Preserve,
    Constant(FrameRate),
}

pub(super) struct Timeline {
    pub layout: RampLayout,
    pub source_duration: f64,
    pub samples: Vec<FrameSample>,
    pub timing: Timing,
    pub rate: (u32, u32),
    boundaries: Vec<u64>,
}

fn nanos(seconds: f64) -> Result<u64, String> {
    let value = (seconds * NS as f64).round();
    if !value.is_finite() || value < 0.0 || value >= u64::MAX as f64 {
        return Err("Output duration overflow".into());
    }
    Ok(value as u64)
}

/// At a cut the outgoing piece ends just before the incoming one starts.
/// The layout's inverse includes both endpoints for interactive seeking.
pub(super) fn moment(layout: &RampLayout, at: f64) -> Result<SourceMoment, String> {
    layout
        .source_at(at.next_up())
        .ok_or_else(|| "Missing source time on the edit timeline".into())
}

fn budget(bytes: u128, limit: Option<u64>) -> Result<(), String> {
    if let Some(ceiling) = limit {
        if bytes > u128::from(ceiling) {
            return Err(format!("Frame timeline exceeds the current memory budget ({bytes} bytes required, ceiling {ceiling} bytes)"));
        }
    }
    Ok(())
}

fn source_boundaries(
    header: &PrecisionHeader,
    rate: FrameRate,
    limit: Option<u64>,
) -> Result<Cow<'_, [u64]>, String> {
    let len = header
        .frame_count
        .checked_add(1)
        .ok_or("Source picture count overflow")?;
    budget(len as u128 * size_of::<u64>() as u128, limit)?;
    if let Some(pts) = header.presentation_ns() {
        if pts.len() != len || pts[0] != 0 || pts.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err("Source presentation times must start at zero and increase through the final frame end".into());
        }
        return Ok(Cow::Borrowed(pts));
    }
    let mut pts = Vec::new();
    pts.try_reserve_exact(len)
        .map_err(|_| "Cannot allocate the source picture clock")?;
    for index in 0..len {
        pts.push(rate.boundary(index)?);
    }
    Ok(Cow::Owned(pts))
}

fn picture_range(pts: &[u64], segment: RampSegment) -> Result<Range<usize>, String> {
    let start = nanos(segment.source_start())?;
    let end = nanos(segment.source_end())?;
    let first = pts
        .partition_point(|&t| t <= start)
        .saturating_sub(1)
        .min(pts.len() - 2);
    if matches!(segment, RampSegment::Hold { .. }) {
        let frame = nearest_picture(pts, first, start);
        return Ok(frame..frame + 1);
    }
    if end <= start || end > pts[pts.len() - 1] {
        return Err("Source interval cannot be represented on the presentation clock".into());
    }
    Ok(first..pts.partition_point(|&t| t < end))
}

fn nearest_picture(pts: &[u64], frame: usize, at: u64) -> usize {
    if frame + 2 < pts.len() && at.abs_diff(pts[frame + 1]) <= at.abs_diff(pts[frame]) {
        frame + 1
    } else {
        frame
    }
}

/// A reverse frame occupies (start, end], so an exact source boundary
/// selects the preceding interval. This includes the very first picture
/// at the end of a reversed clip without repeating its last picture.
fn bracket(pts: &[u64], moment: SourceMoment) -> Result<(usize, usize, f64), String> {
    let at = nanos(moment.source_time)?.min(pts[pts.len() - 1]);
    let last = pts.len() - 2;
    let reverse = moment.direction == Direction::Reverse;
    let index = pts
        .partition_point(|&t| t < at || (!reverse && t == at))
        .saturating_sub(1)
        .min(last);
    if moment.held {
        let held = nearest_picture(pts, index, at);
        return Ok((held, held, 0.0));
    }
    let (next, elapsed) = if reverse {
        (index.saturating_sub(1), pts[index + 1] - at)
    } else {
        ((index + 1).min(last), at - pts[index])
    };
    let fraction = if next == index {
        0.0
    } else {
        elapsed as f64 / (pts[index + 1] - pts[index]) as f64
    };
    Ok((index, next, fraction))
}

impl Timeline {
    pub fn build(
        header: &PrecisionHeader,
        options: &Options,
        container: VideoContainer,
        limit: Option<u64>,
    ) -> Result<Self, String> {
        if header.frame_count == 0 {
            return Err("Time remap requires video".into());
        }
        let source_rate = FrameRate::new(header.fps)?;
        let source = source_boundaries(header, source_rate, limit)?;
        let source_end = source[header.frame_count];
        // Restore the exact rational duration when the measured terminal
        // boundary is its nearest nanosecond, including fractional-rate media.
        let source_duration = if source_rate.boundary(header.frame_count)? == source_end {
            source_rate.seconds(header.frame_count)
        } else {
            source_end as f64 / NS as f64
        };
        let layout = options.layout(source_duration)?;
        let end_ns = nanos(layout.output_duration())?;
        if end_ns == 0 {
            return Err("Output duration is below one nanosecond".into());
        }
        let timing = options.timing.unwrap_or(Timing::Constant(source_rate));
        let pieces = layout.layout_segments();
        let count = match timing {
            Timing::Constant(rate) => rate.count(end_ns)?,
            Timing::Preserve => pieces.iter().try_fold(0usize, |count, &(_, _, segment)| {
                count
                    .checked_add(picture_range(&source, segment)?.len())
                    .ok_or_else(|| "Output duration overflow".to_string())
            })?,
        };
        let per_frame = size_of::<FrameSample>() + size_of::<u64>();
        budget(
            count as u128 * per_frame as u128
                + (source.len() as u128 + 1) * size_of::<u64>() as u128,
            limit,
        )?;
        let mut samples = Vec::new();
        let mut boundaries = Vec::new();
        samples
            .try_reserve_exact(count)
            .map_err(|_| "Cannot allocate the frame timeline")?;
        boundaries
            .try_reserve_exact(count.checked_add(1).ok_or("Output duration overflow")?)
            .map_err(|_| "Cannot allocate the presentation clock")?;
        let rate = match timing {
            Timing::Constant(rate) => {
                for index in 0..count {
                    let output_time = rate.seconds(index);
                    let point = moment(&layout, output_time)?;
                    let (frame, next, fraction) = bracket(&source, point)?;
                    samples.push(FrameSample {
                        output_index: index as u64,
                        output_time,
                        source_time: point.source_time,
                        source_frame: frame as u64,
                        next_source_frame: next as u64,
                        fraction,
                        direction: point.direction,
                    });
                    boundaries.push(rate.boundary(index)?);
                }
                boundaries.push(rate.boundary(count)?);
                rate
            }
            Timing::Preserve => {
                for (base, length, segment) in pieces {
                    let range = picture_range(&source, segment)?;
                    for offset in 0..range.len() {
                        // Invert each *source interval* in its own layout
                        // piece. Endpoints shared by cuts/holds can map to
                        // more than one output time.
                        let (frame, source_time, output_time, direction) = match segment {
                            RampSegment::Hold { at, .. } => {
                                (range.start, at, base, Direction::Forward)
                            }
                            RampSegment::Play {
                                start,
                                end,
                                direction,
                                profile,
                            } => {
                                let reverse = direction == Direction::Reverse;
                                let frame = if reverse {
                                    range.end - 1 - offset
                                } else {
                                    range.start + offset
                                };
                                let edge = source[frame + usize::from(reverse)];
                                let at = if offset == 0 {
                                    if reverse {
                                        end
                                    } else {
                                        start
                                    }
                                } else {
                                    edge as f64 / NS as f64
                                };
                                let place = ((at - start) / (end - start)).clamp(0.0, 1.0);
                                let share = profile.integral(0.0, place) / profile.mean();
                                let elapsed = if reverse { 1.0 - share } else { share };
                                (frame, at, base + length * elapsed, direction)
                            }
                        };
                        samples.push(FrameSample {
                            output_index: samples.len() as u64,
                            output_time,
                            source_time,
                            source_frame: frame as u64,
                            next_source_frame: frame as u64,
                            fraction: 0.0,
                            direction,
                        });
                        boundaries.push(nanos(output_time)?);
                    }
                }
                boundaries.push(end_ns);
                if boundaries.windows(2).any(|p| p[0] >= p[1]) {
                    return Err(
                        "Retimed frame duration is below the nanosecond clock resolution".into(),
                    );
                }
                let rate = if source_rate.boundary(count)? == end_ns {
                    source_rate
                } else {
                    FrameRate::average(count, end_ns)?
                };
                if container == VideoContainer::Avi
                    && boundaries
                        .iter()
                        .enumerate()
                        .any(|(index, &pts)| rate.boundary(index) != Ok(pts))
                {
                    return Err("AVI cannot preserve variable frame durations. Choose MOV, MP4 or MKV, or request cfr: true".into());
                }
                rate
            }
        };
        Ok(Self {
            layout,
            source_duration,
            samples,
            timing,
            rate: (rate.0, rate.1),
            boundaries,
        })
    }

    pub fn table_bytes(&self) -> u128 {
        self.samples.len() as u128 * size_of::<FrameSample>() as u128
            + self.boundaries.len() as u128 * size_of::<u64>() as u128
    }

    pub fn start_ns(&self, index: usize) -> u64 {
        self.boundaries[index]
    }

    pub fn duration_ns(&self, index: usize) -> u64 {
        self.boundaries[index + 1] - self.boundaries[index]
    }

    pub fn packet<'a>(&self, index: usize, data: &'a [u8], keyframe: bool) -> TimedPacket<'a> {
        TimedPacket {
            data,
            pts_ns: self.start_ns(index),
            duration_ns: self.duration_ns(index),
            keyframe,
        }
    }

    /// Use a common exact media timescale for all presentation boundaries.
    /// ISO BMFF sample deltas are unsigned 32-bit values even for wide tracks.
    pub fn mp4_clock(&self) -> Result<((u32, u32), Option<Vec<u32>>), String> {
        if let Timing::Constant(rate) = self.timing {
            return Ok(((rate.0, rate.1), None));
        }
        let tick_ns = self.boundaries.iter().fold(NS, |mut a, &time| {
            let mut b = time;
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        });
        let mut durations = Vec::new();
        durations
            .try_reserve_exact(self.samples.len())
            .map_err(|_| "Cannot allocate picture durations")?;
        for pair in self.boundaries.windows(2) {
            durations.push(u32::try_from((pair[1] - pair[0]) / tick_ns).map_err(|_| {
                "Frame duration exceeds the exact MP4 media clock. Choose Matroska for this edit"
            })?);
        }
        Ok((((NS / tick_ns) as u32, durations[0]), Some(durations)))
    }
}
