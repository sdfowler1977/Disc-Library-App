//! The proxy media workflow and the GOP-aligned segment planner.
//!
//! Editing original media is expensive, so the product edits against a
//! proxy: a smaller, faster encode of the same material. The proxy media
//! profile describes that encode at runtime - picture size, frame rate,
//! keyframe layout, rate and codec - and the toggle mapper answers, for
//! every frame of the edited timeline, which media feeds the picture: the
//! original or the proxy, and which frame of that media it is. The mapping
//! is frame-accurate: every output frame lands on the exact source frame
//! the edit keeps, and when the two media run at different frame rates the
//! proxy frame is the one whose time interval contains the source frame's
//! own time, computed as exact rational arithmetic with no rounding drift.
//!
//! The finished render does not re-encode what it does not need to. The
//! segment planner walks the edited timeline against the source media's
//! keyframe layout and splits it into segments:
//!
//! - a run that starts on a keyframe and carries no effect streams through
//!   untouched;
//! - a run that starts mid-GOP re-encodes only from its first frame to the
//!   next keyframe, re-anchoring the cut at a random access point;
//! - an effect range re-encodes the frames it covers plus the tail of the
//!   GOP after the last affected frame, because the copied frames that
//!   follow reference pictures the re-encode replaced; the next keyframe
//!   is the first frame whose references all point at copied pictures.
//!
//! A cut whose two sides both land on keyframes is pure passthrough: zero
//! re-encoded frames. A mid-GOP trim re-encodes the smallest span that
//! makes the cut decodable, down to a single frame. Nothing caps the
//! number of segments, their length, or the size of the timeline: the plan
//! carries every segment the edit produces.
//!
//! Everything here is plain integer arithmetic over the standard library.
//! There is no unsafe code, no external program, no floating point, and no
//! setting baked into the module: every number arrives through the profile,
//! the media description, or the edit list at runtime.

use std::fmt;

/// A frame rate as an exact rational number of frames per second.
///
/// The rate is carried as a numerator and a denominator so that the
/// conversions between media of different rates stay exact: the time of
/// frame `n` is `n * den / num` seconds, and every frame lookup is a floor
/// of an exact rational product, never a floating point multiply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameRate {
    /// Frames per second, numerator.
    pub num: u32,
    /// Frames per second, denominator.
    pub den: u32,
}

impl FrameRate {
    /// Builds a rate; both parts must be greater than zero.
    pub fn new(num: u32, den: u32) -> Result<Self, String> {
        if num == 0 {
            return Err("the frame rate numerator must be greater than zero".to_string());
        }
        if den == 0 {
            return Err("the frame rate denominator must be greater than zero".to_string());
        }
        Ok(Self { num, den })
    }

    /// The frame of `self` whose time interval contains the time of
    /// `frame` measured at the `from` rate.
    ///
    /// The time of source frame `n` is `n * from.den / from.num` seconds.
    /// The frame of `self` that contains that instant is the floor of the
    /// exact rational `time * self.num / self.den`, computed in wider
    /// integers so the result carries no rounding drift. When the two rates
    /// are equal the answer is `frame` itself.
    pub fn containing_frame(&self, from: &FrameRate, frame: u64) -> Result<u64, String> {
        let numerator = (frame as u128)
            .checked_mul(from.den as u128)
            .and_then(|value| value.checked_mul(self.num as u128))
            .ok_or_else(|| "the frame time conversion overflows the exact product".to_string())?;
        let denominator = (from.num as u128)
            .checked_mul(self.den as u128)
            .ok_or_else(|| "the frame time conversion overflows the exact product".to_string())?;
        let value = numerator / denominator;
        if value > u64::MAX as u128 {
            return Err("the mapped frame index does not fit a frame index".to_string());
        }
        Ok(value as u64)
    }
}

/// The keyframe layout of a media file.
///
/// A GOP plan answers where the random access points sit. A regular plan
/// places a keyframe every `gop_size` frames starting at
/// `first_keyframe`; an explicit plan carries the measured keyframe
/// positions directly. Both are runtime data: the planner never invents a
/// keyframe position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GopPlan {
    /// Keyframes at `first_keyframe + k * gop_size` for every k >= 0.
    Regular {
        /// The number of frames between consecutive keyframes.
        gop_size: u64,
        /// The position of the first keyframe.
        first_keyframe: u64,
    },
    /// The measured keyframe positions, strictly increasing.
    Explicit(Vec<u64>),
}

impl GopPlan {
    /// Builds a regular plan; the GOP size must be greater than zero.
    pub fn new_regular(gop_size: u64, first_keyframe: u64) -> Result<Self, String> {
        if gop_size == 0 {
            return Err("the GOP size must be greater than zero".to_string());
        }
        Ok(Self::Regular {
            gop_size,
            first_keyframe,
        })
    }

    /// Builds an explicit plan from measured keyframe positions; the list
    /// must be strictly increasing.
    pub fn new_explicit(keyframes: Vec<u64>) -> Result<Self, String> {
        for pair in keyframes.windows(2) {
            if pair[1] <= pair[0] {
                return Err("the explicit keyframe list must be strictly increasing".to_string());
            }
        }
        Ok(Self::Explicit(keyframes))
    }

    /// Checks the plan against a media of `frame_count` frames: every
    /// explicit keyframe must sit inside the media.
    pub fn validate_against(&self, frame_count: u64) -> Result<(), String> {
        match self {
            Self::Regular { gop_size, .. } => {
                if *gop_size == 0 {
                    Err("the GOP size must be greater than zero".to_string())
                } else {
                    Ok(())
                }
            }
            Self::Explicit(keyframes) => {
                for pair in keyframes.windows(2) {
                    if pair[1] <= pair[0] {
                        return Err(
                            "the explicit keyframe list must be strictly increasing".to_string()
                        );
                    }
                }
                if let Some(&last) = keyframes.last() {
                    if last >= frame_count {
                        return Err(format!(
                            "the keyframe at frame {last} lies beyond the {frame_count} frame media"
                        ));
                    }
                }
                Ok(())
            }
        }
    }

    /// True when `frame` is itself a keyframe.
    pub fn is_keyframe(&self, frame: u64) -> bool {
        self.keyframe_at_or_before(frame) == Some(frame)
    }

    /// The last keyframe at or before `frame`, when one exists.
    pub fn keyframe_at_or_before(&self, frame: u64) -> Option<u64> {
        match self {
            Self::Regular {
                gop_size,
                first_keyframe,
            } => {
                if frame < *first_keyframe {
                    None
                } else {
                    let offset = (frame - first_keyframe) / gop_size;
                    first_keyframe.checked_add(offset.checked_mul(*gop_size)?)
                }
            }
            Self::Explicit(keyframes) => {
                let index = keyframes.partition_point(|key| *key <= frame);
                if index == 0 {
                    None
                } else {
                    Some(keyframes[index - 1])
                }
            }
        }
    }

    /// The first keyframe strictly after `frame`, when one exists.
    pub fn next_keyframe_after(&self, frame: u64) -> Option<u64> {
        match self {
            Self::Regular {
                gop_size,
                first_keyframe,
            } => {
                if frame < *first_keyframe {
                    Some(*first_keyframe)
                } else {
                    let offset = (frame - first_keyframe) / gop_size;
                    first_keyframe.checked_add(offset.checked_add(1)?.checked_mul(*gop_size)?)
                }
            }
            Self::Explicit(keyframes) => {
                let index = keyframes.partition_point(|key| *key <= frame);
                keyframes.get(index).copied()
            }
        }
    }

    /// The first keyframe at or after `frame`, when one exists.
    pub fn next_keyframe_at_or_after(&self, frame: u64) -> Option<u64> {
        match self {
            Self::Regular {
                gop_size,
                first_keyframe,
            } => {
                if frame <= *first_keyframe {
                    Some(*first_keyframe)
                } else {
                    let offset = (frame - first_keyframe - 1) / gop_size;
                    first_keyframe.checked_add(offset.checked_add(1)?.checked_mul(*gop_size)?)
                }
            }
            Self::Explicit(keyframes) => {
                let index = keyframes.partition_point(|key| *key < frame);
                keyframes.get(index).copied()
            }
        }
    }
}

/// The description of one original media file: how many frames it carries,
/// the rate they run at, and where its keyframes sit.
#[derive(Clone, Debug)]
pub struct SourceMedia {
    /// The neutral name the workflow carries for this media.
    pub label: String,
    /// The number of frames in the media.
    pub frame_count: u64,
    /// The rate the frames run at.
    pub rate: FrameRate,
    /// The keyframe layout of the media.
    pub gop: GopPlan,
}

impl SourceMedia {
    /// Builds the description; the frame count must be greater than zero
    /// and the keyframe plan must sit inside the media.
    pub fn new(
        label: impl Into<String>,
        frame_count: u64,
        rate: FrameRate,
        gop: GopPlan,
    ) -> Result<Self, String> {
        if frame_count == 0 {
            return Err("the media must carry at least one frame".to_string());
        }
        gop.validate_against(frame_count)?;
        Ok(Self {
            label: label.into(),
            frame_count,
            rate,
            gop,
        })
    }
}

/// The runtime-configurable profile of the proxy media.
///
/// Every value of the profile arrives at runtime: the profile is the encode
/// description the product builds from the user's settings, and the module
/// carries no default of its own. The frame rate and the keyframe layout
/// drive the toggle mapping; the picture size, rate and codec ride along so
/// the re-encode surface can encode the boundary spans with the same
/// description.
#[derive(Clone, Debug)]
pub struct ProxyProfile {
    /// The neutral name the workflow carries for this profile.
    pub label: String,
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// The rate the proxy frames run at.
    pub rate: FrameRate,
    /// The number of frames the proxy media carries.
    pub frame_count: u64,
    /// The keyframe layout of the proxy media.
    pub gop: GopPlan,
    /// The target rate in bits per second.
    pub bitrate_bps: u64,
    /// The neutral codec label of the proxy encode.
    pub codec: String,
}

impl ProxyProfile {
    /// Builds the profile; the picture size, the frame count and the rate
    /// must all be greater than zero and the keyframe plan must sit inside
    /// the proxy media.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        label: impl Into<String>,
        width: u32,
        height: u32,
        rate: FrameRate,
        frame_count: u64,
        gop: GopPlan,
        bitrate_bps: u64,
        codec: impl Into<String>,
    ) -> Result<Self, String> {
        if width == 0 {
            return Err("the proxy picture width must be greater than zero".to_string());
        }
        if height == 0 {
            return Err("the proxy picture height must be greater than zero".to_string());
        }
        if frame_count == 0 {
            return Err("the proxy media must carry at least one frame".to_string());
        }
        if bitrate_bps == 0 {
            return Err("the proxy rate must be greater than zero".to_string());
        }
        gop.validate_against(frame_count)?;
        Ok(Self {
            label: label.into(),
            width,
            height,
            rate,
            frame_count,
            gop,
            bitrate_bps,
            codec: codec.into(),
        })
    }
}

/// Which media a frame is served from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaSource {
    /// The frame comes from the original media.
    Original,
    /// The frame comes from the proxy media.
    Proxy,
}

impl fmt::Display for MediaSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Original => f.write_str("original"),
            Self::Proxy => f.write_str("proxy"),
        }
    }
}

/// One toggle of the original and proxy selection at an exact output frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToggleSwitch {
    /// The first output frame served by the new media.
    pub at_output_frame: u64,
    /// The media the switch selects.
    pub to: MediaSource,
}

/// The frame-accurate mapping of one output frame to its media.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameMapping {
    /// The position of the frame on the edited output timeline.
    pub output_frame: u64,
    /// The frame of the original media the output frame keeps.
    pub source_frame: u64,
    /// The media the frame is served from.
    pub media: MediaSource,
    /// The frame index inside the selected media.
    pub media_frame: u64,
}

/// The frame-accurate mapper between the edited output timeline and the
/// original and proxy media.
///
/// The mapper walks the edit list to find the source frame an output frame
/// keeps, applies the toggle switches to decide which media serves it, and
/// converts the source frame into the frame of that media. The conversion
/// is exact rational arithmetic: the proxy frame is the one whose time
/// interval contains the source frame's time, so a timeline that mixes
/// rates carries no cumulative rounding drift.
#[derive(Clone, Debug)]
pub struct ProxyToggleMapper {
    source: SourceMedia,
    proxy: ProxyProfile,
    keeps: Vec<KeptSpan>,
    initial: MediaSource,
    switches: Vec<ToggleSwitch>,
    span_ends: Vec<u64>,
}

impl ProxyToggleMapper {
    /// Builds the mapper. The switches must be strictly increasing and must
    /// sit inside the output timeline, and the proxy media must cover the
    /// latest source frame the edit keeps.
    pub fn new(
        source: SourceMedia,
        proxy: ProxyProfile,
        edit: &EditList,
        initial: MediaSource,
        switches: Vec<ToggleSwitch>,
    ) -> Result<Self, String> {
        for pair in switches.windows(2) {
            if pair[1].at_output_frame <= pair[0].at_output_frame {
                return Err("the toggle switches must be strictly increasing".to_string());
            }
        }
        let output_frames = edit.output_frames();
        for switch in &switches {
            if switch.at_output_frame >= output_frames {
                return Err(format!(
                    "the toggle switch at output frame {} lies beyond the {output_frames} frame timeline",
                    switch.at_output_frame
                ));
            }
        }
        let mut span_ends: Vec<u64> = Vec::with_capacity(edit.keeps.len());
        let mut running = 0u64;
        for keep in &edit.keeps {
            running += keep.end - keep.start;
            span_ends.push(running);
        }
        if let Some(&last_keep) = edit.keeps.last() {
            let latest = last_keep.end - 1;
            let proxy_frame = proxy.rate.containing_frame(&source.rate, latest)?;
            if proxy_frame >= proxy.frame_count {
                return Err(format!(
                    "the proxy media of {} frames does not cover source frame {latest}",
                    proxy.frame_count
                ));
            }
        }
        Ok(Self {
            source,
            proxy,
            keeps: edit.keeps.clone(),
            initial,
            switches,
            span_ends,
        })
    }

    /// The number of output frames the mapper covers.
    pub fn output_frames(&self) -> u64 {
        self.span_ends.last().copied().unwrap_or(0)
    }

    /// The media that serves `output_frame`.
    pub fn media_at(&self, output_frame: u64) -> Result<MediaSource, String> {
        let output_frames = self.output_frames();
        if output_frame >= output_frames {
            return Err(format!(
                "output frame {output_frame} lies beyond the {output_frames} frame timeline"
            ));
        }
        let index = self
            .switches
            .partition_point(|switch| switch.at_output_frame <= output_frame);
        if index == 0 {
            Ok(self.initial)
        } else {
            Ok(self.switches[index - 1].to)
        }
    }

    /// The full frame-accurate mapping of one output frame.
    pub fn map(&self, output_frame: u64) -> Result<FrameMapping, String> {
        let output_frames = self.output_frames();
        if output_frame >= output_frames {
            return Err(format!(
                "output frame {output_frame} lies beyond the {output_frames} frame timeline"
            ));
        }
        let index = self.span_ends.partition_point(|end| *end <= output_frame);
        let keep = &self.keeps[index];
        let span_start = if index == 0 {
            0
        } else {
            self.span_ends[index - 1]
        };
        let source_frame = keep.start + (output_frame - span_start);
        let media = {
            let switch_index = self
                .switches
                .partition_point(|switch| switch.at_output_frame <= output_frame);
            if switch_index == 0 {
                self.initial
            } else {
                self.switches[switch_index - 1].to
            }
        };
        let media_frame = match media {
            MediaSource::Original => source_frame,
            MediaSource::Proxy => {
                let proxy_frame = self
                    .proxy
                    .rate
                    .containing_frame(&self.source.rate, source_frame)?;
                if proxy_frame >= self.proxy.frame_count {
                    return Err(format!(
                        "the proxy media of {} frames does not cover source frame {source_frame}",
                        self.proxy.frame_count
                    ));
                }
                proxy_frame
            }
        };
        Ok(FrameMapping {
            output_frame,
            source_frame,
            media,
            media_frame,
        })
    }

    /// The mapping of every output frame in `[start, end)`.
    pub fn map_range(&self, start: u64, end: u64) -> Result<Vec<FrameMapping>, String> {
        let output_frames = self.output_frames();
        if start > end {
            return Err("the mapping range start lies after its end".to_string());
        }
        if end > output_frames {
            return Err(format!(
                "the mapping range end {end} lies beyond the {output_frames} frame timeline"
            ));
        }
        let mut mappings = Vec::new();
        for frame in start..end {
            mappings.push(self.map(frame)?);
        }
        Ok(mappings)
    }
}

/// One run of source frames the edit keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeptSpan {
    /// The first kept source frame.
    pub start: u64,
    /// The first source frame after the run; the span is
    /// `[start, end)`.
    pub end: u64,
}

/// One effect range of the edit: the frames it covers carry the effect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffectRange {
    /// The first frame the effect covers.
    pub start: u64,
    /// The first frame after the effect; the range is `[start, end)`.
    pub end: u64,
    /// The neutral name of the effect.
    pub label: String,
}

/// The edit list: the runs of source frames the timeline keeps, and the
/// effect ranges the render must apply.
///
/// The keeps describe cuts and trims: removing a run leaves the kept runs
/// around it. Adjacent keeps merge, so the list always carries the smallest
/// set of runs the timeline produces.
#[derive(Clone, Debug)]
pub struct EditList {
    /// The kept source runs, ascending and disjoint.
    pub keeps: Vec<KeptSpan>,
    /// The effect ranges, ordered by their start.
    pub effects: Vec<EffectRange>,
}

impl EditList {
    /// Builds the edit list. Every kept run and every effect range must sit
    /// inside the media with a positive length, and the kept runs must not
    /// overlap; adjacent runs merge into one.
    pub fn new(
        source: &SourceMedia,
        keeps: Vec<KeptSpan>,
        effects: Vec<EffectRange>,
    ) -> Result<Self, String> {
        let frame_count = source.frame_count;
        let mut sorted = keeps;
        sorted.sort_by_key(|keep| keep.start);
        let mut merged: Vec<KeptSpan> = Vec::with_capacity(sorted.len());
        for keep in sorted {
            if keep.start >= keep.end {
                return Err(format!(
                    "the kept run [{}, {}) has no frames",
                    keep.start, keep.end
                ));
            }
            if keep.end > frame_count {
                return Err(format!(
                    "the kept run ending at frame {} lies beyond the {frame_count} frame media",
                    keep.end
                ));
            }
            if let Some(last) = merged.last_mut() {
                if keep.start < last.end {
                    return Err(format!(
                        "the kept runs [{}, {}) and [{}, {}) overlap",
                        last.start, last.end, keep.start, keep.end
                    ));
                }
                if keep.start == last.end {
                    last.end = keep.end;
                    continue;
                }
            }
            merged.push(keep);
        }
        let mut sorted_effects = effects;
        for effect in &sorted_effects {
            if effect.start >= effect.end {
                return Err(format!(
                    "the effect range [{}, {}) has no frames",
                    effect.start, effect.end
                ));
            }
            if effect.end > frame_count {
                return Err(format!(
                    "the effect range ending at frame {} lies beyond the {frame_count} frame media",
                    effect.end
                ));
            }
        }
        sorted_effects.sort_by(|a, b| a.start.cmp(&b.start).then(a.end.cmp(&b.end)));
        Ok(Self {
            keeps: merged,
            effects: sorted_effects,
        })
    }

    /// The edit list that keeps the whole media.
    pub fn full(source: &SourceMedia) -> Self {
        Self {
            keeps: vec![KeptSpan {
                start: 0,
                end: source.frame_count,
            }],
            effects: Vec::new(),
        }
    }

    /// The edit list of one trim that keeps the run
    /// `[in_point, out_point)`.
    pub fn trimmed(source: &SourceMedia, in_point: u64, out_point: u64) -> Result<Self, String> {
        Self::new(
            source,
            vec![KeptSpan {
                start: in_point,
                end: out_point,
            }],
            Vec::new(),
        )
    }

    /// Adds an effect range; the range must sit inside the media with a
    /// positive length.
    pub fn add_effect(
        &mut self,
        source: &SourceMedia,
        start: u64,
        end: u64,
        label: impl Into<String>,
    ) -> Result<(), String> {
        if start >= end {
            return Err(format!("the effect range [{start}, {end}) has no frames"));
        }
        if end > source.frame_count {
            return Err(format!(
                "the effect range ending at frame {end} lies beyond the {} frame media",
                source.frame_count
            ));
        }
        self.effects.push(EffectRange {
            start,
            end,
            label: label.into(),
        });
        self.effects
            .sort_by(|a, b| a.start.cmp(&b.start).then(a.end.cmp(&b.end)));
        Ok(())
    }

    /// The number of output frames the edit list produces.
    pub fn output_frames(&self) -> u64 {
        self.keeps.iter().map(|keep| keep.end - keep.start).sum()
    }
}

/// Why a run of frames is re-encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReencodeReason {
    /// A kept run starts mid-GOP; the run re-encodes from its first frame
    /// to the next keyframe so the cut lands on a random access point.
    BoundaryAnchor,
    /// An effect range covers the frames, and the frames after the last
    /// affected frame re-encode up to the next keyframe so the copied
    /// frames reference re-encoded pictures.
    EffectCoverage,
}

impl fmt::Display for ReencodeReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BoundaryAnchor => f.write_str("boundary anchor"),
            Self::EffectCoverage => f.write_str("effect coverage"),
        }
    }
}

/// The treatment one run of source frames receives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Treatment {
    /// The frames stream through untouched.
    Passthrough,
    /// The frames re-encode; the reasons carry every cause and are never
    /// empty.
    Reencode {
        /// The causes of the re-encode, in canonical order.
        reasons: Vec<ReencodeReason>,
    },
}

/// The frames inside a planned segment that carry an effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EffectSpan {
    /// The first frame that carries the effect.
    pub start: u64,
    /// The first frame after the effect; the span is `[start, end)`.
    pub end: u64,
}

/// One planned segment of the render.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedSegment {
    /// The first source frame of the segment.
    pub source_start: u64,
    /// The first source frame after the segment; the segment is
    /// `[source_start, source_end)`.
    pub source_end: u64,
    /// How the segment is rendered.
    pub treatment: Treatment,
    /// The effect frames the segment carries, in order.
    pub effect_ranges: Vec<EffectSpan>,
}

/// The complete render plan: every segment of the edited timeline with its
/// treatment.
#[derive(Clone, Debug)]
pub struct SegmentPlan {
    /// The segments, in timeline order, tiling the kept frames exactly.
    pub segments: Vec<PlannedSegment>,
    /// The total number of kept output frames.
    pub output_frames: u64,
    /// The frames that stream through untouched.
    pub passthrough_frames: u64,
    /// The frames that re-encode.
    pub reencode_frames: u64,
}

impl SegmentPlan {
    /// A single-line, deterministic record of the plan.
    pub fn receipt(&self) -> String {
        format!(
            "segment plan: {} segments, {} output frames, {} passthrough frames, {} re-encode frames",
            self.segments.len(),
            self.output_frames,
            self.passthrough_frames,
            self.reencode_frames
        )
    }
}

/// One re-encode region inside a kept run, before regions are merged.
struct ReencodeRegion {
    start: u64,
    end: u64,
    boundary: bool,
    effect: bool,
    effects: Vec<(u64, u64)>,
}

/// Plans the render of one edited timeline.
///
/// The planner walks the kept runs against the source keyframe layout. A
/// run that starts on a keyframe streams through; a run that starts mid-GOP
/// re-encodes from its first frame to the next keyframe; an effect range
/// re-encodes the frames it covers plus the tail of the GOP after the last
/// affected frame, because the copied frames that follow reference pictures
/// the re-encode replaced. Overlapping and adjacent regions merge, and the
/// plan carries every segment the edit produces: nothing caps the number of
/// segments or their length.
pub fn plan_segments(source: &SourceMedia, edit: &EditList) -> SegmentPlan {
    let frame_count = source.frame_count;
    let gop = &source.gop;
    let mut segments: Vec<PlannedSegment> = Vec::new();
    let mut output_frames = 0u64;
    let mut passthrough_frames = 0u64;
    let mut reencode_frames = 0u64;

    for keep in &edit.keeps {
        let start = keep.start;
        let end = keep.end;
        output_frames += end - start;

        let mut regions: Vec<ReencodeRegion> = Vec::new();
        if start > 0 && !gop.is_keyframe(start) {
            let region_end = gop
                .next_keyframe_after(start)
                .unwrap_or(frame_count)
                .min(end);
            regions.push(ReencodeRegion {
                start,
                end: region_end,
                boundary: true,
                effect: false,
                effects: Vec::new(),
            });
        }
        for effect in &edit.effects {
            if effect.end <= start || effect.start >= end {
                continue;
            }
            let effect_start = effect.start.max(start);
            let effect_end = effect.end.min(end);
            let region_end = if effect_end < end {
                gop.next_keyframe_at_or_after(effect_end)
                    .unwrap_or(frame_count)
                    .min(end)
            } else {
                effect_end
            };
            regions.push(ReencodeRegion {
                start: effect_start,
                end: region_end,
                boundary: false,
                effect: true,
                effects: vec![(effect_start, effect_end)],
            });
        }

        regions.sort_by_key(|region| region.start);
        let mut merged: Vec<ReencodeRegion> = Vec::with_capacity(regions.len());
        for region in regions {
            if let Some(last) = merged.last_mut() {
                if region.start <= last.end {
                    last.end = last.end.max(region.end);
                    last.boundary |= region.boundary;
                    last.effect |= region.effect;
                    last.effects.extend(region.effects);
                    continue;
                }
            }
            merged.push(region);
        }

        let mut position = start;
        for region in &merged {
            let region_start = region.start.max(position);
            let region_end = region.end.min(end);
            if region_start > position {
                segments.push(PlannedSegment {
                    source_start: position,
                    source_end: region_start,
                    treatment: Treatment::Passthrough,
                    effect_ranges: Vec::new(),
                });
                passthrough_frames += region_start - position;
            }
            let mut reasons = Vec::new();
            if region.boundary {
                reasons.push(ReencodeReason::BoundaryAnchor);
            }
            if region.effect {
                reasons.push(ReencodeReason::EffectCoverage);
            }
            let effect_ranges: Vec<EffectSpan> = region
                .effects
                .iter()
                .filter(|(from, to)| *from < region_end && *to > region_start)
                .map(|(from, to)| EffectSpan {
                    start: (*from).max(region_start),
                    end: (*to).min(region_end),
                })
                .collect();
            segments.push(PlannedSegment {
                source_start: region_start,
                source_end: region_end,
                treatment: Treatment::Reencode { reasons },
                effect_ranges,
            });
            reencode_frames += region_end - region_start;
            position = region_end;
        }
        if position < end {
            segments.push(PlannedSegment {
                source_start: position,
                source_end: end,
                treatment: Treatment::Passthrough,
                effect_ranges: Vec::new(),
            });
            passthrough_frames += end - position;
        }
    }

    SegmentPlan {
        segments,
        output_frames,
        passthrough_frames,
        reencode_frames,
    }
}

/// The proxy media workflow: one original media, its proxy profile, and the
/// edit list, tying the toggle mapper and the render planner together.
#[derive(Clone, Debug)]
pub struct ProxyWorkflow {
    source: SourceMedia,
    proxy: ProxyProfile,
    edit: EditList,
}

impl ProxyWorkflow {
    /// Assembles the workflow from validated members.
    pub fn new(source: SourceMedia, proxy: ProxyProfile, edit: EditList) -> Self {
        Self {
            source,
            proxy,
            edit,
        }
    }

    /// The original media description.
    pub fn source(&self) -> &SourceMedia {
        &self.source
    }

    /// The proxy media profile.
    pub fn proxy(&self) -> &ProxyProfile {
        &self.proxy
    }

    /// The edit list.
    pub fn edit(&self) -> &EditList {
        &self.edit
    }

    /// Builds the toggle mapper for the workflow.
    pub fn toggle_mapper(
        &self,
        initial: MediaSource,
        switches: &[ToggleSwitch],
    ) -> Result<ProxyToggleMapper, String> {
        ProxyToggleMapper::new(
            self.source.clone(),
            self.proxy.clone(),
            &self.edit,
            initial,
            switches.to_vec(),
        )
    }

    /// Plans the render of the workflow's edit list.
    pub fn render_plan(&self) -> SegmentPlan {
        plan_segments(&self.source, &self.edit)
    }
}
