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
//! The proxy media file generation writes the real stream bytes: every
//! frame of the source is downscaled to the proxy picture size by an
//! integer box filter and encoded into the proxy stream by an integer
//! discrete cosine transform whose coefficients are quantized against the
//! target rate and coded with a run-length table, keyframes following the
//! profile's own keyframe layout and the frames between them predicting
//! from the reconstructed picture before them. The frames are encoded
//! across worker threads, put back together in frame order, written to
//! disk as a self-describing file, and the file is read back and verified
//! against its own digest before the workflow carries it. The worker
//! count, the keyframe layout and the target rate are runtime settings:
//! nothing caps them, and a value the work does not fill simply leaves its
//! workers idle.
//!
//! Everything here is plain integer arithmetic over the standard library.
//! There is no unsafe code, no external program, and no floating point. No
//! setting is baked into the module: every number that steers the work -
//! the picture size, the frame rate, the keyframe layout, the target rate
//! and the worker count - arrives through the profile, the media
//! description, the edit list, or the file settings at runtime. The
//! constants that remain inside the module belong to the format itself:
//! the scale of the discrete cosine table, the size of the transform
//! blocks, and the coding tables.

use std::fmt;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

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
        let index = self
            .span_ends
            .partition_point(|end| *end <= output_frame);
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
                let proxy_frame =
                    self.proxy.rate.containing_frame(&self.source.rate, source_frame)?;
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
    pub fn trimmed(
        source: &SourceMedia,
        in_point: u64,
        out_point: u64,
    ) -> Result<Self, String> {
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
        Self { source, proxy, edit }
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

// ---------------------------------------------------------------------------
// The proxy media file
// ---------------------------------------------------------------------------

/// One frame of the original media, as luma bytes.
#[derive(Clone, Debug)]
pub struct SourceFrame {
    /// The width of the picture in pixels.
    pub width: u32,
    /// The height of the picture in pixels.
    pub height: u32,
    /// The luma of the picture, row by row, one byte per pixel.
    pub data: Vec<u8>,
}

impl SourceFrame {
    /// The frame of the given picture; the bytes must number the pixels.
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self, String> {
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(|| "the picture of a source frame overflows the pixel count".to_string())?;
        if pixels != data.len() as u64 {
            return Err(format!(
                "the source frame carries {pixels} pixels and {} bytes",
                data.len()
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }
}

/// The settings of one proxy media file generation.
///
/// The worker count is a runtime setting and nothing caps it: zero takes the
/// worker count of the machine itself, and any other count is honored. A
/// count the work does not fill simply leaves its workers idle, and the
/// keyframe layout and the target rate ride along in the proxy profile,
/// where they are equally uncapped.
#[derive(Clone, Debug)]
pub struct ProxyFileSettings {
    /// The file the proxy media is written to.
    pub path: PathBuf,
    /// The number of worker threads that encode the frames. Zero takes the
    /// worker count of the machine itself.
    pub workers: usize,
}

impl ProxyFileSettings {
    /// The settings of a generation: the file and the worker count.
    pub fn new(path: impl Into<PathBuf>, workers: usize) -> Self {
        ProxyFileSettings {
            path: path.into(),
            workers,
        }
    }
}

/// A proxy media file: the real stream bytes on disk, read back and
/// verified.
///
/// The file carries every frame of the proxy media, each one downscaled to
/// the proxy picture size and encoded by the integer discrete cosine
/// transform below. The file is self-describing: its header carries the
/// picture size, the frame rate, the keyframe layout, the neutral label of
/// the media and the neutral codec label, the length of the payload, and
/// the digest of the payload. Reading a file verifies the digest and every
/// frame record before any frame is decoded.
pub struct ProxyMedia {
    path: PathBuf,
    width: u32,
    height: u32,
    rate: FrameRate,
    frame_count: u64,
    gop: GopPlan,
    label: String,
    codec: String,
    file_bytes: u64,
    digest: [u8; 32],
    frame_offsets: Vec<usize>,
    payload: Vec<u8>,
}

impl fmt::Debug for ProxyMedia {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "the proxy media file {} at {} by {} with {} frames over {} bytes",
            self.label,
            self.width,
            self.height,
            self.frame_count,
            self.file_bytes
        )
    }
}

impl ProxyMedia {
    /// Generates the proxy media file for one proxy profile.
    ///
    /// Every frame is downscaled to the proxy picture size by the integer
    /// box filter and encoded into the proxy stream; the frames are encoded
    /// across worker threads, put back together in frame order, written to
    /// `settings.path`, and the file is read back and verified - against
    /// its own digest, against the profile it was generated from, and
    /// record by record - before it is returned.
    pub fn generate(
        proxy: &ProxyProfile,
        frames: &[SourceFrame],
        settings: &ProxyFileSettings,
    ) -> Result<ProxyMedia, String> {
        if frames.len() as u64 != proxy.frame_count {
            return Err(format!(
                "the proxy media generation holds {} frames and the profile carries {}",
                frames.len(),
                proxy.frame_count
            ));
        }
        let source_width = frames[0].width;
        let source_height = frames[0].height;
        if source_width == 0 || source_height == 0 {
            return Err("the source frames carry a picture with no pixels".to_string());
        }
        for frame in frames {
            if frame.width != source_width || frame.height != source_height {
                return Err(
                    "the frames of one media do not all carry the same picture size".to_string()
                );
            }
        }
        // The proxy picture is the profile's: every source frame is
        // downscaled to it before it is encoded.
        let width = proxy.width;
        let height = proxy.height;
        // The bits one frame may spend at the target rate: the rate is an
        // exact rational, so the budget is an exact rational product.
        let bits_per_frame = (proxy.bitrate_bps as u128) * u128::from(proxy.rate.den)
            / u128::from(proxy.rate.num);

        let chunks = chunk_bounds(&proxy.gop, proxy.frame_count);
        let encoded = encode_chunks(
            frames,
            width,
            height,
            &proxy.gop,
            &chunks,
            bits_per_frame,
            settings.workers,
        )?;
        if encoded.len() as u64 != proxy.frame_count {
            return Err(format!(
                "the proxy media generation encoded {} frames and the profile carries {}",
                encoded.len(),
                proxy.frame_count
            ));
        }

        let mut payload = Vec::new();
        for frame in &encoded {
            let mut record = Vec::with_capacity(1 + 16 + frame.bytes.len());
            record.push(if frame.keyframe { 1u8 } else { 0u8 });
            record.extend_from_slice(&frame.quantizer.to_le_bytes());
            record.extend_from_slice(&frame.bytes);
            payload.extend_from_slice(&(record.len() as u32).to_le_bytes());
            payload.extend_from_slice(&record);
        }
        let digest = sha256(&payload);

        let mut header = Vec::new();
        header.extend_from_slice(&PROXY_MEDIA_MAGIC);
        header.extend_from_slice(&PROXY_MEDIA_VERSION.to_le_bytes());
        header.extend_from_slice(&width.to_le_bytes());
        header.extend_from_slice(&height.to_le_bytes());
        header.extend_from_slice(&proxy.rate.num.to_le_bytes());
        header.extend_from_slice(&proxy.rate.den.to_le_bytes());
        header.extend_from_slice(&proxy.frame_count.to_le_bytes());
        match &proxy.gop {
            GopPlan::Regular {
                gop_size,
                first_keyframe,
            } => {
                header.push(0);
                header.extend_from_slice(&gop_size.to_le_bytes());
                header.extend_from_slice(&first_keyframe.to_le_bytes());
            }
            GopPlan::Explicit(keyframes) => {
                header.push(1);
                header.extend_from_slice(&(keyframes.len() as u32).to_le_bytes());
                for keyframe in keyframes {
                    header.extend_from_slice(&keyframe.to_le_bytes());
                }
            }
        }
        push_label(&mut header, &proxy.label);
        push_label(&mut header, &proxy.codec);
        header.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        header.extend_from_slice(&digest);

        if let Some(parent) = settings.path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|error| {
                    format!(
                        "the directory of the proxy media file {} could not be made: {error}",
                        settings.path.display()
                    )
                })?;
            }
        }
        let mut file = File::create(&settings.path).map_err(|error| {
            format!(
                "the proxy media file {} could not be created: {error}",
                settings.path.display()
            )
        })?;
        file.write_all(&header).and_then(|()| file.write_all(&payload)).and_then(|()| file.sync_all()).map_err(|error| {
            format!(
                "the proxy media file {} could not be written: {error}",
                settings.path.display()
            )
        })?;
        drop(file);

        // The file is verified against what was generated: the digest of
        // the payload, and every field of the header against the profile.
        let media = ProxyMedia::read(&settings.path)?;
        if media.digest != digest {
            return Err(
                "the proxy media file read back carries a digest other than the one written"
                    .to_string(),
            );
        }
        if media.width != width || media.height != height || media.rate != proxy.rate {
            return Err(
                "the proxy media file read back carries a picture or a rate other than the profile's"
                    .to_string(),
            );
        }
        if media.frame_count != proxy.frame_count || media.gop != proxy.gop {
            return Err(
                "the proxy media file read back carries a frame count or a keyframe layout other than the profile's"
                    .to_string(),
            );
        }
        if media.label != proxy.label || media.codec != proxy.codec {
            return Err(
                "the proxy media file read back carries a label or a codec other than the profile's"
                    .to_string(),
            );
        }
        Ok(media)
    }

    /// Reads a proxy media file from disk and verifies it: the magic, the
    /// version, the header, the digest of the payload, and every frame
    /// record.
    pub fn read(path: &Path) -> Result<ProxyMedia, String> {
        let data = fs::read(path).map_err(|error| {
            format!(
                "the proxy media file {} could not be read: {error}",
                path.display()
            )
        })?;
        let mut reader = ByteReader::new(&data);
        let mut magic = [0u8; 6];
        for slot in magic.iter_mut() {
            *slot = reader.read_u8()?;
        }
        if magic != PROXY_MEDIA_MAGIC {
            return Err(
                "the proxy media file does not carry the proxy media magic".to_string()
            );
        }
        let version = reader.read_u16()?;
        if version != PROXY_MEDIA_VERSION {
            return Err(format!(
                "the proxy media file carries version {version}, which this module does not read"
            ));
        }
        let width = reader.read_u32()?;
        let height = reader.read_u32()?;
        if width == 0 || height == 0 {
            return Err("the proxy media file carries a picture with no pixels".to_string());
        }
        let rate = FrameRate::new(reader.read_u32()?, reader.read_u32()?)?;
        let frame_count = reader.read_u64()?;
        if frame_count == 0 {
            return Err("the proxy media file carries no frames".to_string());
        }
        let gop = match reader.read_u8()? {
            0 => GopPlan::new_regular(reader.read_u64()?, reader.read_u64()?)?,
            1 => {
                let count = reader.read_u32()?;
                let mut keyframes = Vec::with_capacity(count.min(1024) as usize);
                for _ in 0..count {
                    keyframes.push(reader.read_u64()?);
                }
                GopPlan::new_explicit(keyframes)?
            }
            other => {
                return Err(format!(
                    "the proxy media file carries the keyframe plan kind {other}"
                ))
            }
        };
        let label = read_label(&mut reader)?;
        let codec = read_label(&mut reader)?;
        let payload_len = reader.read_u64()?;
        let mut digest = [0u8; 32];
        for slot in digest.iter_mut() {
            *slot = reader.read_u8()?;
        }
        let header_len = reader.position();
        let payload_end = header_len
            .checked_add(payload_len as usize)
            .ok_or_else(|| "the payload length of the proxy media file overflows".to_string())?;
        if payload_end > data.len() {
            return Err(format!(
                "the proxy media file holds {payload_len} payload bytes after a {header_len} byte header and {} bytes in all",
                data.len()
            ));
        }
        let payload = &data[header_len..payload_end];
        if sha256(payload) != digest {
            return Err(
                "the payload of the proxy media file does not match its digest".to_string()
            );
        }

        let mut frame_offsets = Vec::new();
        let mut position = 0usize;
        for index in 0..frame_count {
            if position + 4 > payload.len() {
                return Err(format!(
                    "the frame record at frame {index} runs past the end of the payload"
                ));
            }
            let length = u32::from_le_bytes([
                payload[position],
                payload[position + 1],
                payload[position + 2],
                payload[position + 3],
            ]) as usize;
            if position + 4 + length > payload.len() || length < 17 {
                return Err(format!(
                    "the frame record at frame {index} carries {length} bytes, which the payload cannot hold"
                ));
            }
            let flags = payload[position + 4];
            if flags & !1 != 0 {
                return Err(format!(
                    "the frame record at frame {index} carries bits outside its keyframe flag"
                ));
            }
            frame_offsets.push(position + 4);
            position += 4 + length;
        }
        if position != payload.len() {
            return Err(
                "the frame records do not fill the payload of the proxy media file".to_string()
            );
        }

        Ok(ProxyMedia {
            path: path.to_path_buf(),
            width,
            height,
            rate,
            frame_count,
            gop,
            label,
            codec,
            file_bytes: data.len() as u64,
            digest,
            frame_offsets,
            payload: payload.to_vec(),
        })
    }

    /// The path the file was written to.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The width of the proxy picture in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The height of the proxy picture in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The rate the proxy frames run at.
    pub fn rate(&self) -> FrameRate {
        self.rate
    }

    /// The number of frames the file carries.
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// The keyframe layout of the proxy media.
    pub fn gop(&self) -> &GopPlan {
        &self.gop
    }

    /// The neutral name the workflow carries for the media.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The neutral codec label of the proxy encode.
    pub fn codec(&self) -> &str {
        &self.codec
    }

    /// The number of bytes the file carries.
    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    /// The digest of the payload, as it stands in the file.
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Decodes one frame of the proxy media back to luma bytes.
    ///
    /// The frames of a proxy stream reference the picture before them, so
    /// the chain is decoded from the first frame up to the one asked for;
    /// every frame on the way is decoded by the same code that decoded the
    /// file on the way in.
    pub fn decode_frame(&self, index: u64) -> Result<Vec<u8>, String> {
        if index >= self.frame_count {
            return Err(format!(
                "the proxy media frame {index} lies beyond the {} frame media",
                self.frame_count
            ));
        }
        let mut prediction: Option<Vec<u8>> = None;
        let mut decoded = Vec::new();
        for frame in 0..=index {
            let (flags, quantizer, bytes) = self.frame_record(frame)?;
            let blocks = decode_coefficients(self.width, self.height, bytes)?;
            let reference: Option<&[u8]> = if flags & 1 != 0 {
                None
            } else {
                prediction.as_deref()
            };
            decoded = reconstruct(self.width, self.height, reference, quantizer, &blocks);
            prediction = Some(decoded.clone());
        }
        Ok(decoded)
    }

    /// The record of one frame: its keyframe flag, its quantizer and its
    /// coded coefficients.
    fn frame_record(&self, index: u64) -> Result<(u8, i128, &[u8]), String> {
        let offset = *self
            .frame_offsets
            .get(index as usize)
            .ok_or_else(|| "the frame record index lies beyond the file".to_string())?;
        let record = &self.payload[offset..];
        if record.len() < 17 {
            return Err("the frame record is shorter than its header".to_string());
        }
        let flags = record[0];
        let quantizer = i128::from_le_bytes([
            record[1],
            record[2],
            record[3],
            record[4],
            record[5],
            record[6],
            record[7],
            record[8],
            record[9],
            record[10],
            record[11],
            record[12],
            record[13],
            record[14],
            record[15],
            record[16],
        ]);
        Ok((flags, quantizer, &record[17..]))
    }
}

/// The magic of a proxy media file.
const PROXY_MEDIA_MAGIC: [u8; 6] = *b"DLPRX1";

/// The version of the proxy media file format this module writes.
const PROXY_MEDIA_VERSION: u16 = 1;

/// The scale the discrete cosine table carries, so the transform runs in
/// plain integers.
const DCT_SCALE: i64 = 16384;

/// The cosine of every angle the transform needs: `cos(j * pi / 16)` for
/// `j` from zero to eight, at the scale above. The remaining angles follow
/// from the symmetries of the cosine.
const DCT_TABLE: [i64; 9] = [16384, 16069, 15137, 13623, 11585, 9102, 6270, 3196, 0];

/// The order the coefficients of a block are coded in: the direct current
/// first, then the alternating current by rising frequency.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// One encoded frame of the proxy stream.
struct EncodedFrame {
    /// True when the frame is a keyframe.
    keyframe: bool,
    /// The quantization step the coefficients were quantized against.
    quantizer: i128,
    /// The coded coefficients.
    bytes: Vec<u8>,
}

/// The first frame of each keyframe-aligned chunk of the media.
///
/// Every chunk starts on a keyframe - or on the first frame, which is
/// always a keyframe - so a chunk encodes on its own: its first frame is
/// a keyframe and the frames after it predict from the reconstructed
/// pictures before them, all inside the chunk. Chunks are therefore
/// independent work, and they are encoded across the worker threads.
fn chunk_bounds(gop: &GopPlan, frame_count: u64) -> Vec<(u64, u64)> {
    let mut bounds: Vec<u64> = vec![0];
    for frame in 1..frame_count {
        if gop.is_keyframe(frame) {
            bounds.push(frame);
        }
    }
    bounds.push(frame_count);
    bounds.windows(2).map(|pair| (pair[0], pair[1])).collect()
}

/// Encodes every frame of the media across the worker threads and puts the
/// encoded frames back together in frame order.
fn encode_chunks(
    frames: &[SourceFrame],
    width: u32,
    height: u32,
    gop: &GopPlan,
    chunks: &[(u64, u64)],
    bits_per_frame: u128,
    workers: usize,
) -> Result<Vec<EncodedFrame>, String> {
    let results: Arc<Mutex<Vec<Option<Vec<EncodedFrame>>>>> = Arc::new(Mutex::new(
        (0..chunks.len()).map(|_| None).collect(),
    ));
    let next = Arc::new(AtomicUsize::new(0));
    let worker_count = if workers > 0 {
        workers
    } else {
        thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
    };
    // The scheduling is bounded by the work: a worker count the chunks do
    // not fill simply leaves its workers idle. Nothing caps the setting.
    let worker_count = worker_count.min(chunks.len()).max(1);
    thread::scope(|scope| {
        for _ in 0..worker_count {
            let results = Arc::clone(&results);
            let next = Arc::clone(&next);
            scope.spawn(move || {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= chunks.len() {
                        break;
                    }
                    let (start, end) = chunks[index];
                    let encoded =
                        encode_chunk(frames, width, height, gop, start, end, bits_per_frame);
                    let mut results = results
                        .lock()
                        .unwrap_or_else(|error| error.into_inner());
                    results[index] = Some(encoded);
                }
            });
        }
    });
    let mut results = results.lock().unwrap_or_else(|error| error.into_inner());
    let slots = std::mem::take(&mut *results);
    let mut encoded = Vec::new();
    for chunk in slots {
        if let Some(chunk) = chunk {
            encoded.extend(chunk);
        }
    }
    Ok(encoded)
}

/// Encodes one keyframe-aligned chunk of the media.
fn encode_chunk(
    frames: &[SourceFrame],
    width: u32,
    height: u32,
    gop: &GopPlan,
    start: u64,
    end: u64,
    bits_per_frame: u128,
) -> Vec<EncodedFrame> {
    let mut encoded = Vec::new();
    let mut prediction: Option<Vec<u8>> = None;
    for index in start..end {
        let frame = &frames[index as usize];
        let source = downscale(frame, width, height);
        let keyframe = index == start || gop.is_keyframe(index);
        let (encoded_frame, blocks) =
            encode_frame(width, height, &source, prediction.as_deref(), keyframe, bits_per_frame);
        // The reference the next frame predicts from is the picture the
        // decoder will reconstruct, found by the same code the decoder
        // runs.
        let reconstructed = reconstruct(
            width,
            height,
            prediction.as_deref(),
            encoded_frame.quantizer,
            &blocks,
        );
        prediction = Some(reconstructed);
        encoded.push(encoded_frame);
    }
    encoded
}

/// Encodes one downscaled frame and returns it with the quantized
/// coefficients the reconstruction runs on.
fn encode_frame(
    width: u32,
    height: u32,
    source: &[u8],
    prediction: Option<&[u8]>,
    keyframe: bool,
    bits_per_frame: u128,
) -> (EncodedFrame, Vec<[i64; 64]>) {
    let blocks_x = width.div_ceil(8);
    let blocks_y = height.div_ceil(8);
    let mut coefficients =
        Vec::with_capacity((u64::from(blocks_x) * u64::from(blocks_y)) as usize);
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let mut block = [0i64; 64];
            for row in 0..8u32 {
                let source_row = (by * 8 + row).min(height - 1);
                for column in 0..8u32 {
                    let source_column = (bx * 8 + column).min(width - 1);
                    let place = source_row * width + source_column;
                    let value = source[place as usize] as i64;
                    let predicted = prediction
                        .map(|picture| picture[place as usize] as i64)
                        .unwrap_or(0);
                    block[row as usize * 8 + column as usize] = value - predicted;
                }
            }
            coefficients.push(forward_dct(&block));
        }
    }

    // The quantizer follows the target rate: the more bits a frame may
    // spend, the finer the coefficients it carries. Nothing caps it; the
    // rate arrives at runtime and the quantizer is found from it.
    let energy: i128 = coefficients
        .iter()
        .flat_map(|block| block.iter())
        .map(|value| (*value as i128).abs())
        .sum();
    let scaled_energy = energy / ((DCT_SCALE * DCT_SCALE) as i128);
    let quantizer = (scaled_energy / (bits_per_frame as i128).max(1) / 4).max(1);

    let quantized: Vec<[i64; 64]> = coefficients
        .iter()
        .map(|block| {
            let mut quantized = [0i64; 64];
            for (slot, value) in quantized.iter_mut().zip(block.iter()) {
                *slot = div_round(*value as i128, quantizer * (DCT_SCALE * DCT_SCALE) as i128)
                    as i64;
            }
            quantized
        })
        .collect();

    // Each coded coefficient carries the run of zeros before it; a zero
    // value ends the run of a block and the block ends after position 63.
    let mut bytes = Vec::new();
    let mut previous_dc = 0i64;
    for block in &quantized {
        let dc = block[0];
        write_varint(&mut bytes, zigzag_encode(dc - previous_dc));
        previous_dc = dc;
        let mut run = 0usize;
        for position in 1..64 {
            let value = block[ZIGZAG[position]];
            if value == 0 {
                run += 1;
                continue;
            }
            write_varint(&mut bytes, run as u64);
            write_varint(&mut bytes, zigzag_encode(value));
            run = 0;
            if position == 63 {
                break;
            }
        }
        if run > 0 {
            write_varint(&mut bytes, run as u64);
            write_varint(&mut bytes, 0);
        }
    }

    (
        EncodedFrame {
            keyframe,
            quantizer,
            bytes,
        },
        quantized,
    )
}

/// Decodes the coded coefficients of one frame.
fn decode_coefficients(width: u32, height: u32, bytes: &[u8]) -> Result<Vec<[i64; 64]>, String> {
    let blocks =
        u64::from(width.div_ceil(8)) * u64::from(height.div_ceil(8));
    let mut reader = ByteReader::new(bytes);
    let mut quantized = Vec::with_capacity(blocks as usize);
    let mut previous_dc = 0i64;
    for _ in 0..blocks {
        let dc = previous_dc.checked_add(zigzag_decode(reader.read_varint()?))
            .ok_or_else(|| "the direct current of a block overflows".to_string())?;
        previous_dc = dc;
        let mut block = [0i64; 64];
        block[0] = dc;
        // The run carries the zeros before the next coefficient, counted
        // from the first alternating current slot; a zero value ends the
        // block and the last slot is position 63.
        let mut next = 1usize;
        while next < 64 {
            let run = reader.read_varint()?;
            let value = reader.read_varint()?;
            if value == 0 {
                break;
            }
            let position = next
                .checked_add(run as usize)
                .ok_or_else(|| "the coded run of a block overflows".to_string())?;
            if position >= 64 {
                return Err("the coded coefficients run past the end of the block".to_string());
            }
            block[ZIGZAG[position]] = zigzag_decode(value);
            next = position + 1;
        }
        quantized.push(block);
    }
    Ok(quantized)
}

/// Reconstructs one frame from its quantized coefficients and the picture
/// before it.
fn reconstruct(
    width: u32,
    height: u32,
    prediction: Option<&[u8]>,
    quantizer: i128,
    quantized: &[[i64; 64]],
) -> Vec<u8> {
    let blocks_x = width.div_ceil(8);
    let blocks_y = height.div_ceil(8);
    let mut picture = vec![0u8; width as usize * height as usize];
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let block = &quantized[(u64::from(by) * u64::from(blocks_x) + u64::from(bx)) as usize];
            // The quantized coefficient carries the picture at the scale of
            // the quantizer; the inverse transform below divides the scale
            // back out, so the dequantized value is the product alone.
            let mut dequantized = [0i64; 64];
            for (slot, value) in dequantized.iter_mut().zip(block.iter()) {
                *slot = (*value as i128 * quantizer) as i64;
            }
            let pixels = inverse_dct(&dequantized);
            for row in 0..8u32 {
                let picture_row = by * 8 + row;
                if picture_row >= height {
                    continue;
                }
                for column in 0..8u32 {
                    let picture_column = bx * 8 + column;
                    if picture_column >= width {
                        continue;
                    }
                    let place = picture_row * width + picture_column;
                    let predicted = prediction
                        .map(|picture| picture[place as usize] as i64)
                        .unwrap_or(0);
                    picture[place as usize] =
                        (predicted + pixels[row as usize * 8 + column as usize]).clamp(0, 255)
                            as u8;
                }
            }
        }
    }
    picture
}

/// The two-dimensional discrete cosine transform of one block, at the
/// scale of the table above.
fn forward_dct(block: &[i64; 64]) -> [i64; 64] {
    let mut rows = [0i64; 64];
    for row in 0..8usize {
        for frequency in 0..8usize {
            let mut sum = 0i64;
            for sample in 0..8usize {
                sum += block[row * 8 + sample] * dct_cosine((2 * sample + 1) * frequency);
            }
            rows[row * 8 + frequency] = sum;
        }
    }
    let mut coefficients = [0i64; 64];
    for frequency in 0..8usize {
        for row in 0..8usize {
            let mut sum = 0i64;
            for sample in 0..8usize {
                sum += rows[sample * 8 + frequency] * dct_cosine((2 * sample + 1) * row);
            }
            coefficients[row * 8 + frequency] = sum;
        }
    }
    coefficients
}

/// The two-dimensional inverse discrete cosine transform of one block.
///
/// The first pass contracts the column frequency of every row and the
/// second pass contracts the row frequency of every column, each at the
/// scale of the table, so the transform undoes the forward transform
/// block for block.
fn inverse_dct(coefficients: &[i64; 64]) -> [i64; 64] {
    let mut rows = [0i64; 64];
    for row in 0..8usize {
        for column in 0..8usize {
            let mut sum = 0i128;
            for frequency in 0..8usize {
                let weight = if frequency == 0 { 1 } else { 2 };
                sum += weight as i128
                    * coefficients[row * 8 + frequency] as i128
                    * dct_cosine((2 * column + 1) * frequency) as i128;
            }
            rows[row * 8 + column] = div_round(sum, 8 * DCT_SCALE as i128) as i64;
        }
    }
    let mut pixels = [0i64; 64];
    for column in 0..8usize {
        for row in 0..8usize {
            let mut sum = 0i128;
            for frequency in 0..8usize {
                let weight = if frequency == 0 { 1 } else { 2 };
                sum += weight as i128
                    * rows[frequency * 8 + column] as i128
                    * dct_cosine((2 * row + 1) * frequency) as i128;
            }
            pixels[row * 8 + column] = div_round(sum, 8 * DCT_SCALE as i128) as i64;
        }
    }
    pixels
}

/// The cosine of `index * pi / 16`, found from the symmetries of the
/// cosine at the scale of the table. The cosine repeats every 32 steps of
/// `pi / 16`, mirrors around 16 with a change of sign, and mirrors around
/// 32, so the whole of it comes from the nine entries above.
fn dct_cosine(index: usize) -> i64 {
    let remainder = index % 32;
    if remainder <= 8 {
        DCT_TABLE[remainder]
    } else if remainder <= 16 {
        -DCT_TABLE[16 - remainder]
    } else if remainder <= 24 {
        -DCT_TABLE[remainder - 16]
    } else {
        DCT_TABLE[32 - remainder]
    }
}

/// The integer box filter: every output pixel carries the average of the
/// source pixels it covers, weighted by the share of the pixel each source
/// pixel holds. The whole filter runs in plain integers.
fn downscale(frame: &SourceFrame, width: u32, height: u32) -> Vec<u8> {
    let source_width = u64::from(frame.width);
    let source_height = u64::from(frame.height);
    let target_width = u64::from(width);
    let target_height = u64::from(height);
    let mut middle = vec![0u8; source_height as usize * target_width as usize];
    for row in 0..source_height {
        for column in 0..target_width {
            let first = column * source_width / target_width;
            let last = ((column + 1) * source_width + target_width - 1) / target_width;
            let mut accumulated = 0u64;
            for sample in first..last.min(source_width) {
                let left = (sample * target_width).max(column * source_width);
                let right = ((sample + 1) * target_width).min((column + 1) * source_width);
                if right > left {
                    accumulated +=
                        frame.data[row as usize * source_width as usize + sample as usize] as u64
                            * (right - left);
                }
            }
            middle[row as usize * target_width as usize + column as usize] =
                div_round_u64(accumulated, source_width) as u8;
        }
    }
    let mut picture = vec![0u8; width as usize * height as usize];
    for column in 0..target_width {
        for row in 0..target_height {
            let first = row * source_height / target_height;
            let last = ((row + 1) * source_height + target_height - 1) / target_height;
            let mut accumulated = 0u64;
            for sample in first..last.min(source_height) {
                let top = (sample * target_height).max(row * source_height);
                let bottom =
                    ((sample + 1) * target_height).min((row + 1) * source_height);
                if bottom > top {
                    accumulated +=
                        middle[sample as usize * target_width as usize + column as usize] as u64
                            * (bottom - top);
                }
            }
            picture[row as usize * target_width as usize + column as usize] =
                div_round_u64(accumulated, source_height) as u8;
        }
    }
    picture
}

/// The integer division rounded to the nearest whole, away from zero.
fn div_round(value: i128, divisor: i128) -> i128 {
    let half = divisor / 2;
    if value >= 0 {
        (value + half) / divisor
    } else {
        -((-value + half) / divisor)
    }
}

/// The same, over unsigned integers.
fn div_round_u64(value: u64, divisor: u64) -> u64 {
    (value + divisor / 2) / divisor
}

/// Writes one value as the variable length code the stream uses.
fn write_varint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

/// Maps a signed value onto the unsigned range so small magnitudes code
/// small.
fn zigzag_encode(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

/// The signed value behind a zigzag coded one.
fn zigzag_decode(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

/// A bounds-checked reader over the bytes of a file or a frame.
struct ByteReader<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> ByteReader<'a> {
    /// The reader over the given bytes.
    fn new(data: &'a [u8]) -> Self {
        ByteReader { data, position: 0 }
    }

    /// The number of bytes the reader has passed.
    fn position(&self) -> usize {
        self.position
    }

    /// One byte, or the end of the input.
    fn read_u8(&mut self) -> Result<u8, String> {
        let byte = *self
            .data
            .get(self.position)
            .ok_or_else(|| "the input ends in the middle of a value".to_string())?;
        self.position += 1;
        Ok(byte)
    }

    /// Two bytes, little endian.
    fn read_u16(&mut self) -> Result<u16, String> {
        let low = u32::from(self.read_u8()?);
        let high = u32::from(self.read_u8()?);
        Ok((high << 8 | low) as u16)
    }

    /// Four bytes, little endian.
    fn read_u32(&mut self) -> Result<u32, String> {
        let first = u32::from(self.read_u8()?);
        let second = u32::from(self.read_u8()?);
        let third = u32::from(self.read_u8()?);
        let fourth = u32::from(self.read_u8()?);
        Ok(u32::from_le_bytes([first as u8, second as u8, third as u8, fourth as u8]))
    }

    /// Eight bytes, little endian.
    fn read_u64(&mut self) -> Result<u64, String> {
        let low = self.read_u32()?;
        let high = self.read_u32()?;
        Ok(u64::from(low) | (u64::from(high) << 32))
    }

    /// One value in the variable length code the stream uses.
    fn read_varint(&mut self) -> Result<u64, String> {
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            let byte = self.read_u8()?;
            result |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift >= 64 {
                return Err("the variable length code runs past sixty-four bits".to_string());
            }
        }
    }
}

/// Writes one label as its length and its bytes.
fn push_label(out: &mut Vec<u8>, label: &str) {
    out.extend_from_slice(&(label.len() as u16).to_le_bytes());
    out.extend_from_slice(label.as_bytes());
}

/// Reads one label back.
fn read_label(reader: &mut ByteReader<'_>) -> Result<String, String> {
    let length = reader.read_u16()? as usize;
    let mut bytes = vec![0u8; length];
    for slot in bytes.iter_mut() {
        *slot = reader.read_u8()?;
    }
    String::from_utf8(bytes)
        .map_err(|error| format!("the label of the proxy media file is not text: {error}"))
}

/// The digest of the payload of a proxy media file, per the standard
/// secure hash the file format names.
fn sha256(data: &[u8]) -> [u8; 32] {
    const ROUND_KEYS: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state = [
        0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = data.to_vec();
    let bit_length = (data.len() as u64).wrapping_mul(8);
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_length.to_be_bytes());
    for chunk in message.chunks(64) {
        let mut words = [0u32; 64];
        for index in 0..16 {
            words[index] = u32::from_be_bytes([
                chunk[index * 4],
                chunk[index * 4 + 1],
                chunk[index * 4 + 2],
                chunk[index * 4 + 3],
            ]);
        }
        for index in 16..64 {
            let lower = words[index - 15];
            let upper = words[index - 2];
            let sigma_lower =
                lower.rotate_right(7) ^ lower.rotate_right(18) ^ (lower >> 10);
            let sigma_upper =
                upper.rotate_right(17) ^ upper.rotate_right(19) ^ (upper >> 3);
            words[index] = words[index - 16]
                .wrapping_add(sigma_lower)
                .wrapping_add(words[index - 7])
                .wrapping_add(sigma_upper);
        }
        let mut working = state;
        for index in 0..64 {
            let sigma_upper = working[4]
                .rotate_right(6)
                ^ working[4].rotate_right(11)
                ^ working[4].rotate_right(25);
            let choose = (working[4] & working[5]) ^ (!working[4] & working[6]);
            let first = working[7]
                .wrapping_add(sigma_upper)
                .wrapping_add(choose)
                .wrapping_add(ROUND_KEYS[index])
                .wrapping_add(words[index]);
            let sigma_lower = working[0]
                .rotate_right(2)
                ^ working[0].rotate_right(13)
                ^ working[0].rotate_right(22);
            let majority = (working[0] & working[1]) ^ (working[0] & working[2])
                ^ (working[1] & working[2]);
            let second = sigma_lower.wrapping_add(majority);
            working[7] = working[6];
            working[6] = working[5];
            working[5] = working[4];
            working[4] = working[3].wrapping_add(first);
            working[3] = working[2];
            working[2] = working[1];
            working[1] = working[0];
            working[0] = first.wrapping_add(second);
        }
        for index in 0..8 {
            state[index] = state[index].wrapping_add(working[index]);
        }
    }
    let mut digest = [0u8; 32];
    for index in 0..8 {
        digest[index * 4..index * 4 + 4].copy_from_slice(&state[index].to_be_bytes());
    }
    digest
}