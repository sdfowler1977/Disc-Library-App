//! Automatic track, episode and chapter splitting for a running capture.
//!
//! The capture engine measures every picture it records: how much the picture
//! moved against the one before it, and how loud the audio that came with it
//! was. This module turns those two measurements into cut points, places each
//! cut where the media can carry it without a click, and turns the cut points
//! into the names and the chapter titles the finished files carry.
//!
//! Three kinds of boundary are recognised:
//!
//! - A **silence** boundary sits inside a run of quiet, so the cut happens
//!   where nothing is spoken.
//! - A **scene change** boundary sits where the picture moves by more than the
//!   run of pictures around it usually moves by.
//! - An **episode** boundary sits where the capture engine reports a new
//!   title for the programme.
//!
//! The rules that decide these things live in the settings registry, so the
//! automatic mode runs on the product defaults and the professional mode can
//! tune every number. The cut points are measured, never guessed: the silence
//! threshold is a level in decibels relative to full scale, the silence has
//! to last a minimum time, and no segment shorter than the shortest-segment
//! setting is ever produced.
//!
//! The cut itself is fade safe. The file before the cut keeps the post-roll
//! and the file after it keeps the pre-roll, so the two overlap instead of
//! leaving a gap, and for a silence boundary the whole overlap sits inside
//! the quiet run, where nothing is heard either way.
//!
//! The offline scene chaptering in `scene_chapters` measures the same
//! boundaries in a finished file. That path reads the pictures of a file on
//! disk; this one reads the frames of a capture that is still running, so the
//! file is cut while it is written. The radio and audiobook hubs split
//! recorded files by the titles the stream carries; this one splits by what
//! the media itself shows and sounds like, so it also works for a capture
//! that carries no titles at all.

use crate::settings_registry::SettingsRegistry;
use crate::streaming_outputs::{FileNameTemplate, TemplateContext};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The result of a call that can fail.
type R<T> = Result<T, String>;

/// What one split produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitUnit {
    /// One file per track.
    Track,
    /// One file per episode.
    Episode,
    /// One file per chapter.
    Chapter,
}

impl SplitUnit {
    /// The name the settings registry and the reports use.
    pub fn as_str(self) -> &'static str {
        match self {
            SplitUnit::Track => "track",
            SplitUnit::Episode => "episode",
            SplitUnit::Chapter => "chapter",
        }
    }

    /// Read a unit from the name the settings registry holds.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "track" => Some(SplitUnit::Track),
            "episode" => Some(SplitUnit::Episode),
            "chapter" => Some(SplitUnit::Chapter),
            _ => None,
        }
    }

    /// The label the segment titles carry.
    pub fn label(self) -> &'static str {
        match self {
            SplitUnit::Track => "Track",
            SplitUnit::Episode => "Episode",
            SplitUnit::Chapter => "Chapter",
        }
    }

    /// Every unit, in the order the choice lists them.
    pub fn all() -> [SplitUnit; 3] {
        [SplitUnit::Track, SplitUnit::Episode, SplitUnit::Chapter]
    }
}

/// The rules that decide where a recording is cut.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitRules {
    /// Whether the recording is cut at all.
    pub enabled: bool,
    /// What one cut produces.
    pub unit: SplitUnit,
    /// The level below which the audio counts as quiet, in decibels relative
    /// to full scale.
    pub silence_dbfs: f32,
    /// How long the quiet has to last before it carries a cut.
    pub min_silence_ms: u64,
    /// The share of the usual motion a picture has to reach before it counts
    /// as a scene change, in percent.
    pub scene_ratio_percent: u32,
    /// The shortest segment the rules allow.
    pub min_segment_ms: u64,
    /// How much of the media before a cut the file after the cut keeps.
    pub pre_roll_ms: u64,
    /// How much of the media after a cut the file before the cut keeps.
    pub post_roll_ms: u64,
    /// Maximum buffered samples for the live split metrics queue outside YOLO
    /// mode (`0` means uncapped).
    pub split_metrics_queue_capacity: usize,
    /// Consecutive frames that must exceed the scene-change ratio before a
    /// scene boundary is confirmed.
    pub scene_confirm_frames: u32,
    /// Exponential moving-average weight for baseline motion energy (`0.0..=1.0`).
    pub motion_average_weight: f64,
}

impl Default for SplitRules {
    fn default() -> Self {
        Self {
            enabled: true,
            unit: SplitUnit::Track,
            silence_dbfs: -45.0,
            min_silence_ms: 1_200,
            scene_ratio_percent: 400,
            min_segment_ms: 30_000,
            pre_roll_ms: 250,
            post_roll_ms: 250,
            split_metrics_queue_capacity: DEFAULT_SPLIT_METRICS_QUEUE_CAPACITY,
            scene_confirm_frames: crate::settings_registry::DEFAULT_SCENE_CONFIRM_FRAMES,
            motion_average_weight: crate::settings_registry::DEFAULT_MOTION_AVERAGE_WEIGHT,
        }
    }
}

/// The name the product gives the file of a split recording when the operator
/// has not chosen one.
pub use crate::settings_registry::DEFAULT_NAMING_TEMPLATE;
/// Default bounded capacity for the live split metrics queue outside YOLO mode.
pub use crate::settings_registry::DEFAULT_SPLIT_METRICS_QUEUE_CAPACITY;

impl SplitRules {
    /// The rules the product runs on when nothing has been changed.
    pub fn defaults() -> Self {
        Self::default()
    }

    /// The rules the saved settings hold, with the product defaults for
    /// every setting that is missing or holds something the rules cannot use.
    pub fn from_registry(registry: &SettingsRegistry) -> Self {
        let mut rules = Self::defaults();
        if let Ok(value) = registry.get_bool("capture_scheduler.auto_split") {
            rules.enabled = value;
        }
        if let Ok(value) = registry.get_text("capture_scheduler.split_unit") {
            if let Some(unit) = SplitUnit::parse(&value) {
                rules.unit = unit;
            }
        }
        if let Ok(value) = registry.get_float("capture_scheduler.silence_db") {
            if (-120.0..=0.0).contains(&value) {
                rules.silence_dbfs = value as f32;
            }
        }
        if let Ok(value) = registry.get_int("capture_scheduler.min_silence_ms") {
            if value >= 0 {
                rules.min_silence_ms = value as u64;
            }
        }
        if let Ok(value) = registry.get_int("capture_scheduler.scene_ratio") {
            if let Ok(ratio) = u32::try_from(value) {
                if ratio >= 1 {
                    rules.scene_ratio_percent = ratio;
                }
            }
        }
        if let Ok(value) = registry.get_int("capture_scheduler.min_segment_ms") {
            if value >= 1 {
                rules.min_segment_ms = value as u64;
            }
        }
        if let Ok(value) = registry.get_int("capture_scheduler.pre_roll_ms") {
            if value >= 0 {
                rules.pre_roll_ms = value as u64;
            }
        }
        if let Ok(value) = registry.get_int("capture_scheduler.post_roll_ms") {
            if value >= 0 {
                rules.post_roll_ms = value as u64;
            }
        }
        if let Ok(value) =
            registry.get_int(crate::settings_registry::SPLIT_METRICS_QUEUE_CAPACITY_KEY)
        {
            if let Ok(capacity) = usize::try_from(value) {
                rules.split_metrics_queue_capacity = capacity;
            }
        }
        if let Ok(value) = registry.get_int(crate::settings_registry::SCENE_CONFIRM_FRAMES_KEY) {
            if let Ok(frames) = u32::try_from(value) {
                if frames >= 1 {
                    rules.scene_confirm_frames = frames;
                }
            }
        }
        if let Ok(value) = registry.get_float(crate::settings_registry::MOTION_AVERAGE_WEIGHT_KEY) {
            if value.is_finite() && (0.0..=1.0).contains(&value) && value > 0.0 {
                rules.motion_average_weight = value;
            }
        }
        rules
    }

    /// The silence threshold in tenths of a decibel, the unit the capture
    /// engine measures the audio level in.
    pub fn silence_tenths(&self) -> i32 {
        (self.silence_dbfs * 10.0).round() as i32
    }

    /// The rules as the reports show them.
    pub fn to_value(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "unit": self.unit.as_str(),
            "silence_dbfs": self.silence_dbfs,
            "min_silence_ms": self.min_silence_ms,
            "scene_ratio_percent": self.scene_ratio_percent,
            "min_segment_ms": self.min_segment_ms,
            "pre_roll_ms": self.pre_roll_ms,
            "post_roll_ms": self.post_roll_ms,
            "split_metrics_queue_capacity": self.split_metrics_queue_capacity,
            "scene_confirm_frames": self.scene_confirm_frames,
            "motion_average_weight": self.motion_average_weight,
        })
    }
}

/// Why a recording was cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryKind {
    /// A run of quiet.
    Silence,
    /// A change in the picture.
    SceneChange,
    /// A new title for the programme.
    Episode,
}

impl BoundaryKind {
    /// The name the reports use.
    pub fn as_str(self) -> &'static str {
        match self {
            BoundaryKind::Silence => "silence",
            BoundaryKind::SceneChange => "scene change",
            BoundaryKind::Episode => "episode",
        }
    }
}

/// One cut point in a recording.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Boundary {
    /// Where the cut sits on the recording timeline.
    pub at_ms: u64,
    /// Why the recording was cut.
    pub kind: BoundaryKind,
    /// The title the programme carried at the cut, when it carried one.
    pub title: Option<String>,
    /// How much of the media before the cut the file after the cut keeps.
    pub pre_roll_ms: u64,
    /// How much of the media after the cut the file before the cut keeps.
    pub post_roll_ms: u64,
}

impl Boundary {
    /// The boundary as the reports show it.
    pub fn to_value(&self) -> Value {
        json!({
            "at_ms": self.at_ms,
            "kind": self.kind.as_str(),
            "title": self.title,
            "pre_roll_ms": self.pre_roll_ms,
            "post_roll_ms": self.post_roll_ms,
        })
    }
}

/// One measurement of a running capture.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitTick {
    /// Where the measurement sits on the recording timeline.
    pub at_ms: u64,
    /// The level of the audio in tenths of a decibel, when the capture
    /// carries audio at all.
    pub audio_dbfs_tenths: Option<i32>,
    /// How much the picture moved against the one before it.
    pub motion_energy: u32,
    /// The title the programme carries, when the capture engine knows one.
    pub episode_title: Option<String>,
}

impl SplitTick {
    /// A measurement of a capture that carries no audio.
    pub fn silent(at_ms: u64) -> Self {
        Self {
            at_ms,
            audio_dbfs_tenths: None,
            motion_energy: 0,
            episode_title: None,
        }
    }
}

/// Maximum possible value of per-frame `motion_energy` reported by
/// `screen_capture::analysis::analyze_frame` (`mean_channel_motion`), which
/// averages `|dR| + |dG| + |dB|` per sampled pixel (`3 * 255 = 765`).
pub const MAX_MOTION_ENERGY: u32 = 3 * 255;

/// The motion a picture has to reach before it counts as a scene change on
/// its own. Calibrated to the `0..=765` `mean_channel_motion` scale (~10% of
/// full-scale RGB shift, i.e., an average delta of 25 per channel) so real
/// scene transitions trigger while still desktops, noise, and small scrolling
/// bands do not false-trigger against a quiet average.
pub const SCENE_FLOOR: u32 = 75;

/// The cut points one running capture has found.
#[derive(Clone, Debug)]
pub struct BoundaryDetector {
    rules: SplitRules,
    boundaries: Vec<Boundary>,
    pending: Vec<Boundary>,
    last_boundary_ms: u64,
    silence_since_ms: Option<u64>,
    motion_average: f64,
    motion_samples: u32,
    scene_streak_frames: u32,
    scene_streak_since_ms: Option<u64>,
    episode_title: Option<String>,
    observed_untitled_tick: bool,
}

impl BoundaryDetector {
    /// A detector that works to the given rules.
    pub fn new(rules: SplitRules) -> Self {
        Self {
            rules,
            boundaries: Vec::new(),
            pending: Vec::new(),
            last_boundary_ms: 0,
            silence_since_ms: None,
            motion_average: 0.0,
            motion_samples: 0,
            scene_streak_frames: 0,
            scene_streak_since_ms: None,
            episode_title: None,
            observed_untitled_tick: false,
        }
    }

    /// Seed the initial episode title active at the start of a recording so a
    /// subsequent live title change splits reliably even if initial samples
    /// were evicted from a bounded metrics queue before observation began.
    pub fn seed_episode_title(&mut self, title: &str) {
        let trimmed = title.trim();
        if !trimmed.is_empty() && self.episode_title.is_none() {
            self.episode_title = Some(trimmed.to_owned());
        }
    }

    /// The rules the detector works to.
    pub fn rules(&self) -> &SplitRules {
        &self.rules
    }

    /// Every cut point the detector has found.
    pub fn boundaries(&self) -> &[Boundary] {
        &self.boundaries
    }

    /// Forget the measurements taken so far, keeping the rules.
    pub fn reset(&mut self) {
        self.boundaries.clear();
        self.pending.clear();
        self.last_boundary_ms = 0;
        self.silence_since_ms = None;
        self.motion_average = 0.0;
        self.motion_samples = 0;
        self.scene_streak_frames = 0;
        self.scene_streak_since_ms = None;
        self.episode_title = None;
        self.observed_untitled_tick = false;
    }

    /// Feed one measurement in, and take the cut point it found if it found
    /// one. A measurement can carry more than one cut point, so the rest stay
    /// behind and come out of the next calls.
    pub fn feed(&mut self, tick: &SplitTick) -> Option<Boundary> {
        if !self.rules.enabled {
            return None;
        }
        let scene = self.take_scene_boundary(tick);
        // Do not pollute the baseline moving average with an unconfirmed
        // candidate spike frame, otherwise high `scene_ratio_percent` values
        // (up to 2000%) can suppress the confirmation frame.
        if self.motion_samples == 0 || self.scene_streak_frames == 0 {
            self.update_motion_average(tick);
        }
        let silence = self.take_silence_boundary(tick);
        let episode = self.take_episode_boundary(tick);
        // A new title for the programme is the strongest signal, a run of
        // quiet comes next, and a change in the picture is the weakest.
        for found in [episode, silence, scene].into_iter().flatten() {
            if !self.far_enough(found.at_ms) {
                continue;
            }
            self.last_boundary_ms = found.at_ms;
            self.boundaries.push(found.clone());
            self.pending.push(found);
        }
        self.pending.first().cloned().and_then(|first| {
            self.pending.remove(0);
            Some(first)
        })
    }

    /// Whether a cut point is far enough from the last one to be worth
    /// making: a segment shorter than the shortest-segment setting is never
    /// produced.
    fn far_enough(&self, at_ms: u64) -> bool {
        at_ms.saturating_sub(self.last_boundary_ms) >= self.rules.min_segment_ms
    }

    /// Keep the running average of the motion, so a change of picture can be
    /// measured against what the picture usually does.
    fn update_motion_average(&mut self, tick: &SplitTick) {
        let energy = f64::from(tick.motion_energy);
        let weight = if self.rules.motion_average_weight.is_finite()
            && self.rules.motion_average_weight > 0.0
            && self.rules.motion_average_weight <= 1.0
        {
            self.rules.motion_average_weight
        } else {
            crate::settings_registry::DEFAULT_MOTION_AVERAGE_WEIGHT
        };
        self.motion_average = if self.motion_samples == 0 {
            energy
        } else {
            self.motion_average * (1.0 - weight) + energy * weight
        };
        self.motion_samples += 1;
    }

    /// A cut point where the picture moved by more than it usually moves.
    fn take_scene_boundary(&mut self, tick: &SplitTick) -> Option<Boundary> {
        if self.motion_samples == 0 {
            return None;
        }
        let ratio = f64::from(self.rules.scene_ratio_percent) / 100.0;
        let average = self.motion_average.max(1.0);
        let confirm_frames = self.rules.scene_confirm_frames.max(1);
        let hot =
            tick.motion_energy >= SCENE_FLOOR && f64::from(tick.motion_energy) >= average * ratio;
        if hot {
            self.scene_streak_frames += 1;
            if self.scene_streak_frames == 1 {
                self.scene_streak_since_ms = Some(tick.at_ms);
            }
            if self.scene_streak_frames < confirm_frames {
                return None;
            }
            let at_ms = self.scene_streak_since_ms.unwrap_or(tick.at_ms);
            self.scene_streak_frames = 0;
            self.scene_streak_since_ms = None;
            return Some(Boundary {
                at_ms,
                kind: BoundaryKind::SceneChange,
                title: None,
                pre_roll_ms: self.rules.pre_roll_ms,
                post_roll_ms: self.rules.post_roll_ms,
            });
        }
        self.scene_streak_frames = 0;
        self.scene_streak_since_ms = None;
        None
    }

    /// A cut point inside a run of quiet.
    fn take_silence_boundary(&mut self, tick: &SplitTick) -> Option<Boundary> {
        let level = tick.audio_dbfs_tenths?;
        if level <= self.rules.silence_tenths() {
            if self.silence_since_ms.is_none() {
                self.silence_since_ms = Some(tick.at_ms);
            }
            return None;
        }
        let start = self.silence_since_ms.take()?;
        if tick.at_ms < start {
            return None;
        }
        let length = tick.at_ms - start;
        if length < self.rules.min_silence_ms {
            return None;
        }
        // The cut goes inside the quiet run, with the pre-roll before it and
        // the post-roll after it inside the run as well, so the overlap the
        // two files carry is silent.
        let pre = self.rules.pre_roll_ms.min(length / 2);
        let post = self
            .rules
            .post_roll_ms
            .min(length.saturating_sub(pre));
        let interior = length - pre - post;
        let at_ms = start + pre + interior / 2;
        Some(Boundary {
            at_ms,
            kind: BoundaryKind::Silence,
            title: None,
            pre_roll_ms: pre,
            post_roll_ms: post,
        })
    }

    /// A cut point where the programme carries a new title.
    fn take_episode_boundary(&mut self, tick: &SplitTick) -> Option<Boundary> {
        let title = match tick.episode_title.as_deref().map(str::trim) {
            Some(title) if !title.is_empty() => title,
            _ => {
                if self.episode_title.is_none() {
                    self.observed_untitled_tick = true;
                }
                return None;
            }
        };
        if let Some(previous) = self.episode_title.as_deref() {
            if previous == title {
                return None;
            }
            if !self.far_enough(tick.at_ms) {
                // Defer committing the new title until min_segment_ms has
                // elapsed so an early title change triggers cleanly once
                // the minimum segment duration is satisfied.
                return None;
            }
        } else if self.observed_untitled_tick && self.far_enough(tick.at_ms) {
            // The recording ran untitled past min_segment_ms and now received
            // a live episode title: split at this point on the metrics timeline.
        } else {
            // The very first title observed (or a title set before
            // min_segment_ms) names the active segment rather than triggering
            // a cut before a second episode starts.
            self.episode_title = Some(title.to_owned());
            return None;
        }
        self.episode_title = Some(title.to_owned());
        Some(Boundary {
            at_ms: tick.at_ms,
            kind: BoundaryKind::Episode,
            title: Some(title.to_owned()),
            pre_roll_ms: self.rules.pre_roll_ms,
            post_roll_ms: self.rules.post_roll_ms,
        })
    }
}

/// One file of a split recording.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    /// The number of the file, counting from one.
    pub index: u32,
    /// Where the file starts on the recording timeline.
    pub start_ms: u64,
    /// Where the file ends on the recording timeline.
    pub end_ms: u64,
    /// The title the file carries.
    pub title: String,
    /// The cut point that ended the file before this one.
    pub boundary: Option<BoundaryKind>,
}

/// The files a recording is cut into.
pub fn plan(boundaries: &[Boundary], total_ms: u64, rules: &SplitRules) -> Vec<Segment> {
    let mut segments: Vec<Segment> = Vec::new();
    let mut start_ms = 0u64;
    let mut index = 1u32;
    for boundary in boundaries {
        if boundary.at_ms <= start_ms {
            continue;
        }
        let end_ms = boundary
            .at_ms
            .saturating_add(boundary.post_roll_ms)
            .min(total_ms);
        if end_ms <= start_ms {
            continue;
        }
        segments.push(Segment {
            index,
            start_ms,
            end_ms,
            title: segment_title(rules.unit, index, None),
            boundary: None,
        });
        index += 1;
        start_ms = boundary
            .at_ms
            .saturating_sub(boundary.pre_roll_ms)
            .max(segments.last().map(|s| s.start_ms).unwrap_or(0));
    }
    segments.push(Segment {
        index,
        start_ms,
        end_ms: total_ms.max(start_ms),
        title: segment_title(rules.unit, index, None),
        boundary: boundaries.last().map(|b| b.kind),
    });
    // The title of a file that follows a cut is the title the programme
    // carried at that cut, when it carried one.
    for (position, segment) in segments.iter_mut().enumerate() {
        if position == 0 {
            continue;
        }
        if let Some(boundary) = boundaries.get(position - 1) {
            if let Some(title) = boundary.title.as_deref() {
                segment.title = segment_title(rules.unit, segment.index, Some(title));
            }
        }
    }
    segments
}

/// The title a file carries.
pub fn segment_title(unit: SplitUnit, index: u32, title: Option<&str>) -> String {
    match title {
        Some(title) if !title.trim().is_empty() => title.trim().to_owned(),
        _ => format!("{} {}", unit.label(), index),
    }
}

/// The name a file of a split recording is written under.
///
/// The name comes from the template the operator chose, so the same rules
/// that decide where the recording is cut also decide what the files are
/// called. The date and the time are the ones the recording started on.
pub fn render_name(
    template: &FileNameTemplate,
    segment: &Segment,
    date: &str,
    time: &str,
    scene: &str,
    profile: &str,
    extension: &str,
) -> R<String> {
    template.render(&TemplateContext {
        date: date.to_owned(),
        time: time.to_owned(),
        scene: scene.to_owned(),
        profile: profile.to_owned(),
        title: segment.title.clone(),
        extension: extension.to_owned(),
        index: segment.index,
    })
}

/// Write the title of a file into the file itself, so the name and the
/// metadata the player shows agree.
pub fn tag_title(path: &Path, title: &str) -> R<()> {
    crate::media_pipeline::mp4::set_mp4_title(path, title)
}

/// The name a file of a split recording is written under, when the operator
/// has not chosen a template.
pub fn default_template() -> R<FileNameTemplate> {
    FileNameTemplate::parse(DEFAULT_NAMING_TEMPLATE)
}

/// The day and the time a recording started on, as the naming template wants
/// them: the day as `2026-12-26` and the time as `20-30-00`.
pub fn date_and_time(epoch_secs: u64) -> (String, String) {
    let days = (epoch_secs / 86_400) as i64;
    let seconds_of_day = epoch_secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    let hours = seconds_of_day / 3_600;
    let minutes = (seconds_of_day % 3_600) / 60;
    let seconds = seconds_of_day % 60;
    (
        format!("{year:04}-{month:02}-{day:02}"),
        format!("{hours:02}-{minutes:02}-{seconds:02}"),
    )
}

/// The year, the month and the day a number of days since the epoch falls
/// on, by the calendar the days are counted in.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    // The days are shifted so that the leap day lands at the end of the
    // four-year cycle, and the year is then read off the shifted days.
    let shifted = days + 719_468;
    let era = if shifted >= 0 { shifted } else { shifted - 146_096 } / 146_097;
    let day_of_era = (shifted - era * 146_097) as u64;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era as i64 + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * month_prime + 2) / 5 + 1) as u32;
    let month = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    } as u32;
    (if month <= 2 { year + 1 } else { year }, month, day)
}

/// The active episode title read from the saved settings, if non-empty.
pub fn episode_title(registry: &SettingsRegistry) -> Option<String> {
    registry
        .get_text(crate::settings_registry::EPISODE_TITLE_KEY)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// The name template the operator chose, read from the saved settings.
///
/// A template the operator wrote that the naming rules cannot use is
/// refused, and the product default is used instead, so a recording is never
/// left without a name.
pub fn naming_template(registry: &SettingsRegistry) -> R<FileNameTemplate> {
    match registry.get_text("capture_scheduler.naming_template") {
        Ok(text) if !text.trim().is_empty() => {
            FileNameTemplate::parse(text.trim()).or_else(|_| default_template())
        }
        _ => default_template(),
    }
}

/// The split rules and the cut points of a running capture.
///
/// The capture engine keeps one of these for the length of a recording and
/// hands it every measurement it takes. A cut point it finds asks the
/// recording to open the next file, so the files are written one after
/// another while the recording runs.
#[derive(Clone, Debug)]
pub struct LiveSplitter {
    rules: SplitRules,
    detector: BoundaryDetector,
}

impl LiveSplitter {
    /// A splitter that works to the given rules.
    pub fn new(rules: SplitRules) -> Self {
        Self {
            detector: BoundaryDetector::new(rules.clone()),
            rules,
        }
    }

    /// A splitter that works to the saved settings.
    pub fn from_registry(registry: &SettingsRegistry) -> Self {
        Self::new(SplitRules::from_registry(registry))
    }

    /// A splitter that never cuts.
    pub fn off() -> Self {
        let mut rules = SplitRules::defaults();
        rules.enabled = false;
        Self::new(rules)
    }

    /// The rules the splitter works to.
    pub fn rules(&self) -> &SplitRules {
        &self.rules
    }

    /// Whether the splitter cuts at all.
    pub fn enabled(&self) -> bool {
        self.rules.enabled
    }

    /// Every cut point the splitter has found.
    pub fn boundaries(&self) -> &[Boundary] {
        self.detector.boundaries()
    }

    /// Seed the initial episode title active at the start of the recording.
    pub fn seed_episode_title(&mut self, title: &str) {
        self.detector.seed_episode_title(title);
    }

    /// Hand one measurement in, and take the cut point it found if it found
    /// one.
    pub fn observe(&mut self, tick: &SplitTick) -> Option<Boundary> {
        self.detector.feed(tick)
    }
}

/// The measurements a capture takes, in the unit the capture engine reports
/// them in.
pub fn tick_from_analysis(
    at_ms: u64,
    audio_dbfs_tenths: Option<i32>,
    motion_energy: u32,
    episode_title: Option<String>,
) -> SplitTick {
    SplitTick {
        at_ms,
        audio_dbfs_tenths,
        motion_energy,
        episode_title,
    }
}

/// The files a recording is written as, named after the template and
/// materialized with their planned pre/post-roll timing.
///
/// The recording writes its first file under the name it was given and every
/// file after a cut beside it with the part number the recorder adds. Every
/// planned segment's source part must exist on disk; a missing expected part is
/// reported as an error rather than silently skipped. When the recorded parts
/// are real media files, the planned `[start_ms, end_ms]` windows (including
/// pre-roll and post-roll overlap) are applied directly to the encoded output
/// media before the final files are renamed and title-tagged.
pub fn name_segments(
    base: &Path,
    segments: &[Segment],
    template: &FileNameTemplate,
    date: &str,
    time: &str,
    scene: &str,
    profile: &str,
) -> R<Vec<PathBuf>> {
    if segments.is_empty() {
        return Ok(Vec::new());
    }
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("capture");
    let extension = base
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("mp4");
    let folder = base.parent().unwrap_or_else(|| Path::new("."));

    // Every planned segment must have its corresponding recorder-produced part
    // file on disk. A missing part indicates a lost cut or failed rotation.
    let mut sources = Vec::with_capacity(segments.len());
    let mut missing = Vec::new();
    for segment in segments {
        let source = segment_path(base, stem, extension, segment.index);
        if !source.exists() {
            missing.push(format!("part {} ({})", segment.index, source.display()));
        } else {
            sources.push(source);
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "Missing expected split {}: {}",
            if missing.len() == 1 { "part" } else { "parts" },
            missing.join(", ")
        ));
    }

    // Resolve and validate every target filename up front so a naming error or
    // collision with an unrelated existing file never leaves half-renamed parts.
    let mut targets = Vec::with_capacity(segments.len());
    for segment in segments {
        let rendered = render_name(
            template,
            segment,
            date,
            time,
            scene,
            profile,
            extension,
        )?;
        let target = folder.join(format!("{rendered}.{extension}"));
        if targets.iter().any(|existing| existing == &target) {
            return Err(format!(
                "The split naming template renders duplicate target {}",
                target.display()
            ));
        }
        if target.exists() && !sources.iter().any(|src| src == &target) {
            return Err(format!(
                "The split recording already has a file called {}",
                target.display()
            ));
        }
        targets.push(target);
    }

    let needs_roll_overlap = segments
        .windows(2)
        .any(|pair| pair[0].end_ms > pair[1].start_ms);

    // Probe whether all recorded parts are readable MP4 media. When they are,
    // stitch them into the continuous recording timeline and emit each planned
    // `[start_ms, end_ms]` window so pre-roll, post-roll, and exact boundary
    // positions are physically present in the encoded output parts.
    let mp4_tracks: Result<Vec<Vec<crate::media_pipeline::mp4::Mp4Track>>, String> = sources
        .iter()
        .map(|src| crate::media_pipeline::mp4::read_tracks(src))
        .collect();
    if let Ok(part_tracks) = mp4_tracks {
        return materialize_mp4_segments(
            base,
            folder,
            stem,
            extension,
            segments,
            &sources,
            &targets,
            &part_tracks,
        );
    }

    if needs_roll_overlap {
        return Err(
            "Planned pre/post-roll timing requires readable MP4 media parts to trim or encode"
                .to_owned(),
        );
    }

    // Fallback for non-MP4 files with no overlap: stage renames cleanly so
    // target == source swaps work without collisions.
    let mut staged = Vec::with_capacity(segments.len());
    for (idx, source) in sources.iter().enumerate() {
        let tmp = folder.join(format!(".{stem}.split-rename-{idx}.{extension}"));
        if tmp.exists() {
            let _ = std::fs::remove_file(&tmp);
        }
        std::fs::rename(source, &tmp).map_err(|e| {
            format!(
                "Cannot stage split recording {}: {e}",
                source.display()
            )
        })?;
        staged.push(tmp);
    }
    let mut written = Vec::with_capacity(segments.len());
    for ((tmp, target), segment) in staged
        .into_iter()
        .zip(targets.into_iter())
        .zip(segments.iter())
    {
        std::fs::rename(&tmp, &target).map_err(|e| {
            format!(
                "Cannot rename split recording {} to {}: {e}",
                tmp.display(),
                target.display()
            )
        })?;
        if extension.eq_ignore_ascii_case("mp4") || extension.eq_ignore_ascii_case("m4v") {
            tag_title(&target, &segment.title)?;
        }
        written.push(target);
    }
    Ok(written)
}

#[allow(clippy::too_many_arguments)]
fn materialize_mp4_segments(
    base: &Path,
    folder: &Path,
    stem: &str,
    extension: &str,
    segments: &[Segment],
    sources: &[PathBuf],
    targets: &[PathBuf],
    part_tracks: &[Vec<crate::media_pipeline::mp4::Mp4Track>],
) -> R<Vec<PathBuf>> {
    use crate::audio_track_splitter::tags::TrackTags;
    use crate::media_pipeline::types::MediaTags;
    use crate::music_video_rip::cut::{self, Container};
    use crate::music_video_rip::reencode;

    let mut actual_total_ms = 0u64;
    let mut total_video_bytes = 0u64;
    for tracks in part_tracks {
        let video = tracks
            .iter()
            .find(|t| t.is_video())
            .ok_or_else(|| "A recorded split part carries no video track".to_owned())?;
        let part_ms = if video.timescale > 0 {
            video
                .duration_ticks
                .saturating_mul(1_000)
                / u64::from(video.timescale)
        } else {
            0
        };
        actual_total_ms = actual_total_ms.saturating_add(part_ms);
        total_video_bytes = total_video_bytes.saturating_add(
            video.sizes.iter().map(|&s| u64::from(s)).sum::<u64>(),
        );
    }
    if actual_total_ms == 0 {
        return Err(format!(
            "Recorded media {} has zero video duration and cannot be split",
            base.display()
        ));
    }

    let video_bitrate_kbps = ((total_video_bytes.saturating_mul(8)) / actual_total_ms.max(1))
        .max(1_000)
        .min(u64::from(u32::MAX)) as u32;
    let audio_bitrate_kbps = 192u32;

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let combined_tmp = if sources.len() > 1 {
        let tmp = folder.join(format!(
            ".{stem}.auto-split-master-{}-{stamp}.{extension}",
            std::process::id()
        ));
        let part_refs: Vec<&Path> = sources.iter().map(PathBuf::as_path).collect();
        if let Err(err) =
            crate::media_pipeline::mux::concat(&part_refs, &tmp, &MediaTags::default())
        {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!(
                "Cannot combine split parts to apply pre/post-roll timing: {err}"
            ));
        }
        Some(tmp)
    } else {
        None
    };
    let master_path = combined_tmp.as_deref().unwrap_or(sources[0].as_path());

    // Measure the combined master's actual video duration so every planned
    // window stays strictly inside the available media timeline.
    let master_tracks = crate::media_pipeline::mp4::read_tracks(master_path)?;
    let master_video = master_tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| "Combined split master carries no video track".to_owned())?;
    let master_ms = if master_video.timescale > 0 {
        master_video
            .duration_ticks
            .saturating_mul(1_000)
            / u64::from(master_video.timescale)
    } else {
        actual_total_ms
    };
    let timeline_ms = master_ms.max(actual_total_ms);

    let mut staged_paths: Vec<PathBuf> = Vec::with_capacity(segments.len());
    let cleanup_staged = |staged: &[PathBuf], combined: Option<&PathBuf>| {
        for path in staged {
            let _ = std::fs::remove_file(path);
        }
        if let Some(tmp) = combined {
            let _ = std::fs::remove_file(tmp);
        }
    };

    for (idx, segment) in segments.iter().enumerate() {
        let seg_start_ms = segment.start_ms.min(timeline_ms.saturating_sub(1));
        let seg_end_ms = segment.end_ms.min(timeline_ms);
        if seg_end_ms <= seg_start_ms {
            cleanup_staged(&staged_paths, combined_tmp.as_ref());
            return Err(format!(
                "Planned segment {} ({}) window [{}, {}] ms is empty within {timeline_ms} ms recording",
                segment.index, segment.title, segment.start_ms, segment.end_ms
            ));
        }
        let staged = folder.join(format!(
            ".{stem}.auto-split-part{}-{}-{stamp}.{extension}",
            idx + 1,
            std::process::id()
        ));
        let media_tags = MediaTags {
            title: segment.title.clone(),
            ..MediaTags::default()
        };
        let track_tags = TrackTags::default();
        let cut_result = reencode::cut_mp4_reencoded(
            master_path,
            &staged,
            seg_start_ms,
            seg_end_ms,
            video_bitrate_kbps,
            audio_bitrate_kbps,
            &media_tags,
            &track_tags,
        )
        .or_else(|reencode_err| {
            let _ = std::fs::remove_file(&staged);
            cut::cut(
                master_path,
                &staged,
                seg_start_ms,
                seg_end_ms,
                Container::Mp4,
                &media_tags,
                &track_tags,
            )
            .map_err(|copy_err| {
                format!(
                    "Cannot trim split segment {} ({}): re-encode failed ({reencode_err}); stream-copy failed ({copy_err})",
                    segment.index, segment.title
                )
            })
        });
        if let Err(err) = cut_result {
            let _ = std::fs::remove_file(&staged);
            cleanup_staged(&staged_paths, combined_tmp.as_ref());
            return Err(err);
        }
        if let Err(err) = tag_title(&staged, &segment.title) {
            let _ = std::fs::remove_file(&staged);
            cleanup_staged(&staged_paths, combined_tmp.as_ref());
            return Err(format!(
                "Cannot write title tag for split segment {} ({}): {err}",
                segment.index, segment.title
            ));
        }
        staged_paths.push(staged);
    }

    if let Some(tmp) = combined_tmp.as_ref() {
        let _ = std::fs::remove_file(tmp);
    }
    for source in sources {
        std::fs::remove_file(source).map_err(|e| {
            for path in &staged_paths {
                let _ = std::fs::remove_file(path);
            }
            format!("Cannot replace raw split part {}: {e}", source.display())
        })?;
    }
    let mut written = Vec::with_capacity(segments.len());
    for (staged, target) in staged_paths.into_iter().zip(targets.iter()) {
        std::fs::rename(&staged, target).map_err(|e| {
            format!(
                "Cannot move materialized split segment {} to {}: {e}",
                staged.display(),
                target.display()
            )
        })?;
        written.push(target.clone());
    }
    Ok(written)
}

/// The path the recorder writes the file of a segment to.
///
/// Segment 1 is written directly to `base` (`{stem}.{extension}`), and every
/// rotated segment written by `ContainerMediaSink` / `Mp4Sink` is numbered
/// from 2 (`{stem}_part2.{extension}`, `{stem}_part3.{extension}`, ...).
pub fn segment_path(base: &Path, stem: &str, extension: &str, index: u32) -> PathBuf {
    let folder = base.parent().unwrap_or_else(|| Path::new("."));
    if index <= 1 {
        return base.to_path_buf();
    }
    folder.join(format!("{stem}_part{index}.{extension}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rules() -> SplitRules {
        let mut rules = SplitRules::defaults();
        rules.min_silence_ms = 1_000;
        rules.min_segment_ms = 1_000;
        rules.pre_roll_ms = 100;
        rules.post_roll_ms = 100;
        rules
    }

    fn tick(at_ms: u64, dbfs: Option<i32>, motion: u32) -> SplitTick {
        SplitTick {
            at_ms,
            audio_dbfs_tenths: dbfs,
            motion_energy: motion,
            episode_title: None,
        }
    }

    #[test]
    fn the_rules_the_product_runs_on_are_the_documented_ones() {
        let rules = SplitRules::defaults();
        assert!(rules.enabled);
        assert_eq!(rules.unit, SplitUnit::Track);
        assert_eq!(rules.silence_dbfs, -45.0);
        assert_eq!(rules.min_silence_ms, 1_200);
        assert_eq!(rules.scene_ratio_percent, 400);
        assert_eq!(rules.min_segment_ms, 30_000);
        assert_eq!(rules.pre_roll_ms, 250);
        assert_eq!(rules.post_roll_ms, 250);
    }

    #[test]
    fn a_quiet_run_carries_a_cut_inside_it() {
        let mut detector = BoundaryDetector::new(rules());
        // The picture runs before the quiet stretch, so the part in front of
        // the cut is long enough to be worth cutting.
        assert!(detector.feed(&tick(0, Some(-200), 0)).is_none());
        assert!(detector.feed(&tick(5_000, Some(-500), 0)).is_none());
        assert!(detector.feed(&tick(6_000, Some(-500), 0)).is_none());
        let boundary = detector
            .feed(&tick(6_500, Some(-200), 0))
            .expect("the quiet run carries a cut");
        assert_eq!(boundary.kind, BoundaryKind::Silence);
        // The cut sits inside the quiet run, with the rolls inside it too.
        assert!(boundary.at_ms >= 5_000);
        assert!(boundary.at_ms <= 6_400);
        assert!(boundary.at_ms - boundary.pre_roll_ms >= 5_000);
        assert!(boundary.at_ms + boundary.post_roll_ms <= 6_500);
    }

    #[test]
    fn a_short_quiet_run_carries_no_cut() {
        let mut detector = BoundaryDetector::new(rules());
        assert!(detector.feed(&tick(0, Some(-500), 0)).is_none());
        assert!(detector
            .feed(&tick(400, Some(-200), 0))
            .is_none());
        assert!(detector.boundaries().is_empty());
    }

    #[test]
    fn a_capture_without_audio_is_never_cut_for_quiet() {
        let mut detector = BoundaryDetector::new(rules());
        assert!(detector.feed(&tick(0, None, 0)).is_none());
        assert!(detector.feed(&tick(5_000, None, 0)).is_none());
        assert!(detector.boundaries().is_empty());
    }

    #[test]
    fn a_picture_that_moves_more_than_it_usually_does_carries_a_cut() {
        let mut detector = BoundaryDetector::new(rules());
        for step in 0..40 {
            assert!(detector.feed(&tick(step * 100, Some(-200), 1_000)).is_none());
        }
        // A change of picture is only a cut once it holds, so the jump has
        // to be there twice.
        assert!(detector.feed(&tick(4_000, Some(-200), 900_000)).is_none());
        let boundary = detector
            .feed(&tick(4_100, Some(-200), 900_000))
            .expect("the change of picture carries a cut");
        assert_eq!(boundary.kind, BoundaryKind::SceneChange);
        assert!(boundary.at_ms <= 4_000);
    }

    #[test]
    fn a_steady_picture_carries_no_cut() {
        let mut detector = BoundaryDetector::new(rules());
        for step in 0..60 {
            assert!(detector.feed(&tick(step * 100, Some(-200), 900_000)).is_none());
        }
        assert!(detector.boundaries().is_empty());
    }

    #[test]
    fn a_new_title_carries_a_cut() {
        let mut detector = BoundaryDetector::new(rules());
        let mut first = tick(0, Some(-200), 0);
        first.episode_title = Some("Show S01E01".into());
        assert!(detector.feed(&first).is_none());
        let mut second = tick(4_000, Some(-200), 0);
        second.episode_title = Some("Show S01E02".into());
        let boundary = detector
            .feed(&second)
            .expect("the new title carries a cut");
        assert_eq!(boundary.kind, BoundaryKind::Episode);
        assert_eq!(boundary.title.as_deref(), Some("Show S01E02"));
    }

    #[test]
    fn a_segment_shorter_than_the_shortest_one_is_never_produced() {
        let mut detector = BoundaryDetector::new(SplitRules {
            min_segment_ms: 30_000,
            ..rules()
        });
        assert!(detector.feed(&tick(0, Some(-500), 0)).is_none());
        assert!(detector.feed(&tick(1_000, Some(-500), 0)).is_none());
        assert!(detector
            .feed(&tick(1_500, Some(-200), 0))
            .is_none());
        assert!(detector.boundaries().is_empty());
    }

    #[test]
    fn the_files_overlap_around_a_cut_instead_of_leaving_a_gap() {
        let mut detector = BoundaryDetector::new(rules());
        detector.feed(&tick(0, Some(-200), 0));
        detector.feed(&tick(5_000, Some(-500), 0));
        detector.feed(&tick(6_000, Some(-500), 0));
        let boundary = detector
            .feed(&tick(6_500, Some(-200), 0))
            .expect("the quiet run carries a cut");
        let segments = plan(&detector.boundaries().to_vec(), 10_000, &rules());
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].start_ms, 0);
        assert_eq!(segments[1].start_ms, boundary.at_ms - boundary.pre_roll_ms);
        assert!(segments[0].end_ms >= segments[1].start_ms);
    }

    #[test]
    fn the_files_are_named_after_the_template() {
        let segments = plan(
            &[Boundary {
                at_ms: 5_000,
                kind: BoundaryKind::Silence,
                title: None,
                pre_roll_ms: 0,
                post_roll_ms: 0,
            }],
            10_000,
            &rules(),
        );
        let template = default_template().expect("the default template reads");
        let name = render_name(
            &template,
            &segments[1],
            "2026-12-26",
            "20-30-00",
            "Studio",
            "Evening",
            "mp4",
        )
        .expect("the name renders");
        // A name in the product carries no spaces.
        assert_eq!(name, "Track-2-2");
    }

    #[test]
    fn a_programme_title_names_the_file_that_follows_the_cut() {
        let segments = plan(
            &[Boundary {
                at_ms: 5_000,
                kind: BoundaryKind::Episode,
                title: Some("Show S01E02".into()),
                pre_roll_ms: 0,
                post_roll_ms: 0,
            }],
            10_000,
            &rules(),
        );
        assert_eq!(segments[1].title, "Show S01E02");
        assert_eq!(segments[0].title, "Track 1");
    }

    #[test]
    fn the_units_are_named_for_the_product() {
        assert_eq!(SplitUnit::parse("track"), Some(SplitUnit::Track));
        assert_eq!(SplitUnit::parse("EPISODE"), Some(SplitUnit::Episode));
        assert_eq!(SplitUnit::parse("chapter"), Some(SplitUnit::Chapter));
        assert_eq!(SplitUnit::parse("album"), None);
        assert_eq!(SplitUnit::all().len(), 3);
    }

    #[test]
    fn scene_change_triggers_within_real_channel_motion_range() {
        assert!(
            SCENE_FLOOR < MAX_MOTION_ENERGY,
            "scene floor ({SCENE_FLOOR}) must lie within 0..={MAX_MOTION_ENERGY}"
        );
        let mut detector = BoundaryDetector::new(rules());
        // Typical active video motion on the 0..=765 mean_channel_motion scale.
        for step in 0..30 {
            assert!(detector.feed(&tick(step * 100, Some(-200), 15)).is_none());
        }
        // Real scene transition within 0..=765 (e.g. average 80/channel delta = 240).
        assert!(detector.feed(&tick(3_000, Some(-200), 240)).is_none());
        let boundary = detector
            .feed(&tick(3_100, Some(-200), 240))
            .expect("scene change in 0..=765 metric range must trigger");
        assert_eq!(boundary.kind, BoundaryKind::SceneChange);
        assert_eq!(boundary.at_ms, 3_000);
    }

    #[test]
    fn scene_change_triggers_even_at_high_configured_scene_ratio() {
        let mut high_ratio = rules();
        high_ratio.scene_ratio_percent = 1_500; // 15x
        let mut detector = BoundaryDetector::new(high_ratio);
        for step in 0..20 {
            assert!(detector.feed(&tick(step * 100, Some(-200), 10)).is_none());
        }
        // 300 >= 10 * 15 (150) and 300 <= 765.
        assert!(detector.feed(&tick(2_000, Some(-200), 300)).is_none());
        let boundary = detector
            .feed(&tick(2_100, Some(-200), 300))
            .expect("high scene_ratio_percent must still confirm on tick 2");
        assert_eq!(boundary.kind, BoundaryKind::SceneChange);
        assert_eq!(boundary.at_ms, 2_000);
    }

    #[test]
    fn subtle_motion_below_scene_floor_does_not_false_trigger_on_still_desktop() {
        let mut detector = BoundaryDetector::new(rules());
        for step in 0..20 {
            assert!(detector.feed(&tick(step * 100, Some(-200), 0)).is_none());
        }
        // Small cursor/UI motion below SCENE_FLOOR must not trigger even against 0 baseline.
        for step in 20..30 {
            assert!(detector.feed(&tick(step * 100, Some(-200), 40)).is_none());
        }
        assert!(detector.boundaries().is_empty());
    }

    #[test]
    fn segment_paths_align_with_recorder_part_numbering() {
        let base = Path::new("recordings/show.mp4");
        assert_eq!(
            segment_path(base, "show", "mp4", 1),
            PathBuf::from("recordings/show.mp4")
        );
        assert_eq!(
            segment_path(base, "show", "mp4", 2),
            PathBuf::from("recordings/show_part2.mp4")
        );
        assert_eq!(
            segment_path(base, "show", "mp4", 3),
            PathBuf::from("recordings/show_part3.mp4")
        );
    }

    fn write_real_mp4(path: &Path, fps: u32, frame_lumas: &[u8]) {
        use crate::media_pipeline::aac::AacEncoder;
        use crate::media_pipeline::compute::ComputeTopology;
        use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
        use crate::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
        use crate::media_pipeline::types::{MediaTags, MemoryPolicy};

        let width = 64u32;
        let height = 48u32;
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut cfg = H264EncoderConfig::new(width as usize, height as usize, fps, 1_500);
        cfg.use_cabac = false;
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut writer =
            Mp4Writer::create(path, width, height, fps, &MediaTags::default(), &[]).unwrap();
        writer.set_video_config(enc.avcc_record());
        let frame_us = 1_000_000u64 / u64::from(fps.max(1));
        for (i, &luma) in frame_lumas.iter().enumerate() {
            let y = vec![luma; (width * height) as usize];
            let uv = vec![128u8; ((width / 2) * (height / 2)) as usize];
            let (pkt, _) =
                enc.encode_yuv420p(&topology, &y, &uv, &uv, (i as u64) * frame_us, i % 10 == 0);
            writer
                .write_video_sample(&pkt.avcc_sample, pkt.keyframe)
                .unwrap();
        }
        let sample_rate = 48_000u32;
        let channels = 2u16;
        let aac = AacEncoder::new(sample_rate, channels, 128);
        let audio_track = writer.add_audio(AudioTrackSpec::aac(
            "Audio".to_owned(),
            *b"eng",
            sample_rate,
            channels,
            aac.audio_specific_config(),
        ));
        let total_samples = ((frame_lumas.len() as u64) * u64::from(sample_rate)) / u64::from(fps.max(1));
        let aac_frames = (total_samples / 1024).max(1) as usize;
        let pcm = vec![2_000i16; aac_frames * 1024 * usize::from(channels)];
        for frame in aac.encode_pcm(&pcm, 0) {
            writer.write_audio_sample(audio_track, &frame.data).unwrap();
        }
        writer.finish().unwrap();
    }

    fn decode_first_and_last_luma(path: &Path) -> (u8, u8, usize, u64) {
        use crate::media_pipeline::h264::BaselineH264Decoder;
        use crate::media_pipeline::mp4;

        let tracks = mp4::read_tracks(path).expect("mp4 tracks read");
        let video = tracks.iter().find(|t| t.is_video()).expect("video track");
        let dur_ms = (video.duration_ticks * 1_000) / u64::from(video.timescale.max(1));
        let mut dec = BaselineH264Decoder::from_avcc(&video.avcc_record).expect("decoder");
        let mut file = std::fs::File::open(path).unwrap();
        let mut buf = Vec::new();
        let mut first_mean = 0u8;
        let mut last_mean = 0u8;
        for idx in 0..video.sizes.len() {
            mp4::read_sample_into(&mut file, video, idx, &mut buf).unwrap();
            let pic = dec.decode_avcc_sample(&buf).expect("frame decodes");
            let mean = (pic.y.iter().map(|&v| u64::from(v)).sum::<u64>() / pic.y.len().max(1) as u64) as u8;
            if idx == 0 {
                first_mean = mean;
            }
            last_mean = mean;
        }
        (first_mean, last_mean, video.sizes.len(), dur_ms)
    }

    #[test]
    fn name_segments_renames_three_recorder_parts_in_order() {
        let dir = std::env::temp_dir().join(format!(
            "dl-auto-split-parts-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let base = dir.join("stream.mp4");
        let part2 = dir.join("stream_part2.mp4");
        let part3 = dir.join("stream_part3.mp4");
        write_real_mp4(&base, 10, &vec![40u8; 20]);
        write_real_mp4(&part2, 10, &vec![128u8; 20]);
        write_real_mp4(&part3, 10, &vec![220u8; 20]);

        let segments = plan(
            &[
                Boundary {
                    at_ms: 2_000,
                    kind: BoundaryKind::SceneChange,
                    title: None,
                    pre_roll_ms: 0,
                    post_roll_ms: 0,
                },
                Boundary {
                    at_ms: 4_000,
                    kind: BoundaryKind::Silence,
                    title: None,
                    pre_roll_ms: 0,
                    post_roll_ms: 0,
                },
            ],
            6_000,
            &rules(),
        );
        assert_eq!(segments.len(), 3);
        let template = FileNameTemplate::parse("{scene}-{index}").unwrap();
        let renamed = name_segments(
            &base,
            &segments,
            &template,
            "2026-12-26",
            "20-00-00",
            "Show",
            "Studio",
        )
        .unwrap();
        assert_eq!(renamed.len(), 3);
        assert_eq!(renamed[0].file_name().unwrap(), "Show-1.mp4");
        assert_eq!(renamed[1].file_name().unwrap(), "Show-2.mp4");
        assert_eq!(renamed[2].file_name().unwrap(), "Show-3.mp4");
        let (y1_first, _, count1, dur1) = decode_first_and_last_luma(&renamed[0]);
        let (y2_first, _, count2, dur2) = decode_first_and_last_luma(&renamed[1]);
        let (y3_first, _, count3, dur3) = decode_first_and_last_luma(&renamed[2]);
        assert!(y1_first < 80, "part 1 must be dark, got {y1_first}");
        assert!((90..=170).contains(&y2_first), "part 2 must be mid-gray, got {y2_first}");
        assert!(y3_first > 180, "part 3 must be bright, got {y3_first}");
        assert_eq!((count1, count2, count3), (20, 20, 20));
        assert_eq!((dur1, dur2, dur3), (2_000, 2_000, 2_000));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn name_segments_fails_when_a_planned_part_is_missing() {
        let dir = std::env::temp_dir().join(format!(
            "dl-auto-split-missing-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let base = dir.join("stream.mp4");
        write_real_mp4(&base, 10, &vec![40u8; 20]);
        // Deliberately do NOT write stream_part2.mp4.

        let segments = plan(
            &[Boundary {
                at_ms: 2_000,
                kind: BoundaryKind::SceneChange,
                title: None,
                pre_roll_ms: 0,
                post_roll_ms: 0,
            }],
            4_000,
            &rules(),
        );
        let template = FileNameTemplate::parse("{scene}-{index}").unwrap();
        let err = name_segments(
            &base,
            &segments,
            &template,
            "2026-12-26",
            "20-00-00",
            "Show",
            "Studio",
        )
        .expect_err("missing planned part must return an error, not silently skip");
        assert!(
            err.contains("part 2") || err.contains("stream_part2.mp4"),
            "error must name the missing part: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn name_segments_applies_pre_and_post_roll_overlap_to_real_mp4_parts() {
        let dir = std::env::temp_dir().join(format!(
            "dl-auto-split-roll-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let base = dir.join("capture.mp4");
        let part2 = dir.join("capture_part2.mp4");
        // 30 frames at 10 fps = 3000 ms dark (part 1), 30 frames = 3000 ms bright (part 2).
        write_real_mp4(&base, 10, &vec![32u8; 30]);
        write_real_mp4(&part2, 10, &vec![224u8; 30]);

        let segments = plan(
            &[Boundary {
                at_ms: 3_000,
                kind: BoundaryKind::SceneChange,
                title: None,
                pre_roll_ms: 500,
                post_roll_ms: 500,
            }],
            6_000,
            &rules(),
        );
        assert_eq!(segments.len(), 2);
        assert_eq!((segments[0].start_ms, segments[0].end_ms), (0, 3_500));
        assert_eq!((segments[1].start_ms, segments[1].end_ms), (2_500, 6_000));

        let template = FileNameTemplate::parse("{scene}-{index}").unwrap();
        let written = name_segments(
            &base,
            &segments,
            &template,
            "2026-12-26",
            "20-00-00",
            "Overlap",
            "Studio",
        )
        .expect("roll materialization succeeds");
        assert_eq!(written.len(), 2);

        let (p1_first, p1_last, p1_frames, p1_dur) = decode_first_and_last_luma(&written[0]);
        let (p2_first, p2_last, p2_frames, p2_dur) = decode_first_and_last_luma(&written[1]);
        assert!(p1_dur >= 3_400, "part 1 must carry 500ms post-roll (got {p1_dur} ms)");
        assert!(p2_dur >= 3_400, "part 2 must carry 500ms pre-roll (got {p2_dur} ms)");
        assert!(p1_frames >= 35, "part 1 frame count with post-roll: {p1_frames}");
        assert!(p2_frames >= 35, "part 2 frame count with pre-roll: {p2_frames}");
        assert!(p1_first < 80, "part 1 starts dark: {p1_first}");
        assert!(p1_last > 180, "part 1 ends bright due to post-roll into part 2: {p1_last}");
        assert!(p2_first < 80, "part 2 starts dark due to pre-roll from part 1: {p2_first}");
        assert!(p2_last > 180, "part 2 ends bright: {p2_last}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn from_registry_accepts_uncapped_r16_split_settings() {
        use crate::settings_registry::{Origin, SettingValue};

        let mut reg = SettingsRegistry::new();
        reg.set("capture_scheduler.min_silence_ms", SettingValue::Int(60_000), Origin::UserOverride)
            .expect("uncapped min_silence_ms accepted");
        reg.set("capture_scheduler.scene_ratio", SettingValue::Int(5_000), Origin::UserOverride)
            .expect("uncapped scene_ratio accepted");
        reg.set("capture_scheduler.min_segment_ms", SettingValue::Int(3_600_000), Origin::UserOverride)
            .expect("uncapped min_segment_ms accepted");
        reg.set("capture_scheduler.pre_roll_ms", SettingValue::Int(30_000), Origin::UserOverride)
            .expect("uncapped pre_roll_ms accepted");
        reg.set("capture_scheduler.post_roll_ms", SettingValue::Int(30_000), Origin::UserOverride)
            .expect("uncapped post_roll_ms accepted");
        reg.set("capture_scheduler.episode_title", SettingValue::Text("Show S02E01".into()), Origin::UserOverride)
            .expect("episode_title setting accepted");
        reg.set("capture_scheduler.split_metrics_queue_capacity", SettingValue::Int(100_000), Origin::UserOverride)
            .expect("uncapped split_metrics_queue_capacity accepted");
        reg.set("capture_scheduler.scene_confirm_frames", SettingValue::Int(4), Origin::UserOverride)
            .expect("custom scene_confirm_frames accepted");
        reg.set("capture_scheduler.motion_average_weight", SettingValue::Float(0.25), Origin::UserOverride)
            .expect("custom motion_average_weight accepted");

        let parsed = SplitRules::from_registry(&reg);
        assert_eq!(parsed.min_silence_ms, 60_000);
        assert_eq!(parsed.scene_ratio_percent, 5_000);
        assert_eq!(parsed.min_segment_ms, 3_600_000);
        assert_eq!(parsed.pre_roll_ms, 30_000);
        assert_eq!(parsed.post_roll_ms, 30_000);
        assert_eq!(parsed.split_metrics_queue_capacity, 100_000);
        assert_eq!(parsed.scene_confirm_frames, 4);
        assert!((parsed.motion_average_weight - 0.25).abs() < 1e-9);
        assert_eq!(episode_title(&reg).as_deref(), Some("Show S02E01"));

        // Verify scene_confirm_frames takes effect in BoundaryDetector.
        let mut custom = rules();
        custom.scene_confirm_frames = 3;
        let mut detector = BoundaryDetector::new(custom);
        for step in 0..10 {
            assert!(detector.feed(&tick(step * 100, Some(-200), 10)).is_none());
        }
        assert!(detector.feed(&tick(1_500, Some(-200), 300)).is_none());
        assert!(
            detector.feed(&tick(1_600, Some(-200), 300)).is_none(),
            "2 hot frames must not confirm when scene_confirm_frames is 3"
        );
        let confirmed = detector
            .feed(&tick(1_700, Some(-200), 300))
            .expect("3rd consecutive hot frame must confirm when scene_confirm_frames is 3");
        assert_eq!(confirmed.kind, BoundaryKind::SceneChange);
        assert_eq!(confirmed.at_ms, 1_500);

        // Explicit 0 represents an uncapped queue.
        reg.set("capture_scheduler.split_metrics_queue_capacity", SettingValue::Int(0), Origin::UserOverride)
            .expect("0 (uncapped) split_metrics_queue_capacity accepted");
        assert_eq!(SplitRules::from_registry(&reg).split_metrics_queue_capacity, 0);
    }

    #[test]
    fn seeded_episode_title_splits_on_first_observed_change_at_tick_pts() {
        let mut splitter = LiveSplitter::new(rules());
        splitter.seed_episode_title("Show S01E01");

        // Even if early "Show S01E01" samples were evicted before observation,
        // the first observed sample carrying "Show S01E02" past min_segment_ms
        // splits at that exact metrics-timeline timestamp.
        let mut changed = tick(2_500, Some(-200), 0);
        changed.episode_title = Some("Show S01E02".into());
        let boundary = splitter
            .observe(&changed)
            .expect("seeded episode title must split on first changed title past min_segment_ms");
        assert_eq!(boundary.kind, BoundaryKind::Episode);
        assert_eq!(boundary.at_ms, 2_500);
        assert_eq!(boundary.title.as_deref(), Some("Show S01E02"));
    }

    #[test]
    fn untitled_recording_splits_when_live_episode_title_arrives_past_min_segment() {
        let mut detector = BoundaryDetector::new(rules());
        assert!(detector.feed(&tick(0, Some(-200), 0)).is_none());
        assert!(detector.feed(&tick(800, Some(-200), 0)).is_none());

        let mut titled = tick(2_000, Some(-200), 0);
        titled.episode_title = Some("Live Episode 2".into());
        let boundary = detector
            .feed(&titled)
            .expect("live episode title after untitled run past min_segment_ms must split");
        assert_eq!(boundary.kind, BoundaryKind::Episode);
        assert_eq!(boundary.at_ms, 2_000);
        assert_eq!(boundary.title.as_deref(), Some("Live Episode 2"));
    }
}
