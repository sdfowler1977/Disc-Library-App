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
/// are real media files (MP4, Hybrid MP4, fragmented fMP4, QuickTime MOV,
/// Matroska MKV, WebM, MPEG-TS, or FLV), the planned `[start_ms, end_ms]`
/// windows (including pre-roll and post-roll overlap) are applied directly to
/// the encoded output media while preserving the raw recorded files on disk.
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
    // collision with an unrelated existing file never leaves half-written parts.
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

    // Detect the recorded container format from the real file headers and
    // materialize every planned `[start_ms, end_ms]` window across the full
    // product container matrix (MP4, Hybrid MP4, fMP4, MOV, MKV, WebM, TS, FLV)
    // while preserving the raw recordings intact on disk.
    match detect_split_container(&sources[0], extension) {
        SplitContainer::Ebml { webm } => {
            return materialize_mkv_segments(
                base,
                folder,
                stem,
                extension,
                if webm { "webm" } else { "matroska" },
                segments,
                &sources,
                &targets,
            );
        }
        SplitContainer::Flv => {
            return materialize_flv_segments(
                base,
                folder,
                stem,
                extension,
                segments,
                &sources,
                &targets,
            );
        }
        SplitContainer::MpegTs => {
            return materialize_ts_segments(
                base,
                folder,
                stem,
                extension,
                segments,
                &sources,
                &targets,
            );
        }
        SplitContainer::FragmentedMp4 => {
            return materialize_fmp4_segments(
                base,
                folder,
                stem,
                extension,
                segments,
                &sources,
                &targets,
            );
        }
        SplitContainer::IsoBmff => {
            let mp4_tracks: Result<Vec<Vec<crate::media_pipeline::mp4::Mp4Track>>, String> =
                sources
                    .iter()
                    .map(|src| crate::media_pipeline::mp4::read_tracks(src))
                    .collect();
            if let Ok(part_tracks) = mp4_tracks {
                let all_have_stsz_video = part_tracks.iter().all(|tracks| {
                    tracks
                        .iter()
                        .find(|t| t.is_video())
                        .is_some_and(|v| !v.sizes.is_empty())
                });
                if all_have_stsz_video {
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
                // Fragmented MP4 where moov/stsz is empty and samples live in moof/mdat.
                return materialize_fmp4_segments(
                    base,
                    folder,
                    stem,
                    extension,
                    segments,
                    &sources,
                    &targets,
                );
            }
        }
        SplitContainer::Unknown => {}
    }

    if needs_roll_overlap {
        return Err(format!(
            "Planned pre/post-roll timing requires readable media parts (MP4, Hybrid MP4, fMP4, MOV, MKV, WebM, MPEG-TS, or FLV); could not parse {}",
            sources[0].display()
        ));
    }

    // Fallback for unrecognized non-overlapping files: copy into staged files
    // and publish while preserving raw recordings on disk.
    let stamp = unique_stage_stamp();
    let mut staged = Vec::with_capacity(segments.len());
    for (idx, (source, segment)) in sources.iter().zip(segments.iter()).enumerate() {
        let tmp = folder.join(format!(
            ".{stem}.split-copy-{idx}-{}-{stamp}.{extension}",
            std::process::id()
        ));
        if let Err(err) = std::fs::copy(source, &tmp) {
            for prev in &staged {
                let _ = std::fs::remove_file(prev);
            }
            return Err(format!(
                "Cannot copy split recording {}: {err}",
                source.display()
            ));
        }
        if extension.eq_ignore_ascii_case("mp4")
            || extension.eq_ignore_ascii_case("m4v")
            || extension.eq_ignore_ascii_case("mov")
        {
            if let Err(err) = tag_title(&tmp, &segment.title) {
                let _ = std::fs::remove_file(&tmp);
                for prev in &staged {
                    let _ = std::fs::remove_file(prev);
                }
                return Err(err);
            }
        }
        staged.push(tmp);
    }
    publish_staged_preserving_raw(staged, &targets, &sources, folder, stem, extension)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitContainer {
    IsoBmff,
    FragmentedMp4,
    Ebml { webm: bool },
    MpegTs,
    Flv,
    Unknown,
}

fn unique_stage_stamp() -> u64 {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    nanos ^ COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn detect_split_container(path: &Path, extension: &str) -> SplitContainer {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return SplitContainer::Unknown;
    };
    let mut head = [0u8; 576];
    let mut filled = 0usize;
    while filled < head.len() {
        match file.read(&mut head[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    let slice = &head[..filled];
    if slice.len() >= 4 && slice[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        let webm = slice.windows(4).any(|w| w == b"webm")
            || extension.eq_ignore_ascii_case("webm");
        return SplitContainer::Ebml { webm };
    }
    if slice.len() >= 4 && &slice[..3] == b"FLV" && slice[3] == 0x01 {
        return SplitContainer::Flv;
    }
    if slice.len() >= 8 && &slice[4..8] == b"ftyp" {
        if file_has_top_level_box(path, b"moof") {
            return SplitContainer::FragmentedMp4;
        }
        return SplitContainer::IsoBmff;
    }
    if crate::media_pipeline::transport::packet_layout(slice).is_some() {
        return SplitContainer::MpegTs;
    }
    SplitContainer::Unknown
}

fn file_has_top_level_box(path: &Path, wanted: &[u8; 4]) -> bool {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let Ok(len) = file.metadata().map(|m| m.len()) else {
        return false;
    };
    let mut pos = 0u64;
    let mut hdr = [0u8; 16];
    while pos + 8 <= len {
        if file.seek(SeekFrom::Start(pos)).is_err() || file.read_exact(&mut hdr[..8]).is_err() {
            break;
        }
        let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
        let fourcc = [hdr[4], hdr[5], hdr[6], hdr[7]];
        if &fourcc == wanted {
            return true;
        }
        let box_size = if size32 == 0 {
            len.saturating_sub(pos)
        } else if size32 == 1 {
            if pos + 16 > len || file.read_exact(&mut hdr[8..16]).is_err() {
                break;
            }
            u64::from_be_bytes(hdr[8..16].try_into().unwrap())
        } else {
            size32
        };
        if box_size < 8 {
            break;
        }
        pos = match pos.checked_add(box_size) {
            Some(next) if next <= len => next,
            _ => break,
        };
    }
    false
}

/// Move materialized segment files into `targets` while preserving every raw
/// recording file in `sources`. If a rendered target path equals a raw source
/// path, a non-colliding raw backup copy is saved before replacing `target`.
fn publish_staged_preserving_raw(
    staged_paths: Vec<PathBuf>,
    targets: &[PathBuf],
    sources: &[PathBuf],
    folder: &Path,
    stem: &str,
    extension: &str,
) -> R<Vec<PathBuf>> {
    for (idx, target) in targets.iter().enumerate() {
        if sources.iter().any(|src| src == target) {
            let mut attempt = 0u32;
            let backup = loop {
                let candidate = if idx == 0 && attempt == 0 {
                    folder.join(format!("{stem}_raw.{extension}"))
                } else if attempt == 0 {
                    folder.join(format!("{stem}_part{}_raw.{extension}", idx + 1))
                } else {
                    folder.join(format!(
                        "{stem}_part{}_raw{attempt}.{extension}",
                        idx + 1
                    ))
                };
                if !candidate.exists() {
                    break candidate;
                }
                attempt += 1;
            };
            if let Err(e) = std::fs::copy(target, &backup) {
                for path in &staged_paths {
                    let _ = std::fs::remove_file(path);
                }
                return Err(format!(
                    "Cannot preserve raw recording {} to {}: {e}",
                    target.display(),
                    backup.display()
                ));
            }
        }
    }

    let mut written = Vec::with_capacity(targets.len());
    for (idx, (staged, target)) in staged_paths.iter().zip(targets.iter()).enumerate() {
        if let Err(e) = std::fs::rename(staged, target) {
            for remaining in &staged_paths[idx..] {
                let _ = std::fs::remove_file(remaining);
            }
            return Err(format!(
                "Cannot move materialized split segment {} to {}: {e}",
                staged.display(),
                target.display()
            ));
        }
        written.push(target.clone());
    }
    Ok(written)
}

/// Frame-accurate H.264 AVCC window re-encoder shared by MKV, fMP4, TS, and FLV
/// materializers when a planned pre-roll start timestamp falls mid-GOP.
fn reencode_h264_avcc_window(
    avcc: &[u8],
    frames: &[(u64, bool, &[u8])],
    seg_start_ms: u64,
    seg_end_ms: u64,
    fps: u32,
    bitrate_kbps: u32,
) -> R<(u64, Vec<u8>, Vec<(u64, bool, Vec<u8>)>)> {
    use crate::media_pipeline::compute::ComputeTopology;
    use crate::media_pipeline::h264::{BaselineH264Decoder, H264EncoderConfig, RealH264Encoder};
    use crate::media_pipeline::types::MemoryPolicy;

    let kf_idx = frames
        .iter()
        .rposition(|(pts, kf, _)| *kf && *pts <= seg_start_ms)
        .ok_or_else(|| "No H.264 keyframe at or before segment start".to_owned())?;
    let mut dec = BaselineH264Decoder::from_avcc(avcc)?;
    let mut kept = Vec::new();
    for &(pts_ms, _, sample) in &frames[kf_idx..] {
        if pts_ms >= seg_end_ms && !kept.is_empty() {
            break;
        }
        let pic = dec.decode_avcc_sample(sample)?;
        if pts_ms >= seg_start_ms {
            kept.push((pts_ms, pic));
        }
    }
    if kept.is_empty() {
        return Err("No H.264 frames decoded inside requested roll window".to_owned());
    }
    let actual_start_ms = kept[0].0;
    let width = kept[0].1.width;
    let height = kept[0].1.height;
    let fps = fps.max(1);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(width, height, fps, bitrate_kbps.max(1_000));
    cfg.use_cabac = false;
    let mut enc = RealH264Encoder::with_config(cfg);
    let out_avcc = enc.avcc_record();
    let gop = (fps as usize).max(1);
    let mut out_frames = Vec::with_capacity(kept.len());
    for (idx, (pts_ms, pic)) in kept.into_iter().enumerate() {
        let rel_ms = pts_ms.saturating_sub(actual_start_ms);
        let force_idr = idx == 0 || idx % gop == 0;
        let (pkt, _) = enc.encode_yuv420p(
            &topology,
            &pic.y,
            &pic.u,
            &pic.v,
            rel_ms.saturating_mul(1_000),
            force_idr,
        );
        out_frames.push((rel_ms, pkt.keyframe, pkt.avcc_sample));
    }
    Ok((actual_start_ms, out_avcc, out_frames))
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

    let first_video = part_tracks[0]
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| "A recorded split part carries no video track".to_owned())?;
    if first_video.codec != "avc1" {
        return materialize_non_h264_mp4_segments(
            base,
            folder,
            stem,
            extension,
            segments,
            sources,
            targets,
            part_tracks,
        );
    }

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

    let stamp = unique_stage_stamp();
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
    publish_staged_preserving_raw(staged_paths, targets, sources, folder, stem, extension)
}

/// Direct sample-level concat and keyframe-aligned roll slicing for non-H.264
/// MP4/MOV recordings (HEVC, AV1, ProRes, DNxHR, FFV1, MJPEG).
#[allow(clippy::too_many_arguments)]
fn materialize_non_h264_mp4_segments(
    base: &Path,
    folder: &Path,
    stem: &str,
    extension: &str,
    segments: &[Segment],
    sources: &[PathBuf],
    targets: &[PathBuf],
    part_tracks: &[Vec<crate::media_pipeline::mp4::Mp4Track>],
) -> R<Vec<PathBuf>> {
    use crate::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer};
    use crate::media_pipeline::types::MediaTags;

    let first_video = part_tracks[0]
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| "A recorded split part carries no video track".to_owned())?;
    let video_fourcc: [u8; 4] = first_video
        .codec
        .as_bytes()
        .get(..4)
        .and_then(|s| s.try_into().ok())
        .unwrap_or(*b"avc1");
    let config_fourcc: [u8; 4] = match &video_fourcc {
        b"hvc1" | b"hev1" => *b"hvcC",
        b"av01" => *b"av1C",
        b"FFV1" => *b"glbl",
        _ => *b"avcC",
    };
    let fps = if first_video.sample_delta > 0 && first_video.timescale > 0 {
        ((first_video.timescale + first_video.sample_delta / 2) / first_video.sample_delta).max(1)
    } else {
        30
    };

    struct TimelineSample {
        pts_ms: u64,
        duration: u32,
        keyframe: bool,
        data: Vec<u8>,
    }

    let mut video_samples = Vec::new();
    let first_audio_tracks: Vec<&mp4::Mp4Track> =
        part_tracks[0].iter().filter(|t| t.is_audio()).collect();
    let mut audio_streams: Vec<Vec<TimelineSample>> =
        (0..first_audio_tracks.len()).map(|_| Vec::new()).collect();

    let mut base_ms = 0u64;
    for (part_idx, (src, tracks)) in sources.iter().zip(part_tracks.iter()).enumerate() {
        let mut file = std::fs::File::open(src)
            .map_err(|e| format!("Cannot open split part {}: {e}", src.display()))?;
        let v = tracks
            .iter()
            .find(|t| t.is_video())
            .ok_or_else(|| format!("Split part {} carries no video track", part_idx + 1))?;
        let v_scale = u64::from(v.timescale.max(1));
        let mut v_ticks = 0u64;
        for i in 0..v.sizes.len() {
            let dur = v.sample_durations.get(i).copied().unwrap_or(v.sample_delta.max(1));
            let pts_ms = base_ms.saturating_add(v_ticks.saturating_mul(1_000) / v_scale);
            let kf = v.sync_samples.is_empty() || v.sync_samples.contains(&((i + 1) as u32));
            let data = mp4::read_sample(&mut file, v, i)?;
            video_samples.push(TimelineSample {
                pts_ms,
                duration: dur,
                keyframe: kf,
                data,
            });
            v_ticks = v_ticks.saturating_add(u64::from(dur));
        }
        for (a_idx, a_track) in tracks.iter().filter(|t| t.is_audio()).enumerate() {
            if a_idx >= audio_streams.len() {
                break;
            }
            let a_scale = u64::from(a_track.timescale.max(1));
            let mut a_ticks = 0u64;
            for i in 0..a_track.sizes.len() {
                let dur = a_track
                    .sample_durations
                    .get(i)
                    .copied()
                    .unwrap_or(a_track.sample_delta.max(1));
                let pts_ms = base_ms.saturating_add(a_ticks.saturating_mul(1_000) / a_scale);
                let data = mp4::read_sample(&mut file, a_track, i)?;
                audio_streams[a_idx].push(TimelineSample {
                    pts_ms,
                    duration: dur,
                    keyframe: true,
                    data,
                });
                a_ticks = a_ticks.saturating_add(u64::from(dur));
            }
        }
        let part_ms = v_ticks.saturating_mul(1_000) / v_scale;
        base_ms = base_ms.saturating_add(part_ms);
    }

    if base_ms == 0 || video_samples.is_empty() {
        return Err(format!(
            "Recorded media {} has zero video duration and cannot be split",
            base.display()
        ));
    }

    let stamp = unique_stage_stamp();
    let mut staged_paths = Vec::with_capacity(segments.len());
    for (idx, segment) in segments.iter().enumerate() {
        let seg_start_ms = segment.start_ms.min(base_ms.saturating_sub(1));
        let seg_end_ms = segment.end_ms.min(base_ms);
        if seg_end_ms <= seg_start_ms {
            for p in &staged_paths {
                let _ = std::fs::remove_file(p);
            }
            return Err(format!(
                "Planned segment {} ({}) window [{}, {}] ms is empty within {base_ms} ms recording",
                segment.index, segment.title, segment.start_ms, segment.end_ms
            ));
        }
        let start_idx = video_samples
            .iter()
            .rposition(|s| s.keyframe && s.pts_ms <= seg_start_ms)
            .unwrap_or(0);
        let actual_start_ms = video_samples[start_idx].pts_ms;
        let end_idx = video_samples[start_idx..]
            .iter()
            .position(|s| s.pts_ms >= seg_end_ms)
            .map(|rel| (start_idx + rel).max(start_idx + 1))
            .unwrap_or(video_samples.len());
        let staged = folder.join(format!(
            ".{stem}.auto-split-part{}-{}-{stamp}.{extension}",
            idx + 1,
            std::process::id()
        ));
        let tags = MediaTags {
            title: segment.title.clone(),
            ..MediaTags::default()
        };
        let mut writer = Mp4Writer::create(
            &staged,
            first_video.width,
            first_video.height,
            fps,
            &tags,
            &[],
        )?;
        if extension.eq_ignore_ascii_case("mov") {
            writer.set_brand(Mp4Brand::QuickTime);
        }
        writer.set_video_codec(video_fourcc, config_fourcc, first_video.avcc_record.clone());
        if first_video.timescale > 0 && first_video.sample_delta > 0 {
            writer.set_picture_rate(first_video.timescale, first_video.sample_delta)?;
        }
        let mut out_audio_ids = Vec::with_capacity(first_audio_tracks.len());
        for track in &first_audio_tracks {
            let spec = if track.is_ac3 {
                AudioTrackSpec::ac3(
                    "Audio",
                    *b"und",
                    track.sample_rate.max(1),
                    track.channels.max(1),
                )
            } else if let Some(pcm) = track.pcm {
                AudioTrackSpec::pcm(
                    "Audio",
                    *b"und",
                    track.sample_rate.max(1),
                    track.channels.max(1),
                    pcm.depth,
                )
            } else {
                AudioTrackSpec::aac(
                    "Audio",
                    *b"und",
                    track.sample_rate.max(1),
                    track.channels.max(1),
                    track.audio_specific_config,
                )
            };
            out_audio_ids.push(writer.add_audio(spec));
        }
        let mut durations = Vec::with_capacity(end_idx - start_idx);
        for sample in &video_samples[start_idx..end_idx] {
            writer.write_video_sample(&sample.data, sample.keyframe)?;
            durations.push(sample.duration);
        }
        writer.set_video_durations(&durations)?;
        for (a_idx, &track_id) in out_audio_ids.iter().enumerate() {
            for sample in audio_streams[a_idx]
                .iter()
                .filter(|s| s.pts_ms >= actual_start_ms && s.pts_ms < seg_end_ms)
            {
                writer.write_audio_sample_with_duration(track_id, &sample.data, sample.duration)?;
            }
        }
        if let Err(err) = writer.finish() {
            let _ = std::fs::remove_file(&staged);
            for p in &staged_paths {
                let _ = std::fs::remove_file(p);
            }
            return Err(err);
        }
        staged_paths.push(staged);
    }

    publish_staged_preserving_raw(staged_paths, targets, sources, folder, stem, extension)
}

fn avcc_sample_is_idr(sample: &[u8]) -> bool {
    let mut pos = 0usize;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes([
            sample[pos],
            sample[pos + 1],
            sample[pos + 2],
            sample[pos + 3],
        ]) as usize;
        pos += 4;
        if len == 0 || pos + len > sample.len() {
            break;
        }
        if (sample[pos] & 0x1F) == 5 {
            return true;
        }
        pos += len;
    }
    false
}

/// Materialize planned pre/post-roll segments for Matroska (`.mkv`) and WebM
/// (`.webm`) recordings while preserving the raw recordings on disk.
#[allow(clippy::too_many_arguments)]
fn materialize_mkv_segments(
    base: &Path,
    folder: &Path,
    stem: &str,
    extension: &str,
    doc_type: &str,
    segments: &[Segment],
    sources: &[PathBuf],
    targets: &[PathBuf],
) -> R<Vec<PathBuf>> {
    use crate::media_pipeline::mkv::{
        self, MkvBlock, MkvTrackKind, MkvTrackSpec, MkvWriter,
    };
    use crate::media_pipeline::profile::Colour;

    let mut demuxed = Vec::with_capacity(sources.len());
    for src in sources {
        demuxed.push(mkv::read_mkv_media(src).map_err(|e| {
            format!("Cannot read {doc_type} split part {}: {e}", src.display())
        })?);
    }
    let first = &demuxed[0];
    let video_track = first
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .ok_or_else(|| format!("Recorded {doc_type} {} carries no video track", base.display()))?;
    let video_track_num = video_track.track_number;

    // Stitch every part's blocks onto one continuous timeline in milliseconds.
    let mut all_video: Vec<MkvBlock> = Vec::new();
    let mut all_other: Vec<MkvBlock> = Vec::new();
    let mut cumulative_ms = 0u64;
    let mut total_video_bytes = 0u64;

    for part in &demuxed {
        let part_video = part.tracks.iter().find(|t| t.track_type == 1);
        let default_step_ms = part_video
            .map(|t| (t.default_duration_ns / 1_000_000).max(1))
            .filter(|&d| d > 0)
            .unwrap_or(33);
        let mut video_pts = Vec::new();
        let mut max_pts = 0u64;
        for blk in &part.blocks {
            max_pts = max_pts.max(blk.pts_ms);
            if blk.track_number == video_track_num {
                video_pts.push(blk.pts_ms);
                total_video_bytes = total_video_bytes.saturating_add(blk.data.len() as u64);
                let true_keyframe = if video_track.codec_id == "V_MPEG4/ISO/AVC" {
                    avcc_sample_is_idr(&blk.data)
                } else {
                    blk.keyframe
                };
                all_video.push(MkvBlock {
                    track_number: blk.track_number,
                    pts_ms: cumulative_ms.saturating_add(blk.pts_ms),
                    duration_ms: blk.duration_ms,
                    keyframe: true_keyframe,
                    data: blk.data.clone(),
                });
            } else {
                all_other.push(MkvBlock {
                    track_number: blk.track_number,
                    pts_ms: cumulative_ms.saturating_add(blk.pts_ms),
                    duration_ms: blk.duration_ms,
                    keyframe: blk.keyframe,
                    data: blk.data.clone(),
                });
            }
        }
        let measured_step = video_pts
            .windows(2)
            .filter_map(|w| w[1].checked_sub(w[0]).filter(|&d| d > 0))
            .next()
            .unwrap_or(default_step_ms);
        let inferred_end = if part.blocks.is_empty() {
            0
        } else {
            max_pts.saturating_add(measured_step)
        };
        let part_duration = part.duration_ms.max(inferred_end);
        cumulative_ms = cumulative_ms.saturating_add(part_duration);
    }

    all_video.sort_by_key(|b| b.pts_ms);
    all_other.sort_by_key(|b| b.pts_ms);
    let timeline_ms = cumulative_ms;
    if timeline_ms == 0 || all_video.is_empty() {
        return Err(format!(
            "Recorded {doc_type} {} has zero video duration and cannot be split",
            base.display()
        ));
    }

    let step_ms = if video_track.default_duration_ns > 0 {
        (video_track.default_duration_ns / 1_000_000).max(1)
    } else {
        all_video
            .windows(2)
            .filter_map(|w| w[1].pts_ms.checked_sub(w[0].pts_ms).filter(|&d| d > 0))
            .next()
            .unwrap_or(33)
    };
    let fps = ((1_000 + step_ms / 2) / step_ms.max(1)).clamp(1, 240) as u32;
    let video_bitrate_kbps = ((total_video_bytes.saturating_mul(8)) / timeline_ms.max(1))
        .max(1_000)
        .min(u64::from(u32::MAX)) as u32;

    let base_specs: Vec<MkvTrackSpec> = first
        .tracks
        .iter()
        .map(|t| MkvTrackSpec {
            track_number: t.track_number,
            codec_id: t.codec_id.clone(),
            codec_private: t.codec_private.clone(),
            language: t.language,
            name: t.name.clone(),
            default_track: true,
            kind: match t.track_type {
                1 => MkvTrackKind::Video {
                    width: t.width.max(2),
                    height: t.height.max(2),
                    default_duration_ns: if t.default_duration_ns > 0 {
                        t.default_duration_ns
                    } else {
                        step_ms.saturating_mul(1_000_000)
                    },
                    colour: Colour::default(),
                    bits_per_channel: (t.bit_depth as u8).max(8),
                },
                2 => MkvTrackKind::Audio {
                    sample_rate: t.sample_rate.max(1),
                    channels: t.channels.max(1),
                },
                _ => MkvTrackKind::Subtitle,
            },
        })
        .collect();

    let stamp = unique_stage_stamp();
    let mut staged_paths = Vec::with_capacity(segments.len());

    for (idx, segment) in segments.iter().enumerate() {
        let seg_start_ms = segment.start_ms.min(timeline_ms.saturating_sub(1));
        let seg_end_ms = segment.end_ms.min(timeline_ms);
        if seg_end_ms <= seg_start_ms {
            for p in &staged_paths {
                let _ = std::fs::remove_file(p);
            }
            return Err(format!(
                "Planned segment {} ({}) window [{}, {}] ms is empty within {timeline_ms} ms recording",
                segment.index, segment.title, segment.start_ms, segment.end_ms
            ));
        }

        let mut seg_specs = base_specs.clone();
        let exact_kf_at_start = all_video
            .iter()
            .any(|b| b.keyframe && b.pts_ms == seg_start_ms);

        let (actual_start_ms, seg_video_blocks): (u64, Vec<MkvBlock>) =
            if video_track.codec_id == "V_MPEG4/ISO/AVC"
                && !video_track.codec_private.is_empty()
                && !exact_kf_at_start
            {
                let frame_refs: Vec<(u64, bool, &[u8])> = all_video
                    .iter()
                    .map(|b| (b.pts_ms, b.keyframe, b.data.as_slice()))
                    .collect();
                match reencode_h264_avcc_window(
                    &video_track.codec_private,
                    &frame_refs,
                    seg_start_ms,
                    seg_end_ms,
                    fps,
                    video_bitrate_kbps,
                ) {
                    Ok((actual_start, new_avcc, frames)) => {
                        if let Some(vspec) = seg_specs
                            .iter_mut()
                            .find(|s| s.track_number == video_track_num)
                        {
                            vspec.codec_private = new_avcc;
                        }
                        let blocks = frames
                            .into_iter()
                            .map(|(rel_ms, kf, data)| MkvBlock {
                                track_number: video_track_num,
                                pts_ms: rel_ms,
                                duration_ms: Some(step_ms),
                                keyframe: kf,
                                data,
                            })
                            .collect();
                        (actual_start, blocks)
                    }
                    Err(_) => slice_mkv_video_keyframe_aligned(&all_video, seg_start_ms, seg_end_ms),
                }
            } else {
                slice_mkv_video_keyframe_aligned(&all_video, seg_start_ms, seg_end_ms)
            };

        let mut seg_blocks = seg_video_blocks;
        for blk in &all_other {
            if blk.pts_ms >= actual_start_ms && blk.pts_ms < seg_end_ms {
                seg_blocks.push(MkvBlock {
                    track_number: blk.track_number,
                    pts_ms: blk.pts_ms.saturating_sub(actual_start_ms),
                    duration_ms: blk.duration_ms,
                    keyframe: blk.keyframe,
                    data: blk.data.clone(),
                });
            }
        }
        seg_blocks.sort_by_key(|b| (b.pts_ms, if b.track_number == video_track_num { 0 } else { 1 }));

        let seg_duration_ms = seg_end_ms.saturating_sub(actual_start_ms).max(step_ms);
        let staged = folder.join(format!(
            ".{stem}.auto-split-part{}-{}-{stamp}.{extension}",
            idx + 1,
            std::process::id()
        ));
        let tags: Vec<(String, String)> = if doc_type == "webm" {
            Vec::new()
        } else {
            vec![("TITLE".to_owned(), segment.title.clone())]
        };
        let mut writer = match MkvWriter::create_with_doc_type_and_tags(
            &staged,
            &segment.title,
            doc_type,
            &seg_specs,
            &tags,
        ) {
            Ok(w) => w,
            Err(err) => {
                for p in &staged_paths {
                    let _ = std::fs::remove_file(p);
                }
                return Err(err);
            }
        };
        let mut write_err = None;
        for blk in &seg_blocks {
            let is_subtitle = seg_specs
                .iter()
                .find(|s| s.track_number == blk.track_number)
                .is_some_and(|s| matches!(s.kind, MkvTrackKind::Subtitle));
            let res = if is_subtitle && blk.duration_ms.is_some() {
                writer.write_block_with_duration(
                    blk.track_number,
                    blk.pts_ms,
                    blk.duration_ms,
                    blk.keyframe,
                    &blk.data,
                )
            } else {
                writer.write_block(blk.track_number, blk.pts_ms, blk.keyframe, &blk.data)
            };
            if let Err(err) = res {
                write_err = Some(err);
                break;
            }
        }
        if let Some(err) = write_err {
            drop(writer);
            let _ = std::fs::remove_file(&staged);
            for p in &staged_paths {
                let _ = std::fs::remove_file(p);
            }
            return Err(err);
        }
        if let Err(err) = writer.finish(Some(seg_duration_ms)) {
            let _ = std::fs::remove_file(&staged);
            for p in &staged_paths {
                let _ = std::fs::remove_file(p);
            }
            return Err(err);
        }
        staged_paths.push(staged);
    }

    publish_staged_preserving_raw(staged_paths, targets, sources, folder, stem, extension)
}

fn slice_mkv_video_keyframe_aligned(
    all_video: &[crate::media_pipeline::mkv::MkvBlock],
    seg_start_ms: u64,
    seg_end_ms: u64,
) -> (u64, Vec<crate::media_pipeline::mkv::MkvBlock>) {
    let start_idx = all_video
        .iter()
        .rposition(|b| b.keyframe && b.pts_ms <= seg_start_ms)
        .unwrap_or(0);
    let actual_start_ms = all_video[start_idx].pts_ms;
    let mut out = Vec::new();
    for blk in &all_video[start_idx..] {
        if blk.pts_ms >= seg_end_ms && !out.is_empty() {
            break;
        }
        let mut cloned = blk.clone();
        cloned.pts_ms = blk.pts_ms.saturating_sub(actual_start_ms);
        out.push(cloned);
    }
    (actual_start_ms, out)
}

// ---------------------------------------------------------------------------
// Fragmented MP4 (`fmp4`) roll materialization
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Fmp4TrackInfo {
    track_id: u32,
    is_video: bool,
    timescale: u32,
    width: u32,
    height: u32,
    codec: [u8; 4],
    avcc: Vec<u8>,
    raw_trak: Vec<u8>,
    default_duration: u32,
    default_size: u32,
    default_flags: u32,
}

#[derive(Clone, Debug)]
struct Fmp4Sample {
    track_id: u32,
    pts_ms: u64,
    duration_ticks: u32,
    keyframe: bool,
    data: Vec<u8>,
}

fn mp4_iter_boxes(data: &[u8]) -> Vec<([u8; 4], usize, usize)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let mut fourcc = [0u8; 4];
        fourcc.copy_from_slice(&data[pos + 4..pos + 8]);
        let (body_start, end) = if size32 == 0 {
            (pos + 8, data.len())
        } else if size32 == 1 {
            if pos + 16 > data.len() {
                break;
            }
            let large = u64::from_be_bytes(data[pos + 8..pos + 16].try_into().unwrap());
            let Some(end) = usize::try_from(large).ok().and_then(|l| pos.checked_add(l)) else {
                break;
            };
            (pos + 16, end.min(data.len()))
        } else {
            let Some(end) = pos.checked_add(size32) else {
                break;
            };
            (pos + 8, end.min(data.len()))
        };
        if end < body_start || end <= pos {
            break;
        }
        out.push((fourcc, body_start, end));
        pos = end;
    }
    out
}

fn mp4_wrap_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let total = (8 + body.len()) as u32;
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(body);
    out
}

fn mp4_find_subbox<'a>(data: &'a [u8], wanted: &[u8; 4]) -> Option<&'a [u8]> {
    mp4_iter_boxes(data)
        .into_iter()
        .find(|(id, _, _)| id == wanted)
        .map(|(_, s, e)| &data[s..e])
}

fn parse_fmp4_part(path: &Path) -> R<(Vec<u8>, Vec<Fmp4TrackInfo>, Vec<Fmp4Sample>)> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Cannot read fMP4 part {}: {e}", path.display()))?;
    let top = mp4_iter_boxes(&bytes);
    let ftyp = top
        .iter()
        .find(|(id, _, _)| id == b"ftyp")
        .map(|&(_, s, e)| bytes[s - 8..e].to_vec())
        .unwrap_or_else(|| mp4_wrap_box(b"ftyp", b"iso5\x00\x00\x02\x00iso5iso6mp41"));
    let (_, moov_s, moov_e) = top
        .iter()
        .copied()
        .find(|(id, _, _)| id == b"moov")
        .ok_or_else(|| format!("fMP4 part {} is missing moov", path.display()))?;
    let moov = &bytes[moov_s..moov_e];

    let mut trex_defaults: std::collections::BTreeMap<u32, (u32, u32, u32)> =
        std::collections::BTreeMap::new();
    if let Some(mvex) = mp4_find_subbox(moov, b"mvex") {
        for (id, s, e) in mp4_iter_boxes(mvex) {
            if &id == b"trex" && e - s >= 24 {
                let b = &mvex[s..e];
                let tid = u32::from_be_bytes(b[4..8].try_into().unwrap());
                let def_dur = u32::from_be_bytes(b[12..16].try_into().unwrap());
                let def_sz = u32::from_be_bytes(b[16..20].try_into().unwrap());
                let def_fl = u32::from_be_bytes(b[20..24].try_into().unwrap());
                trex_defaults.insert(tid, (def_dur, def_sz, def_fl));
            }
        }
    }

    let mut tracks = Vec::new();
    for (id, s, e) in mp4_iter_boxes(moov) {
        if &id != b"trak" {
            continue;
        }
        let trak = &moov[s..e];
        let raw_trak = moov[s - 8..e].to_vec();
        let Some(tkhd) = mp4_find_subbox(trak, b"tkhd") else {
            continue;
        };
        if tkhd.len() < 84 {
            continue;
        }
        let ver = tkhd[0];
        let (track_id, w_off) = if ver == 1 && tkhd.len() >= 96 {
            (u32::from_be_bytes(tkhd[20..24].try_into().unwrap()), 88usize)
        } else {
            (u32::from_be_bytes(tkhd[12..16].try_into().unwrap()), 76usize)
        };
        let width = (u32::from_be_bytes(tkhd[w_off..w_off + 4].try_into().unwrap())) >> 16;
        let height = (u32::from_be_bytes(tkhd[w_off + 4..w_off + 8].try_into().unwrap())) >> 16;

        let Some(mdia) = mp4_find_subbox(trak, b"mdia") else {
            continue;
        };
        let timescale = mp4_find_subbox(mdia, b"mdhd")
            .and_then(|mdhd| {
                if mdhd.first() == Some(&1) && mdhd.len() >= 24 {
                    Some(u32::from_be_bytes(mdhd[20..24].try_into().unwrap()))
                } else if mdhd.len() >= 16 {
                    Some(u32::from_be_bytes(mdhd[12..16].try_into().unwrap()))
                } else {
                    None
                }
            })
            .unwrap_or(90_000)
            .max(1);
        let is_video = mp4_find_subbox(mdia, b"hdlr")
            .is_some_and(|h| h.len() >= 12 && &h[8..12] == b"vide");
        let mut codec = *b"avc1";
        let mut avcc = Vec::new();
        if let Some(stsd) = mp4_find_subbox(mdia, b"minf")
            .and_then(|m| mp4_find_subbox(m, b"stbl"))
            .and_then(|s| mp4_find_subbox(s, b"stsd"))
        {
            if stsd.len() >= 16 {
                if let Some((entry_fourcc, es, ee)) = mp4_iter_boxes(&stsd[8..]).into_iter().next() {
                    codec = entry_fourcc;
                    let entry = &stsd[8 + es..8 + ee];
                    if is_video && entry.len() > 78 {
                        if let Some(cfg) = mp4_find_subbox(&entry[78..], b"avcC") {
                            avcc = cfg.to_vec();
                        }
                    }
                }
            }
        }
        let (default_duration, default_size, default_flags) =
            trex_defaults.get(&track_id).copied().unwrap_or((0, 0, 0));
        tracks.push(Fmp4TrackInfo {
            track_id,
            is_video,
            timescale,
            width,
            height,
            codec,
            avcc,
            raw_trak,
            default_duration,
            default_size,
            default_flags,
        });
    }

    let mut samples = Vec::new();
    let mut track_next_decode: std::collections::BTreeMap<u32, u64> =
        std::collections::BTreeMap::new();
    for (id, moof_s, moof_e) in &top {
        if id != b"moof" {
            continue;
        }
        let moof_box_start = moof_s - 8;
        let moof = &bytes[*moof_s..*moof_e];
        for (tid, traf_s, traf_e) in mp4_iter_boxes(moof) {
            if &tid != b"traf" {
                continue;
            }
            let traf = &moof[traf_s..traf_e];
            let Some(tfhd) = mp4_find_subbox(traf, b"tfhd") else {
                continue;
            };
            if tfhd.len() < 8 {
                continue;
            }
            let tf_flags = u32::from_be_bytes([0, tfhd[1], tfhd[2], tfhd[3]]);
            let track_id = u32::from_be_bytes(tfhd[4..8].try_into().unwrap());
            let Some(tinfo) = tracks.iter().find(|t| t.track_id == track_id) else {
                continue;
            };
            let mut off = 8usize;
            let base_data_offset = if tf_flags & 0x000001 != 0 && off + 8 <= tfhd.len() {
                let v = u64::from_be_bytes(tfhd[off..off + 8].try_into().unwrap()) as usize;
                off += 8;
                v
            } else {
                moof_box_start
            };
            if tf_flags & 0x000002 != 0 {
                off += 4;
            }
            let tf_def_dur = if tf_flags & 0x000008 != 0 && off + 4 <= tfhd.len() {
                let v = u32::from_be_bytes(tfhd[off..off + 4].try_into().unwrap());
                off += 4;
                v
            } else {
                tinfo.default_duration
            };
            let tf_def_size = if tf_flags & 0x000010 != 0 && off + 4 <= tfhd.len() {
                let v = u32::from_be_bytes(tfhd[off..off + 4].try_into().unwrap());
                off += 4;
                v
            } else {
                tinfo.default_size
            };
            let tf_def_flags = if tf_flags & 0x000020 != 0 && off + 4 <= tfhd.len() {
                let v = u32::from_be_bytes(tfhd[off..off + 4].try_into().unwrap());
                v
            } else {
                tinfo.default_flags
            };

            let mut decode_time = mp4_find_subbox(traf, b"tfdt")
                .and_then(|tfdt| {
                    if tfdt.first() == Some(&1) && tfdt.len() >= 12 {
                        Some(u64::from_be_bytes(tfdt[4..12].try_into().unwrap()))
                    } else if tfdt.len() >= 8 {
                        Some(u64::from(u32::from_be_bytes(tfdt[4..8].try_into().unwrap())))
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| *track_next_decode.get(&track_id).unwrap_or(&0));

            for (sub_id, trun_s, trun_e) in mp4_iter_boxes(traf) {
                if &sub_id != b"trun" {
                    continue;
                }
                let trun = &traf[trun_s..trun_e];
                if trun.len() < 8 {
                    continue;
                }
                let tr_flags = u32::from_be_bytes([0, trun[1], trun[2], trun[3]]);
                let count = u32::from_be_bytes(trun[4..8].try_into().unwrap()) as usize;
                let mut p = 8usize;
                let data_offset = if tr_flags & 0x000001 != 0 && p + 4 <= trun.len() {
                    let v = i32::from_be_bytes(trun[p..p + 4].try_into().unwrap());
                    p += 4;
                    v
                } else {
                    0
                };
                let first_flags = if tr_flags & 0x000004 != 0 && p + 4 <= trun.len() {
                    let v = u32::from_be_bytes(trun[p..p + 4].try_into().unwrap());
                    p += 4;
                    Some(v)
                } else {
                    None
                };
                let mut cursor = (base_data_offset as isize + data_offset as isize).max(0) as usize;
                for idx in 0..count {
                    let dur = if tr_flags & 0x000100 != 0 && p + 4 <= trun.len() {
                        let v = u32::from_be_bytes(trun[p..p + 4].try_into().unwrap());
                        p += 4;
                        v
                    } else {
                        tf_def_dur
                    };
                    let size = if tr_flags & 0x000200 != 0 && p + 4 <= trun.len() {
                        let v = u32::from_be_bytes(trun[p..p + 4].try_into().unwrap());
                        p += 4;
                        v
                    } else {
                        tf_def_size
                    } as usize;
                    let sflags = if tr_flags & 0x000400 != 0 && p + 4 <= trun.len() {
                        let v = u32::from_be_bytes(trun[p..p + 4].try_into().unwrap());
                        p += 4;
                        v
                    } else if idx == 0 {
                        first_flags.unwrap_or(tf_def_flags)
                    } else {
                        tf_def_flags
                    };
                    if tr_flags & 0x000800 != 0 && p + 4 <= trun.len() {
                        p += 4;
                    }
                    if cursor + size > bytes.len() {
                        return Err(format!(
                            "Truncated fMP4 sample payload in {}",
                            path.display()
                        ));
                    }
                    let pts_ms = decode_time
                        .saturating_mul(1_000)
                        / u64::from(tinfo.timescale.max(1));
                    let keyframe = if !tinfo.is_video {
                        true
                    } else {
                        (sflags & 0x0001_0000) == 0
                    };
                    samples.push(Fmp4Sample {
                        track_id,
                        pts_ms,
                        duration_ticks: dur.max(1),
                        keyframe,
                        data: bytes[cursor..cursor + size].to_vec(),
                    });
                    cursor += size;
                    decode_time = decode_time.saturating_add(u64::from(dur.max(1)));
                }
            }
            track_next_decode.insert(track_id, decode_time);
        }
    }
    Ok((ftyp, tracks, samples))
}

fn replace_avcc_in_trak(raw_trak: &[u8], new_avcc: &[u8]) -> Vec<u8> {
    if raw_trak.len() < 8 {
        return raw_trak.to_vec();
    }
    fn rewrite(bytes: &[u8], new_avcc: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(bytes.len() + 32);
        for (id, s, e) in mp4_iter_boxes(bytes) {
            let body = &bytes[s..e];
            let replaced = match &id {
                b"trak" | b"mdia" | b"minf" | b"stbl" => mp4_wrap_box(&id, &rewrite(body, new_avcc)),
                b"stsd" if body.len() >= 8 => {
                    let mut stsd_body = body[..8].to_vec();
                    for (entry_id, es, ee) in mp4_iter_boxes(&body[8..]) {
                        let ebody = &body[8 + es..8 + ee];
                        if (&entry_id == b"avc1" || &entry_id == b"avc3") && ebody.len() > 78 {
                            let mut entry_out = ebody[..78].to_vec();
                            for (cid, cs, ce) in mp4_iter_boxes(&ebody[78..]) {
                                if &cid == b"avcC" {
                                    entry_out.extend_from_slice(&mp4_wrap_box(b"avcC", new_avcc));
                                } else {
                                    entry_out.extend_from_slice(&ebody[78 + cs - 8..78 + ce]);
                                }
                            }
                            stsd_body.extend_from_slice(&mp4_wrap_box(&entry_id, &entry_out));
                        } else {
                            stsd_body.extend_from_slice(&body[8 + es - 8..8 + ee]);
                        }
                    }
                    mp4_wrap_box(b"stsd", &stsd_body)
                }
                _ => bytes[s - 8..e].to_vec(),
            };
            out.extend_from_slice(&replaced);
        }
        out
    }
    rewrite(raw_trak, new_avcc)
}

fn write_fmp4_file(
    path: &Path,
    ftyp: &[u8],
    tracks: &[Fmp4TrackInfo],
    samples_by_track: &std::collections::BTreeMap<u32, Vec<Fmp4Sample>>,
    title: &str,
) -> R<()> {
    use std::io::Write;
    let mut file = std::fs::File::create(path)
        .map_err(|e| format!("Cannot create fMP4 segment {}: {e}", path.display()))?;
    file.write_all(ftyp).map_err(|e| e.to_string())?;

    // Build moov: mvhd + traks + mvex(trex...) + udta/meta/ilst/©nam
    let mut mvhd = vec![0u8; 100];
    mvhd[12..16].copy_from_slice(&1000u32.to_be_bytes()); // timescale = 1000
    // matrix unity
    mvhd[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    let next_tid = tracks.iter().map(|t| t.track_id).max().unwrap_or(0) + 1;
    mvhd[96..100].copy_from_slice(&next_tid.to_be_bytes());
    // rate = 1.0, volume = 1.0
    mvhd[20..24].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[24..26].copy_from_slice(&0x0100u16.to_be_bytes());

    let mut moov_body = mp4_wrap_box(b"mvhd", &mvhd);
    let mut mvex_body = Vec::new();
    for t in tracks {
        moov_body.extend_from_slice(&t.raw_trak);
        let mut trex = vec![0u8; 24];
        trex[4..8].copy_from_slice(&t.track_id.to_be_bytes());
        trex[8..12].copy_from_slice(&1u32.to_be_bytes()); // default_sample_description_index = 1
        trex[12..16].copy_from_slice(&t.default_duration.max(1).to_be_bytes());
        trex[16..20].copy_from_slice(&0u32.to_be_bytes());
        trex[20..24].copy_from_slice(&0u32.to_be_bytes());
        mvex_body.extend_from_slice(&mp4_wrap_box(b"trex", &trex));
    }
    moov_body.extend_from_slice(&mp4_wrap_box(b"mvex", &mvex_body));
    if !title.is_empty() {
        let mut data_body = Vec::with_capacity(8 + title.len());
        data_body.extend_from_slice(&1u32.to_be_bytes()); // UTF-8
        data_body.extend_from_slice(&0u32.to_be_bytes());
        data_body.extend_from_slice(title.as_bytes());
        let nam = mp4_wrap_box(b"\xa9nam", &mp4_wrap_box(b"data", &data_body));
        let ilst = mp4_wrap_box(b"ilst", &nam);
        let mut hdlr = vec![0u8; 25];
        hdlr[8..12].copy_from_slice(b"mdir");
        let mut meta_body = vec![0u8; 4];
        meta_body.extend_from_slice(&mp4_wrap_box(b"hdlr", &hdlr));
        meta_body.extend_from_slice(&ilst);
        moov_body.extend_from_slice(&mp4_wrap_box(b"udta", &mp4_wrap_box(b"meta", &meta_body)));
    }
    file.write_all(&mp4_wrap_box(b"moov", &moov_body))
        .map_err(|e| e.to_string())?;

    // Emit one clean fragment carrying all track samples for this segment.
    let mut mdat_payload = Vec::new();
    struct FragTrack<'a> {
        track_id: u32,
        is_video: bool,
        samples: &'a [Fmp4Sample],
        payload_offset: usize,
    }
    let mut frag_tracks = Vec::new();
    for t in tracks {
        if let Some(list) = samples_by_track.get(&t.track_id) {
            if !list.is_empty() {
                let payload_offset = mdat_payload.len();
                for s in list {
                    mdat_payload.extend_from_slice(&s.data);
                }
                frag_tracks.push(FragTrack {
                    track_id: t.track_id,
                    is_video: t.is_video,
                    samples: list.as_slice(),
                    payload_offset,
                });
            }
        }
    }

    let build_moof = |moof_size_guess: usize| -> Vec<u8> {
        let mut mfhd = vec![0u8; 8];
        mfhd[4..8].copy_from_slice(&1u32.to_be_bytes());
        let mut moof_body = mp4_wrap_box(b"mfhd", &mfhd);
        for ft in &frag_tracks {
            let mut tfhd = vec![0u8; 8];
            // default-base-is-moof (0x020000)
            tfhd[1] = 0x02;
            tfhd[4..8].copy_from_slice(&ft.track_id.to_be_bytes());
            let mut tfdt = vec![0u8; 12];
            tfdt[0] = 1; // version 1 (64-bit baseMediaDecodeTime = 0)
            let mut trun = Vec::with_capacity(12 + ft.samples.len() * 12);
            // version 0, flags = data-offset(0x01) | duration(0x100) | size(0x200) | flags(0x400)
            trun.extend_from_slice(&[0x00, 0x00, 0x07, 0x01]);
            trun.extend_from_slice(&(ft.samples.len() as u32).to_be_bytes());
            let data_offset = (moof_size_guess + 8 + ft.payload_offset) as i32;
            trun.extend_from_slice(&data_offset.to_be_bytes());
            for s in ft.samples {
                trun.extend_from_slice(&s.duration_ticks.max(1).to_be_bytes());
                trun.extend_from_slice(&(s.data.len() as u32).to_be_bytes());
                let flags: u32 = if !ft.is_video || s.keyframe {
                    0x0200_0000
                } else {
                    0x0101_0000
                };
                trun.extend_from_slice(&flags.to_be_bytes());
            }
            let mut traf_body = mp4_wrap_box(b"tfhd", &tfhd);
            traf_body.extend_from_slice(&mp4_wrap_box(b"tfdt", &tfdt));
            traf_body.extend_from_slice(&mp4_wrap_box(b"trun", &trun));
            moof_body.extend_from_slice(&mp4_wrap_box(b"traf", &traf_body));
        }
        mp4_wrap_box(b"moof", &moof_body)
    };
    let pass1 = build_moof(0);
    let moof = build_moof(pass1.len());
    file.write_all(&moof).map_err(|e| e.to_string())?;
    file.write_all(&mp4_wrap_box(b"mdat", &mdat_payload))
        .map_err(|e| e.to_string())?;
    file.sync_data().map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn materialize_fmp4_segments(
    base: &Path,
    folder: &Path,
    stem: &str,
    extension: &str,
    segments: &[Segment],
    sources: &[PathBuf],
    targets: &[PathBuf],
) -> R<Vec<PathBuf>> {
    let mut parsed_parts = Vec::with_capacity(sources.len());
    for src in sources {
        parsed_parts.push(parse_fmp4_part(src)?);
    }
    let ftyp = parsed_parts[0].0.clone();
    let tracks = parsed_parts[0].1.clone();
    let video_track = tracks
        .iter()
        .find(|t| t.is_video)
        .ok_or_else(|| format!("Recorded fMP4 {} carries no video track", base.display()))?
        .clone();

    let mut all_video: Vec<Fmp4Sample> = Vec::new();
    let mut all_audio: std::collections::BTreeMap<u32, Vec<Fmp4Sample>> =
        std::collections::BTreeMap::new();
    let mut cumulative_ms = 0u64;
    let mut total_video_bytes = 0u64;

    for (_, part_tracks, part_samples) in &parsed_parts {
        let mut part_video_ticks = 0u64;
        let part_v_scale = part_tracks
            .iter()
            .find(|t| t.is_video)
            .map(|t| u64::from(t.timescale.max(1)))
            .unwrap_or(u64::from(video_track.timescale.max(1)));
        for s in part_samples {
            let mut shifted = s.clone();
            shifted.pts_ms = cumulative_ms.saturating_add(s.pts_ms);
            if s.track_id == video_track.track_id {
                part_video_ticks = part_video_ticks.saturating_add(u64::from(s.duration_ticks));
                total_video_bytes = total_video_bytes.saturating_add(s.data.len() as u64);
                all_video.push(shifted);
            } else {
                all_audio.entry(s.track_id).or_default().push(shifted);
            }
        }
        let part_ms = part_video_ticks.saturating_mul(1_000) / part_v_scale;
        cumulative_ms = cumulative_ms.saturating_add(part_ms);
    }

    let timeline_ms = cumulative_ms;
    if timeline_ms == 0 || all_video.is_empty() {
        return Err(format!(
            "Recorded fMP4 {} has zero video duration and cannot be split",
            base.display()
        ));
    }

    let avg_dur_ticks = all_video[0].duration_ticks.max(1);
    let fps = ((video_track.timescale + avg_dur_ticks / 2) / avg_dur_ticks).clamp(1, 240);
    let bitrate_kbps = ((total_video_bytes.saturating_mul(8)) / timeline_ms.max(1))
        .max(1_000)
        .min(u64::from(u32::MAX)) as u32;

    let stamp = unique_stage_stamp();
    let mut staged_paths = Vec::with_capacity(segments.len());

    for (idx, segment) in segments.iter().enumerate() {
        let seg_start_ms = segment.start_ms.min(timeline_ms.saturating_sub(1));
        let seg_end_ms = segment.end_ms.min(timeline_ms);
        if seg_end_ms <= seg_start_ms {
            for p in &staged_paths {
                let _ = std::fs::remove_file(p);
            }
            return Err(format!(
                "Planned segment {} ({}) window [{}, {}] ms is empty within {timeline_ms} ms recording",
                segment.index, segment.title, segment.start_ms, segment.end_ms
            ));
        }

        let mut seg_tracks = tracks.clone();
        let exact_kf = all_video
            .iter()
            .any(|s| s.keyframe && s.pts_ms == seg_start_ms);

        let (actual_start_ms, seg_video): (u64, Vec<Fmp4Sample>) =
            if &video_track.codec == b"avc1" && !video_track.avcc.is_empty() && !exact_kf {
                let refs: Vec<(u64, bool, &[u8])> = all_video
                    .iter()
                    .map(|s| (s.pts_ms, s.keyframe, s.data.as_slice()))
                    .collect();
                match reencode_h264_avcc_window(
                    &video_track.avcc,
                    &refs,
                    seg_start_ms,
                    seg_end_ms,
                    fps,
                    bitrate_kbps,
                ) {
                    Ok((actual_start, new_avcc, frames)) => {
                        if let Some(vt) = seg_tracks
                            .iter_mut()
                            .find(|t| t.track_id == video_track.track_id)
                        {
                            vt.raw_trak = replace_avcc_in_trak(&vt.raw_trak, &new_avcc);
                            vt.avcc = new_avcc;
                        }
                        let samples = frames
                            .into_iter()
                            .map(|(rel_ms, kf, data)| Fmp4Sample {
                                track_id: video_track.track_id,
                                pts_ms: rel_ms,
                                duration_ticks: avg_dur_ticks,
                                keyframe: kf,
                                data,
                            })
                            .collect();
                        (actual_start, samples)
                    }
                    Err(_) => slice_fmp4_video_keyframe_aligned(&all_video, seg_start_ms, seg_end_ms),
                }
            } else {
                slice_fmp4_video_keyframe_aligned(&all_video, seg_start_ms, seg_end_ms)
            };

        let mut samples_by_track: std::collections::BTreeMap<u32, Vec<Fmp4Sample>> =
            std::collections::BTreeMap::new();
        samples_by_track.insert(video_track.track_id, seg_video);
        for (&tid, list) in &all_audio {
            let sliced: Vec<Fmp4Sample> = list
                .iter()
                .filter(|s| s.pts_ms >= actual_start_ms && s.pts_ms < seg_end_ms)
                .map(|s| Fmp4Sample {
                    track_id: tid,
                    pts_ms: s.pts_ms.saturating_sub(actual_start_ms),
                    duration_ticks: s.duration_ticks,
                    keyframe: true,
                    data: s.data.clone(),
                })
                .collect();
            samples_by_track.insert(tid, sliced);
        }

        let staged = folder.join(format!(
            ".{stem}.auto-split-part{}-{}-{stamp}.{extension}",
            idx + 1,
            std::process::id()
        ));
        if let Err(err) =
            write_fmp4_file(&staged, &ftyp, &seg_tracks, &samples_by_track, &segment.title)
        {
            let _ = std::fs::remove_file(&staged);
            for p in &staged_paths {
                let _ = std::fs::remove_file(p);
            }
            return Err(err);
        }
        staged_paths.push(staged);
    }

    publish_staged_preserving_raw(staged_paths, targets, sources, folder, stem, extension)
}

fn slice_fmp4_video_keyframe_aligned(
    all_video: &[Fmp4Sample],
    seg_start_ms: u64,
    seg_end_ms: u64,
) -> (u64, Vec<Fmp4Sample>) {
    let start_idx = all_video
        .iter()
        .rposition(|s| s.keyframe && s.pts_ms <= seg_start_ms)
        .unwrap_or(0);
    let actual_start_ms = all_video[start_idx].pts_ms;
    let mut out = Vec::new();
    for s in &all_video[start_idx..] {
        if s.pts_ms >= seg_end_ms && !out.is_empty() {
            break;
        }
        let mut cloned = s.clone();
        cloned.pts_ms = s.pts_ms.saturating_sub(actual_start_ms);
        out.push(cloned);
    }
    (actual_start_ms, out)
}

// ---------------------------------------------------------------------------
// MPEG-TS (`.ts`) roll materialization
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct TsUnit {
    pid: u16,
    pts_90k: u64,
    keyframe: bool,
    payload: Vec<u8>,
}

fn annexb_split_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0usize;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 {
            if i + 4 <= data.len() && data[i + 2] == 0 && data[i + 3] == 1 {
                starts.push((i, i + 4));
                i += 4;
                continue;
            }
            if data[i + 2] == 1 {
                starts.push((i, i + 3));
                i += 3;
                continue;
            }
        }
        i += 1;
    }
    let mut nals = Vec::with_capacity(starts.len());
    for idx in 0..starts.len() {
        let start = starts[idx].1;
        let end = starts.get(idx + 1).map(|s| s.0).unwrap_or(data.len());
        if start < end {
            nals.push(&data[start..end]);
        }
    }
    nals
}

fn annexb_to_avcc_sample(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    for nal in annexb_split_nals(data) {
        let ntype = nal[0] & 0x1F;
        // Skip AUD (9); keep slice/SPS/PPS/IDR NALs length-prefixed.
        if ntype == 9 {
            continue;
        }
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    out
}

fn avcc_record_from_annexb(units: &[TsUnit]) -> Option<Vec<u8>> {
    let mut sps: Option<Vec<u8>> = None;
    let mut pps: Option<Vec<u8>> = None;
    for u in units {
        for nal in annexb_split_nals(&u.payload) {
            match nal[0] & 0x1F {
                7 if sps.is_none() && nal.len() >= 4 => sps = Some(nal.to_vec()),
                8 if pps.is_none() => pps = Some(nal.to_vec()),
                _ => {}
            }
        }
        if sps.is_some() && pps.is_some() {
            break;
        }
    }
    let sps = sps?;
    let pps = pps?;
    let mut avcc = vec![1, sps[1], sps[2], sps[3], 0xFF, 0xE1];
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&sps);
    avcc.push(1);
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&pps);
    Some(avcc)
}

fn avcc_sample_to_annexb(avcc_record: &[u8], sample: &[u8], include_sps_pps: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(sample.len() + 64);
    if include_sps_pps && avcc_record.len() >= 8 {
        let num_sps = usize::from(avcc_record[5] & 0x1F);
        let mut p = 6usize;
        for _ in 0..num_sps {
            if p + 2 > avcc_record.len() {
                break;
            }
            let len = u16::from_be_bytes([avcc_record[p], avcc_record[p + 1]]) as usize;
            p += 2;
            if p + len <= avcc_record.len() {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(&avcc_record[p..p + len]);
            }
            p += len;
        }
        if p < avcc_record.len() {
            let num_pps = usize::from(avcc_record[p]);
            p += 1;
            for _ in 0..num_pps {
                if p + 2 > avcc_record.len() {
                    break;
                }
                let len = u16::from_be_bytes([avcc_record[p], avcc_record[p + 1]]) as usize;
                p += 2;
                if p + len <= avcc_record.len() {
                    out.extend_from_slice(&[0, 0, 0, 1]);
                    out.extend_from_slice(&avcc_record[p..p + len]);
                }
                p += len;
            }
        }
    }
    let mut pos = 0usize;
    while pos + 4 <= sample.len() {
        let len = u32::from_be_bytes(sample[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + len > sample.len() {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&sample[pos..pos + len]);
        pos += len;
    }
    out
}

fn ts_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            crc = if (crc & 0x8000_0000) != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn ts_write_section_packet(
    file: &mut std::fs::File,
    pid: u16,
    cc: &mut u8,
    section: &[u8],
) -> R<()> {
    use std::io::Write;
    let mut pkt = [0xFFu8; 188];
    pkt[0] = 0x47;
    pkt[1] = 0x40 | ((pid >> 8) as u8 & 0x1F);
    pkt[2] = (pid & 0xFF) as u8;
    pkt[3] = 0x10 | (*cc & 0x0F);
    *cc = (*cc + 1) & 0x0F;
    pkt[4] = 0x00; // pointer_field
    let take = section.len().min(183);
    pkt[5..5 + take].copy_from_slice(&section[..take]);
    file.write_all(&pkt).map_err(|e| e.to_string())
}

fn ts_write_pes(
    file: &mut std::fs::File,
    pid: u16,
    stream_id: u8,
    cc: &mut u8,
    pts_90k: u64,
    random_access: bool,
    pcr_90k: Option<u64>,
    payload: &[u8],
    unbounded_video: bool,
) -> R<()> {
    use std::io::Write;
    let pts = pts_90k & 0x1_FFFF_FFFF;
    let pts_bytes = [
        0x21 | (((pts >> 30) as u8 & 0x07) << 1),
        ((pts >> 22) & 0xFF) as u8,
        0x01 | (((pts >> 15) as u8 & 0x7F) << 1),
        ((pts >> 7) & 0xFF) as u8,
        0x01 | (((pts & 0x7F) as u8) << 1),
    ];
    let total_after_len = 3 + 5 + payload.len();
    let pes_len: u16 = if unbounded_video || total_after_len > usize::from(u16::MAX) {
        0
    } else {
        total_after_len as u16
    };
    let mut pes = Vec::with_capacity(14 + payload.len());
    pes.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
    pes.extend_from_slice(&pes_len.to_be_bytes());
    pes.extend_from_slice(&[0x84, 0x80, 0x05]);
    pes.extend_from_slice(&pts_bytes);
    pes.extend_from_slice(payload);

    let mut cursor = 0usize;
    let mut first = true;
    while cursor < pes.len() {
        let mut pkt = [0xFFu8; 188];
        pkt[0] = 0x47;
        pkt[1] = (if first { 0x40 } else { 0x00 }) | ((pid >> 8) as u8 & 0x1F);
        pkt[2] = (pid & 0xFF) as u8;
        let min_adapt = if first && pcr_90k.is_some() {
            8
        } else if first && random_access {
            2
        } else {
            0
        };
        let remain = pes.len() - cursor;
        let max_payload = 184 - min_adapt;
        let (adapt_total, payload_take) = if remain >= max_payload {
            (min_adapt, max_payload)
        } else {
            ((184 - remain).max(min_adapt), remain)
        };
        pkt[3] = (if adapt_total > 0 { 0x30 } else { 0x10 }) | (*cc & 0x0F);
        *cc = (*cc + 1) & 0x0F;
        if adapt_total > 0 {
            let adapt_len = (adapt_total - 1) as u8;
            pkt[4] = adapt_len;
            if adapt_len >= 1 {
                let mut flags = 0u8;
                if first && random_access {
                    flags |= 0x40;
                }
                if first && pcr_90k.is_some() && adapt_len >= 7 {
                    flags |= 0x10;
                }
                pkt[5] = flags;
                if (flags & 0x10) != 0 {
                    let base = pcr_90k.unwrap_or(0) & 0x1_FFFF_FFFF;
                    pkt[6] = ((base >> 25) & 0xFF) as u8;
                    pkt[7] = ((base >> 17) & 0xFF) as u8;
                    pkt[8] = ((base >> 9) & 0xFF) as u8;
                    pkt[9] = ((base >> 1) & 0xFF) as u8;
                    pkt[10] = (((base & 1) as u8) << 7) | 0x7E;
                    pkt[11] = 0x00;
                }
            }
        }
        let p_start = 4 + adapt_total;
        pkt[p_start..p_start + payload_take].copy_from_slice(&pes[cursor..cursor + payload_take]);
        file.write_all(&pkt).map_err(|e| e.to_string())?;
        cursor += payload_take;
        first = false;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn materialize_ts_segments(
    base: &Path,
    folder: &Path,
    stem: &str,
    extension: &str,
    segments: &[Segment],
    sources: &[PathBuf],
    targets: &[PathBuf],
) -> R<Vec<PathBuf>> {
    use crate::media_pipeline::transport::{Codec, TsDemuxer};
    use std::collections::BTreeMap;

    let mut video_codec: Option<Codec> = None;
    let mut video_pid: Option<u16> = None;
    let mut audio_pids: BTreeMap<u16, (Codec, [u8; 3])> = BTreeMap::new();
    let mut all_video: Vec<TsUnit> = Vec::new();
    let mut all_audio: Vec<TsUnit> = Vec::new();
    let mut cumulative_90k = 0u64;
    let mut total_video_bytes = 0u64;

    for src in sources {
        let mut demuxer = TsDemuxer::open(src)?;
        let mut active: BTreeMap<u16, (Codec, [u8; 3], Option<u64>, Vec<u8>)> = BTreeMap::new();
        let mut part_units: Vec<(u16, Codec, [u8; 3], u64, Vec<u8>)> = Vec::new();
        let mut part_first_pts: Option<u64> = None;
        let mut last_pid_pts: BTreeMap<u16, u64> = BTreeMap::new();

        while let Some(chunk) = demuxer.next_chunk()? {
            if chunk.pes_start {
                if let Some((codec, lang, pts, buf)) = active.remove(&chunk.pid) {
                    if !buf.is_empty() {
                        let resolved_pts = pts
                            .or_else(|| last_pid_pts.get(&chunk.pid).copied())
                            .unwrap_or(0);
                        part_first_pts = Some(part_first_pts.map_or(resolved_pts, |m| m.min(resolved_pts)));
                        part_units.push((chunk.pid, codec, lang, resolved_pts, buf));
                    }
                }
                if let Some(p) = chunk.pts {
                    last_pid_pts.insert(chunk.pid, p);
                }
                active.insert(
                    chunk.pid,
                    (chunk.codec, chunk.language, chunk.pts, chunk.data),
                );
            } else if let Some(entry) = active.get_mut(&chunk.pid) {
                entry.3.extend_from_slice(&chunk.data);
            }
        }
        for (pid, (codec, lang, pts, buf)) in active {
            if !buf.is_empty() {
                let resolved_pts = pts.or_else(|| last_pid_pts.get(&pid).copied()).unwrap_or(0);
                part_first_pts = Some(part_first_pts.map_or(resolved_pts, |m| m.min(resolved_pts)));
                part_units.push((pid, codec, lang, resolved_pts, buf));
            }
        }
        let origin = part_first_pts.unwrap_or(0);
        let mut part_v_pts = Vec::new();
        for (pid, codec, lang, pts, payload) in part_units {
            let rel_90k = pts.saturating_sub(origin);
            let is_vid = matches!(codec, Codec::H264 | Codec::Hevc | Codec::Video);
            if is_vid {
                if video_pid.is_none() {
                    video_pid = Some(pid);
                    video_codec = Some(codec);
                }
                if video_pid == Some(pid) {
                    let kf = match codec {
                        Codec::H264 => annexb_split_nals(&payload)
                            .iter()
                            .any(|n| (n[0] & 0x1F) == 5),
                        Codec::Hevc => annexb_split_nals(&payload)
                            .iter()
                            .any(|n| matches!((n[0] >> 1) & 0x3F, 19..=21)),
                        _ => true,
                    };
                    part_v_pts.push(rel_90k);
                    total_video_bytes = total_video_bytes.saturating_add(payload.len() as u64);
                    all_video.push(TsUnit {
                        pid,
                        pts_90k: cumulative_90k.saturating_add(rel_90k),
                        keyframe: kf,
                        payload,
                    });
                }
            } else if matches!(codec, Codec::Aac | Codec::Ac3 | Codec::MpegAudio) {
                audio_pids.entry(pid).or_insert((codec, lang));
                all_audio.push(TsUnit {
                    pid,
                    pts_90k: cumulative_90k.saturating_add(rel_90k),
                    keyframe: true,
                    payload,
                });
            }
        }
        part_v_pts.sort_unstable();
        let step_90k = part_v_pts
            .windows(2)
            .filter_map(|w| w[1].checked_sub(w[0]).filter(|&d| d > 0))
            .next()
            .unwrap_or(3_000);
        let part_span = part_v_pts
            .last()
            .copied()
            .map(|last| last.saturating_add(step_90k))
            .unwrap_or(0);
        cumulative_90k = cumulative_90k.saturating_add(part_span);
    }

    all_video.sort_by_key(|u| u.pts_90k);
    all_audio.sort_by_key(|u| u.pts_90k);
    let timeline_ms = cumulative_90k / 90;
    let Some(v_codec) = video_codec else {
        return Err(format!("Recorded MPEG-TS {} carries no video PID", base.display()));
    };
    if timeline_ms == 0 || all_video.is_empty() {
        return Err(format!(
            "Recorded MPEG-TS {} has zero video duration and cannot be split",
            base.display()
        ));
    }
    let step_90k = all_video
        .windows(2)
        .filter_map(|w| w[1].pts_90k.checked_sub(w[0].pts_90k).filter(|&d| d > 0))
        .next()
        .unwrap_or(3_000);
    let fps = ((90_000 + step_90k / 2) / step_90k.max(1)).clamp(1, 240) as u32;
    let bitrate_kbps = ((total_video_bytes.saturating_mul(8)) / timeline_ms.max(1))
        .max(1_000)
        .min(u64::from(u32::MAX)) as u32;
    let h264_avcc = if v_codec == Codec::H264 {
        avcc_record_from_annexb(&all_video)
    } else {
        None
    };

    let stamp = unique_stage_stamp();
    let mut staged_paths = Vec::with_capacity(segments.len());

    for (idx, segment) in segments.iter().enumerate() {
        let seg_start_ms = segment.start_ms.min(timeline_ms.saturating_sub(1));
        let seg_end_ms = segment.end_ms.min(timeline_ms);
        if seg_end_ms <= seg_start_ms {
            for p in &staged_paths {
                let _ = std::fs::remove_file(p);
            }
            return Err(format!(
                "Planned segment {} ({}) window [{}, {}] ms is empty within {timeline_ms} ms recording",
                segment.index, segment.title, segment.start_ms, segment.end_ms
            ));
        }

        let exact_kf = all_video
            .iter()
            .any(|u| u.keyframe && (u.pts_90k / 90) == seg_start_ms);

        let (actual_start_90k, seg_video): (u64, Vec<TsUnit>) =
            if v_codec == Codec::H264 && !exact_kf {
                if let Some(ref avcc) = h264_avcc {
                    let avcc_samples: Vec<(u64, bool, Vec<u8>)> = all_video
                        .iter()
                        .map(|u| (u.pts_90k / 90, u.keyframe, annexb_to_avcc_sample(&u.payload)))
                        .collect();
                    let refs: Vec<(u64, bool, &[u8])> = avcc_samples
                        .iter()
                        .map(|(pts, kf, buf)| (*pts, *kf, buf.as_slice()))
                        .collect();
                    match reencode_h264_avcc_window(
                        avcc,
                        &refs,
                        seg_start_ms,
                        seg_end_ms,
                        fps,
                        bitrate_kbps,
                    ) {
                        Ok((actual_start_ms, out_avcc, frames)) => {
                            let units = frames
                                .into_iter()
                                .map(|(rel_ms, kf, sample)| TsUnit {
                                    pid: 0x0100,
                                    pts_90k: rel_ms.saturating_mul(90),
                                    keyframe: kf,
                                    payload: avcc_sample_to_annexb(&out_avcc, &sample, kf),
                                })
                                .collect();
                            (actual_start_ms.saturating_mul(90), units)
                        }
                        Err(_) => slice_ts_video_keyframe_aligned(&all_video, seg_start_ms, seg_end_ms),
                    }
                } else {
                    slice_ts_video_keyframe_aligned(&all_video, seg_start_ms, seg_end_ms)
                }
            } else {
                slice_ts_video_keyframe_aligned(&all_video, seg_start_ms, seg_end_ms)
            };

        let seg_end_90k = seg_end_ms.saturating_mul(90);
        let seg_audio: Vec<TsUnit> = all_audio
            .iter()
            .filter(|u| u.pts_90k >= actual_start_90k && u.pts_90k < seg_end_90k)
            .map(|u| TsUnit {
                pid: u.pid,
                pts_90k: u.pts_90k.saturating_sub(actual_start_90k),
                keyframe: true,
                payload: u.payload.clone(),
            })
            .collect();

        let staged = folder.join(format!(
            ".{stem}.auto-split-part{}-{}-{stamp}.{extension}",
            idx + 1,
            std::process::id()
        ));
        let write_res = (|| -> R<()> {
            let mut file = std::fs::File::create(&staged)
                .map_err(|e| format!("Cannot create TS segment {}: {e}", staged.display()))?;
            let mut cc_pat = 0u8;
            let mut cc_pmt = 0u8;
            let mut cc_vid = 0u8;
            let mut cc_aud: BTreeMap<u16, u8> = BTreeMap::new();
            let v_stream_type: u8 = match v_codec {
                Codec::H264 => 0x1B,
                Codec::Hevc => 0x24,
                _ => 0x02,
            };
            let out_vid_pid = 0x0100u16;
            let mut pat = vec![0x00, 0xB0, 13, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x00, 0x01, 0xF0, 0x00];
            let pat_crc = ts_crc32(&pat);
            pat.extend_from_slice(&pat_crc.to_be_bytes());
            let mut es_info = vec![v_stream_type, 0xE1, 0x00, 0xF0, 0x00];
            let mut pid_remap: BTreeMap<u16, (u16, u8)> = BTreeMap::new();
            for (a_idx, (&orig_pid, &(codec, lang))) in audio_pids.iter().enumerate() {
                let out_pid = 0x0101u16 + a_idx as u16;
                let stype = match codec {
                    Codec::Ac3 => 0x81,
                    Codec::MpegAudio => 0x03,
                    _ => 0x0F,
                };
                pid_remap.insert(orig_pid, (out_pid, stype));
                es_info.push(stype);
                es_info.push(0xE0 | ((out_pid >> 8) as u8 & 0x1F));
                es_info.push((out_pid & 0xFF) as u8);
                es_info.extend_from_slice(&[0xF0, 0x06, 0x0A, 0x04, lang[0], lang[1], lang[2], 0x00]);
            }
            let sec_len = (9 + es_info.len() + 4) as u16;
            let mut pmt = vec![
                0x02,
                0xB0 | ((sec_len >> 8) as u8 & 0x0F),
                (sec_len & 0xFF) as u8,
                0x00,
                0x01,
                0xC1,
                0x00,
                0x00,
                0xE1,
                0x00, // PCR PID = 0x0100
                0xF0,
                0x00,
            ];
            pmt.extend_from_slice(&es_info);
            let pmt_crc = ts_crc32(&pmt);
            pmt.extend_from_slice(&pmt_crc.to_be_bytes());

            ts_write_section_packet(&mut file, 0x0000, &mut cc_pat, &pat)?;
            ts_write_section_packet(&mut file, 0x1000, &mut cc_pmt, &pmt)?;

            let mut merged: Vec<(u64, bool, &TsUnit)> = Vec::with_capacity(seg_video.len() + seg_audio.len());
            for u in &seg_video {
                merged.push((u.pts_90k, true, u));
            }
            for u in &seg_audio {
                merged.push((u.pts_90k, false, u));
            }
            merged.sort_by_key(|&(pts, is_vid, _)| (pts, if is_vid { 0 } else { 1 }));

            let mut frames_since_psi = 0usize;
            for (pts, is_vid, u) in merged {
                if is_vid {
                    if u.keyframe && frames_since_psi > 0 {
                        ts_write_section_packet(&mut file, 0x0000, &mut cc_pat, &pat)?;
                        ts_write_section_packet(&mut file, 0x1000, &mut cc_pmt, &pmt)?;
                    }
                    ts_write_pes(
                        &mut file,
                        out_vid_pid,
                        0xE0,
                        &mut cc_vid,
                        pts,
                        u.keyframe,
                        Some(pts),
                        &u.payload,
                        true,
                    )?;
                    frames_since_psi += 1;
                } else if let Some(&(out_pid, stype)) = pid_remap.get(&u.pid) {
                    let cc = cc_aud.entry(out_pid).or_insert(0);
                    let sid = if stype == 0x81 { 0xBD } else { 0xC0 };
                    ts_write_pes(
                        &mut file,
                        out_pid,
                        sid,
                        cc,
                        pts,
                        false,
                        None,
                        &u.payload,
                        false,
                    )?;
                }
            }
            file.sync_data().map_err(|e| e.to_string())
        })();
        if let Err(err) = write_res {
            let _ = std::fs::remove_file(&staged);
            for p in &staged_paths {
                let _ = std::fs::remove_file(p);
            }
            return Err(err);
        }
        staged_paths.push(staged);
    }

    publish_staged_preserving_raw(staged_paths, targets, sources, folder, stem, extension)
}

fn slice_ts_video_keyframe_aligned(
    all_video: &[TsUnit],
    seg_start_ms: u64,
    seg_end_ms: u64,
) -> (u64, Vec<TsUnit>) {
    let start_90k = seg_start_ms.saturating_mul(90);
    let end_90k = seg_end_ms.saturating_mul(90);
    let start_idx = all_video
        .iter()
        .rposition(|u| u.keyframe && u.pts_90k <= start_90k)
        .unwrap_or(0);
    let actual_start_90k = all_video[start_idx].pts_90k;
    let mut out = Vec::new();
    for u in &all_video[start_idx..] {
        if u.pts_90k >= end_90k && !out.is_empty() {
            break;
        }
        out.push(TsUnit {
            pid: u.pid,
            pts_90k: u.pts_90k.saturating_sub(actual_start_90k),
            keyframe: u.keyframe,
            payload: u.payload.clone(),
        });
    }
    (actual_start_90k, out)
}

// ---------------------------------------------------------------------------
// Flash Video (`.flv`) roll materialization
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct FlvTag {
    tag_type: u8,
    pts_ms: u64,
    keyframe: bool,
    body: Vec<u8>,
}

fn flv_is_video_seq_header(body: &[u8]) -> bool {
    if body.len() >= 2 && (body[0] & 0x80) != 0 {
        // Enhanced FLV: IsExHeader(1) | FrameType(3) | PacketType(4); 0 = SequenceStart
        (body[0] & 0x0F) == 0
    } else {
        // Standard FLV AVC: codec_id == 7 and avc_packet_type == 0
        body.len() >= 5 && (body[0] & 0x0F) == 7 && body[1] == 0
    }
}

fn flv_is_video_keyframe(body: &[u8]) -> bool {
    if body.is_empty() {
        return false;
    }
    if (body[0] & 0x80) != 0 {
        ((body[0] >> 4) & 0x07) == 1
    } else {
        (body[0] >> 4) == 1
    }
}

fn flv_is_audio_seq_header(body: &[u8]) -> bool {
    if body.len() >= 2 && (body[0] >> 4) == 10 && body[1] == 0 {
        return true; // AAC sequence header
    }
    if body.len() >= 2 && (body[0] >> 4) == 9 && (body[0] & 0x0F) == 5 && (body[1] & 0x0F) == 0 {
        return true; // Enhanced FLV multitrack sequence start
    }
    false
}

fn flv_patch_metadata_duration(script_body: &mut [u8], duration_secs: f64) {
    let needle = b"\x00\x08duration\x00";
    if let Some(pos) = script_body
        .windows(needle.len())
        .position(|w| w == needle)
    {
        let off = pos + needle.len();
        if off + 8 <= script_body.len() {
            script_body[off..off + 8].copy_from_slice(&duration_secs.to_be_bytes());
        }
    }
}

fn flv_write_tag(file: &mut std::fs::File, tag_type: u8, pts_ms: u64, body: &[u8]) -> R<()> {
    use std::io::Write;
    let sz = body.len() as u32;
    let ts = pts_ms as u32;
    let hdr = [
        tag_type,
        ((sz >> 16) & 0xFF) as u8,
        ((sz >> 8) & 0xFF) as u8,
        (sz & 0xFF) as u8,
        ((ts >> 16) & 0xFF) as u8,
        ((ts >> 8) & 0xFF) as u8,
        (ts & 0xFF) as u8,
        ((ts >> 24) & 0xFF) as u8,
        0,
        0,
        0,
    ];
    file.write_all(&hdr).map_err(|e| e.to_string())?;
    file.write_all(body).map_err(|e| e.to_string())?;
    let prev = 11u32 + sz;
    file.write_all(&prev.to_be_bytes())
        .map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn materialize_flv_segments(
    base: &Path,
    folder: &Path,
    stem: &str,
    extension: &str,
    segments: &[Segment],
    sources: &[PathBuf],
    targets: &[PathBuf],
) -> R<Vec<PathBuf>> {
    use std::io::Write;

    let mut header_flags = 0x01u8;
    let mut script_tag: Option<Vec<u8>> = None;
    let mut video_seq_header: Option<Vec<u8>> = None;
    let mut audio_seq_headers: Vec<Vec<u8>> = Vec::new();
    let mut all_video: Vec<FlvTag> = Vec::new();
    let mut all_audio: Vec<FlvTag> = Vec::new();
    let mut cumulative_ms = 0u64;
    let mut total_video_bytes = 0u64;

    for (part_idx, src) in sources.iter().enumerate() {
        let bytes = std::fs::read(src)
            .map_err(|e| format!("Cannot read FLV split part {}: {e}", src.display()))?;
        if bytes.len() < 13 || &bytes[..3] != b"FLV" || bytes[3] != 0x01 {
            return Err(format!("Invalid FLV header in {}", src.display()));
        }
        if part_idx == 0 {
            header_flags = bytes[4];
        }
        let data_off = u32::from_be_bytes(bytes[5..9].try_into().unwrap()) as usize;
        let mut pos = data_off.saturating_add(4);
        let mut part_v_pts = Vec::new();
        let mut max_pts = 0u64;
        while pos + 11 <= bytes.len() {
            let tag_type = bytes[pos];
            let sz = ((usize::from(bytes[pos + 1])) << 16)
                | ((usize::from(bytes[pos + 2])) << 8)
                | usize::from(bytes[pos + 3]);
            let ts = ((u64::from(bytes[pos + 7])) << 24)
                | ((u64::from(bytes[pos + 4])) << 16)
                | ((u64::from(bytes[pos + 5])) << 8)
                | u64::from(bytes[pos + 6]);
            let body_start = pos + 11;
            let body_end = body_start.saturating_add(sz);
            if body_end > bytes.len() {
                break;
            }
            let body = &bytes[body_start..body_end];
            match tag_type {
                0x12 => {
                    if part_idx == 0 && script_tag.is_none() {
                        script_tag = Some(body.to_vec());
                    }
                }
                0x09 => {
                    if flv_is_video_seq_header(body) {
                        if part_idx == 0 && video_seq_header.is_none() {
                            video_seq_header = Some(body.to_vec());
                        }
                    } else if !(body.len() >= 2 && (body[0] & 0x0F) == 7 && body[1] == 2) {
                        // Skip AVC end-of-sequence marker (packet_type == 2)
                        max_pts = max_pts.max(ts);
                        part_v_pts.push(ts);
                        total_video_bytes = total_video_bytes.saturating_add(body.len() as u64);
                        all_video.push(FlvTag {
                            tag_type: 0x09,
                            pts_ms: cumulative_ms.saturating_add(ts),
                            keyframe: flv_is_video_keyframe(body),
                            body: body.to_vec(),
                        });
                    }
                }
                0x08 => {
                    if flv_is_audio_seq_header(body) {
                        if part_idx == 0 {
                            audio_seq_headers.push(body.to_vec());
                        }
                    } else {
                        max_pts = max_pts.max(ts);
                        all_audio.push(FlvTag {
                            tag_type: 0x08,
                            pts_ms: cumulative_ms.saturating_add(ts),
                            keyframe: true,
                            body: body.to_vec(),
                        });
                    }
                }
                _ => {}
            }
            pos = body_end.saturating_add(4);
        }
        part_v_pts.sort_unstable();
        let step_ms = part_v_pts
            .windows(2)
            .filter_map(|w| w[1].checked_sub(w[0]).filter(|&d| d > 0))
            .next()
            .unwrap_or(33);
        if !part_v_pts.is_empty() || max_pts > 0 {
            cumulative_ms = cumulative_ms.saturating_add(max_pts.saturating_add(step_ms));
        }
    }

    all_video.sort_by_key(|t| t.pts_ms);
    all_audio.sort_by_key(|t| t.pts_ms);
    let timeline_ms = cumulative_ms;
    if timeline_ms == 0 || all_video.is_empty() {
        return Err(format!(
            "Recorded FLV {} has zero video duration and cannot be split",
            base.display()
        ));
    }

    let step_ms = all_video
        .windows(2)
        .filter_map(|w| w[1].pts_ms.checked_sub(w[0].pts_ms).filter(|&d| d > 0))
        .next()
        .unwrap_or(33);
    let fps = ((1_000 + step_ms / 2) / step_ms.max(1)).clamp(1, 240) as u32;
    let bitrate_kbps = ((total_video_bytes.saturating_mul(8)) / timeline_ms.max(1))
        .max(1_000)
        .min(u64::from(u32::MAX)) as u32;
    let is_avc = video_seq_header
        .as_ref()
        .is_some_and(|s| s.len() > 5 && (s[0] & 0x0F) == 7 && s[1] == 0);

    let stamp = unique_stage_stamp();
    let mut staged_paths = Vec::with_capacity(segments.len());

    for (idx, segment) in segments.iter().enumerate() {
        let seg_start_ms = segment.start_ms.min(timeline_ms.saturating_sub(1));
        let seg_end_ms = segment.end_ms.min(timeline_ms);
        if seg_end_ms <= seg_start_ms {
            for p in &staged_paths {
                let _ = std::fs::remove_file(p);
            }
            return Err(format!(
                "Planned segment {} ({}) window [{}, {}] ms is empty within {timeline_ms} ms recording",
                segment.index, segment.title, segment.start_ms, segment.end_ms
            ));
        }

        let mut seg_v_seq = video_seq_header.clone();
        let exact_kf = all_video
            .iter()
            .any(|t| t.keyframe && t.pts_ms == seg_start_ms);

        let (actual_start_ms, seg_video): (u64, Vec<FlvTag>) = if is_avc && !exact_kf {
            let avcc = &video_seq_header.as_ref().unwrap()[5..];
            let refs: Vec<(u64, bool, &[u8])> = all_video
                .iter()
                .filter_map(|t| {
                    if t.body.len() > 5 && (t.body[0] & 0x0F) == 7 && t.body[1] == 1 {
                        Some((t.pts_ms, t.keyframe, &t.body[5..]))
                    } else {
                        None
                    }
                })
                .collect();
            match reencode_h264_avcc_window(avcc, &refs, seg_start_ms, seg_end_ms, fps, bitrate_kbps)
            {
                Ok((actual_start, new_avcc, frames)) => {
                    let mut seq = vec![0x17, 0x00, 0x00, 0x00, 0x00];
                    seq.extend_from_slice(&new_avcc);
                    seg_v_seq = Some(seq);
                    let tags = frames
                        .into_iter()
                        .map(|(rel_ms, kf, sample)| {
                            let mut body = Vec::with_capacity(5 + sample.len());
                            body.push(if kf { 0x17 } else { 0x27 });
                            body.push(0x01);
                            body.extend_from_slice(&[0x00, 0x00, 0x00]);
                            body.extend_from_slice(&sample);
                            FlvTag {
                                tag_type: 0x09,
                                pts_ms: rel_ms,
                                keyframe: kf,
                                body,
                            }
                        })
                        .collect();
                    (actual_start, tags)
                }
                Err(_) => slice_flv_video_keyframe_aligned(&all_video, seg_start_ms, seg_end_ms),
            }
        } else {
            slice_flv_video_keyframe_aligned(&all_video, seg_start_ms, seg_end_ms)
        };

        let mut merged = seg_video;
        for tag in &all_audio {
            if tag.pts_ms >= actual_start_ms && tag.pts_ms < seg_end_ms {
                merged.push(FlvTag {
                    tag_type: 0x08,
                    pts_ms: tag.pts_ms.saturating_sub(actual_start_ms),
                    keyframe: true,
                    body: tag.body.clone(),
                });
            }
        }
        merged.sort_by_key(|t| (t.pts_ms, if t.tag_type == 0x09 { 0 } else { 1 }));

        let seg_dur_secs = seg_end_ms.saturating_sub(actual_start_ms) as f64 / 1000.0;
        let staged = folder.join(format!(
            ".{stem}.auto-split-part{}-{}-{stamp}.{extension}",
            idx + 1,
            std::process::id()
        ));
        let write_res = (|| -> R<()> {
            let mut file = std::fs::File::create(&staged)
                .map_err(|e| format!("Cannot create FLV segment {}: {e}", staged.display()))?;
            file.write_all(&[b'F', b'L', b'V', 0x01, header_flags, 0, 0, 0, 9])
                .map_err(|e| e.to_string())?;
            file.write_all(&0u32.to_be_bytes())
                .map_err(|e| e.to_string())?;
            if let Some(mut meta) = script_tag.clone() {
                flv_patch_metadata_duration(&mut meta, seg_dur_secs);
                flv_write_tag(&mut file, 0x12, 0, &meta)?;
            }
            if let Some(ref seq) = seg_v_seq {
                flv_write_tag(&mut file, 0x09, 0, seq)?;
            }
            for seq in &audio_seq_headers {
                flv_write_tag(&mut file, 0x08, 0, seq)?;
            }
            for tag in &merged {
                flv_write_tag(&mut file, tag.tag_type, tag.pts_ms, &tag.body)?;
            }
            file.sync_data().map_err(|e| e.to_string())
        })();
        if let Err(err) = write_res {
            let _ = std::fs::remove_file(&staged);
            for p in &staged_paths {
                let _ = std::fs::remove_file(p);
            }
            return Err(err);
        }
        staged_paths.push(staged);
    }

    publish_staged_preserving_raw(staged_paths, targets, sources, folder, stem, extension)
}

fn slice_flv_video_keyframe_aligned(
    all_video: &[FlvTag],
    seg_start_ms: u64,
    seg_end_ms: u64,
) -> (u64, Vec<FlvTag>) {
    let start_idx = all_video
        .iter()
        .rposition(|t| t.keyframe && t.pts_ms <= seg_start_ms)
        .unwrap_or(0);
    let actual_start_ms = all_video[start_idx].pts_ms;
    let mut out = Vec::new();
    for t in &all_video[start_idx..] {
        if t.pts_ms >= seg_end_ms && !out.is_empty() {
            break;
        }
        out.push(FlvTag {
            tag_type: 0x09,
            pts_ms: t.pts_ms.saturating_sub(actual_start_ms),
            keyframe: t.keyframe,
            body: t.body.clone(),
        });
    }
    (actual_start_ms, out)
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
        assert!(base.exists(), "raw base recording must be preserved");
        assert!(part2.exists(), "raw _part2 recording must be preserved");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write_real_mkv(path: &Path, fps: u32, frame_lumas: &[u8]) {
        use crate::media_pipeline::aac::AacEncoder;
        use crate::media_pipeline::compute::ComputeTopology;
        use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
        use crate::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
        use crate::media_pipeline::profile::Colour;
        use crate::media_pipeline::types::MemoryPolicy;

        let width = 64u32;
        let height = 48u32;
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut cfg = H264EncoderConfig::new(width as usize, height as usize, fps, 1_500);
        cfg.use_cabac = false;
        let mut enc = RealH264Encoder::with_config(cfg);
        let sample_rate = 48_000u32;
        let channels = 2u16;
        let aac = AacEncoder::new(sample_rate, channels, 128);
        let step_ms = (1_000 / u64::from(fps.max(1))).max(1);
        let specs = vec![
            MkvTrackSpec {
                track_number: 1,
                codec_id: "V_MPEG4/ISO/AVC".to_owned(),
                codec_private: enc.avcc_record(),
                language: *b"und",
                name: "Video".to_owned(),
                default_track: true,
                kind: MkvTrackKind::Video {
                    width,
                    height,
                    default_duration_ns: step_ms * 1_000_000,
                    colour: Colour::default(),
                    bits_per_channel: 8,
                },
            },
            MkvTrackSpec {
                track_number: 2,
                codec_id: "A_AAC".to_owned(),
                codec_private: aac.audio_specific_config().to_vec(),
                language: *b"eng",
                name: "Audio".to_owned(),
                default_track: true,
                kind: MkvTrackKind::Audio {
                    sample_rate,
                    channels,
                },
            },
        ];
        let mut writer = MkvWriter::create(path, "Raw", &specs).unwrap();
        let frame_us = 1_000_000u64 / u64::from(fps.max(1));
        for (i, &luma) in frame_lumas.iter().enumerate() {
            let y = vec![luma; (width * height) as usize];
            let uv = vec![128u8; ((width / 2) * (height / 2)) as usize];
            let (pkt, _) =
                enc.encode_yuv420p(&topology, &y, &uv, &uv, (i as u64) * frame_us, i % 10 == 0);
            writer
                .write_block(1, (i as u64) * step_ms, pkt.keyframe, &pkt.avcc_sample)
                .unwrap();
        }
        let total_ms = (frame_lumas.len() as u64) * step_ms;
        let total_samples = ((frame_lumas.len() as u64) * u64::from(sample_rate)) / u64::from(fps.max(1));
        let aac_frames = (total_samples / 1024).max(1) as usize;
        let pcm = vec![2_000i16; aac_frames * 1024 * usize::from(channels)];
        for (idx, frame) in aac.encode_pcm(&pcm, 0).into_iter().enumerate() {
            let pts_ms = ((idx as u64) * 1024 * 1_000) / u64::from(sample_rate);
            writer.write_block(2, pts_ms, true, &frame.data).unwrap();
        }
        writer.finish(Some(total_ms)).unwrap();
    }

    fn write_real_webm(path: &Path, fps: u32, frame_lumas: &[u8]) {
        use crate::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
        use crate::media_pipeline::profile::Colour;
        use crate::media_pipeline::vp8::Vp8Encoder;

        let width = 64u32;
        let height = 48u32;
        let mut enc = Vp8Encoder::new(width as usize, height as usize, 40, 1_000);
        let step_ms = (1_000 / u64::from(fps.max(1))).max(1);
        let specs = vec![MkvTrackSpec {
            track_number: 1,
            codec_id: "V_VP8".to_owned(),
            codec_private: Vec::new(),
            language: *b"und",
            name: "Video".to_owned(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width,
                height,
                default_duration_ns: step_ms * 1_000_000,
                colour: Colour::default(),
                bits_per_channel: 8,
            },
        }];
        let mut writer =
            MkvWriter::create_with_doc_type_and_tags(path, "RawWebM", "webm", &specs, &[])
                .unwrap();
        for (i, &luma) in frame_lumas.iter().enumerate() {
            let y = vec![luma; (width * height) as usize];
            let uv = vec![128u8; ((width / 2) * (height / 2)) as usize];
            let frame = enc.encode_keyframe(&y, &uv, &uv);
            writer
                .write_block(1, (i as u64) * step_ms, true, &frame)
                .unwrap();
        }
        writer.finish(Some((frame_lumas.len() as u64) * step_ms)).unwrap();
    }

    fn write_real_fmp4(path: &Path, fps: u32, frame_lumas: &[u8]) {
        use crate::media_pipeline::compute::ComputeTopology;
        use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
        use crate::media_pipeline::types::MemoryPolicy;

        let width = 64u32;
        let height = 48u32;
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut cfg = H264EncoderConfig::new(width as usize, height as usize, fps, 1_500);
        cfg.use_cabac = false;
        let mut enc = RealH264Encoder::with_config(cfg);
        let avcc = enc.avcc_record();
        let timescale = 90_000u32;
        let delta = timescale / fps.max(1);

        // Minimal valid visual trak for fMP4
        let mut tkhd = vec![0u8; 84];
        tkhd[3] = 0x03; // enabled | in_movie
        tkhd[12..16].copy_from_slice(&1u32.to_be_bytes());
        tkhd[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        tkhd[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        tkhd[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
        tkhd[76..80].copy_from_slice(&(width << 16).to_be_bytes());
        tkhd[80..84].copy_from_slice(&(height << 16).to_be_bytes());

        let mut mdhd = vec![0u8; 24];
        mdhd[12..16].copy_from_slice(&timescale.to_be_bytes());
        let mut hdlr = vec![0u8; 25];
        hdlr[8..12].copy_from_slice(b"vide");

        let mut avc1 = vec![0u8; 78];
        avc1[6..8].copy_from_slice(&1u16.to_be_bytes());
        avc1[24..26].copy_from_slice(&(width as u16).to_be_bytes());
        avc1[26..28].copy_from_slice(&(height as u16).to_be_bytes());
        avc1[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        avc1[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        avc1[40..42].copy_from_slice(&1u16.to_be_bytes());
        avc1[74..76].copy_from_slice(&0x0018u16.to_be_bytes());
        avc1[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());
        avc1.extend_from_slice(&mp4_wrap_box(b"avcC", &avcc));

        let mut stsd = vec![0u8; 8];
        stsd[4..8].copy_from_slice(&1u32.to_be_bytes());
        stsd.extend_from_slice(&mp4_wrap_box(b"avc1", &avc1));
        let empty8 = vec![0u8; 8];
        let empty12 = vec![0u8; 12];
        let mut stbl = mp4_wrap_box(b"stsd", &stsd);
        stbl.extend_from_slice(&mp4_wrap_box(b"stts", &empty8));
        stbl.extend_from_slice(&mp4_wrap_box(b"stsc", &empty8));
        stbl.extend_from_slice(&mp4_wrap_box(b"stsz", &empty12));
        stbl.extend_from_slice(&mp4_wrap_box(b"stco", &empty8));
        let minf = mp4_wrap_box(b"stbl", &stbl);
        let mut mdia = mp4_wrap_box(b"mdhd", &mdhd);
        mdia.extend_from_slice(&mp4_wrap_box(b"hdlr", &hdlr));
        mdia.extend_from_slice(&mp4_wrap_box(b"minf", &minf));
        let mut trak = mp4_wrap_box(b"tkhd", &tkhd);
        trak.extend_from_slice(&mp4_wrap_box(b"mdia", &mdia));

        let track_info = Fmp4TrackInfo {
            track_id: 1,
            is_video: true,
            timescale,
            width,
            height,
            codec: *b"avc1",
            avcc,
            raw_trak: mp4_wrap_box(b"trak", &trak),
            default_duration: delta,
            default_size: 0,
            default_flags: 0,
        };
        let frame_us = 1_000_000u64 / u64::from(fps.max(1));
        let step_ms = 1_000u64 / u64::from(fps.max(1));
        let mut samples = Vec::with_capacity(frame_lumas.len());
        for (i, &luma) in frame_lumas.iter().enumerate() {
            let y = vec![luma; (width * height) as usize];
            let uv = vec![128u8; ((width / 2) * (height / 2)) as usize];
            let (pkt, _) =
                enc.encode_yuv420p(&topology, &y, &uv, &uv, (i as u64) * frame_us, i % 10 == 0);
            samples.push(Fmp4Sample {
                track_id: 1,
                pts_ms: (i as u64) * step_ms,
                duration_ticks: delta,
                keyframe: pkt.keyframe,
                data: pkt.avcc_sample,
            });
        }
        let mut map = std::collections::BTreeMap::new();
        map.insert(1u32, samples);
        let ftyp = mp4_wrap_box(b"ftyp", b"iso5\x00\x00\x02\x00iso5iso6mp41");
        write_fmp4_file(path, &ftyp, &[track_info], &map, "RawFmp4").unwrap();
    }

    fn write_real_ts(path: &Path, fps: u32, frame_lumas: &[u8]) {
        use crate::media_pipeline::compute::ComputeTopology;
        use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
        use crate::media_pipeline::types::MemoryPolicy;

        let width = 64u32;
        let height = 48u32;
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut cfg = H264EncoderConfig::new(width as usize, height as usize, fps, 1_500);
        cfg.use_cabac = false;
        let mut enc = RealH264Encoder::with_config(cfg);
        let avcc = enc.avcc_record();

        let mut file = std::fs::File::create(path).unwrap();
        let mut cc_pat = 0u8;
        let mut cc_pmt = 0u8;
        let mut cc_vid = 0u8;
        let mut pat = vec![0x00, 0xB0, 13, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x00, 0x01, 0xF0, 0x00];
        let pat_crc = ts_crc32(&pat);
        pat.extend_from_slice(&pat_crc.to_be_bytes());
        let es_info = vec![0x1B, 0xE1, 0x00, 0xF0, 0x00];
        let sec_len = (9 + es_info.len() + 4) as u16;
        let mut pmt = vec![
            0x02,
            0xB0 | ((sec_len >> 8) as u8 & 0x0F),
            (sec_len & 0xFF) as u8,
            0x00,
            0x01,
            0xC1,
            0x00,
            0x00,
            0xE1,
            0x00,
            0xF0,
            0x00,
        ];
        pmt.extend_from_slice(&es_info);
        let pmt_crc = ts_crc32(&pmt);
        pmt.extend_from_slice(&pmt_crc.to_be_bytes());
        ts_write_section_packet(&mut file, 0x0000, &mut cc_pat, &pat).unwrap();
        ts_write_section_packet(&mut file, 0x1000, &mut cc_pmt, &pmt).unwrap();

        let frame_us = 1_000_000u64 / u64::from(fps.max(1));
        let step_90k = 90_000u64 / u64::from(fps.max(1));
        for (i, &luma) in frame_lumas.iter().enumerate() {
            let y = vec![luma; (width * height) as usize];
            let uv = vec![128u8; ((width / 2) * (height / 2)) as usize];
            let (pkt, _) =
                enc.encode_yuv420p(&topology, &y, &uv, &uv, (i as u64) * frame_us, i % 10 == 0);
            let annexb = avcc_sample_to_annexb(&avcc, &pkt.avcc_sample, pkt.keyframe);
            let pts_90k = (i as u64) * step_90k;
            ts_write_pes(
                &mut file,
                0x0100,
                0xE0,
                &mut cc_vid,
                pts_90k,
                pkt.keyframe,
                Some(pts_90k),
                &annexb,
                true,
            )
            .unwrap();
        }
        file.sync_data().unwrap();
    }

    fn write_real_flv(path: &Path, fps: u32, frame_lumas: &[u8]) {
        use crate::media_pipeline::compute::ComputeTopology;
        use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
        use crate::media_pipeline::types::MemoryPolicy;
        use std::io::Write;

        let width = 64u32;
        let height = 48u32;
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut cfg = H264EncoderConfig::new(width as usize, height as usize, fps, 1_500);
        cfg.use_cabac = false;
        let mut enc = RealH264Encoder::with_config(cfg);
        let avcc = enc.avcc_record();

        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(&[b'F', b'L', b'V', 0x01, 0x01, 0, 0, 0, 9]).unwrap();
        file.write_all(&0u32.to_be_bytes()).unwrap();
        let mut seq = vec![0x17, 0x00, 0x00, 0x00, 0x00];
        seq.extend_from_slice(&avcc);
        flv_write_tag(&mut file, 0x09, 0, &seq).unwrap();

        let frame_us = 1_000_000u64 / u64::from(fps.max(1));
        let step_ms = 1_000u64 / u64::from(fps.max(1));
        for (i, &luma) in frame_lumas.iter().enumerate() {
            let y = vec![luma; (width * height) as usize];
            let uv = vec![128u8; ((width / 2) * (height / 2)) as usize];
            let (pkt, _) =
                enc.encode_yuv420p(&topology, &y, &uv, &uv, (i as u64) * frame_us, i % 10 == 0);
            let mut body = Vec::with_capacity(5 + pkt.avcc_sample.len());
            body.push(if pkt.keyframe { 0x17 } else { 0x27 });
            body.push(0x01);
            body.extend_from_slice(&[0x00, 0x00, 0x00]);
            body.extend_from_slice(&pkt.avcc_sample);
            flv_write_tag(&mut file, 0x09, (i as u64) * step_ms, &body).unwrap();
        }
        file.sync_data().unwrap();
    }

    fn decode_avcc_first_last(avcc: &[u8], samples: &[&[u8]]) -> (u8, u8) {
        use crate::media_pipeline::h264::BaselineH264Decoder;
        let mut dec = BaselineH264Decoder::from_avcc(avcc).expect("h264 decoder");
        let mut first = 0u8;
        let mut last = 0u8;
        for (i, s) in samples.iter().enumerate() {
            let pic = dec.decode_avcc_sample(s).expect("frame decodes");
            let mean = (pic.y.iter().map(|&v| u64::from(v)).sum::<u64>() / pic.y.len().max(1) as u64) as u8;
            if i == 0 {
                first = mean;
            }
            last = mean;
        }
        (first, last)
    }

    #[test]
    fn name_segments_applies_pre_and_post_roll_across_full_container_matrix_and_preserves_raw() {
        let dir = std::env::temp_dir().join(format!(
            "dl-auto-split-matrix-{}",
            unique_stage_stamp()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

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
        let template = FileNameTemplate::parse("{scene}-{index}").unwrap();

        // 1. MKV (H.264 + AAC)
        {
            let sub = dir.join("mkv");
            std::fs::create_dir_all(&sub).unwrap();
            let base = sub.join("raw.mkv");
            let part2 = sub.join("raw_part2.mkv");
            write_real_mkv(&base, 10, &vec![32u8; 30]);
            write_real_mkv(&part2, 10, &vec![224u8; 30]);
            let raw1_len = std::fs::metadata(&base).unwrap().len();
            let raw2_len = std::fs::metadata(&part2).unwrap().len();
            let out = name_segments(&base, &segments, &template, "2026-12-29", "10-00-00", "MkvRoll", "Studio")
                .expect("MKV roll overlap must succeed");
            assert_eq!(out.len(), 2);
            assert!(base.exists() && std::fs::metadata(&base).unwrap().len() == raw1_len, "raw MKV part 1 preserved");
            assert!(part2.exists() && std::fs::metadata(&part2).unwrap().len() == raw2_len, "raw MKV part 2 preserved");
            let m1 = crate::media_pipeline::mkv::read_mkv_media(&out[0]).expect("MKV part 1 readable");
            let m2 = crate::media_pipeline::mkv::read_mkv_media(&out[1]).expect("MKV part 2 readable");
            assert!(m1.duration_ms >= 3_400, "MKV part 1 duration with post-roll: {}", m1.duration_ms);
            assert!(m2.duration_ms >= 3_400, "MKV part 2 duration with pre-roll: {}", m2.duration_ms);
            let v1_avcc = &m1.tracks.iter().find(|t| t.track_type == 1).unwrap().codec_private;
            let v2_avcc = &m2.tracks.iter().find(|t| t.track_type == 1).unwrap().codec_private;
            let v1_s: Vec<&[u8]> = m1.blocks.iter().filter(|b| b.track_number == 1).map(|b| b.data.as_slice()).collect();
            let v2_s: Vec<&[u8]> = m2.blocks.iter().filter(|b| b.track_number == 1).map(|b| b.data.as_slice()).collect();
            let (p1_first, p1_last) = decode_avcc_first_last(v1_avcc, &v1_s);
            let (p2_first, p2_last) = decode_avcc_first_last(v2_avcc, &v2_s);
            assert!(p1_first < 80 && p1_last > 180, "MKV part 1 overlap luma ({p1_first} -> {p1_last})");
            assert!(p2_first < 80 && p2_last > 180, "MKV part 2 overlap luma ({p2_first} -> {p2_last})");
        }

        // 2. WebM (VP8)
        {
            let sub = dir.join("webm");
            std::fs::create_dir_all(&sub).unwrap();
            let base = sub.join("raw.webm");
            let part2 = sub.join("raw_part2.webm");
            write_real_webm(&base, 10, &vec![32u8; 30]);
            write_real_webm(&part2, 10, &vec![224u8; 30]);
            let out = name_segments(&base, &segments, &template, "2026-12-29", "10-00-00", "WebmRoll", "Studio")
                .expect("WebM roll overlap must succeed");
            assert_eq!(out.len(), 2);
            assert!(base.exists() && part2.exists(), "raw WebM recordings preserved");
            for path in &out {
                let head = std::fs::read(path).unwrap();
                assert!(head[..64.min(head.len())].windows(4).any(|w| w == b"webm"), "WebM DocType preserved");
                let media = crate::media_pipeline::mkv::read_mkv_media(path).expect("WebM readable");
                assert!(media.duration_ms >= 3_400, "WebM segment carries roll overlap: {}", media.duration_ms);
                let vblocks: Vec<&[u8]> = media.blocks.iter().filter(|b| b.track_number == 1).map(|b| b.data.as_slice()).collect();
                assert!(vblocks.len() >= 35, "WebM frame count with roll: {}", vblocks.len());
                let (_, _, y_first, _, _) = crate::media_pipeline::vp8::decode_vp8_keyframe(vblocks[0]).expect("WebM first frame decodes");
                let (_, _, y_last, _, _) = crate::media_pipeline::vp8::decode_vp8_keyframe(vblocks[vblocks.len() - 1]).expect("WebM last frame decodes");
                let first_mean = (y_first.iter().map(|&v| u64::from(v)).sum::<u64>() / y_first.len() as u64) as u8;
                let last_mean = (y_last.iter().map(|&v| u64::from(v)).sum::<u64>() / y_last.len() as u64) as u8;
                assert!(first_mean < 80 && last_mean > 180, "WebM overlap luma ({first_mean} -> {last_mean})");
            }
        }

        // 3. QuickTime MOV (H.264 + AAC)
        {
            let sub = dir.join("mov");
            std::fs::create_dir_all(&sub).unwrap();
            let base = sub.join("raw.mov");
            let part2 = sub.join("raw_part2.mov");
            write_real_mp4(&base, 10, &vec![32u8; 30]);
            write_real_mp4(&part2, 10, &vec![224u8; 30]);
            let out = name_segments(&base, &segments, &template, "2026-12-29", "10-00-00", "MovRoll", "Studio")
                .expect("MOV roll overlap must succeed");
            assert_eq!(out.len(), 2);
            assert!(base.exists() && part2.exists(), "raw MOV recordings preserved");
            let (p1_first, p1_last, p1_frames, p1_dur) = decode_first_and_last_luma(&out[0]);
            let (p2_first, p2_last, p2_frames, p2_dur) = decode_first_and_last_luma(&out[1]);
            assert!(p1_dur >= 3_400 && p2_dur >= 3_400 && p1_frames >= 35 && p2_frames >= 35);
            assert!(p1_first < 80 && p1_last > 180 && p2_first < 80 && p2_last > 180);
            let head = std::fs::read(&out[0]).unwrap();
            assert!(&head[4..12] == b"ftypqt  ", "MOV QuickTime brand preserved");
        }

        // 4. Fragmented MP4 (fMP4)
        {
            let sub = dir.join("fmp4");
            std::fs::create_dir_all(&sub).unwrap();
            let base = sub.join("raw.mp4");
            let part2 = sub.join("raw_part2.mp4");
            write_real_fmp4(&base, 10, &vec![32u8; 30]);
            write_real_fmp4(&part2, 10, &vec![224u8; 30]);
            let out = name_segments(&base, &segments, &template, "2026-12-29", "10-00-00", "Fmp4Roll", "Studio")
                .expect("fMP4 roll overlap must succeed");
            assert_eq!(out.len(), 2);
            assert!(base.exists() && part2.exists(), "raw fMP4 recordings preserved");
            assert!(file_has_top_level_box(&out[0], b"moof"), "fMP4 output preserves fragments");
            assert!(file_has_top_level_box(&out[1], b"moof"), "fMP4 output preserves fragments");
            let (_, t1, s1) = parse_fmp4_part(&out[0]).expect("fMP4 part 1 parses");
            let (_, t2, s2) = parse_fmp4_part(&out[1]).expect("fMP4 part 2 parses");
            let s1_refs: Vec<&[u8]> = s1.iter().map(|s| s.data.as_slice()).collect();
            let s2_refs: Vec<&[u8]> = s2.iter().map(|s| s.data.as_slice()).collect();
            let (p1_first, p1_last) = decode_avcc_first_last(&t1[0].avcc, &s1_refs);
            let (p2_first, p2_last) = decode_avcc_first_last(&t2[0].avcc, &s2_refs);
            assert!(s1_refs.len() >= 35 && s2_refs.len() >= 35);
            assert!(p1_first < 80 && p1_last > 180 && p2_first < 80 && p2_last > 180);
        }

        // 5. MPEG-TS (H.264 Annex-B)
        {
            let sub = dir.join("ts");
            std::fs::create_dir_all(&sub).unwrap();
            let base = sub.join("raw.ts");
            let part2 = sub.join("raw_part2.ts");
            write_real_ts(&base, 10, &vec![32u8; 30]);
            write_real_ts(&part2, 10, &vec![224u8; 30]);
            let out = name_segments(&base, &segments, &template, "2026-12-29", "10-00-00", "TsRoll", "Studio")
                .expect("MPEG-TS roll overlap must succeed");
            assert_eq!(out.len(), 2);
            assert!(base.exists() && part2.exists(), "raw MPEG-TS recordings preserved");
            for (idx, path) in out.iter().enumerate() {
                let mut d = crate::media_pipeline::transport::TsDemuxer::open(path).expect("TS opens");
                let mut units = Vec::new();
                let mut cur: Option<(u64, Vec<u8>)> = None;
                while let Some(c) = d.next_chunk().unwrap() {
                    if c.pes_start {
                        if let Some((pts, buf)) = cur.take() {
                            units.push(TsUnit { pid: c.pid, pts_90k: pts, keyframe: false, payload: buf });
                        }
                        cur = Some((c.pts.unwrap_or(0), c.data));
                    } else if let Some(ref mut e) = cur {
                        e.1.extend_from_slice(&c.data);
                    }
                }
                if let Some((pts, buf)) = cur {
                    units.push(TsUnit { pid: 0x0100, pts_90k: pts, keyframe: false, payload: buf });
                }
                assert!(units.len() >= 35, "TS part {} frame count with roll: {}", idx + 1, units.len());
                let avcc = avcc_record_from_annexb(&units).expect("TS part carries SPS/PPS");
                let samples: Vec<Vec<u8>> = units.iter().map(|u| annexb_to_avcc_sample(&u.payload)).collect();
                let refs: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
                let (first, last) = decode_avcc_first_last(&avcc, &refs);
                assert!(first < 80 && last > 180, "TS part {} overlap luma ({first} -> {last})", idx + 1);
            }
        }

        // 6. Flash Video FLV (AVC)
        {
            let sub = dir.join("flv");
            std::fs::create_dir_all(&sub).unwrap();
            let base = sub.join("raw.flv");
            let part2 = sub.join("raw_part2.flv");
            write_real_flv(&base, 10, &vec![32u8; 30]);
            write_real_flv(&part2, 10, &vec![224u8; 30]);
            let out = name_segments(&base, &segments, &template, "2026-12-29", "10-00-00", "FlvRoll", "Studio")
                .expect("FLV roll overlap must succeed");
            assert_eq!(out.len(), 2);
            assert!(base.exists() && part2.exists(), "raw FLV recordings preserved");
            for (idx, path) in out.iter().enumerate() {
                let bytes = std::fs::read(path).unwrap();
                assert!(&bytes[..4] == b"FLV\x01", "FLV header preserved");
                let mut pos = 13usize;
                let mut avcc = Vec::new();
                let mut frames = Vec::new();
                while pos + 11 <= bytes.len() {
                    let tt = bytes[pos];
                    let sz = ((bytes[pos + 1] as usize) << 16) | ((bytes[pos + 2] as usize) << 8) | (bytes[pos + 3] as usize);
                    let body = &bytes[pos + 11..pos + 11 + sz];
                    if tt == 0x09 && body.len() > 5 {
                        if body[1] == 0 {
                            avcc = body[5..].to_vec();
                        } else if body[1] == 1 {
                            frames.push(&body[5..]);
                        }
                    }
                    pos += 11 + sz + 4;
                }
                assert!(frames.len() >= 35, "FLV part {} frame count with roll: {}", idx + 1, frames.len());
                let (first, last) = decode_avcc_first_last(&avcc, &frames);
                assert!(first < 80 && last > 180, "FLV part {} overlap luma ({first} -> {last})", idx + 1);
            }
        }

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
