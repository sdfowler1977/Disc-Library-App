//! The Dazzle bindings for the batch queue and the scene review widgets.
//!
//! The two widget declarations under `design/widgets/` are compiled into the
//! binary with `include_str!` and read through the Dazzle declaration parser
//! this program already carries, so a change to a declaration is a change to
//! the program and a declaration the program cannot read fails the tests
//! instead of the running surface.
//!
//! Each declaration is bound to the engine it names: the batch queue widget
//! to the crash-resistant batch queue and its progress telemetry, and the
//! scene review widget to the scene quality measurement, its review and its
//! before and after strip. The bindings expose the engine's own state through
//! the view models the widgets draw - queue rows with their save-verification
//! badges, the honest progress lines, the review flags, the measured
//! timeline markers and the review strip position - and never repeat a number
//! the declaration declares.
//!
//! Every command a widget declares is wired to a handler here and back: the
//! tests collect the commands the declarations carry and run each one through
//! the surface, so a control without a handler or a handler without a control
//! fails the tests.

use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

use crate::autopilot::Advisor;
use crate::batch_queue::{BatchQueue, Counts, Item, Origin, Outcome, Phase};
use crate::design_widgets::{Declaration, WIDGET, WIDGET_CATALOG};
use crate::disc::R;
use crate::scene_qc::{Borders, Finding, Picture, Review, ReviewFacts, SceneAdvisor, Settings};

/// Text rows for the render queue panel, derived from the current operation response.
pub fn render_lines(response: &serde_json::Value) -> Vec<String> {
    let queue = response.get("queue").unwrap_or(&serde_json::Value::Null);
    let depth = queue
        .get("depth")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let mut lines = vec![format!("Render queue: {depth} active")];
    if let Some(rate) = queue
        .get("throughput_per_hour")
        .and_then(serde_json::Value::as_f64)
    {
        lines.push(format!("Measured throughput: {rate:.1} jobs per hour"));
    }
    if let Some(eta) = queue.get("eta_ms").and_then(serde_json::Value::as_u64) {
        lines.push(format!(
            "Estimated remaining: {}",
            format_duration(Duration::from_millis(eta))
        ));
    }
    let jobs = response.get("jobs").and_then(serde_json::Value::as_array);
    for job in jobs.into_iter().flatten() {
        let id = job
            .get("id")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let state = job
            .get("state")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown");
        let progress = job.get("progress").and_then(serde_json::Value::as_f64);
        let output = job
            .get("output")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let mut line = format!("{id}: {state}");
        if let Some(progress) = progress {
            line.push_str(&format!(" {:.0}%", progress * 100.0));
        }
        if !output.is_empty() {
            line.push_str(&format!(" → {output}"));
        }
        if let Some(error) = job.get("error").and_then(serde_json::Value::as_str) {
            if !error.is_empty() {
                line.push_str(&format!(" — {error}"));
            }
        }
        lines.push(line);
    }
    lines
}

/// The batch queue widget declaration, compiled into the binary.
pub const BATCH_QUEUE_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.batch-queue.dzv3");

/// The scene review widget declaration, compiled into the binary.
pub const SCENE_QC_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.scene-qc.dzv3");

/// The surface identity of the batch queue widget.
pub const BATCH_QUEUE_ID: &str = "widget.disc-library.batch-queue";

/// The surface identity of the scene review widget.
pub const SCENE_QC_ID: &str = "widget.disc-library.scene-qc";

/// The commands the batch queue widget declares: the node that carries each
/// command and the command name. Every entry is wired to a handler on
/// [`BatchQueueSurface`] and back, and the tests pin the list both ways.
pub const BATCH_QUEUE_COMMANDS: [(&str, &str); 8] = [
    ("action.disc-library.batch_queue.add_titles", "add_titles"),
    (
        "action.disc-library.batch_queue.clear_finished",
        "clear_finished",
    ),
    ("action.disc-library.batch_queue.pause", "pause"),
    ("action.disc-library.batch_queue.resume", "resume"),
    ("control.disc-library.batch_queue.row_hold", "hold_release"),
    (
        "control.disc-library.batch_queue.row_priority_lower",
        "priority_lower",
    ),
    (
        "control.disc-library.batch_queue.row_priority_raise",
        "priority_raise",
    ),
    ("control.disc-library.batch_queue.row_remove", "remove"),
];

/// The commands the scene review widget declares: the node that carries each
/// command and the command name. Every entry is wired to a handler on
/// [`SceneQcSurface`] and back, and the tests pin the list both ways.
pub const SCENE_QC_COMMANDS: [(&str, &str); 4] = [
    ("action.disc-library.scene_qc.apply_crop", "apply_crop"),
    ("action.disc-library.scene_qc.run_review", "run_review"),
    ("control.disc-library.scene_qc.strip_back", "strip_back"),
    (
        "control.disc-library.scene_qc.strip_forward",
        "strip_forward",
    ),
];

/// The batch queue widget declaration.
///
/// Panics when the declaration cannot be read, which is an authoring error the
/// tests catch rather than a state the running surface can reach.
pub fn batch_queue() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        crate::design_widgets::parse_runtime(BATCH_QUEUE_SOURCE, &WIDGET, WIDGET_CATALOG, "widget")
            .unwrap_or_else(|error| panic!("the batch queue declaration is unreadable: {error}"))
    })
}

/// The scene review widget declaration.
///
/// Panics when the declaration cannot be read, which is an authoring error the
/// tests catch rather than a state the running surface can reach.
pub fn scene_review() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        crate::design_widgets::parse_runtime(SCENE_QC_SOURCE, &WIDGET, WIDGET_CATALOG, "widget")
            .unwrap_or_else(|error| panic!("the scene review declaration is unreadable: {error}"))
    })
}

/// Collect every command a declaration carries, as the node that declares it
/// and the command name, in a stable order.
pub fn declared_commands(declaration: &Declaration) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = declaration
        .nodes
        .iter()
        .filter_map(|node| {
            node.text("command")
                .map(|command| (node.id.clone(), command.to_owned()))
        })
        .collect();
    out.sort();
    out
}

/// The verification state of one saved copy, as the badge shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveBadge {
    /// The copy has not passed verification yet.
    Pending,
    /// The copy passed verification.
    Verified,
    /// The copy failed verification.
    Failed,
}

impl SaveBadge {
    /// The badge state name the declaration declares.
    pub fn name(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Verified => "verified",
            Self::Failed => "failed",
        }
    }
}

/// The badge a queue item's phase puts its saved copy in. The batch queue
/// marks an item done only when its work completed, and the product verifies
/// every saved copy, so a done item carries a verified copy; a failed item
/// carries the failure; every other item is still pending.
fn badge_of(phase: Phase) -> SaveBadge {
    match phase {
        Phase::Done => SaveBadge::Verified,
        Phase::Failed => SaveBadge::Failed,
        _ => SaveBadge::Pending,
    }
}

/// The origin of an item as the queue row shows it.
fn origin_label(origin: &Origin) -> String {
    match origin {
        Origin::Disc { drive, volume } => format!("Disc in {drive} ({volume})"),
        Origin::File { path } => format!("File {}", path.display()),
    }
}

/// One queue row as the widget shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct QueueRow {
    /// The item the row carries.
    pub item_id: String,
    /// The title the item was queued under.
    pub title: String,
    /// The origin of the item, in plain words.
    pub origin: String,
    /// The phase the item is in.
    pub phase: &'static str,
    /// The dispatch priority the item carries.
    pub priority: i32,
    /// The progress the item has reported, in percent.
    pub progress: f32,
    /// How many attempts the item has taken.
    pub attempts: u32,
    /// The last error the item ran into, when it has one.
    pub last_error: String,
    /// The note the item last reported.
    pub note: String,
    /// The verification state of the item's saved copy.
    pub badge: SaveBadge,
}

/// Read one queue item as the row the widget shows.
pub fn queue_row(item: &Item) -> QueueRow {
    QueueRow {
        item_id: item.id.clone(),
        title: item.title.clone(),
        origin: origin_label(&item.origin),
        phase: item.phase.name(),
        priority: item.priority,
        progress: item.progress,
        attempts: item.attempts,
        last_error: item.last_error.clone(),
        note: item.note.clone(),
        badge: badge_of(item.phase),
    }
}

/// The queue progress as the status surface shows it.
#[derive(Clone, Debug)]
pub struct QueueStatus {
    /// The number of items in each state.
    pub counts: Counts,
    /// How many items have completed.
    pub completed: u64,
    /// How many items have failed.
    pub failed: u64,
    /// Whether the queue is paused.
    pub paused: bool,
    /// The estimated time remaining, when the telemetry can support one.
    pub eta: Option<Duration>,
    /// The measured throughput, when the telemetry can support one.
    pub throughput_per_hour: Option<f64>,
    /// The average duration of a completed item, when there is one.
    pub average_item: Option<Duration>,
}

impl QueueStatus {
    /// The plain lines the status surface shows, in the order the declaration
    /// declares its fields. A measurement the telemetry cannot support reads
    /// `unknown` instead of a guess.
    pub fn lines(&self) -> Vec<String> {
        let mut lines = vec![
            match self.eta {
                Some(duration) => {
                    format!("Estimated time remaining: {}.", format_duration(duration))
                }
                None => "Estimated time remaining: unknown.".to_owned(),
            },
            match self.throughput_per_hour {
                Some(rate) => format!("Throughput: {:.1} titles per hour.", rate),
                None => "Throughput: unknown.".to_owned(),
            },
            format!("{} completed, {} failed.", self.completed, self.failed),
        ];
        if self.paused {
            lines.push("The queue is paused.".to_owned());
        }
        lines
    }
}

/// A duration in plain words, coarse enough to read at a glance.
fn format_duration(duration: Duration) -> String {
    let total = duration.as_secs();
    if total < 60 {
        format!("{total} seconds")
    } else if total < 3600 {
        format!("{} minutes", total / 60)
    } else {
        format!("{} hours {} minutes", total / 3600, (total % 3600) / 60)
    }
}

/// The batch queue widget bound to the batch queue engine.
#[derive(Debug)]
pub struct BatchQueueSurface {
    declaration: &'static Declaration,
    queue: BatchQueue,
}

impl BatchQueueSurface {
    /// Bind the widget declaration to a queue.
    pub fn bind(queue: BatchQueue) -> Self {
        Self {
            declaration: batch_queue(),
            queue,
        }
    }

    /// The declaration the surface was built from.
    pub fn declaration(&self) -> &'static Declaration {
        self.declaration
    }

    /// The bound queue, for the telemetry and dispatch the surface does not
    /// restate.
    pub fn queue(&self) -> &BatchQueue {
        &self.queue
    }

    /// The bound queue for mutation.
    pub fn queue_mut(&mut self) -> &mut BatchQueue {
        &mut self.queue
    }

    /// The queue's rows in the order the widget shows them: the pending items
    /// in dispatch order, then the finished ones with the most recently
    /// finished first.
    pub fn rows(&self) -> Vec<QueueRow> {
        self.queue.list().iter().map(queue_row).collect()
    }

    /// The queue's progress, read from the queue's own telemetry.
    pub fn status(&self) -> QueueStatus {
        let telemetry = self.queue.telemetry();
        QueueStatus {
            counts: self.queue.counts(),
            completed: telemetry.completed,
            failed: telemetry.failed,
            paused: self.queue.paused(),
            eta: self.queue.eta(),
            throughput_per_hour: self.queue.throughput_items_per_hour(),
            average_item: self.queue.average_item_duration(),
        }
    }

    /// The badge the widget shows for one item, when the item is on the queue.
    pub fn badge(&self, item_id: &str) -> Option<SaveBadge> {
        self.queue.get(item_id).map(|item| badge_of(item.phase))
    }

    /// Put a disc on the queue; returns the item it queued.
    pub fn add_disc(&mut self, title: &str, drive: &str, volume: &str) -> R<String> {
        let item = self.queue.enqueue_disc(title, drive, volume)?;
        Ok(item.id)
    }

    /// Put a local file on the queue; returns the item it queued.
    pub fn add_file(&mut self, title: &str, path: &Path) -> R<String> {
        let item = self.queue.enqueue_file(title, path)?;
        Ok(item.id)
    }

    /// Move one item one place earlier in the dispatch order.
    pub fn priority_raise(&mut self, item_id: &str) -> R<()> {
        let current = self.current_priority(item_id)?;
        self.queue.set_priority(item_id, current + 1)
    }

    /// Move one item one place later in the dispatch order.
    pub fn priority_lower(&mut self, item_id: &str) -> R<()> {
        let current = self.current_priority(item_id)?;
        self.queue.set_priority(item_id, current - 1)
    }

    /// Hold the item the control names, or release it back to the queue when
    /// it is already held.
    pub fn hold_release(&mut self, item_id: &str) -> R<()> {
        let phase = self
            .queue
            .get(item_id)
            .map(|item| item.phase)
            .ok_or_else(|| missing_item(item_id))?;
        match phase {
            Phase::Queued => self.queue.hold(item_id),
            Phase::Held => self.queue.release(item_id),
            _ => Err(format!("Item {item_id:?} is neither queued nor held")),
        }
    }

    /// Take one item off the queue.
    pub fn remove(&mut self, item_id: &str) -> R<()> {
        self.queue.remove(item_id)
    }

    /// Stop dispatching until the queue is resumed.
    pub fn pause(&mut self) -> R<()> {
        self.queue.pause()
    }

    /// Start dispatching again.
    pub fn resume(&mut self) -> R<()> {
        self.queue.resume()
    }

    /// Remove the finished items from the queue; returns how many it removed.
    pub fn clear_finished(&mut self) -> R<usize> {
        self.queue.clear_finished()
    }

    /// Begin one item.
    pub fn start(&mut self, item_id: &str) -> R<()> {
        self.queue.start(item_id, SystemTime::now())
    }

    /// Record one item's progress.
    pub fn progress(&mut self, item_id: &str, percent: f32, note: &str) -> R<()> {
        self.queue.progress(item_id, percent, note)
    }

    /// Finish one item with its outcome.
    pub fn finish(&mut self, item_id: &str, outcome: Outcome) -> R<()> {
        self.queue.finish(item_id, outcome, SystemTime::now())
    }

    /// Run one command the widget declares against the queue. The row
    /// commands act on the item `item_id` names; the queue-level commands take
    /// no item. `add_titles` is answered by the file and disc pickers, which
    /// call [`BatchQueueSurface::add_disc`] and
    /// [`BatchQueueSurface::add_file`], so it reports that here.
    pub fn run(&mut self, command: &str, item_id: Option<&str>) -> R<()> {
        match command {
            "priority_raise" => self.priority_raise(row(item_id)?),
            "priority_lower" => self.priority_lower(row(item_id)?),
            "hold_release" => self.hold_release(row(item_id)?),
            "remove" => self.remove(row(item_id)?),
            "pause" => self.pause(),
            "resume" => self.resume(),
            "clear_finished" => self.clear_finished().map(|_| ()),
            "add_titles" => Err("Add titles is answered by the file and disc pickers.".into()),
            other => Err(format!("The widget declares no command {other:?}")),
        }
    }

    fn current_priority(&self, item_id: &str) -> R<i32> {
        self.queue
            .get(item_id)
            .map(|item| item.priority)
            .ok_or_else(|| missing_item(item_id))
    }
}

/// The item a row command names.
fn row(item_id: Option<&str>) -> R<&str> {
    item_id.ok_or_else(|| "The command needs the item it acts on".to_owned())
}

/// The error a command on a missing item returns.
fn missing_item(item_id: &str) -> String {
    format!("No batch item {item_id:?}")
}

/// The kind of a timeline marker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkerKind {
    /// The start of a scene.
    SceneStart,
    /// A title card.
    TitleCard,
    /// A chapter mark.
    ChapterMarker,
}

impl MarkerKind {
    /// Every kind of marker the declaration declares.
    pub const ALL: [Self; 3] = [Self::SceneStart, Self::TitleCard, Self::ChapterMarker];

    /// The marker kind name the declaration declares.
    pub fn name(self) -> &'static str {
        match self {
            Self::SceneStart => "scene_start",
            Self::TitleCard => "title_card",
            Self::ChapterMarker => "chapter_marker",
        }
    }
}

/// One artifact timeline marker as the widget shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimelineMarker {
    /// What kind of artifact the marker carries.
    pub kind: MarkerKind,
    /// The picture the marker sits at.
    pub frame: u32,
    /// The title the review names for the artifact, when a peer named one.
    pub title: Option<String>,
}

/// Read one review as the timeline markers the widget shows: the scene starts,
/// the title cards and the chapter marks the measurement put in force, in
/// picture order.
pub fn timeline_markers(review: &Review) -> Vec<TimelineMarker> {
    let mut markers: Vec<TimelineMarker> = review
        .scenes
        .iter()
        .map(|scene| TimelineMarker {
            kind: MarkerKind::SceneStart,
            frame: scene.start,
            title: scene.title.clone(),
        })
        .chain(review.titles.iter().map(|title| TimelineMarker {
            kind: MarkerKind::TitleCard,
            frame: title.run.first,
            title: title.title.clone(),
        }))
        .chain(review.chapters.iter().map(|chapter| TimelineMarker {
            kind: MarkerKind::ChapterMarker,
            frame: chapter.start,
            title: chapter.title.clone(),
        }))
        .collect();
    markers.sort_by_key(|marker| marker.frame);
    markers
}

/// One visual quality flag as the widget shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QcFlag {
    /// The defect the finding measured.
    pub defect: &'static str,
    /// The run of pictures the finding covers, when it covers one.
    pub run: Option<crate::scene_qc::Run>,
    /// The one line the finding measured.
    pub receipt: String,
}

impl QcFlag {
    fn of(finding: &Finding) -> Self {
        Self {
            defect: finding.defect().name(),
            run: finding.run(),
            receipt: finding.receipt().line().to_owned(),
        }
    }
}

/// Read the findings a review measured as the flags the widget shows.
pub fn qc_flags(facts: &ReviewFacts) -> Vec<QcFlag> {
    facts.findings.iter().map(QcFlag::of).collect()
}

/// The position of the before and after review strip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReviewStrip {
    /// The pair the strip shows, counting from the first.
    pub position: usize,
    /// How many pairs the reviewed sequence holds.
    pub count: usize,
}

impl ReviewStrip {
    /// Show the pair before the one shown; holds at the first.
    pub fn step_back(&mut self) {
        self.position = self.position.saturating_sub(1);
    }

    /// Show the pair after the one shown; holds at the last.
    pub fn step_forward(&mut self) {
        if self.position + 1 < self.count {
            self.position += 1;
        }
    }

    /// Show the pair a position names, clamped into the sequence.
    pub fn jump(&mut self, position: usize) {
        self.position = position.min(self.count.saturating_sub(1));
    }
}

/// The scene review widget bound to the scene quality measurement.
pub struct SceneQcSurface {
    declaration: &'static Declaration,
    pictures: Vec<Picture>,
    facts: Option<ReviewFacts>,
    review: Option<Review>,
    strip: ReviewStrip,
}

impl SceneQcSurface {
    /// Bind the widget declaration to a sequence of pictures.
    pub fn new(pictures: Vec<Picture>) -> Self {
        Self {
            declaration: scene_review(),
            pictures,
            facts: None,
            review: None,
            strip: ReviewStrip::default(),
        }
    }

    /// The declaration the surface was built from.
    pub fn declaration(&self) -> &'static Declaration {
        self.declaration
    }

    /// Run the review over the bound pictures: the visual check measures the
    /// defects and the deterministic review puts the boundaries in force. The
    /// review the measurement put in force is returned.
    pub fn run_review(&mut self) -> Review {
        let facts = ReviewFacts::collect("Scene review", &self.pictures, &Settings::default());
        let review = SceneAdvisor::propose_deterministic(&facts);
        self.strip.count = facts.frames as usize;
        self.facts = Some(facts);
        self.review = Some(review.clone());
        review
    }

    /// The flags the widget shows, from the findings the check measured. Empty
    /// until a review has run.
    pub fn flags(&self) -> Vec<QcFlag> {
        match &self.facts {
            Some(facts) => qc_flags(facts),
            None => Vec::new(),
        }
    }

    /// The timeline markers the widget shows, from the boundaries the review
    /// put in force. Empty until a review has run.
    pub fn markers(&self) -> Vec<TimelineMarker> {
        match &self.review {
            Some(review) => timeline_markers(review),
            None => Vec::new(),
        }
    }

    /// The crop the measurement found, when the pictures carry borders.
    pub fn crop(&self) -> Option<Borders> {
        self.review.as_ref().and_then(|review| review.crop)
    }

    /// Apply the crop the measurement found: the borders the consumer crops
    /// the pictures to. `None` when the pictures carry no borders.
    pub fn apply_crop(&self) -> Option<Borders> {
        self.crop()
    }

    /// The position of the review strip.
    pub fn strip(&self) -> &ReviewStrip {
        &self.strip
    }

    /// The review strip for mutation.
    pub fn strip_mut(&mut self) -> &mut ReviewStrip {
        &mut self.strip
    }

    /// Show the pair before the one shown.
    pub fn strip_back(&mut self) {
        self.strip.step_back();
    }

    /// Show the pair after the one shown.
    pub fn strip_forward(&mut self) {
        self.strip.step_forward();
    }

    /// Run one command the widget declares against the review.
    pub fn run(&mut self, command: &str) -> R<()> {
        match command {
            "run_review" => {
                self.run_review();
                Ok(())
            }
            "apply_crop" => {
                self.apply_crop();
                Ok(())
            }
            "strip_back" => {
                self.strip_back();
                Ok(())
            }
            "strip_forward" => {
                self.strip_forward();
                Ok(())
            }
            other => Err(format!("The widget declares no command {other:?}")),
        }
    }
}

/// The summary lines the status surface shows: what the review measured, in
/// plain words, in the order the declaration declares its fields. A review
/// that has not run reports nothing rather than a guess.
pub fn review_summary_lines(surface: &SceneQcSurface) -> Vec<String> {
    let Some(facts) = &surface.facts else {
        return Vec::new();
    };
    let Some(review) = &surface.review else {
        return Vec::new();
    };
    vec![
        format!(
            "{} findings measured over {} pictures.",
            facts.findings.len(),
            facts.frames
        ),
        format!(
            "{} scenes, {} title cards, {} chapters.",
            review.scenes.len(),
            review.titles.len(),
            review.chapters.len()
        ),
        match &review.crop {
            Some(borders) => format!(
                "Crop: {} top, {} bottom, {} left, {} right.",
                borders.top, borders.bottom, borders.left, borders.right
            ),
            None => "Crop: none found.".to_owned(),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::batch_queue::Policy;
    use crate::design_widgets::{
        forbidden_label, parse, version_number, CATALOG_SCHEMA_VERSION, VIEWPORT_WIDGET,
        VIEWPORT_WIDGET_CATALOG,
    };
    use crate::scene_qc::{ChapterMark, Run, SceneMark, TitleMark};

    /// A scratch queue under the shared scratch root, keyed by the process and
    /// the test name so concurrent runs never share a checkpoint.
    fn scratch_queue(name: &str) -> BatchQueue {
        let _env_read = crate::overrides::test_env_read_lock();
        let root =
            std::env::temp_dir().join(format!("disc-queue-widgets-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        BatchQueue::open_with(&root.join("queue.json"), Policy::default())
            .expect("the scratch queue opens")
    }

    fn surface_with(name: &str) -> BatchQueueSurface {
        BatchQueueSurface::bind(scratch_queue(name))
    }

    /// A solid picture at one luma level.
    fn solid(luma: u8, frames: usize) -> Vec<Picture> {
        vec![Picture::solid(16, 16, luma); frames]
    }

    /// A title-like sequence: four still pictures carrying a text-like block
    /// with strong edges, then six pictures of a moving scene.
    fn title_like_sequence() -> Vec<Picture> {
        let mut pictures = Vec::new();
        for _ in 0..4 {
            let mut picture = Picture::solid(64, 48, 16);
            for y in 12..36 {
                for x in 16..48u32 {
                    // Alternating two-pixel stripes give the card the strong
                    // edge pixels a title card is measured on.
                    let level = if (x / 2) % 2 == 0 { 235 } else { 16 };
                    picture.luma[y as usize * 64 + x as usize] = level;
                }
            }
            pictures.push(picture);
        }
        for frame in 0..6 {
            let mut picture = Picture::solid(64, 48, 16);
            let top = 4 + 2 * frame;
            for y in top..top + 4 {
                for x in 0..64u32 {
                    picture.luma[y as usize * 64 + x as usize] = 235;
                }
            }
            pictures.push(picture);
        }
        pictures
    }

    /// A letterboxed sequence: black bars at the top and the bottom, content
    /// between them.
    fn letterboxed_sequence(frames: usize) -> Vec<Picture> {
        let mut pictures = Vec::new();
        for _ in 0..frames {
            let mut picture = Picture::solid(16, 16, 16);
            for y in 4..12 {
                for x in 0..16u32 {
                    picture.luma[y as usize * 16 + x as usize] = 128;
                }
            }
            pictures.push(picture);
        }
        pictures
    }

    #[test]
    fn the_batch_queue_declaration_conforms_to_the_widget_catalog() {
        let declaration = batch_queue();
        assert_eq!(declaration.id, BATCH_QUEUE_ID);
        assert_eq!(declaration.surface_class, "widget");
        assert_eq!(declaration.catalog, WIDGET_CATALOG);
        assert_eq!(declaration.schema_version, CATALOG_SCHEMA_VERSION);
        let slots: Vec<&str> = declaration
            .slots
            .iter()
            .map(|slot| slot.id.as_str())
            .collect();
        assert_eq!(
            slots,
            [
                "content",
                "decoration",
                "status",
                "actions",
                "future_extensions"
            ]
        );
        let content = declaration.slot_children("content");
        let decoration = declaration.slot_children("decoration");
        let status = declaration.slot_children("status");
        let actions = declaration.slot_children("actions");
        assert_eq!(content.len(), 2);
        assert_eq!(decoration.len(), 1);
        assert_eq!(status.len(), 1);
        assert_eq!(actions.len(), 4);
        assert!(declaration.slot_children("future_extensions").is_empty());
    }

    #[test]
    fn the_scene_review_declaration_conforms_to_the_widget_catalog() {
        let declaration = scene_review();
        assert_eq!(declaration.id, SCENE_QC_ID);
        assert_eq!(declaration.surface_class, "widget");
        assert_eq!(declaration.catalog, WIDGET_CATALOG);
        assert_eq!(declaration.schema_version, CATALOG_SCHEMA_VERSION);
        let slots: Vec<&str> = declaration
            .slots
            .iter()
            .map(|slot| slot.id.as_str())
            .collect();
        assert_eq!(
            slots,
            [
                "content",
                "decoration",
                "status",
                "actions",
                "future_extensions"
            ]
        );
        let content = declaration.slot_children("content");
        let decoration = declaration.slot_children("decoration");
        let status = declaration.slot_children("status");
        let actions = declaration.slot_children("actions");
        assert_eq!(content.len(), 3);
        assert_eq!(decoration.len(), 1);
        assert_eq!(status.len(), 1);
        assert_eq!(actions.len(), 2);
        assert!(declaration.slot_children("future_extensions").is_empty());
    }

    #[test]
    fn every_node_is_bound_to_a_declared_slot_and_carries_an_identifier() {
        for declaration in [batch_queue(), scene_review()] {
            assert!(!declaration.nodes.is_empty());
            for (index, node) in declaration.nodes.iter().enumerate() {
                // The root node binds to the root slot, which the catalog
                // carries beside the five declared slots.
                if index != declaration.root {
                    assert!(
                        declaration.slot(&node.slot).is_some(),
                        "{}: node {} binds to undeclared slot {:?}",
                        declaration.id,
                        node.id,
                        node.slot
                    );
                }
                assert!(
                    !node.id.is_empty(),
                    "a node without an id in {}",
                    declaration.id
                );
                assert!(
                    node.kind.starts_with("component.v3.") || node.kind.starts_with("resource."),
                    "{}: node {} carries the kind {}",
                    declaration.id,
                    node.id,
                    node.kind
                );
                assert!(!node.widget_class.is_empty());
            }
        }
    }

    #[test]
    fn the_batch_queue_commands_are_declared_once_each() {
        let declared = declared_commands(batch_queue());
        let mut expected: Vec<(String, String)> = BATCH_QUEUE_COMMANDS
            .iter()
            .map(|(node, command)| ((*node).to_owned(), (*command).to_owned()))
            .collect();
        expected.sort();
        assert_eq!(declared, expected);
    }

    #[test]
    fn the_scene_review_commands_are_declared_once_each() {
        let declared = declared_commands(scene_review());
        let mut expected: Vec<(String, String)> = SCENE_QC_COMMANDS
            .iter()
            .map(|(node, command)| ((*node).to_owned(), (*command).to_owned()))
            .collect();
        expected.sort();
        assert_eq!(declared, expected);
    }

    #[test]
    fn a_digest_that_does_not_match_the_document_is_refused() {
        let broken = BATCH_QUEUE_SOURCE
            .replace("\"title\": \"Batch queue\"", "\"title\": \"Renamed queue\"");
        let error = parse(&broken, &WIDGET, WIDGET_CATALOG, "widget")
            .expect_err("a renamed title leaves the digest behind");
        assert!(error.contains("digest"), "{error}");

        let broken = SCENE_QC_SOURCE.replace(
            "\"title\": \"Scene review\"",
            "\"title\": \"Renamed review\"",
        );
        let error = parse(&broken, &WIDGET, WIDGET_CATALOG, "widget")
            .expect_err("a renamed title leaves the digest behind");
        assert!(error.contains("digest"), "{error}");
    }

    #[test]
    fn a_declaration_read_against_another_catalog_is_refused() {
        // The viewport catalog carries a sixth slot the widget catalog does
        // not, so the declaration's five slots cannot bind to it.
        let error = parse(
            BATCH_QUEUE_SOURCE,
            &VIEWPORT_WIDGET,
            WIDGET_CATALOG,
            "widget",
        )
        .expect_err("the batch queue declaration read against the viewport slots is refused");
        assert!(error.contains("slots"), "{error}");

        let error = parse(
            BATCH_QUEUE_SOURCE,
            &VIEWPORT_WIDGET,
            VIEWPORT_WIDGET_CATALOG,
            "widget",
        )
        .expect_err("the batch queue declaration read against the viewport catalog is refused");
        assert!(error.contains("claims"), "{error}");
    }

    #[test]
    fn a_declaration_that_is_not_json_is_refused() {
        let error = parse("[1, 2]", &WIDGET, WIDGET_CATALOG, "widget")
            .expect_err("an array is not a declaration");
        assert!(error.contains("not an object"), "{error}");
    }

    #[test]
    fn labels_are_neutral_and_carry_no_version() {
        for declaration in [batch_queue(), scene_review()] {
            assert!(!declaration.labels().is_empty());
            for label in declaration.labels() {
                assert_eq!(
                    forbidden_label(label),
                    None,
                    "{}: label {label:?} is not neutral",
                    declaration.id
                );
                assert_eq!(
                    version_number(label),
                    None,
                    "{}: label {label:?} carries a version",
                    declaration.id
                );
            }
        }
        assert_eq!(forbidden_label("Advanced capture"), Some("advanced"));
        assert_eq!(forbidden_label("SOTA restore"), Some("sota"));
        assert_eq!(forbidden_label("Native queue"), Some("native"));
        assert_eq!(forbidden_label("Mistral page"), Some("mistral"));
        assert_eq!(forbidden_label("Obs overlay"), Some("obs"));
        assert_eq!(forbidden_label("Queue list"), None);
        // A forbidden word only counts as a whole word.
        assert_eq!(forbidden_label("Observe the queue"), None);
        assert_eq!(version_number("Preview 1.0"), Some("1.0"));
        assert_eq!(version_number("127.0.0.1"), Some("127.0.0.1"));
        assert_eq!(version_number("Use port 8080"), None);
        assert_eq!(version_number("Queue list"), None);
    }

    #[test]
    fn geometry_tokens_are_read_by_the_path_they_are_declared_at() {
        let declaration = batch_queue();
        assert_eq!(
            declaration
                .token("decoration.disc-library.batch_queue.panel/row_height_dip")
                .expect("the panel declares the row height"),
            34
        );
        let declaration = scene_review();
        assert_eq!(
            declaration
                .token("decoration.disc-library.scene_qc.panel/marker_track_height_dip")
                .expect("the panel declares the marker track height"),
            18
        );
    }

    #[test]
    fn the_badge_names_match_the_states_the_declaration_declares() {
        let declaration = batch_queue();
        let badge = declaration
            .node("content.disc-library.batch_queue.save_badge")
            .expect("the badge node is declared");
        let states: Vec<&str> = badge
            .properties
            .get("states")
            .and_then(|value| value.as_array())
            .map(|items| items.iter().filter_map(|item| item.as_str()).collect())
            .expect("the badge declares its states");
        for state in [SaveBadge::Pending, SaveBadge::Verified, SaveBadge::Failed] {
            assert!(
                states.contains(&state.name()),
                "badge state {:?} is not declared",
                state
            );
        }
    }

    #[test]
    fn the_marker_kinds_match_the_kinds_the_declaration_declares() {
        let declaration = scene_review();
        let timeline = declaration
            .node("content.disc-library.scene_qc.timeline")
            .expect("the timeline node is declared");
        let kinds: Vec<&str> = timeline
            .properties
            .get("marker_kinds")
            .and_then(|value| value.as_array())
            .map(|items| items.iter().filter_map(|item| item.as_str()).collect())
            .expect("the timeline declares its marker kinds");
        for kind in MarkerKind::ALL {
            assert!(
                kinds.contains(&kind.name()),
                "marker kind {:?} is not declared",
                kind
            );
        }
    }

    #[test]
    fn queue_rows_carry_the_engine_state() {
        let item = Item {
            id: "1-0".into(),
            title: "Home Movie".into(),
            origin: Origin::Disc {
                drive: "SR-8X".into(),
                volume: "MOVIE".into(),
            },
            priority: 1,
            phase: Phase::Done,
            attempts: 1,
            retry_after_ms: None,
            last_error: String::new(),
            note: String::new(),
            progress: 100.0,
            resident_bytes: 0,
            resource_mode: None,
            work_bytes: Some(1000),
            enqueued_ms: 0,
            active_since_ms: None,
            finished_ms: Some(100),
            completed_ms: Some(100),
        };
        let row = queue_row(&item);
        assert_eq!(row.item_id, "1-0");
        assert_eq!(row.title, "Home Movie");
        assert_eq!(row.origin, "Disc in SR-8X (MOVIE)");
        assert_eq!(row.phase, "done");
        assert_eq!(row.badge, SaveBadge::Verified);

        let failed = Item {
            phase: Phase::Failed,
            last_error: "The drive could not be read".into(),
            ..item.clone()
        };
        let row = queue_row(&failed);
        assert_eq!(row.phase, "failed");
        assert_eq!(row.badge, SaveBadge::Failed);
        assert_eq!(row.last_error, "The drive could not be read");

        let pending = Item {
            phase: Phase::Running,
            ..item.clone()
        };
        assert_eq!(queue_row(&pending).badge, SaveBadge::Pending);

        let file = Item {
            origin: Origin::File {
                path: "/movies/home-video.mp4".into(),
            },
            ..item
        };
        assert_eq!(queue_row(&file).origin, "File /movies/home-video.mp4");
    }

    #[test]
    fn the_surface_rows_follow_the_queue() {
        let mut surface = surface_with("rows");
        let disc = surface
            .add_disc("Home Movie", "SR-8X", "MOVIE")
            .expect("the disc queues");
        let file = surface
            .add_file("Home Video", Path::new("/movies/home-video.mp4"))
            .expect("the file queues");
        let rows = surface.rows();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].item_id, disc);
        assert_eq!(rows[0].title, "Home Movie");
        assert_eq!(rows[0].origin, "Disc in SR-8X (MOVIE)");
        assert_eq!(rows[0].phase, "queued");
        assert_eq!(rows[0].badge, SaveBadge::Pending);
        assert_eq!(rows[1].item_id, file);
        assert_eq!(rows[1].origin, "File /movies/home-video.mp4");

        surface.start(&disc).expect("the item starts");
        surface
            .finish(&disc, Outcome::done())
            .expect("the item completes");
        let rows = surface.rows();
        assert_eq!(rows.len(), 2);
        // The pending item stays on top; the finished one moves to the bottom.
        assert_eq!(rows[0].item_id, file);
        assert_eq!(rows[0].phase, "queued");
        assert_eq!(rows[1].item_id, disc);
        assert_eq!(rows[1].phase, "done");
        assert_eq!(rows[1].badge, SaveBadge::Verified);

        surface.start(&file).expect("the item starts");
        surface
            .finish(&file, Outcome::fail("The copy could not be verified"))
            .expect("the item fails");
        let rows = surface.rows();
        let failed = rows
            .iter()
            .find(|row| row.item_id == file)
            .expect("the row");
        assert_eq!(failed.badge, SaveBadge::Failed);
        assert_eq!(failed.last_error, "The copy could not be verified");
        assert_eq!(surface.badge(&file), Some(SaveBadge::Failed));
        assert_eq!(surface.badge("missing"), None);
    }

    #[test]
    fn the_priority_controls_reorder_the_dispatch() {
        let mut surface = surface_with("priority");
        let first = surface.add_disc("First", "SR-8X", "FIRST").expect("queues");
        let second = surface
            .add_disc("Second", "SR-8X", "SECOND")
            .expect("queues");
        let pending: Vec<String> = surface
            .queue()
            .pending()
            .iter()
            .map(|item| item.id.clone())
            .collect();
        assert_eq!(pending, vec![first.clone(), second.clone()]);

        surface.priority_raise(&second).expect("raises");
        let pending: Vec<String> = surface
            .queue()
            .pending()
            .iter()
            .map(|item| item.id.clone())
            .collect();
        assert_eq!(pending, vec![second.clone(), first.clone()]);

        surface.priority_lower(&second).expect("lowers");
        let pending: Vec<String> = surface
            .queue()
            .pending()
            .iter()
            .map(|item| item.id.clone())
            .collect();
        assert_eq!(pending, vec![first, second]);

        assert!(surface.priority_raise("missing").is_err());
        assert!(surface.run("priority_raise", None).is_err());
    }

    #[test]
    fn hold_and_release_keep_one_item_out_of_the_dispatch() {
        use crate::batch_queue::Dispatch;

        let mut surface = surface_with("hold");
        let held = surface.add_disc("Held", "SR-8X", "HELD").expect("queues");
        let free = surface.add_disc("Free", "SR-8X", "FREE").expect("queues");

        surface.hold_release(&held).expect("holds");
        assert_eq!(surface.queue().counts().held, 1);
        assert_eq!(surface.queue().counts().queued, 1);
        // The held item stays visible in the queue list.
        assert_eq!(surface.rows().len(), 2);

        // Dispatch skips the held item and offers the free one.
        let dispatch = surface.queue().next(SystemTime::now());
        match dispatch {
            Dispatch::Ready(item) => assert_eq!(item.id, free),
            other => panic!("the queue offers the item that is not held, got {other:?}"),
        }

        // Releasing puts the held item back in the dispatch pool; it was
        // queued first, so it goes out first.
        surface.hold_release(&held).expect("releases");
        let dispatch = surface.queue().next(SystemTime::now());
        match dispatch {
            Dispatch::Ready(item) => assert_eq!(item.id, held),
            other => panic!("the released item is dispatched again, got {other:?}"),
        }

        // A running item is not held again, and a removed item leaves the list.
        surface.start(&free).expect("starts");
        assert!(surface.hold_release(&free).is_err());
        surface.remove(&held).expect("removes");
        let rows = surface.rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].item_id, free);
    }

    #[test]
    fn pause_and_resume_are_scoped_to_the_queue() {
        let mut surface = surface_with("pause");
        let item = surface.add_disc("Kept", "SR-8X", "KEPT").expect("queues");
        let before: Vec<String> = surface
            .queue()
            .pending()
            .iter()
            .map(|item| item.id.clone())
            .collect();

        surface.pause().expect("pauses");
        assert!(surface.queue().paused());
        let after: Vec<String> = surface
            .queue()
            .pending()
            .iter()
            .map(|item| item.id.clone())
            .collect();
        assert_eq!(before, after);

        surface.resume().expect("resumes");
        assert!(!surface.queue().paused());
        assert_eq!(surface.badge(&item), Some(SaveBadge::Pending));
    }

    #[test]
    fn clear_finished_removes_the_terminal_rows() {
        let mut surface = surface_with("clear");
        let done = surface.add_disc("Done", "SR-8X", "DONE").expect("queues");
        let queued = surface
            .add_disc("Queued", "SR-8X", "QUEUED")
            .expect("queues");
        surface.start(&done).expect("starts");
        surface.finish(&done, Outcome::done()).expect("completes");
        assert_eq!(surface.rows().len(), 2);

        let removed = surface.clear_finished().expect("clears");
        assert_eq!(removed, 1);
        let rows = surface.rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].item_id, queued);
    }

    #[test]
    fn the_status_reports_honest_telemetry() {
        let surface = surface_with("status");
        let status = surface.status();
        assert_eq!(status.counts.queued, 0);
        assert_eq!(status.eta, None);
        assert_eq!(status.throughput_per_hour, None);
        let lines = status.lines();
        assert!(lines[0].contains("unknown"), "{lines:?}");
        assert!(lines[1].contains("unknown"), "{lines:?}");
        assert!(lines[2].contains("0 completed, 0 failed"), "{lines:?}");
        assert_eq!(lines.len(), 3);

        let mut surface = surface_with("status-measured");
        let item = surface
            .add_disc("Measured", "SR-8X", "MEASURED")
            .expect("queues");
        surface.start(&item).expect("starts");
        surface.finish(&item, Outcome::done()).expect("completes");
        std::thread::sleep(Duration::from_millis(5));
        let second = surface
            .add_disc("Second", "SR-8X", "SECOND")
            .expect("queues");
        surface.start(&second).expect("starts");
        surface.finish(&second, Outcome::done()).expect("completes");

        let status = surface.status();
        assert_eq!(status.completed, 2);
        assert!(status.throughput_per_hour.is_some());
        assert!(status.average_item.is_some());
        let lines = status.lines();
        assert!(lines[1].contains("titles per hour"), "{lines:?}");

        surface.pause().expect("pauses");
        let lines = surface.status().lines();
        assert!(lines.iter().any(|line| line == "The queue is paused."));
    }

    #[test]
    fn the_surface_runs_every_command_the_widget_declares() {
        let mut surface = surface_with("commands");
        let item = surface
            .add_disc("Commanded", "SR-8X", "COMMANDED")
            .expect("queues");
        for (_, command) in BATCH_QUEUE_COMMANDS {
            match command {
                "add_titles" => {
                    let error = surface.run(command, None).expect_err("the pickers answer");
                    assert!(error.contains("pickers"), "{error}");
                }
                "pause" | "resume" | "clear_finished" => surface
                    .run(command, None)
                    .expect("the queue-level command runs"),
                _ => surface
                    .run(command, Some(&item))
                    .expect("the row command runs"),
            }
        }
        let error = surface
            .run("nonsense", None)
            .expect_err("an undeclared command");
        assert!(error.contains("declares no command"), "{error}");
    }

    #[test]
    fn the_scene_review_surface_runs_every_command_the_widget_declares() {
        let mut surface = SceneQcSurface::new(title_like_sequence());
        for (_, command) in SCENE_QC_COMMANDS {
            surface.run(command).expect("the command runs");
        }
        let error = surface.run("nonsense").expect_err("an undeclared command");
        assert!(error.contains("declares no command"), "{error}");
    }

    #[test]
    fn a_surface_without_a_review_shows_nothing() {
        let surface = SceneQcSurface::new(solid(128, 8));
        assert!(surface.flags().is_empty());
        assert!(surface.markers().is_empty());
        assert_eq!(surface.crop(), None);
        assert_eq!(surface.apply_crop(), None);
        assert_eq!(surface.strip().position, 0);
        assert_eq!(surface.strip().count, 0);
    }

    #[test]
    fn the_flags_carry_the_findings_the_check_measured() {
        let facts = ReviewFacts {
            label: "Test".into(),
            width: 16,
            height: 16,
            frames: 8,
            findings: vec![
                Finding::FrozenFrames {
                    run: Run {
                        first: 0,
                        frames: 8,
                    },
                    difference: 0,
                },
                Finding::CropBounds {
                    borders: Borders {
                        top: 2,
                        bottom: 2,
                        left: 0,
                        right: 0,
                    },
                    content_width: 16,
                    content_height: 12,
                },
            ],
            scene_starts: vec![0],
            title_cards: Vec::new(),
            borders: None,
        };
        let flags = qc_flags(&facts);
        assert_eq!(flags.len(), 2);
        assert_eq!(flags[0].defect, "frozen-frames");
        assert_eq!(
            flags[0].run,
            Some(Run {
                first: 0,
                frames: 8
            })
        );
        assert!(flags[0].receipt.contains("holds still"), "{:?}", flags[0]);
        assert_eq!(flags[1].defect, "crop-bounds");
        assert_eq!(flags[1].run, None);
        assert!(flags[1].receipt.contains("borders"), "{:?}", flags[1]);
    }

    #[test]
    fn the_markers_carry_the_boundaries_the_review_put_in_force() {
        let review = Review {
            scenes: vec![
                SceneMark {
                    start: 0,
                    title: None,
                },
                SceneMark {
                    start: 12,
                    title: None,
                },
            ],
            titles: vec![TitleMark {
                run: Run {
                    first: 0,
                    frames: 4,
                },
                title: None,
            }],
            chapters: vec![
                ChapterMark {
                    start: 0,
                    title: None,
                },
                ChapterMark {
                    start: 12,
                    title: None,
                },
            ],
            crop: None,
        };
        let markers = timeline_markers(&review);
        assert_eq!(markers.len(), 5);
        assert_eq!(
            markers[0],
            TimelineMarker {
                kind: MarkerKind::SceneStart,
                frame: 0,
                title: None
            }
        );
        assert_eq!(
            markers[1],
            TimelineMarker {
                kind: MarkerKind::TitleCard,
                frame: 0,
                title: None
            }
        );
        assert_eq!(
            markers[2],
            TimelineMarker {
                kind: MarkerKind::ChapterMarker,
                frame: 0,
                title: None
            }
        );
        assert_eq!(markers[3].frame, 12);
        assert_eq!(markers[4].frame, 12);
    }

    #[test]
    fn the_review_end_to_end_puts_flags_and_markers_in_force() {
        let mut surface = SceneQcSurface::new(title_like_sequence());
        let review = surface.run_review();
        assert!(!review.scenes.is_empty());

        let markers = surface.markers();
        assert!(!markers.is_empty());
        assert!(
            markers
                .iter()
                .any(|marker| marker.kind == MarkerKind::SceneStart),
            "the measured scene starts appear as markers"
        );
        assert!(
            markers
                .iter()
                .any(|marker| marker.kind == MarkerKind::TitleCard),
            "the measured title cards appear as markers"
        );
        for marker in &markers {
            match marker.kind {
                MarkerKind::SceneStart => assert!(
                    review
                        .scenes
                        .iter()
                        .any(|scene| scene.start == marker.frame),
                    "a marker sits at a picture the review did not measure"
                ),
                MarkerKind::TitleCard => assert!(
                    review
                        .titles
                        .iter()
                        .any(|title| title.run.first == marker.frame),
                    "a marker sits at a run the review did not measure"
                ),
                MarkerKind::ChapterMarker => assert!(
                    review
                        .chapters
                        .iter()
                        .any(|chapter| chapter.start == marker.frame),
                    "a marker sits at a picture the review did not measure"
                ),
            }
        }
        // The strip covers every pair the sequence holds.
        assert_eq!(surface.strip().count, title_like_sequence().len());
        assert_eq!(surface.strip().position, 0);
    }

    #[test]
    fn the_review_strip_steps_and_clamps() {
        let mut surface = SceneQcSurface::new(solid(128, 10));
        surface.run_review();
        let count = surface.strip().count;
        assert_eq!(count, 10);

        for _ in 0..count + 5 {
            surface.strip_forward();
        }
        assert_eq!(surface.strip().position, count - 1);

        for _ in 0..count + 5 {
            surface.strip_back();
        }
        assert_eq!(surface.strip().position, 0);

        surface.strip_mut().jump(999);
        assert_eq!(surface.strip().position, count - 1);
        surface.strip_mut().jump(3);
        assert_eq!(surface.strip().position, 3);
        surface.strip_mut().jump(usize::MAX);
        assert_eq!(surface.strip().position, count - 1);
    }

    #[test]
    fn the_crop_comes_from_the_measurement() {
        let mut surface = SceneQcSurface::new(letterboxed_sequence(6));
        surface.run_review();
        let borders = surface.apply_crop().expect("the measurement found borders");
        assert_eq!(borders.top, 4);
        assert_eq!(borders.bottom, 4);
        assert_eq!(borders.left, 0);
        assert_eq!(borders.right, 0);
        assert_eq!(surface.crop(), Some(borders));

        let mut surface = SceneQcSurface::new(solid(128, 6));
        surface.run_review();
        assert_eq!(surface.apply_crop(), None);
    }

    #[test]
    fn the_summary_reports_only_what_the_review_measured() {
        let mut surface = SceneQcSurface::new(letterboxed_sequence(6));
        assert!(review_summary_lines(&surface).is_empty());
        surface.run_review();
        let lines = review_summary_lines(&surface);
        assert_eq!(lines.len(), 3);
        assert!(lines[0].contains("findings measured"), "{lines:?}");
        assert!(lines[0].contains("6 pictures"), "{lines:?}");
        assert!(lines[1].contains("scenes"), "{lines:?}");
        assert!(lines[1].contains("title cards"), "{lines:?}");
        assert!(lines[2].starts_with("Crop: 4 top"), "{lines:?}");
    }

    #[test]
    fn the_format_duration_reads_in_plain_words() {
        assert_eq!(format_duration(Duration::from_secs(45)), "45 seconds");
        assert_eq!(format_duration(Duration::from_secs(150)), "2 minutes");
        assert_eq!(
            format_duration(Duration::from_secs(3900)),
            "1 hours 5 minutes"
        );
    }
}
