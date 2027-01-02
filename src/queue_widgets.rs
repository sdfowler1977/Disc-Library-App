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
    let depth = queue.get("depth").and_then(serde_json::Value::as_u64).unwrap_or(0);
    let mut lines = vec![format!("Render queue: {depth} active")];
    if let Some(rate) = queue.get("throughput_per_hour").and_then(serde_json::Value::as_f64) {
        lines.push(format!("Measured throughput: {rate:.1} jobs per hour"));
    }
    if let Some(eta) = queue.get("eta_ms").and_then(serde_json::Value::as_u64) {
        lines.push(format!("Estimated remaining: {}", format_duration(Duration::from_millis(eta))));
    }
    let jobs = response.get("jobs").and_then(serde_json::Value::as_array);
    for job in jobs.into_iter().flatten() {
        let id = job.get("id").and_then(serde_json::Value::as_u64).unwrap_or(0);
        let state = job.get("state").and_then(serde_json::Value::as_str).unwrap_or("unknown");
        let progress = job.get("progress").and_then(serde_json::Value::as_f64);
        let output = job.get("output").and_then(serde_json::Value::as_str).unwrap_or("");
        let mut line = format!("{id}: {state}");
        if let Some(progress) = progress { line.push_str(&format!(" {:.0}%", progress * 100.0)); }
        if !output.is_empty() { line.push_str(&format!(" → {output}")); }
        if let Some(error) = job.get("error").and_then(serde_json::Value::as_str) {
            if !error.is_empty() { line.push_str(&format!(" — {error}")); }
        }
        lines.push(line);
    }
    lines
}

/// The batch queue widget declaration, compiled into the binary.
pub const BATCH_QUEUE_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.batch-queue.dzv3");

/// The scene review widget declaration, compiled into the binary.
pub const SCENE_QC_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.scene-qc.dzv3");

/// The surface identity of the batch queue widget.
pub const BATCH_QUEUE_ID: &str = "widget.disc-library.batch-queue";

/// The surface identity of the scene review widget.
pub const SCENE_QC_ID: &str = "widget.disc-library.scene-qc";

/// The commands the batch queue widget declares: the node that carries each
/// command and the command name. Every entry is wired to a handler on
/// [`BatchQueueSurface`] and back, and the tests pin the list both ways.
pub const BATCH_QUEUE_COMMANDS: [(&str, &str); 8] = [
    ("action.disc-library.batch_queue.add_titles", "add_titles"),
    ("action.disc-library.batch_queue.clear_finished", "clear_finished"),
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
    ("control.disc-library.scene_qc.strip_forward", "strip_forward"),
];

/// The batch queue widget declaration.
///
/// Panics when the declaration cannot be read, which is an authoring error the
/// tests catch rather than a state the running surface can reach.
pub fn batch_queue() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        crate::design_widgets::parse_runtime(
            BATCH_QUEUE_SOURCE,
            &WIDGET,
            WIDGET_CATALOG,
            "widget",
        )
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
        crate::design_widgets::parse_runtime(
            SCENE_QC_SOURCE,
            &WIDGET,
            WIDGET_CATALOG,
            "widget",
        )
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
                Some(duration) => format!("Estimated time remaining: {}.", format_duration(duration)),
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

