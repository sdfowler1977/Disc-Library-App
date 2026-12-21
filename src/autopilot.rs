//! The drop-and-forget autopilot: probe, classify, plan, receipt, undo.
//!
//! The autopilot turns a source the user put in front of the product into a
//! finished recipe without a single knob. It probes the source with the
//! product's own container survey, decides the recipe with a pure-Rust
//! decision tree, files the work, and writes one line of plain text that
//! says what it decided.
//!
//! Two properties hold at every step:
//!
//! * The decision tree stands on its own. With the AI door closed the
//!   autopilot still probes, decides, files and receipts. A peer only
//!   refuses choices the tree already made.
//! * Every decision can be taken back. The engine keeps the plan it put in
//!   force, the folder it made and the receipt it wrote, and one call puts
//!   all three back.
//!
//! The peer side is provider-agnostic. The autopilot asks the product's
//! provider registry which peers can answer, routes the request by what
//! each peer offers and what the request carries, and keeps the measure of
//! every answer: a peer that has been slow or missing ranks behind the ones
//! that answer. The request reaches the best-ranked peer first and the rest
//! behind it, as a compact typed summary of the source with no local path in
//! it, and only the choices that pass the schema bounds are kept. A peer
//! that is absent, unreachable, slow or wrong changes nothing except the
//! plan the autopilot already had, and with the door closed the plan stands
//! as the decision tree measured it.

use crate::disc::R;
use crate::{ai_providers, file_intake, queue};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// How a source reached the product.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Origin {
    /// A file the user dropped in.
    #[default]
    File,
    /// A disc in the drive.
    Disc,
    /// A capture session.
    Capture,
}

impl Origin {
    pub fn name(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Disc => "disc",
            Self::Capture => "capture",
        }
    }
}

/// What the autopilot saw and what it concluded about it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Observation {
    /// What the user called the source.
    pub label: String,
    /// How the source reached the product.
    pub origin: Origin,
    /// What the container states.
    pub media: Option<file_intake::MediaInfo>,
    /// What the survey concluded about the source.
    pub survey: Option<file_intake::Restoration>,
}

impl Observation {
    /// Probe a file with the product's own container survey and classify it.
    /// The survey is pure Rust: no external program runs and nothing is
    /// written.
    pub fn probe_file(path: &Path) -> R<Self> {
        let media = file_intake::probe(path)?;
        Ok(Self::measured(&label_from_path(path), Origin::File, media))
    }

    /// Build an observation from what a caller already measured.
    pub fn measured(
        label: &str,
        origin: Origin,
        media: file_intake::MediaInfo,
    ) -> Self {
        let survey = file_intake::classify(&media);
        Self {
            label: clean_label(label),
            origin,
            media: Some(media),
            survey: Some(survey),
        }
    }

    /// A source the product has not measured yet.
    pub fn unmeasured(label: &str, origin: Origin) -> Self {
        Self {
            label: clean_label(label),
            origin,
            media: None,
            survey: None,
        }
    }

    /// The picture size the source states.
    pub fn height(&self) -> Option<u32> {
        self.media.as_ref()?.video.map(|v| v.height).filter(|h| *h > 0)
    }

    /// The running time the source states.
    pub fn duration_ms(&self) -> Option<u64> {
        self.media.as_ref().and_then(|m| m.duration_ms)
    }

    /// Whether the survey found this condition.
    pub fn finds(&self, issue: file_intake::SignalIssue) -> bool {
        self.survey
            .as_ref()
            .is_some_and(|s| s.issues.contains(&issue))
    }
}

/// What kind of source the plan is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SourceClass {
    /// A recording from an analogue tape.
    Tape,
    /// A recording from an analogue broadcast or disc.
    Broadcast,
    /// A recording made on a personal computer.
    HomeRecording,
    /// A recording from a digital master.
    Modern,
    /// The source does not say enough to place it.
    Unknown,
}

impl SourceClass {
    pub const ALL: [SourceClass; 5] = [
        SourceClass::Tape,
        SourceClass::Broadcast,
        SourceClass::HomeRecording,
        SourceClass::Modern,
        SourceClass::Unknown,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Tape => "tape",
            Self::Broadcast => "broadcast",
            Self::HomeRecording => "home-recording",
            Self::Modern => "modern",
            Self::Unknown => "unknown",
        }
    }

    /// The name a peer may use for this class.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "tape" | "analogue-tape" | "analog-tape" => Self::Tape,
            "broadcast" | "analogue-broadcast" | "analog-broadcast" => Self::Broadcast,
            "home-recording" | "home" | "personal-computer" => Self::HomeRecording,
            "modern" | "digital" => Self::Modern,
            "unknown" | "unclassified" => Self::Unknown,
            _ => return None,
        })
    }

    /// The folder finished work of this class is filed in.
    pub fn folder(self) -> &'static str {
        match self {
            Self::Tape => "Tape Recordings",
            Self::Broadcast => "Broadcasts",
            Self::HomeRecording => "Home Recordings",
            Self::Modern => "Movies",
            Self::Unknown => "Unsorted",
        }
    }
}

/// How much repair the plan allows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tier {
    /// Keep the source as it looks and deliver it.
    Faithful,
    /// Repair what the survey found and lift the picture to the archival size.
    Archival,
}

impl Tier {
    pub fn name(self) -> &'static str {
        match self {
            Self::Faithful => "faithful",
            Self::Archival => "archival",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "faithful" => Self::Faithful,
            "archival" => Self::Archival,
            _ => return None,
        })
    }
}

/// The picture size the plan asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    /// Leave the picture at the size the source carries.
    Keep,
    Frame480,
    Frame720,
    Frame1080,
    Frame2160,
}

impl Target {
    pub const ALL: [Target; 5] = [
        Target::Keep,
        Target::Frame480,
        Target::Frame720,
        Target::Frame1080,
        Target::Frame2160,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Keep => "keep",
            Self::Frame480 => "480p",
            Self::Frame720 => "720p",
            Self::Frame1080 => "1080p",
            Self::Frame2160 => "2160p",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "keep" | "source" => Self::Keep,
            "480p" | "480" => Self::Frame480,
            "720p" | "720" => Self::Frame720,
            "1080p" | "1080" => Self::Frame1080,
            "2160p" | "2160" => Self::Frame2160,
            _ => return None,
        })
    }

    /// The line count the delivery size asks for. Zero keeps the source size.
    pub fn height(self) -> u32 {
        match self {
            Self::Keep => 0,
            Self::Frame480 => 480,
            Self::Frame720 => 720,
            Self::Frame1080 => 1080,
            Self::Frame2160 => 2160,
        }
    }
}

/// How the finished file is marked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Chaptering {
    /// No marks.
    None,
    /// Marks where the picture changes.
    Scene,
    /// Marks at a fixed interval.
    Fixed,
}

impl Chaptering {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Scene => "scene",
            Self::Fixed => "fixed",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "none" => Self::None,
            "scene" | "scenes" => Self::Scene,
            "fixed" | "interval" => Self::Fixed,
            _ => return None,
        })
    }
}

/// Which encoder the plan asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EncoderProfile {
    /// The software encoder, which is always present.
    Software,
    /// A hardware encoder, when the machine has one.
    Hardware,
}

impl EncoderProfile {
    pub fn name(self) -> &'static str {
        match self {
            Self::Software => "software",
            Self::Hardware => "hardware",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "software" | "cpu" => Self::Software,
            "hardware" | "hw" => Self::Hardware,
            _ => return None,
        })
    }
}

/// The complete recipe for one source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// What kind of source this is.
    pub source_class: SourceClass,
    /// How much repair the plan allows.
    pub tier: Tier,
    /// The picture size the plan asks for.
    pub target: Target,
    /// How the finished file is marked.
    pub chaptering: Chaptering,
    /// The minutes between marks, for fixed chaptering.
    pub chapter_interval_minutes: u16,
    /// Which encoder the plan asks for.
    pub encoder: EncoderProfile,
    /// The name the finished work carries.
    pub label: String,
}

impl Plan {
    /// The folder the finished work is filed in, under the library root.
    pub fn destination(&self) -> String {
        format!("{}/{}", self.source_class.folder(), self.label)
    }

    /// Put the plan's picture size and encoder choice into a job
    /// configuration.
    pub fn configure(&self, cfg: &mut queue::Config) {
        cfg.height = self.target.height();
        cfg.hw = self.encoder == EncoderProfile::Hardware;
    }

    /// The plan as the typed document the product passes around.
    pub fn to_value(&self) -> Value {
        json!({
            "source_class": self.source_class.name(),
            "tier": self.tier.name(),
            "target": self.target.name(),
            "chaptering": self.chaptering.name(),
            "chapter_interval_minutes": self.chapter_interval_minutes,
            "encoder": self.encoder.name(),
            "label": self.label,
            "destination": self.destination(),
        })
    }

    /// The plan a typed document carries. A field the document states badly
    /// is not a plan.
    pub fn from_value(value: &Value) -> Option<Self> {
        let source_class = SourceClass::parse(value["source_class"].as_str()?)?;
        let tier = Tier::parse(value["tier"].as_str()?)?;
        let target = Target::parse(value["target"].as_str()?)?;
        let chaptering = Chaptering::parse(value["chaptering"].as_str()?)?;
        let encoder = EncoderProfile::parse(value["encoder"].as_str()?)?;
        let minutes = value["chapter_interval_minutes"].as_u64()?;
        let label = clean_label(value["label"].as_str()?);
        Some(Self {
            source_class,
            tier,
            target,
            chaptering,
            chapter_interval_minutes: minutes.clamp(1, 60) as u16,
            encoder,
            label,
        })
    }
}

/// One line of plain text that says what the autopilot decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Receipt(String);

impl Receipt {
    /// Build a receipt from a line. A break or a run of spaces in the text
    /// becomes a single space, so a receipt is always a single line.
    pub fn new(text: &str) -> Self {
        let mut line = String::with_capacity(text.len());
        for ch in text.chars() {
            if ch.is_control() {
                line.push(' ');
            } else {
                line.push(ch);
            }
        }
        Self(line.split_whitespace().collect::<Vec<_>>().join(" "))
    }

    /// The line.
    pub fn line(&self) -> &str {
        &self.0
    }
}

/// Where a plan came from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DecisionSource {
    /// The decision tree.
    Deterministic,
    /// The peer, after the tree.
    Refined,
}

/// A proposal with the record of where it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedProposal<P> {
    /// The plan in force.
    pub proposal: P,
    /// Whether a peer refined the plan.
    pub source: DecisionSource,
    /// Why the baseline was kept, when it was.
    pub fallback: Option<String>,
}

/// The contract every advisor follows.
pub trait Advisor<Obs, Proposal> {
    /// The baseline the product runs on when no peer is reachable. It is
    /// complete on its own and never asks a peer for anything.
    fn propose_deterministic(obs: &Obs) -> Proposal;

    /// The refinement through the user's configured peer. A peer that cannot
    /// answer leaves the baseline in force.
    fn refine_with_ai(
        obs: &Obs,
        baseline: Proposal,
        ai: &AiRouter<'_>,
    ) -> VerifiedProposal<Proposal>;
}

/// The door to the user's configured peers.
pub struct AiRouter<'a> {
    registry: &'a ai_providers::Registry,
    transport: &'a dyn ai_providers::Transport,
}

impl<'a> AiRouter<'a> {
    pub fn new(
        registry: &'a ai_providers::Registry,
        transport: &'a dyn ai_providers::Transport,
    ) -> Self {
        Self { registry, transport }
    }

    /// The registry behind the door.
    pub fn registry(&self) -> &ai_providers::Registry {
        self.registry
    }

    /// The way to a peer.
    pub fn transport(&self) -> &'a dyn ai_providers::Transport {
        self.transport
    }

    /// Whether a peer can answer the request now.
    pub fn is_ready(&self) -> bool {
        choose(self.registry).is_ok()
    }

    /// The peers that can answer one request, best first. A peer is a
    /// candidate when it offers one of the capabilities the request asks
    /// for and its wire shape carries what the request carries. The first
    /// capability with candidates is the pool the request is routed on.
    /// Peers the product has measured as missing answers in a row rank
    /// behind the peers that answer, and among the peers that answer the
    /// faster one ranks first. The order is deterministic: the same
    /// registry, the same request and the same standings give the same
    /// peers in the same order.
    pub fn route(&self, task: &ai_providers::Task) -> Vec<ai_providers::Provider> {
        if !self.registry.enabled {
            return Vec::new();
        }
        let mut chosen: Vec<ai_providers::Provider> = Vec::new();
        for need in needs(task) {
            let pool: Vec<ai_providers::Provider> = self
                .registry
                .candidates(need)
                .into_iter()
                .filter(|peer| fits(peer, task))
                .cloned()
                .collect();
            if !pool.is_empty() {
                chosen = pool;
                break;
            }
        }
        let now = Instant::now();
        let book = ledger();
        chosen.sort_by(|left, right| {
            standing(left, &book, now).cmp(&standing(right, &book, now))
        });
        chosen
    }

    /// Ask one peer and keep the measure of the answer. The product records
    /// how long the peer took and whether it answered, so a request that
    /// comes after this one routes around a peer that has been slow or
    /// missing.
    pub fn ask(
        &self,
        task: &ai_providers::Task,
        peer: &ai_providers::Provider,
    ) -> R<ai_providers::Reply> {
        let started = Instant::now();
        let answer = peer.call(task, self.transport);
        let elapsed = started.elapsed();
        let key = peer_key(peer);
        let mut book = ledger();
        let entry = book.entries.entry(key).or_default();
        if answer.is_ok() {
            entry.note_answer(elapsed);
        } else {
            entry.note_miss(REST);
        }
        answer
    }
}

/// The capabilities the autopilot asks a peer for, in order of preference.
const NEEDS: [ai_providers::Capability; 2] =
    [ai_providers::Capability::Plan, ai_providers::Capability::Text];

/// The peers that can answer, the chosen one first.
fn choose(
    registry: &ai_providers::Registry,
) -> Result<ai_providers::Plan, (ai_providers::Reason, String)> {
    let mut last = (
        ai_providers::Reason::NoCapability,
        "No provider offers the request".to_owned(),
    );
    for need in NEEDS {
        match registry.select(need) {
            ai_providers::Selection::Ready(plan) => return Ok(plan),
            ai_providers::Selection::Unavailable { reason, note } => last = (reason, note),
        }
    }
    Err(last)
}

/// The capabilities one request asks for, in order of preference. The first
/// capability a peer offers is the pool the request is routed on. A request
/// that carries a tool name asks for the tool capability first and a request
/// that carries a picture asks for the vision capability first, so a peer
/// that offers what the request carries is asked before a peer that only
/// answers with text. The plan and text asks come behind them, the same
/// preference the registry has always followed.
fn needs(task: &ai_providers::Task) -> Vec<ai_providers::Capability> {
    let mut asks = Vec::new();
    if task.tool.is_some() {
        asks.push(ai_providers::Capability::ToolUse);
    }
    if task.image.is_some() {
        asks.push(ai_providers::Capability::Vision);
    }
    asks.push(ai_providers::Capability::Plan);
    asks.push(ai_providers::Capability::Text);
    asks
}

/// Whether the peer's wire shape carries what the request carries. A tool
/// peer is asked only for a request that names a tool, a session peer only
/// for a request that carries a session, and a graph peer only for a request
/// that carries a graph. The peer's own request builder would refuse the
/// request without them; the router refuses it first, so the request reaches
/// a peer that can carry it.
fn fits(peer: &ai_providers::Provider, task: &ai_providers::Task) -> bool {
    match peer.kind {
        ai_providers::ProviderKind::Mcp => task.tool.is_some(),
        ai_providers::ProviderKind::Acp => task.session.is_some(),
        ai_providers::ProviderKind::Workflow => task.arguments.is_object(),
        _ => true,
    }
}

/// The standing of one peer: how many answers it has missed in a row, how
/// long its answers take and until when it is set aside. A peer that misses
/// twice in a row is set aside for a while so the next request reaches a
/// peer that answers; one answer puts it back.
#[derive(Clone, Debug, Default)]
struct PeerStanding {
    streak: u32,
    latency_ns: u64,
    resting_until: Option<Instant>,
}

impl PeerStanding {
    /// Record an answer and the time it took. A peer that answers is no
    /// longer missing and no longer set aside.
    fn note_answer(&mut self, latency: Duration) {
        self.streak = 0;
        self.resting_until = None;
        self.latency_ns = blend(self.latency_ns, latency.as_nanos() as u64);
    }

    /// Record a miss. A peer that misses enough times in a row is set aside
    /// until the rest has passed.
    fn note_miss(&mut self, rest: Duration) {
        self.streak += 1;
        if self.streak >= MISSES_BEFORE_REST {
            self.resting_until = Some(Instant::now() + rest);
        }
    }

    /// Whether the peer is set aside right now.
    fn resting(&self, now: Instant) -> bool {
        self.resting_until.is_some_and(|until| now < until)
    }
}

/// The standing of every peer the product has asked. The book is kept for
/// the whole run, so a request that comes after an earlier one starts from
/// what the peers have already shown.
#[derive(Default)]
struct StandingBook {
    entries: BTreeMap<String, PeerStanding>,
}

/// The standing book of the whole run.
static LEDGER: Mutex<StandingBook> = Mutex::new(StandingBook {
    entries: BTreeMap::new(),
});

/// How many misses in a row set a peer aside.
const MISSES_BEFORE_REST: u32 = 2;

/// How long a set-aside peer stays set aside.
const REST: Duration = Duration::from_secs(30);

/// The standing book, locked. A poisoned book is still a book: the entries
/// stand and the run goes on.
fn ledger() -> MutexGuard<'static, StandingBook> {
    LEDGER.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The key the standing of one peer is kept under: the peer's own name, the
/// way it is reached and the model it names. Two peers that differ in any of
/// those keep separate standings.
fn peer_key(peer: &ai_providers::Provider) -> String {
    let endpoint = match &peer.endpoint {
        ai_providers::Endpoint::Http { url, path } => format!("http {url} {path}"),
        ai_providers::Endpoint::Stdio { program, args } => {
            format!("stdio {program} {}", args.join(" "))
        }
    };
    format!("{} {} {}", peer.id, endpoint, peer.model.as_deref().unwrap_or(""))
}

/// A running average of the answer times: the first measure stands as it is
/// and every measure after it moves the average by a quarter.
fn blend(current_ns: u64, sample_ns: u64) -> u64 {
    if current_ns == 0 {
        sample_ns
    } else {
        (current_ns.saturating_mul(3) + sample_ns) / 4
    }
}

/// Where one peer ranks: set-aside peers rank last, and among the peers
/// that are not set aside the unmeasured rank ahead of the measured and the
/// faster answer ranks ahead of the slower one.
fn standing(
    peer: &ai_providers::Provider,
    book: &StandingBook,
    now: Instant,
) -> (bool, u64) {
    match book.entries.get(&peer_key(peer)) {
        Some(entry) => (entry.resting(now), entry.latency_ns),
        None => (false, 0),
    }
}

/// The advisor the autopilot runs on.
pub struct AutopilotAdvisor;

impl Advisor<Observation, Plan> for AutopilotAdvisor {
    fn propose_deterministic(obs: &Observation) -> Plan {
        let source_class = source_class(obs);
        let tier = tier(obs);
        let target = target(obs, tier);
        let (chaptering, chapter_interval_minutes) = chaptering(obs);
        Plan {
            source_class,
            tier,
            target,
            chaptering,
            chapter_interval_minutes,
            encoder: EncoderProfile::Software,
            label: obs.label.clone(),
        }
    }

    fn refine_with_ai(
        obs: &Observation,
        baseline: Plan,
        ai: &AiRouter<'_>,
    ) -> VerifiedProposal<Plan> {
        let task = ai_providers::Task::new(GOAL).with_context(&context(obs, &baseline));
        let peers = ai.route(&task);
        if peers.is_empty() {
            return keep(baseline, closed_note(ai.registry()));
        }
        let mut reason = "The peer gave no answer".to_owned();
        for peer in &peers {
            match ai.ask(&task, peer) {
                Ok(reply) => match refine(&baseline, &reply.text) {
                    Ok(plan) => {
                        return VerifiedProposal {
                            proposal: plan,
                            source: DecisionSource::Refined,
                            fallback: None,
                        }
                    }
                    Err(fault) => reason = fault,
                },
                Err(fault) => reason = fault,
            }
        }
        keep(baseline, reason)
    }
}

/// The plan in force when a peer could not improve it.
fn keep(baseline: Plan, reason: String) -> VerifiedProposal<Plan> {
    VerifiedProposal {
        proposal: baseline,
        source: DecisionSource::Deterministic,
        fallback: Some(reason),
    }
}

/// Why the door stayed closed when no peer could answer the request. The
/// registry says why in its own words when it can; when peers are there but
/// none of them fits the request, the router says so.
fn closed_note(registry: &ai_providers::Registry) -> String {
    let mut note: Option<String> = None;
    for need in [ai_providers::Capability::Plan, ai_providers::Capability::Text] {
        match registry.select(need) {
            ai_providers::Selection::Ready(_) => {
                return "No configured peer answers this request".to_owned()
            }
            ai_providers::Selection::Unavailable { note: why, .. } => note = Some(why),
        }
    }
    note.unwrap_or_else(|| "No configured peer answers this request".to_owned())
}

/// What the autopilot asks a peer for.
const GOAL: &str = "Choose the best recipe for this source.";

/// The request the autopilot sends a peer.
fn context(obs: &Observation, plan: &Plan) -> String {
    let classes = names(SourceClass::ALL.iter().map(|c| c.name()));
    let targets = names(Target::ALL.iter().map(|t| t.name()));
    format!(
        "Answer with one JSON object and nothing else. \
         The keys are source_class, tier, target, chaptering, \
         chapter_interval_minutes, encoder and label. \
         source_class is one of {classes}. \
         tier is one of faithful or archival. \
         target is one of {targets}. \
         chaptering is one of none, scene or fixed. \
         encoder is one of software or hardware. \
         chapter_interval_minutes is a whole number from 1 to 60. \
         label is a short name for the finished work. \
         Leave out any key you have no answer for. \
         The source measures as {}.",
        telemetry(obs, plan)
    )
}

/// The names of a set of choices, in one piece of text.
fn names<'a>(choices: impl Iterator<Item = &'a str>) -> String {
    choices.collect::<Vec<_>>().join(", ")
}

/// The compact typed summary of a source. It carries no local path.
fn telemetry(obs: &Observation, plan: &Plan) -> Value {
    let video = obs.media.as_ref().and_then(|m| m.video);
    let audio = obs.media.as_ref().and_then(|m| m.audio);
    let survey = obs.survey.as_ref();
    json!({
        "label": plan.label,
        "origin": obs.origin.name(),
        "era": survey.and_then(|s| s.era).map(|e| e.name()),
        "issues": survey
            .map(|s| s.issues.iter().map(|i| i.name()).collect::<Vec<_>>())
            .unwrap_or_default(),
        "repairs": survey
            .map(|s| s.steps.iter().map(|i| i.name()).collect::<Vec<_>>())
            .unwrap_or_default(),
        "container": obs.media.as_ref().map(|m| m.container.name()),
        "picture": video.map(|v| json!({
            "codec": v.codec.name(),
            "width": v.width,
            "height": v.height,
            "interlaced": v.interlaced,
        })),
        "sound": audio.map(|a| json!({
            "codec": a.codec.name(),
            "channels": a.channels,
        })),
        "duration_ms": obs.duration_ms(),
        "baseline": {
            "source_class": plan.source_class.name(),
            "tier": plan.tier.name(),
            "target": plan.target.name(),
            "chaptering": plan.chaptering.name(),
            "encoder": plan.encoder.name(),
        }
    })
}

/// Keep only the choices that pass the schema bounds.
fn refine(baseline: &Plan, answer: &str) -> Result<Plan, String> {
    let body = object(answer).ok_or("The answer carried no JSON object")?;
    let value: Value =
        serde_json::from_str(body).map_err(|e| format!("The answer is not JSON: {e}"))?;
    let fields = value
        .as_object()
        .ok_or("The answer is not a JSON object")?;
    let mut plan = baseline.clone();
    for (key, item) in fields {
        match key.as_str() {
            "source_class" => {
                plan.source_class = SourceClass::parse(&text(item)?)
                    .ok_or("The answer named an unknown source class")?
            }
            "tier" => {
                plan.tier =
                    Tier::parse(&text(item)?).ok_or("The answer named an unknown tier")?
            }
            "target" => {
                plan.target = Target::parse(&text(item)?)
                    .ok_or("The answer named an unknown target")?
            }
            "chaptering" => {
                plan.chaptering = Chaptering::parse(&text(item)?)
                    .ok_or("The answer named an unknown chaptering mode")?
            }
            "encoder" => {
                plan.encoder = EncoderProfile::parse(&text(item)?)
                    .ok_or("The answer named an unknown encoder")?
            }
            "chapter_interval_minutes" => {
                let number = item
                    .as_u64()
                    .ok_or("The answer put a non-number in the chapter interval")?;
                plan.chapter_interval_minutes = number.clamp(1, 60) as u16;
            }
            "label" => plan.label = clean_label(&text(item)?),
            _ => {}
        }
    }
    Ok(plan)
}

/// The first JSON object in a piece of text.
fn object(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let mut depth = 0usize;
    let mut quoted = false;
    let mut escaped = false;
    for (index, ch) in text[start..].char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
            continue;
        }
        match ch {
            '"' => quoted = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[start..start + index + 1]);
                }
            }
            _ => {}
        }
    }
    None
}

/// A field that has to carry text.
fn text(value: &Value) -> Result<String, String> {
    value
        .as_str()
        .map(String::from)
        .ok_or_else(|| "The answer put a non-text value in a choice".to_owned())
}

/// The class the survey places the source in.
fn source_class(obs: &Observation) -> SourceClass {
    match obs.survey.as_ref().and_then(|s| s.era) {
        Some(file_intake::SourceEra::AnalogTape) => SourceClass::Tape,
        Some(file_intake::SourceEra::AnalogBroadcast) => SourceClass::Broadcast,
        Some(file_intake::SourceEra::PersonalComputer) => SourceClass::HomeRecording,
        Some(file_intake::SourceEra::Modern) => SourceClass::Modern,
        Some(file_intake::SourceEra::Unclassified) | None => match obs.origin {
            Origin::Disc => SourceClass::Broadcast,
            _ => SourceClass::Unknown,
        },
    }
}

/// The tier the survey asks for. A source that needs the archive repair
/// chain gets it; everything else stays faithful to what it looks like.
fn tier(obs: &Observation) -> Tier {
    let damaged = obs.finds(file_intake::SignalIssue::TapeFormat)
        || obs.finds(file_intake::SignalIssue::CompressedGeneration);
    if damaged {
        Tier::Archival
    } else {
        Tier::Faithful
    }
}

/// The picture size the plan asks for. The delivery size is the size a
/// source below it is lifted to, and the archival size is the size the
/// archive repair chain lifts it to.
fn target(obs: &Observation, tier: Tier) -> Target {
    match obs.height() {
        None => Target::Frame1080,
        Some(height) if height >= 2160 => Target::Keep,
        Some(height) if height >= 1080 => Target::Frame1080,
        _ => match tier {
            Tier::Archival => Target::Frame2160,
            Tier::Faithful => Target::Frame1080,
        },
    }
}

/// The marks the finished file carries. A short recording carries none, a
/// medium one is marked at an interval that gives about three marks, and a
/// long one is marked where the picture changes.
fn chaptering(obs: &Observation) -> (Chaptering, u16) {
    let duration = obs.duration_ms().unwrap_or(0);
    if duration < 5 * 60 * 1000 {
        return (Chaptering::None, 10);
    }
    if duration <= 30 * 60 * 1000 {
        let minutes = (duration / 60_000).max(1);
        return (Chaptering::Fixed, (minutes / 3).clamp(2, 30) as u16);
    }
    (Chaptering::Scene, 10)
}

/// One decision and the receipt that says it.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    /// What the decision was about.
    pub subject: String,
    /// The plan the decision put in force.
    pub plan: Plan,
    /// The one line that says the decision.
    pub receipt: Receipt,
    /// Whether a peer refined the plan.
    pub source: DecisionSource,
    /// The plan the decision replaced.
    pub previous: Option<Plan>,
    /// The folder the work is filed in.
    pub destination: PathBuf,
    /// The folder the decision made, when it made one.
    pub created: Option<PathBuf>,
    /// Why the baseline was kept, when a peer could not improve it.
    pub fallback: Option<String>,
    /// Why the receipt did not reach the journal, when it did not.
    pub journal_error: Option<String>,
}

/// What an undo put back.
#[derive(Clone, Debug, PartialEq)]
pub struct Undo {
    /// The subject the undo was about.
    pub subject: String,
    /// The plan put back in force, when there was one.
    pub restored: Option<Plan>,
    /// The one line that says what was undone.
    pub receipt: Receipt,
    /// The folder the undo took away, when it took one.
    pub removed: Option<PathBuf>,
}

/// The autopilot's working state: the plans in force, the decisions made and
/// the receipt journal.
pub struct Engine {
    library_root: PathBuf,
    journal: Option<PathBuf>,
    current: BTreeMap<String, Plan>,
    decisions: Vec<Decision>,
}

impl Engine {
    /// An engine that files work under a library root.
    pub fn new(library_root: PathBuf) -> Self {
        Self {
            library_root,
            journal: None,
            current: BTreeMap::new(),
            decisions: Vec::new(),
        }
    }

    /// An engine that also keeps a receipt journal.
    pub fn with_journal(mut self, path: PathBuf) -> Self {
        self.journal = Some(path);
        self
    }

    /// The root finished work is filed under.
    pub fn library_root(&self) -> &Path {
        &self.library_root
    }

    /// The decisions made, oldest first.
    pub fn decisions(&self) -> &[Decision] {
        &self.decisions
    }

    /// The plan in force for a subject, whether it was decided in this run
    /// or in an earlier one.
    pub fn plan_for(&self, subject: &str) -> Option<Plan> {
        if let Some(plan) = self.current.get(subject) {
            return Some(plan.clone());
        }
        self.filed()
            .iter()
            .rev()
            .find(|f| f.subject == subject)
            .map(|f| f.plan.clone())
    }

    /// Decide with the decision tree alone.
    pub fn decide(&mut self, obs: &Observation) -> Decision {
        let plan = AutopilotAdvisor::propose_deterministic(obs);
        self.file(obs, plan, DecisionSource::Deterministic, None)
    }

    /// Decide with the decision tree and the user's peer.
    pub fn decide_with_ai(&mut self, obs: &Observation, ai: &AiRouter<'_>) -> Decision {
        let baseline = AutopilotAdvisor::propose_deterministic(obs);
        let verified = AutopilotAdvisor::refine_with_ai(obs, baseline, ai);
        self.file(
            obs,
            verified.proposal,
            verified.source,
            verified.fallback,
        )
    }

    /// Take the last decision back: the plan in force goes back to what it
    /// was, the folder the decision made goes away, and the receipt leaves
    /// the journal.
    ///
    /// The journal holds the decisions, so a decision made in an earlier run
    /// can be taken back in this one.
    pub fn undo(&mut self) -> Option<Undo> {
        let (subject, previous, relative, created, mine) = match self.decisions.pop() {
            Some(decision) => {
                let relative = decision
                    .destination
                    .strip_prefix(&self.library_root)
                    .map(|p| p.to_path_buf())
                    .unwrap_or_default();
                (
                    decision.subject.clone(),
                    decision.previous.clone(),
                    relative,
                    decision.created.is_some(),
                    true,
                )
            }
            None => {
                let filed = self.filed().pop()?;
                (
                    filed.subject.clone(),
                    filed.previous.clone(),
                    PathBuf::from(&filed.destination),
                    filed.created,
                    false,
                )
            }
        };
        match &previous {
            Some(plan) => {
                self.current.insert(subject.clone(), plan.clone());
            }
            None => {
                self.current.remove(&subject);
            }
        }
        let folder = self.library_root.join(&relative);
        let removed = if created {
            fs::remove_dir(&folder).ok().map(|()| folder.clone())
        } else {
            None
        };
        if let Some(path) = self.journal.clone() {
            // The journal line goes only when it is the line this decision
            // wrote.
            let last = self.filed().last().map(|f| f.subject.clone());
            if !mine || last.as_deref() == Some(subject.as_str()) {
                drop_filed(&path).ok();
            }
        }
        Some(Undo {
            receipt: undo_receipt(&subject),
            subject,
            restored: previous,
            removed,
        })
    }

    /// Put a plan in force, file the work and write the receipt.
    fn file(
        &mut self,
        obs: &Observation,
        plan: Plan,
        source: DecisionSource,
        fallback: Option<String>,
    ) -> Decision {
        let subject = obs.label.clone();
        let receipt = receipt(obs, &plan);
        let previous = self.current.insert(subject.clone(), plan.clone());
        let relative = plan.destination();
        let destination = self.library_root.join(&relative);
        let made = if destination.exists() {
            None
        } else {
            fs::create_dir_all(&destination)
                .ok()
                .map(|()| destination.clone())
        };
        let filed = Filed {
            subject: subject.clone(),
            receipt: receipt.line().to_owned(),
            plan: plan.clone(),
            previous: previous.clone(),
            destination: relative.clone(),
            created: made.is_some(),
        };
        let journal_error = match self.journal.clone() {
            Some(path) => write_filed(&path, &filed).err(),
            None => None,
        };
        let decision = Decision {
            subject,
            plan,
            receipt,
            source,
            previous,
            destination,
            created: made,
            fallback,
            journal_error,
        };
        self.decisions.push(decision.clone());
        decision
    }

    /// The decisions the journal holds, oldest first.
    fn filed(&self) -> Vec<Filed> {
        let path = match &self.journal {
            Some(path) => path,
            None => return Vec::new(),
        };
        let text = fs::read_to_string(path).unwrap_or_default();
        text.lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter_map(|value| Filed::from_value(&value))
            .collect()
    }
}

/// A decision as the journal keeps it.
#[derive(Clone, Debug, PartialEq)]
struct Filed {
    subject: String,
    receipt: String,
    plan: Plan,
    previous: Option<Plan>,
    destination: String,
    created: bool,
}

impl Filed {
    fn to_value(&self) -> Value {
        json!({
            "subject": self.subject,
            "receipt": self.receipt,
            "plan": self.plan.to_value(),
            "previous": self.previous.as_ref().map(|p| p.to_value()),
            "destination": self.destination,
            "created": self.created,
        })
    }

    fn from_value(value: &Value) -> Option<Self> {
        Some(Self {
            subject: value["subject"].as_str()?.to_owned(),
            receipt: value["receipt"].as_str()?.to_owned(),
            plan: Plan::from_value(&value["plan"])?,
            previous: match value["previous"].as_object() {
                Some(_) => Plan::from_value(&value["previous"]),
                None => None,
            },
            destination: value["destination"].as_str()?.to_owned(),
            created: value["created"].as_bool().unwrap_or(false),
        })
    }
}

/// The one line that says what was decided.
fn receipt(obs: &Observation, plan: &Plan) -> Receipt {
    let mut line = describe(obs, plan);
    line.push_str(" -> ");
    line.push_str(plan.tier.name());
    line.push(' ');
    line.push_str(plan.target.name());
    if plan.chaptering != Chaptering::None {
        line.push_str(", ");
        line.push_str(plan.chaptering.name());
        if plan.chaptering == Chaptering::Fixed {
            line.push_str(&format!(" every {} min", plan.chapter_interval_minutes));
        }
    }
    line.push_str(", save to ");
    line.push_str(&plan.destination());
    Receipt::new(&line)
}

/// What the source is, in the words the survey uses.
fn describe(obs: &Observation, plan: &Plan) -> String {
    let mut parts = vec![plan.source_class.name().to_owned()];
    if let Some(height) = obs.height() {
        parts.push(format!("{height} lines"));
    }
    if obs.finds(file_intake::SignalIssue::MonoAudio) {
        parts.push("mono sound".to_owned());
    }
    if obs.finds(file_intake::SignalIssue::TapeFields) {
        parts.push("head-switch band".to_owned());
    }
    if obs.finds(file_intake::SignalIssue::Interlaced) {
        parts.push("interlaced".to_owned());
    }
    if obs.finds(file_intake::SignalIssue::CompressedGeneration) {
        parts.push("recompressed".to_owned());
    }
    parts.join(", ")
}

/// The one line that says what was undone.
fn undo_receipt(subject: &str) -> Receipt {
    Receipt::new(&format!("undid the filing of {subject}"))
}

/// The name of a file the user dropped in.
fn label_from_path(path: &Path) -> String {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    clean_label(&stem)
}

/// A name the product can file work under and show on one line. A name that
/// could climb out of its folder is not a name.
fn clean_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_control() || ch == '/' || ch == '\\' {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    let mut folded = String::with_capacity(out.len());
    let mut dots = 0usize;
    for ch in out.chars() {
        if ch == '.' {
            dots += 1;
            if dots > 1 {
                continue;
            }
        } else {
            dots = 0;
        }
        folded.push(ch);
    }
    let joined = folded.split_whitespace().collect::<Vec<_>>().join(" ");
    let joined = if joined == "." { String::new() } else { joined };
    let trimmed: String = joined.chars().take(64).collect();
    if trimmed.is_empty() {
        "Untitled".to_owned()
    } else {
        trimmed
    }
}

/// Add a decision to the journal.
fn write_filed(path: &Path, filed: &Filed) -> R<()> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    writeln!(file, "{}", filed.to_value()).map_err(|e| e.to_string())
}

/// Take the last decision off the journal.
fn drop_filed(path: &Path) -> R<()> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut lines: Vec<&str> = text.lines().collect();
    lines.pop();
    let mut out = String::new();
    for line in lines {
        out.push_str(line);
        out.push('\n');
    }
    queue::save(path, &out)
}

/// The command line entry for the autopilot.
///
/// `--autopilot <file>` plans a dropped file, `--autopilot --disc <name>`
/// plans a disc that has not been measured yet, `--autopilot --capture
/// <name>` plans a capture session, and `--autopilot --undo` takes the last
/// decision back.
pub fn cli(a: &[String]) -> R<String> {
    if a.get(1).map(|s| s.as_str()) != Some("--autopilot") {
        return Err(
            "usage: --autopilot <file|JSON|--disc <name>|--capture <name>|--undo>".to_owned(),
        );
    }
    let home = queue::home();
    let mut engine = engine();
    if a.get(2).map(|s| s.as_str()) == Some("--undo") {
        if a.len() > 3 {
            return Err(format!(
                "Unexpected extra argument '{}' for --autopilot --undo",
                a[3]
            ));
        }
        return match engine.undo() {
            Some(undo) => Ok(json!({
                "undone": undo.subject,
                "receipt": undo.receipt.line(),
                "removed": undo.removed.map(|p| p.display().to_string()),
            })
            .to_string()),
            None => Err("There is nothing to undo".to_owned()),
        };
    }
    let obs = subject(a)?;
    let (registry, transport) = match peer(&home) {
        Ok(pair) => pair,
        Err(fault) => {
            let decision = engine.decide(&obs);
            return Ok(report(&engine, &decision, false, Some(fault)).to_string());
        }
    };
    let ai = AiRouter::new(&registry, &transport);
    let peer_ready = ai.is_ready();
    let decision = engine.decide_with_ai(&obs, &ai);
    let reason = decision.fallback.clone();
    Ok(report(&engine, &decision, peer_ready, reason).to_string())
}

/// The source the command line names. A missing argument, unknown flag, or
/// file the survey cannot read is refused without writing anything.
fn subject(a: &[String]) -> R<Observation> {
    match a.get(2).map(|s| s.as_str()) {
        Some("--disc") => {
            let name = a
                .get(3)
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "Give the disc a name".to_owned())?;
            if a.len() > 4 {
                return Err(format!(
                    "Unexpected extra argument '{}' for --autopilot --disc",
                    a[4]
                ));
            }
            Ok(Observation::unmeasured(name, Origin::Disc))
        }
        Some("--capture") => {
            let name = a
                .get(3)
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "Give the capture a name".to_owned())?;
            if a.len() > 4 {
                return Err(format!(
                    "Unexpected extra argument '{}' for --autopilot --capture",
                    a[4]
                ));
            }
            Ok(Observation::unmeasured(name, Origin::Capture))
        }
        Some(flag) if flag.starts_with('-') => {
            Err(format!("Unknown flag '{flag}' for --autopilot"))
        }
        Some(path) => {
            if path.trim().is_empty() {
                return Err("Give the file to plan".to_owned());
            }
            if a.len() > 3 {
                return Err(format!(
                    "Unexpected extra argument '{}' for --autopilot",
                    a[3]
                ));
            }
            Observation::probe_file(Path::new(path))
        }
        None => Err(
            "Give a file path, JSON request, --disc <name>, --capture <name>, or --undo for --autopilot"
                .to_owned(),
        ),
    }
}

/// What the command line says about a decision.
fn report(
    engine: &Engine,
    decision: &Decision,
    peer_ready: bool,
    fallback: Option<String>,
) -> Value {
    let mut cfg = queue::Config::load();
    decision.plan.configure(&mut cfg);
    json!({
        "receipt": decision.receipt.line(),
        "source": match decision.source {
            DecisionSource::Deterministic => "deterministic",
            DecisionSource::Refined => "refined",
        },
        "peer_ready": peer_ready,
        "fallback": fallback,
        "journal_error": decision.journal_error,
        "library_root": engine.library_root().display().to_string(),
        "destination": decision.destination.display().to_string(),
        "decisions": engine.decisions().len(),
        "plan_in_force": engine.plan_for(&decision.subject).map(|p| p.to_value()),
        "plan": decision.plan.to_value(),
        "delivery": {
            "height": cfg.height,
            "hardware_encoder": cfg.hw,
        },
    })
}

/// The user's own peers, when there are any.
fn peer(home: &Path) -> R<(ai_providers::Registry, ai_providers::HttpTransport)> {
    let path = ai_providers::config_path(home);
    let registry = ai_providers::Registry::read(&path)?;
    Ok((registry, ai_providers::HttpTransport))
}

/// The root finished work is filed under.
fn library_root() -> PathBuf {
    let dest = queue::Config::load().dest;
    if dest.trim().is_empty() {
        queue::home().join("Library")
    } else {
        PathBuf::from(dest)
    }
}

/// The name of the receipt journal the autopilot keeps between runs.
const JOURNAL: &str = "autopilot-receipts.log";

/// The engine the autopilot runs on: the root finished work is filed under,
/// and the receipt journal that outlives the run.
fn engine() -> Engine {
    Engine::new(library_root()).with_journal(queue::home().join(JOURNAL))
}

// ---------------------------------------------------------------------------
// The operation the catalog, the RPC and the UI drive
// ---------------------------------------------------------------------------

/// The actions the operation answers.
const ACTIONS: [&str; 3] = ["status", "plan", "undo"];

/// The JSON fields `autopilot::operation` accepts.
const OPERATION_FIELDS: [&str; 3] = ["action", "source", "peer_access"];

/// Validate one JSON request to the autopilot operation (or saved defaults).
///
/// Rejects non-objects, unknown fields, wrong types for `action`, `source`,
/// or `peer_access`, unknown action names, and `source` on actions that do
/// not take a file.
fn parse_operation_input(input: &Value) -> R<(&'static str, Option<&str>, bool)> {
    let map = input
        .as_object()
        .ok_or_else(|| "autopilot: expected a JSON object".to_owned())?;
    for key in map.keys() {
        if !OPERATION_FIELDS.contains(&key.as_str()) {
            return Err(format!("autopilot: unknown field {key:?}"));
        }
    }
    let action = match map.get("action") {
        None => "status",
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            match trimmed {
                "status" => "status",
                "plan" => "plan",
                "undo" => "undo",
                _ => {
                    return Err(format!(
                        "The autopilot action {trimmed} is not one of {}",
                        names(ACTIONS.iter().copied())
                    ));
                }
            }
        }
        Some(_) => {
            return Err(format!(
                "autopilot: action must be a string ({})",
                names(ACTIONS.iter().copied())
            ));
        }
    };
    let peer_access = match map.get("peer_access") {
        None => true,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => return Err("autopilot: peer_access must be a boolean".to_owned()),
    };
    let source = match map.get("source") {
        None => None,
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        }
        Some(_) => return Err("autopilot: source must be a string".to_owned()),
    };
    if action != "plan" && map.contains_key("source") {
        return Err(format!(
            "autopilot: source is only accepted for the plan action, not {action}"
        ));
    }
    Ok((action, source, peer_access))
}

/// Validate a JSON object for the autopilot operation or its saved defaults.
pub(crate) fn validate_operation_input(input: &Value) -> R<()> {
    parse_operation_input(input).map(|_| ())
}

/// The operation entry the catalog, the RPC and the UI drive.
///
/// `plan` measures one real file with the product's own container survey,
/// decides its recipe with the decision tree and the user's peer, files the
/// work under the library root, writes the receipt and leaves the decision
/// document beside them. `undo` takes the last decision back. `status`
/// reports what the engine holds and whether a peer can answer.
pub fn operation(input: &Value) -> R<Value> {
    let (action, source, consult) = parse_operation_input(input)?;
    match action {
        "status" => Ok(status()),
        "plan" => plan(source, consult),
        _ => undo(),
    }
}

/// Measure one real file, decide its recipe and file the work.
fn plan(source: Option<&str>, consult: bool) -> R<Value> {
    let source = source.ok_or("The autopilot plan names no source file")?;
    let mut engine = engine();
    let obs = Observation::probe_file(Path::new(source))?;
    let mut peer_ready = false;
    let mut note = None;
    let decision = if consult {
        match peer(&queue::home()) {
            Ok((registry, transport)) => {
                let ai = AiRouter::new(&registry, &transport);
                peer_ready = ai.is_ready();
                engine.decide_with_ai(&obs, &ai)
            }
            Err(why) => {
                note = Some(why);
                engine.decide(&obs)
            }
        }
    } else {
        engine.decide(&obs)
    };
    let fault = note.or_else(|| decision.fallback.clone());
    let mut document = report(&engine, &decision, peer_ready, fault);
    document["action"] = json!("plan");
    document["file"] = json!(source);
    document["subject"] = json!(decision.subject);
    document["peer_access"] = json!(consult);
    let kept = decision_path(&decision.subject);
    write_json(&kept, &document)?;
    document["decision_document"] = json!(kept.display().to_string());
    Ok(document)
}

/// Take the last decision back, the filing and the decision document with it.
fn undo() -> R<Value> {
    let mut engine = engine();
    let subject = engine.filed().last().map(|entry| entry.subject.clone());
    let undone = engine
        .undo()
        .ok_or("There is nothing to undo".to_owned())?;
    if let Some(subject) = subject {
        let kept = decision_path(&subject);
        if kept.exists() {
            fs::remove_file(&kept).map_err(|e| format!("The decision document went: {e}"))?;
        }
    }
    Ok(json!({
        "action": "undo",
        "undone": undone.subject,
        "receipt": undone.receipt.line(),
        "removed": undone.removed.map(|p| p.display().to_string()),
        "restored": undone.restored.as_ref().map(|p| p.to_value()),
    }))
}

/// What the engine holds and whether a peer can answer.
fn status() -> Value {
    let engine = engine();
    let home = queue::home();
    let peer_ready = match peer(&home) {
        Ok((registry, transport)) => AiRouter::new(&registry, &transport).is_ready(),
        Err(_) => false,
    };
    let filed = engine.filed();
    let mut seen: Vec<String> = Vec::new();
    let mut plans = Vec::new();
    for entry in filed.iter().rev() {
        if seen.iter().any(|subject| subject == &entry.subject) {
            continue;
        }
        seen.push(entry.subject.clone());
        if let Some(plan) = engine.plan_for(&entry.subject) {
            plans.push(json!({"subject": entry.subject, "plan": plan.to_value()}));
        }
    }
    json!({
        "action": "status",
        "library_root": engine.library_root().display().to_string(),
        "journal": home.join(JOURNAL).display().to_string(),
        "store": store().display().to_string(),
        "peer_ready": peer_ready,
        "filed": filed.len(),
        "plans_in_force": plans,
    })
}

/// The folder the autopilot keeps its own decision documents in.
fn store() -> PathBuf {
    queue::home().join("autopilot")
}

/// The decision document one subject carries, under the store.
fn decision_path(subject: &str) -> PathBuf {
    store().join(format!("{subject}.json"))
}

/// Write one document as pretty JSON, creating the folder it lives in.
fn write_json(path: &Path, value: &Value) -> R<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    queue::save(path, &format!("{text}\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai_providers::{
        Auth, Capability, Endpoint, Provider, ProviderKind, Registry, Request, Transport,
    };
    use std::sync::{Arc, Mutex};

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("autopilot-{}-{name}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn media(
        container: file_intake::Container,
        codec: file_intake::VideoCodec,
        width: u32,
        height: u32,
        interlaced: Option<bool>,
        duration_ms: Option<u64>,
        size_bytes: u64,
    ) -> file_intake::MediaInfo {
        file_intake::MediaInfo {
            container,
            video: Some(file_intake::VideoTrack {
                codec,
                width,
                height,
                fps: Some((25, 1)),
                interlaced,
            }),
            audio: Some(file_intake::AudioTrack {
                codec: file_intake::AudioCodec::Mp2,
                sample_rate: Some(48_000),
                channels: Some(2),
            }),
            duration_ms,
            size_bytes,
        }
    }

    fn tape() -> Observation {
        Observation::measured(
            "Christmas Morning",
            Origin::File,
            media(
                file_intake::Container::Avi,
                file_intake::VideoCodec::Dv,
                720,
                480,
                Some(true),
                Some(3_600_000),
                6_000_000_000,
            ),
        )
    }

    fn master() -> Observation {
        Observation::measured(
            "Field Notes",
            Origin::File,
            media(
                file_intake::Container::Matroska,
                file_intake::VideoCodec::H264,
                1920,
                1080,
                Some(false),
                Some(5_000_000),
                5_000_000_000,
            ),
        )
    }

    /// A peer that answers with a fixed body and records what it was asked.
    struct Peer {
        body: String,
        seen: Arc<Mutex<Vec<String>>>,
    }

    impl Peer {
        fn new(body: &str) -> (Self, Arc<Mutex<Vec<String>>>) {
            let seen = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    body: body.to_owned(),
                    seen: seen.clone(),
                },
                seen,
            )
        }
    }

    impl Transport for Peer {
        fn send(&self, _provider: &Provider, request: &Request) -> R<Vec<u8>> {
            self.seen
                .lock()
                .unwrap()
                .push(String::from_utf8_lossy(&request.body).into_owned());
            Ok(self.body.clone().into_bytes())
        }
    }

    fn registry() -> Registry {
        Registry {
            enabled: true,
            providers: vec![Provider {
                id: "peer".to_owned(),
                kind: ProviderKind::Chat,
                endpoint: Endpoint::Http {
                    url: "http://127.0.0.1:9/peer".to_owned(),
                    path: "/v1/chat/completions".to_owned(),
                },
                auth: Auth::None,
                model: None,
                capabilities: vec![Capability::Text],
                priority: 0,
                enabled: true,
                protocols: Vec::new(),
                oauth: Default::default(),
            }],
        }
    }

    fn chat(text: &str) -> String {
        json!({"choices": [{"message": {"content": text}}]}).to_string()
    }

    #[test]
    fn a_tape_recording_gets_the_archive_recipe() {
        let plan = AutopilotAdvisor::propose_deterministic(&tape());
        assert_eq!(plan.source_class, SourceClass::Tape);
        assert_eq!(plan.tier, Tier::Archival);
        assert_eq!(plan.target, Target::Frame2160);
        assert_eq!(plan.chaptering, Chaptering::Scene);
        assert_eq!(plan.encoder, EncoderProfile::Software);
        assert_eq!(plan.destination(), "Tape Recordings/Christmas Morning");
    }

    #[test]
    fn a_clean_digital_file_stays_faithful() {
        let plan = AutopilotAdvisor::propose_deterministic(&master());
        assert_eq!(plan.source_class, SourceClass::Modern);
        assert_eq!(plan.tier, Tier::Faithful);
        assert_eq!(plan.target, Target::Frame1080);
        assert_eq!(plan.chaptering, Chaptering::Scene);
        assert_eq!(plan.destination(), "Movies/Field Notes");
    }

    #[test]
    fn a_short_recording_is_marked_at_an_interval() {
        let obs = Observation::measured(
            "Holiday Afternoon",
            Origin::File,
            media(
                file_intake::Container::Matroska,
                file_intake::VideoCodec::H264,
                640,
                480,
                Some(false),
                Some(18 * 60 * 1000),
                200_000_000,
            ),
        );
        let plan = AutopilotAdvisor::propose_deterministic(&obs);
        assert_eq!(plan.chaptering, Chaptering::Fixed);
        assert_eq!(plan.chapter_interval_minutes, 6);
        let line = receipt(&obs, &plan);
        assert!(line.line().contains("fixed every 6 min"), "{}", line.line());
    }

    #[test]
    fn a_source_that_says_nothing_gets_no_marks() {
        let obs = Observation::measured(
            "Still Frame",
            Origin::File,
            media(
                file_intake::Container::Matroska,
                file_intake::VideoCodec::H264,
                640,
                480,
                Some(false),
                None,
                200_000_000,
            ),
        );
        let plan = AutopilotAdvisor::propose_deterministic(&obs);
        assert_eq!(plan.chaptering, Chaptering::None);
    }

    #[test]
    fn the_decision_tree_gives_the_same_answer_twice() {
        let first = AutopilotAdvisor::propose_deterministic(&tape());
        let second = AutopilotAdvisor::propose_deterministic(&tape());
        assert_eq!(first, second);
    }

    #[test]
    fn the_plan_carries_the_size_and_the_encoder_into_a_job() {
        let mut cfg = queue::Config::load();
        cfg.height = 0;
        cfg.hw = false;
        let plan = AutopilotAdvisor::propose_deterministic(&tape());
        plan.configure(&mut cfg);
        assert_eq!(cfg.height, 2160);
        assert!(!cfg.hw);
    }

    #[test]
    fn the_receipt_is_one_line_of_plain_words() {
        let obs = tape();
        let plan = AutopilotAdvisor::propose_deterministic(&obs);
        let line = receipt(&obs, &plan);
        let text = line.line();
        assert!(!text.contains('\n'), "{text}");
        assert!(!text.contains('\r'), "{text}");
        assert!(text.contains("tape"), "{text}");
        assert!(text.contains("-> archival 2160p"), "{text}");
        assert!(
            text.contains("save to Tape Recordings/Christmas Morning"),
            "{text}"
        );
    }

    #[test]
    fn a_receipt_never_holds_two_lines() {
        let line = Receipt::new("first line\nsecond line\r\nthird");
        assert!(!line.line().contains('\n'));
        assert_eq!(line.line(), "first line second line third");
    }

    /// A file that carries the boxes the container survey looks for.
    fn container_bytes() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[0, 0, 0, 24]);
        bytes.extend_from_slice(b"ftyp");
        bytes.extend_from_slice(b"isom");
        bytes.extend_from_slice(&[0, 0, 2, 0]);
        bytes.extend_from_slice(b"isom");
        bytes.extend_from_slice(b"iso2");
        bytes.extend_from_slice(&[0, 0, 0, 8]);
        bytes.extend_from_slice(b"moov");
        bytes
    }

    #[test]
    fn the_probe_reads_the_container_of_a_dropped_file() {
        let dir = scratch("probe");
        let path = dir.join("Holiday Movie.mp4");
        fs::write(&path, container_bytes()).unwrap();
        let obs = Observation::probe_file(&path).unwrap();
        assert_eq!(
            obs.media.map(|m| m.container),
            Some(file_intake::Container::IsoBaseMedia)
        );
        assert_eq!(obs.label, "Holiday Movie");
        assert_eq!(obs.origin, Origin::File);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_decision_files_the_work_and_writes_a_receipt() {
        let dir = scratch("file");
        let journal = dir.join("receipts.log");
        let mut engine = Engine::new(dir.join("library")).with_journal(journal.clone());
        let decision = engine.decide(&tape());
        assert!(decision.destination.is_dir());
        assert!(decision.created.is_some());
        assert_eq!(decision.source, DecisionSource::Deterministic);
        assert!(!decision.receipt.line().contains('\n'));
        let written = fs::read_to_string(&journal).unwrap();
        assert_eq!(written.lines().count(), 1);
        let entry: Value = serde_json::from_str(written.lines().next().unwrap()).unwrap();
        assert_eq!(entry["receipt"].as_str().unwrap(), decision.receipt.line());
        assert_eq!(entry["subject"].as_str().unwrap(), "Christmas Morning");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_decision_from_an_earlier_run_can_be_taken_back() {
        let dir = scratch("across");
        let journal = dir.join("receipts.log");
        let root = dir.join("library");
        let folder = root.join("Tape Recordings/Christmas Morning");
        {
            let mut engine = Engine::new(root.clone()).with_journal(journal.clone());
            engine.decide(&tape());
        }
        assert!(folder.is_dir());
        let mut engine = Engine::new(root).with_journal(journal.clone());
        assert!(engine.plan_for("Christmas Morning").is_some());
        let undo = engine.undo().expect("the decision can be taken back");
        assert_eq!(undo.subject, "Christmas Morning");
        assert!(undo.removed.is_some());
        assert!(!folder.exists());
        assert_eq!(fs::read_to_string(&journal).unwrap().lines().count(), 0);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_undo_puts_the_plan_the_folder_and_the_receipt_back() {
        let dir = scratch("undo");
        let journal = dir.join("receipts.log");
        let mut engine = Engine::new(dir.join("library")).with_journal(journal.clone());
        let decision = engine.decide(&tape());
        assert!(decision.destination.is_dir());
        let undo = engine.undo().expect("the decision can be taken back");
        assert_eq!(undo.subject, "Christmas Morning");
        assert!(undo.restored.is_none());
        assert!(!undo.receipt.line().contains('\n'));
        assert!(!decision.destination.exists());
        assert!(engine.plan_for("Christmas Morning").is_none());
        assert!(engine.decisions().is_empty());
        assert_eq!(fs::read_to_string(&journal).unwrap().lines().count(), 0);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_undo_puts_the_previous_plan_back() {
        let dir = scratch("undo-plan");
        let mut engine = Engine::new(dir.join("library"));
        engine.decide(&tape());
        let second = engine.decide(&tape());
        assert!(second.previous.is_some());
        engine.undo().expect("the decision can be taken back");
        assert!(engine.plan_for("Christmas Morning").is_some());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_peer_refines_the_plan() {
        let (peer, _seen) = Peer::new(&chat(
            "{\"source_class\":\"tape\",\"tier\":\"faithful\",\"target\":\"1080p\"}",
        ));
        let registry = registry();
        let ai = AiRouter::new(&registry, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline, &ai);
        assert_eq!(verified.source, DecisionSource::Refined);
        assert!(verified.fallback.is_none());
        assert_eq!(verified.proposal.tier, Tier::Faithful);
        assert_eq!(verified.proposal.target, Target::Frame1080);
        assert_ne!(verified.proposal, AutopilotAdvisor::propose_deterministic(&obs));
    }

    #[test]
    fn a_closed_door_keeps_the_baseline() {
        let registry = Registry::empty();
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline.clone(), &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(verified.proposal, baseline);
        assert!(verified.fallback.is_some());
    }

    #[test]
    fn a_wrong_answer_keeps_the_baseline() {
        let (peer, _seen) = Peer::new(&chat("{\"tier\":\"gold\"}"));
        let registry = registry();
        let ai = AiRouter::new(&registry, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline.clone(), &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(verified.proposal, baseline);
        let reason = verified.fallback.expect("the reason is kept");
        assert!(reason.contains("tier"), "{reason}");
    }

    #[test]
    fn an_answer_that_is_not_json_keeps_the_baseline() {
        let (peer, _seen) = Peer::new(&chat("I would keep the tape as it is."));
        let registry = registry();
        let ai = AiRouter::new(&registry, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline.clone(), &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(verified.proposal, baseline);
        assert!(verified.fallback.is_some());
    }

    #[test]
    fn a_peer_never_sees_a_local_path() {
        let dir = scratch("path");
        let path = dir.join("Holiday Movie.mp4");
        fs::write(&path, container_bytes()).unwrap();
        let (peer, seen) = Peer::new(&chat("{}"));
        let registry = registry();
        let ai = AiRouter::new(&registry, &peer);
        let obs = Observation::probe_file(&path).unwrap();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        AutopilotAdvisor::refine_with_ai(&obs, baseline, &ai);
        let asked = seen.lock().unwrap().clone();
        assert_eq!(asked.len(), 1);
        assert!(!asked[0].contains(&dir.display().to_string()), "{}", asked[0]);
        assert!(!asked[0].contains("Holiday Movie.mp4"), "{}", asked[0]);
        assert!(asked[0].contains("Holiday Movie"), "{}", asked[0]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_number_outside_the_bounds_is_clamped() {
        let (peer, _seen) = Peer::new(&chat("{\"chapter_interval_minutes\":900}"));
        let registry = registry();
        let ai = AiRouter::new(&registry, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline, &ai);
        assert_eq!(verified.proposal.chapter_interval_minutes, 60);
    }

    #[test]
    fn a_peer_cannot_name_a_folder() {
        let (peer, _seen) = Peer::new(&chat("{\"label\":\"../../etc/passwd\"}"));
        let registry = registry();
        let ai = AiRouter::new(&registry, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline, &ai);
        assert!(!verified.proposal.label.contains('/'));
        assert!(!verified.proposal.label.contains(".."));
    }

    #[test]
    fn an_unmeasured_source_still_gets_a_plan() {
        let obs = Observation::unmeasured("Screen Capture", Origin::Capture);
        let plan = AutopilotAdvisor::propose_deterministic(&obs);
        assert_eq!(plan.source_class, SourceClass::Unknown);
        assert_eq!(plan.target, Target::Frame1080);
        assert_eq!(plan.chaptering, Chaptering::None);
        assert_eq!(plan.destination(), "Unsorted/Screen Capture");
    }

    #[test]
    fn the_command_line_plans_a_dropped_file_and_takes_it_back() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("autopilot-cli");
        let media = data.path.join("Holiday Movie.mp4");
        fs::write(&media, container_bytes()).unwrap();
        let args = |rest: &[&str]| -> Vec<String> {
            std::iter::once("disc-library".to_owned())
                .chain(rest.iter().map(|s| (*s).to_owned()))
                .collect()
        };
        let out = cli(&args(&["--autopilot", &media.to_string_lossy()]))
            .expect("the autopilot answers");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["source"].as_str().unwrap(), "deterministic");
        let receipt = value["receipt"].as_str().unwrap();
        assert!(receipt.contains("save to Unsorted/Holiday Movie"), "{receipt}");
        let destination = data.path.join("Library/Unsorted/Holiday Movie");
        assert!(destination.is_dir());
        let journal = data.path.join("autopilot-receipts.log");
        assert_eq!(fs::read_to_string(&journal).unwrap().lines().count(), 1);
        let out = cli(&args(&["--autopilot", "--undo"])).expect("the autopilot answers");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["undone"].as_str().unwrap(), "Holiday Movie");
        assert!(!destination.exists());
        assert_eq!(fs::read_to_string(&journal).unwrap().lines().count(), 0);
    }

    #[test]
    fn the_command_line_refuses_a_file_it_cannot_read() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("autopilot-cli-bad");
        let err = cli(&[
            "disc-library".to_owned(),
            "--autopilot".to_owned(),
            data.path.join("nothing-here.mp4").display().to_string(),
        ])
        .expect_err("unreadable file must fail");
        assert!(!err.is_empty());
        assert!(!data.path.join("Library").exists());
        assert!(!data.path.join("autopilot-receipts.log").exists());
    }

    #[test]
    fn the_command_line_refuses_dangling_and_unknown_flags_without_writing() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("autopilot-cli-dangling");
        for args in [
            vec!["disc-library".to_owned(), "--autopilot".to_owned()],
            vec![
                "disc-library".to_owned(),
                "--autopilot".to_owned(),
                "--bogus".to_owned(),
            ],
            vec![
                "disc-library".to_owned(),
                "--autopilot".to_owned(),
                "--disc".to_owned(),
            ],
            vec![
                "disc-library".to_owned(),
                "--autopilot".to_owned(),
                "--capture".to_owned(),
            ],
            vec![
                "disc-library".to_owned(),
                "--autopilot".to_owned(),
                "--undo".to_owned(),
            ],
        ] {
            let err = cli(&args).expect_err(&format!("{args:?} must fail"));
            assert!(!err.is_empty(), "{args:?}");
        }
        assert!(!data.path.join("Library").exists());
        assert!(!data.path.join("autopilot-receipts.log").exists());
        assert!(!data.path.join("autopilot").exists());
    }

    #[test]
    fn operation_rejects_wrong_types_and_unknown_fields() {
        for bad in [
            json!(123),
            json!([]),
            json!({"action": 123}),
            json!({"action": null}),
            json!({"action": true}),
            json!({"action": "status", "bogus": 1}),
            json!({"peer_access": "false"}),
            json!({"action": "plan", "source": "/tmp/a.m2v", "peer_access": "false"}),
            json!({"action": "plan", "source": 123}),
            json!({"action": "status", "source": "/tmp/a.m2v"}),
            json!({"action": "undo", "source": "/tmp/a.m2v"}),
        ] {
            assert!(
                operation(&bad).is_err(),
                "autopilot::operation must reject {bad}"
            );
            assert!(
                validate_operation_input(&bad).is_err(),
                "validate_operation_input must reject {bad}"
            );
        }
    }

    #[test]
    fn the_door_is_closed_when_no_peer_is_configured() {
        let registry = Registry::empty();
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);
        assert!(!ai.is_ready());
    }

    #[test]
    fn the_door_is_open_when_a_peer_is_configured() {
        let registry = registry();
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);
        assert!(ai.is_ready());
    }

    // The multi-peer router.

    /// A peer with the given name, shape and capabilities.
    fn peer_named(id: &str, kind: ProviderKind, capabilities: &[Capability]) -> Provider {
        Provider {
            id: id.to_owned(),
            kind,
            endpoint: Endpoint::Http {
                url: format!("http://127.0.0.1:9/{id}"),
                path: "/v1/chat/completions".to_owned(),
            },
            auth: Auth::None,
            model: None,
            capabilities: capabilities.to_vec(),
            priority: 0,
            enabled: true,
            protocols: Vec::new(),
            oauth: Default::default(),
        }
    }

    /// A registry over the given peers.
    fn registry_of(providers: Vec<Provider>) -> Registry {
        Registry {
            enabled: true,
            providers,
        }
    }

    /// A peer that is down.
    struct Down;

    impl Transport for Down {
        fn send(&self, _provider: &Provider, _request: &Request) -> R<Vec<u8>> {
            Err("the peer is down".to_owned())
        }
    }

    fn ids(peers: &[Provider]) -> Vec<&str> {
        peers.iter().map(|peer| peer.id.as_str()).collect()
    }

    #[test]
    fn the_request_only_reaches_peers_that_offer_what_it_carries() {
        let plain_chat = peer_named(
            "chat-plain",
            ProviderKind::Chat,
            &[Capability::Plan, Capability::Text],
        );
        let tools = peer_named(
            "tools",
            ProviderKind::Mcp,
            &[Capability::Plan, Capability::Text, Capability::ToolUse],
        );
        let registry = registry_of(vec![plain_chat, tools]);
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);

        let task = ai_providers::Task::new("name the chapter")
            .with_tool("name_chapter", json!({}));
        assert_eq!(ids(&ai.route(&task)), vec!["tools"]);

        let plain = ai_providers::Task::new("answer this");
        assert_eq!(ids(&ai.route(&plain)), vec!["chat-plain"]);
    }

    #[test]
    fn a_picture_request_prefers_a_peer_that_takes_pictures() {
        let plain = peer_named(
            "plain",
            ProviderKind::Chat,
            &[Capability::Plan, Capability::Text],
        );
        let viewer = peer_named(
            "viewer",
            ProviderKind::Chat,
            &[Capability::Plan, Capability::Text, Capability::Vision],
        );
        let registry = registry_of(vec![plain, viewer]);
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);

        let mut picture = ai_providers::Task::new("describe the frame");
        picture.image = Some("data:image/png;base64,AAAA".to_owned());
        assert_eq!(ids(&ai.route(&picture)), vec!["viewer"]);

        let plain_task = ai_providers::Task::new("answer this");
        assert_eq!(ids(&ai.route(&plain_task)), vec!["plain", "viewer"]);
    }

    #[test]
    fn the_faster_answer_ranks_first() {
        // The registry prefers the slow peer; the measurement puts the
        // quick one first.
        let slow = Provider {
            priority: 0,
            ..peer_named("slow", ProviderKind::Chat, &[Capability::Plan, Capability::Text])
        };
        let quick = Provider {
            priority: 1,
            ..peer_named("quick", ProviderKind::Chat, &[Capability::Plan, Capability::Text])
        };
        let slow_key = peer_key(&slow);
        let quick_key = peer_key(&quick);
        let registry = registry_of(vec![slow, quick]);
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);
        {
            let mut book = ledger();
            book.entries
                .entry(slow_key)
                .or_default()
                .note_answer(Duration::from_millis(80));
            book.entries
                .entry(quick_key)
                .or_default()
                .note_answer(Duration::from_millis(10));
        }
        let plain = ai_providers::Task::new("answer this");
        assert_eq!(ids(&ai.route(&plain)), vec!["quick", "slow"]);
    }

    #[test]
    fn a_peer_that_misses_twice_ranks_last_until_it_answers() {
        let sick = peer_named(
            "sick",
            ProviderKind::Chat,
            &[Capability::Plan, Capability::Text],
        );
        let well = peer_named(
            "well",
            ProviderKind::Chat,
            &[Capability::Plan, Capability::Text],
        );
        let sick_key = peer_key(&sick);
        let registry = registry_of(vec![sick, well]);
        let (peer, _seen) = Peer::new(&chat("{}"));
        let ai = AiRouter::new(&registry, &peer);
        {
            let mut book = ledger();
            book.entries
                .entry(sick_key.clone())
                .or_default()
                .note_miss(REST);
            book.entries
                .entry(sick_key.clone())
                .or_default()
                .note_miss(REST);
        }
        let plain = ai_providers::Task::new("answer this");
        assert_eq!(ids(&ai.route(&plain)), vec!["well", "sick"]);
        // The door stays open: a set-aside peer can still answer.
        assert!(ai.is_ready());

        {
            let mut book = ledger();
            book.entries
                .entry(sick_key.clone())
                .or_default()
                .note_answer(Duration::from_millis(5));
        }
        let resting = {
            let book = ledger();
            let entry = book.entries.get(&sick_key).expect("the standing is kept");
            entry.resting(Instant::now())
        };
        assert!(!resting);
        // The recovered peer is back in the running, behind the unmeasured
        // one until it is measured itself.
        assert_eq!(ids(&ai.route(&plain)), vec!["well", "sick"]);
    }

    #[test]
    fn the_standing_is_kept_under_a_key_that_names_the_peer() {
        let first = peer_named("same", ProviderKind::Chat, &[Capability::Text]);
        let again = peer_named("same", ProviderKind::Chat, &[Capability::Text]);
        let other = peer_named("other", ProviderKind::Chat, &[Capability::Text]);
        assert_eq!(peer_key(&first), peer_key(&again));
        assert_ne!(peer_key(&first), peer_key(&other));
    }

    #[test]
    fn a_closed_door_is_named_in_the_answer() {
        let (peer, _seen) = Peer::new(&chat("{}"));
        let empty = Registry::empty();
        let ai = AiRouter::new(&empty, &peer);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline.clone(), &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(verified.proposal, baseline);
        assert_eq!(verified.fallback.as_deref(), Some("AI is switched off"));

        let offered = peer_named("no-use", ProviderKind::Chat, &[Capability::Agent]);
        let registry = registry_of(vec![offered]);
        let ai = AiRouter::new(&registry, &peer);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline, &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert!(verified
            .fallback
            .expect("the reason is kept")
            .contains("text"));
    }

    #[test]
    fn a_missed_peer_is_remembered_and_a_later_request_still_reaches_it() {
        let remembered = peer_named(
            "remembered",
            ProviderKind::Chat,
            &[Capability::Plan, Capability::Text],
        );
        let remembered_key = peer_key(&remembered);
        let registry = registry_of(vec![remembered]);
        let down = Down;
        let ai = AiRouter::new(&registry, &down);
        let obs = tape();
        let baseline = AutopilotAdvisor::propose_deterministic(&obs);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline.clone(), &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        assert_eq!(verified.fallback.as_deref(), Some("the peer is down"));
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline.clone(), &ai);
        assert_eq!(verified.source, DecisionSource::Deterministic);
        {
            let book = ledger();
            let entry = book
                .entries
                .get(&remembered_key)
                .expect("the miss is kept");
            assert_eq!(entry.streak, 2);
            assert!(entry.resting(Instant::now()));
        }
        // A new router over the same registry: the standing survives, and a
        // peer that is the only candidate is never left out.
        let (peer, _seen) = Peer::new(&chat(
            "{\"source_class\":\"tape\",\"tier\":\"faithful\",\"target\":\"1080p\"}",
        ));
        let ai = AiRouter::new(&registry, &peer);
        let verified = AutopilotAdvisor::refine_with_ai(&obs, baseline, &ai);
        assert_eq!(verified.source, DecisionSource::Refined);
        assert!(verified.fallback.is_none());
    }
}
