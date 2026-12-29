//! Global hotkey bindings, macro sequences and automated scene switching.
//!
//! One persisted profile carries all three layers:
//!
//! * a hotkey registry matches key events against exact key strokes. The
//!   platform layer owns raw input capture and delivers each event with the
//!   modifier set held at that instant; the engine matches the full chord and
//!   fires only on presses.
//! * a macro library runs ordered step sequences. Every step waits its
//!   configured delay, then applies its operation: a scene switch, a source
//!   mute toggle, a replay buffer flush, a recording or a streaming toggle, or
//!   another macro by name.
//! * a scene switcher evaluates prioritized rules against a stream of
//!   observations: the foreground window title or process, the audio level,
//!   the idle time and the time of day. Every rule carries its own debounce
//!   hold period and release period, so a condition must be sustained before
//!   it switches the scene and a fired rule re-arms only after a full quiet
//!   period.
//!
//! Every timing, threshold, priority and delay comes from the profile; the
//! engine carries no hardcoded defaults and no caps.
//!
//! The profile persists as JSON: a readable format marker, atomic replacement
//! through a sibling part file and a rename, no identity fields - nothing ties
//! a saved profile to a user, host or machine (R16) - and unknown extra fields
//! are ignored so a newer file still loads (R21).

use serde_json::{json, Value};
use std::fmt;
use std::fs;
use std::path::Path;

/// The readable format marker every persisted profile file carries.
pub const FORMAT_MARKER: &str = "hotkey-macro-profile";

/// The number of minutes in one day. A scheduled window is expressed in
/// minutes since midnight.
const MINUTES_IN_A_DAY: u32 = 1440;

/// One modifier key of a chord. The declaration order is the canonical order
/// used when a stroke is normalized and written back to JSON.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Modifier {
    Control,
    Shift,
    Alt,
    Super,
}

impl Modifier {
    fn token(self) -> &'static str {
        match self {
            Modifier::Control => "control",
            Modifier::Shift => "shift",
            Modifier::Alt => "alt",
            Modifier::Super => "super",
        }
    }

    fn from_token(token: &str) -> Option<Modifier> {
        match token {
            "control" | "ctrl" => Some(Modifier::Control),
            "shift" => Some(Modifier::Shift),
            "alt" => Some(Modifier::Alt),
            "super" | "meta" => Some(Modifier::Super),
            _ => None,
        }
    }
}

/// A key stroke: a canonical, deduplicated modifier set plus one key token.
/// The key token is whatever the platform layer maps a native key to; the
/// engine treats it as an opaque, case-folded identifier.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KeyStroke {
    modifiers: Vec<Modifier>,
    key: String,
}

/// Settings shared by platform registration and live dispatch. Explicit
/// profile bindings take precedence over the matching setting only.
pub const STUDIO_BINDINGS: &[&str] = &[
    "start_record", "stop_record", "pause_record", "resume_record",
    "toggle_record_pause", "start_stream", "stop_stream", "save_replay",
    "studio_transition", "studio_status", "mute_master", "push_to_talk",
];

impl KeyStroke {
    /// Build a stroke from any modifier list and a key token. The modifiers
    /// are sorted into the canonical order and deduplicated; the key is
    /// trimmed and case-folded.
    pub fn new(modifiers: &[Modifier], key: &str) -> KeyStroke {
        let mut modifiers = modifiers.to_vec();
        modifiers.sort();
        modifiers.dedup();
        KeyStroke {
            modifiers,
            key: key.trim().to_lowercase(),
        }
    }

    /// Parse a stroke from its written form, for example
    /// `control+shift+f5` or `ctrl+f5`. Every token before the last one is a
    /// modifier; the last token is the key. `ctrl` and `control`, and `meta`
    /// and `super`, name the same modifier.
    pub fn parse(text: &str) -> Result<KeyStroke, String> {
        let parts: Vec<&str> = text.split('+').collect();
        let key = parts[parts.len() - 1].trim();
        if key.is_empty() {
            return Err(format!("the key stroke {text:?} carries no key"));
        }
        let mut modifiers: Vec<Modifier> = Vec::new();
        for token in &parts[..parts.len() - 1] {
            let token = token.trim();
            let modifier = Modifier::from_token(&token.to_ascii_lowercase()).ok_or_else(|| {
                format!(
                    "the key stroke {text:?} carries the unrecognized modifier {token:?}"
                )
            })?;
            if modifiers.contains(&modifier) {
                return Err(format!(
                    "the key stroke {text:?} repeats the modifier {}",
                    modifier.token()
                ));
            }
            modifiers.push(modifier);
        }
        Ok(KeyStroke::new(&modifiers, key))
    }

    /// The canonical, deduplicated modifier set of the stroke.
    pub fn modifiers(&self) -> &[Modifier] {
        &self.modifiers
    }

    /// The case-folded key token of the stroke.
    pub fn key(&self) -> &str {
        &self.key
    }
}

impl fmt::Display for KeyStroke {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, modifier) in self.modifiers.iter().enumerate() {
            if index > 0 {
                f.write_str("+")?;
            }
            f.write_str(modifier.token())?;
        }
        if !self.modifiers.is_empty() {
            f.write_str("+")?;
        }
        f.write_str(&self.key)
    }
}

/// One key event as the platform layer delivers it: the stroke as held, and
/// whether the key went down or up. Only presses match a binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyEvent {
    pub pressed: bool,
    pub stroke: KeyStroke,
}

/// One action the engine applies: the vocabulary shared by hotkey bindings
/// and macro steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Operation {
    /// Switch to the named scene.
    SwitchScene { scene: String },
    /// Toggle the mute state of the audio source.
    ToggleSourceMute,
    /// Discard the contents of the replay buffer.
    FlushReplayBuffer,
    /// Start or stop the recording.
    ToggleRecording,
    /// Start or stop the stream.
    ToggleStreaming,
    /// Drop a chapter marker on the running recording.
    AddChapterMarker { label: String },
    /// Split the running recording at the current position.
    SplitRecording,
    /// Pause the running recording, or resume the paused one.
    ToggleRecordingPause,
    /// Mute one named audio source. The source is a mixer track number or
    /// the name or identifier of a source in the live scene set.
    MuteSource { source: String },
    /// Unmute one named audio source.
    UnmuteSource { source: String },
    /// Push-to-talk: while the stroke is held the source is live (unmuted);
    /// releasing the stroke ends the talk and restores the prior mute state.
    /// No source names the program bus.
    PushToTalk { source: Option<String> },
    /// The release side of a push-to-talk binding: ends the talk and restores
    /// the mute state the source carried before the talk began.
    PushToTalkEnd { source: Option<String> },
    /// Run another macro by name.
    RunMacro { name: String },
}

/// A fully expanded macro step delivered to a live operation handler.
#[derive(Clone, Debug, PartialEq)]
pub enum ExpandedAction {
    SwitchScene { scene: String },
    ToggleSourceMute,
    FlushReplayBuffer,
    ToggleRecording,
    ToggleStreaming,
    AddChapterMarker { label: String },
    SplitRecording,
    ToggleRecordingPause,
    MuteSource { source: String },
    UnmuteSource { source: String },
    PushToTalk { source: Option<String> },
    PushToTalkEnd { source: Option<String> },
}

impl ExpandedAction {
    pub fn to_json(&self) -> Value {
        match self {
            Self::SwitchScene { scene } => Operation::SwitchScene { scene: scene.clone() }.to_json(),
            Self::ToggleSourceMute => Operation::ToggleSourceMute.to_json(),
            Self::FlushReplayBuffer => Operation::FlushReplayBuffer.to_json(),
            Self::ToggleRecording => Operation::ToggleRecording.to_json(),
            Self::ToggleStreaming => Operation::ToggleStreaming.to_json(),
            Self::AddChapterMarker { label } => {
                Operation::AddChapterMarker { label: label.clone() }.to_json()
            }
            Self::SplitRecording => Operation::SplitRecording.to_json(),
            Self::ToggleRecordingPause => Operation::ToggleRecordingPause.to_json(),
            Self::MuteSource { source } => {
                Operation::MuteSource { source: source.clone() }.to_json()
            }
            Self::UnmuteSource { source } => {
                Operation::UnmuteSource { source: source.clone() }.to_json()
            }
            Self::PushToTalk { source } => Operation::PushToTalk { source: source.clone() }.to_json(),
            Self::PushToTalkEnd { source } => {
                Operation::PushToTalkEnd { source: source.clone() }.to_json()
            }
        }
    }
}

impl TryFrom<Operation> for ExpandedAction {
    type Error = String;
    fn try_from(operation: Operation) -> Result<Self, Self::Error> {
        Ok(match operation {
            Operation::SwitchScene { scene } => Self::SwitchScene { scene },
            Operation::ToggleSourceMute => Self::ToggleSourceMute,
            Operation::FlushReplayBuffer => Self::FlushReplayBuffer,
            Operation::ToggleRecording => Self::ToggleRecording,
            Operation::ToggleStreaming => Self::ToggleStreaming,
            Operation::AddChapterMarker { label } => Self::AddChapterMarker { label },
            Operation::SplitRecording => Self::SplitRecording,
            Operation::ToggleRecordingPause => Self::ToggleRecordingPause,
            Operation::MuteSource { source } => Self::MuteSource { source },
            Operation::UnmuteSource { source } => Self::UnmuteSource { source },
            Operation::PushToTalk { source } => Self::PushToTalk { source },
            Operation::PushToTalkEnd { source } => Self::PushToTalkEnd { source },
            Operation::RunMacro { name } => return Err(format!("Macro {name:?} was not expanded")),
        })
    }
}

impl Operation {
    /// Every action the vocabulary offers, with the arguments each one carries.
    pub fn catalog() -> Vec<Operation> {
        vec![
            Operation::SwitchScene { scene: String::new() },
            Operation::ToggleSourceMute,
            Operation::FlushReplayBuffer,
            Operation::ToggleRecording,
            Operation::ToggleStreaming,
            Operation::AddChapterMarker { label: String::new() },
            Operation::SplitRecording,
            Operation::ToggleRecordingPause,
            Operation::MuteSource { source: String::new() },
            Operation::UnmuteSource { source: String::new() },
            Operation::PushToTalk { source: None },
            Operation::PushToTalkEnd { source: None },
            Operation::RunMacro { name: String::new() },
        ]
    }

    /// The name the operation carries in its persisted form.
    pub fn name(&self) -> &'static str {
        match self {
            Operation::SwitchScene { .. } => "switch_scene",
            Operation::ToggleSourceMute => "toggle_source_mute",
            Operation::FlushReplayBuffer => "flush_replay_buffer",
            Operation::ToggleRecording => "toggle_recording",
            Operation::ToggleStreaming => "toggle_streaming",
            Operation::AddChapterMarker { .. } => "add_chapter_marker",
            Operation::SplitRecording => "split_recording",
            Operation::ToggleRecordingPause => "toggle_recording_pause",
            Operation::MuteSource { .. } => "mute_source",
            Operation::UnmuteSource { .. } => "unmute_source",
            Operation::PushToTalk { .. } => "push_to_talk",
            Operation::PushToTalkEnd { .. } => "push_to_talk_end",
            Operation::RunMacro { .. } => "run_macro",
        }
    }

    /// The persisted form of the operation.
    pub fn to_json(&self) -> Value {
        match self {
            Operation::SwitchScene { scene } => {
                json!({ "kind": self.name(), "scene": scene })
            }
            Operation::ToggleSourceMute => json!({ "kind": self.name() }),
            Operation::FlushReplayBuffer => json!({ "kind": self.name() }),
            Operation::ToggleRecording => json!({ "kind": self.name() }),
            Operation::ToggleStreaming => json!({ "kind": self.name() }),
            Operation::AddChapterMarker { label } => {
                json!({ "kind": self.name(), "label": label })
            }
            Operation::SplitRecording => json!({ "kind": self.name() }),
            Operation::ToggleRecordingPause => json!({ "kind": self.name() }),
            Operation::MuteSource { source } => {
                json!({ "kind": self.name(), "source": source })
            }
            Operation::UnmuteSource { source } => {
                json!({ "kind": self.name(), "source": source })
            }
            Operation::PushToTalk { source } => match source {
                Some(source) => json!({ "kind": self.name(), "source": source }),
                None => json!({ "kind": self.name() }),
            },
            Operation::PushToTalkEnd { source } => match source {
                Some(source) => json!({ "kind": self.name(), "source": source }),
                None => json!({ "kind": self.name() }),
            },
            Operation::RunMacro { name } => {
                json!({ "kind": self.name(), "name": name })
            }
        }
    }

    /// Read one operation from its persisted form. Unknown extra fields are
    /// ignored; an unknown kind is refused.
    pub fn from_json(value: &Value) -> Result<Operation, String> {
        let kind = value
            .get("kind")
            .and_then(Value::as_str)
            .ok_or("a persisted operation carries no kind")?;
        match kind {
            "switch_scene" => Ok(Operation::SwitchScene {
                scene: string_field(value, "scene")?,
            }),
            "toggle_source_mute" => Ok(Operation::ToggleSourceMute),
            "flush_replay_buffer" => Ok(Operation::FlushReplayBuffer),
            "toggle_recording" => Ok(Operation::ToggleRecording),
            "toggle_streaming" => Ok(Operation::ToggleStreaming),
            "add_chapter_marker" => Ok(Operation::AddChapterMarker {
                label: match value.get("label").and_then(Value::as_str) {
                    Some(label) => label.to_owned(),
                    None => String::new(),
                },
            }),
            "split_recording" => Ok(Operation::SplitRecording),
            "toggle_recording_pause" => Ok(Operation::ToggleRecordingPause),
            "mute_source" => Ok(Operation::MuteSource {
                source: string_field(value, "source")?,
            }),
            "unmute_source" => Ok(Operation::UnmuteSource {
                source: string_field(value, "source")?,
            }),
            "push_to_talk" => Ok(Operation::PushToTalk {
                source: optional_string_field(value, "source")?,
            }),
            "push_to_talk_end" => Ok(Operation::PushToTalkEnd {
                source: optional_string_field(value, "source")?,
            }),
            "run_macro" => Ok(Operation::RunMacro {
                name: string_field(value, "name")?,
            }),
            other => Err(format!(
                "a persisted operation carries the unrecognized kind {other:?}"
            )),
        }
    }
}

/// One step of a macro: a delay in milliseconds waited before the step's
/// operation runs. A zero delay waits for nothing.
#[derive(Clone, Debug, PartialEq)]
pub struct MacroStep {
    pub delay_ms: u64,
    pub operation: Operation,
}

/// A named macro: an ordered sequence of steps.
#[derive(Clone, Debug, PartialEq)]
pub struct Macro {
    pub name: String,
    pub steps: Vec<MacroStep>,
}

/// One hotkey binding: a key stroke and the operation it applies.
#[derive(Clone, Debug, PartialEq)]
pub struct Binding {
    pub stroke: KeyStroke,
    pub operation: Operation,
}

/// The condition a scene rule watches. The trigger text of a window title or
/// process match is case-folded; a title match is a substring match, a
/// process match is exact. An audio level trigger latches: the level rising
/// to or above the entry threshold sets the condition true, the level falling
/// to or below the exit threshold sets it false, and a level between the two
/// thresholds holds the previous decision. A scheduled window covers the
/// minutes from its start up to, but not including, its end, wrapping past
/// midnight when the start is later than the end; a window whose start equals
/// its end covers the whole day.
#[derive(Clone, Debug, PartialEq)]
pub enum RuleTrigger {
    WindowTitle { contains: String },
    WindowProcess { process: String },
    AudioLevel { enter_at: f64, exit_at: f64 },
    IdleAtLeast { millis: u64 },
    ScheduledWindow { start: u32, end: u32 },
}

impl RuleTrigger {
    /// Whether the condition holds at one observation. `latched` is the
    /// previous decision of an audio level trigger; every other trigger
    /// ignores it.
    fn holds(&self, observation: &SceneObservation, latched: bool) -> bool {
        match self {
            RuleTrigger::WindowTitle { contains } => observation
                .window_title
                .to_lowercase()
                .contains(&contains.to_lowercase()),
            RuleTrigger::WindowProcess { process } => {
                observation.window_process.to_lowercase() == process.to_lowercase()
            }
            RuleTrigger::AudioLevel { enter_at, exit_at } => {
                if observation.audio_level >= *enter_at {
                    true
                } else if observation.audio_level <= *exit_at {
                    false
                } else {
                    latched
                }
            }
            RuleTrigger::IdleAtLeast { millis } => observation.idle_ms >= *millis,
            RuleTrigger::ScheduledWindow { start, end } => {
                let minute = observation.time_of_day_ms / 60_000;
                in_window(*start, *end, minute)
            }
        }
    }

    /// The persisted form of the trigger.
    pub fn to_json(&self) -> Value {
        match self {
            RuleTrigger::WindowTitle { contains } => {
                json!({ "kind": "window_title", "contains": contains })
            }
            RuleTrigger::WindowProcess { process } => {
                json!({ "kind": "window_process", "process": process })
            }
            RuleTrigger::AudioLevel { enter_at, exit_at } => {
                json!({ "kind": "audio_level", "enter_at": enter_at, "exit_at": exit_at })
            }
            RuleTrigger::IdleAtLeast { millis } => {
                json!({ "kind": "idle_at_least", "millis": millis })
            }
            RuleTrigger::ScheduledWindow { start, end } => {
                json!({ "kind": "scheduled_window", "start": start, "end": end })
            }
        }
    }

    /// Read one trigger from its persisted form. Unknown extra fields are
    /// ignored; an unknown kind is refused.
    pub fn from_json(value: &Value) -> Result<RuleTrigger, String> {
        let kind = value
            .get("kind")
            .and_then(Value::as_str)
            .ok_or("a persisted trigger carries no kind")?;
        match kind {
            "window_title" => Ok(RuleTrigger::WindowTitle {
                contains: string_field(value, "contains")?,
            }),
            "window_process" => Ok(RuleTrigger::WindowProcess {
                process: string_field(value, "process")?,
            }),
            "audio_level" => Ok(RuleTrigger::AudioLevel {
                enter_at: f64_field(value, "enter_at")?,
                exit_at: f64_field(value, "exit_at")?,
            }),
            "idle_at_least" => Ok(RuleTrigger::IdleAtLeast {
                millis: u64_field(value, "millis")?,
            }),
            "scheduled_window" => Ok(RuleTrigger::ScheduledWindow {
                start: u32_field(value, "start")?,
                end: u32_field(value, "end")?,
            }),
            other => Err(format!(
                "a persisted trigger carries the unrecognized kind {other:?}"
            )),
        }
    }
}

/// Whether one minute of the day falls inside a scheduled window. The window
/// is half-open from the start minute up to, but not including, the end
/// minute; it wraps past midnight when the start is later than the end, and a
/// window whose start equals its end covers the whole day.
fn in_window(start: u32, end: u32, minute: u64) -> bool {
    if start == end {
        return true;
    }
    let start = u64::from(start);
    let end = u64::from(end);
    if start < end {
        start <= minute && minute < end
    } else {
        minute >= start || minute < end
    }
}

/// One automated scene-switching rule: a trigger, the scene it switches to,
/// its priority among the rules, and its debounce timings. The hold period is
/// the time the condition must stay true before the rule fires; the release
/// period is the time the condition must stay false before a fired rule arms
/// again. Both periods accept any value, including zero.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneRule {
    pub id: String,
    pub priority: i64,
    pub scene: String,
    pub trigger: RuleTrigger,
    pub hold_ms: u64,
    pub release_ms: u64,
}

/// The state of the world at one evaluation instant, as the platform layer
/// measures it. `now_ms` is any monotonic clock the caller supplies; the
/// engine only compares its values against each other.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneObservation {
    pub now_ms: u64,
    pub window_title: String,
    pub window_process: String,
    pub audio_level: f64,
    pub idle_ms: u64,
    pub time_of_day_ms: u64,
}

/// The switch one evaluation emits: the rule that fired and the scene it
/// claims.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneSwitch {
    pub rule_id: String,
    pub scene: String,
}

/// The per-rule evaluation state. `armed` starts true and drops when the rule
/// fires; it returns only after the release period has fully elapsed. The
/// audio latch survives a firing: the latched condition is what the trigger
/// watches, independent of whether the rule may fire again.
#[derive(Clone, Default)]
struct RuleState {
    latched: bool,
    true_since: Option<u64>,
    false_since: Option<u64>,
    armed: bool,
}

impl RuleState {
    fn armed() -> RuleState {
        RuleState {
            armed: true,
            ..RuleState::default()
        }
    }
}

/// The automated scene switcher: a prioritized rule set plus the debounce
/// state of every rule. Rules are held in firing order - priority from high
/// to low, ties broken by the rule id - so the first rule whose condition is
/// true at an observation is the highest-priority claimant.
pub struct SceneSwitcher {
    rules: Vec<SceneRule>,
    states: Vec<RuleState>,
}

impl SceneSwitcher {
    /// Build a switcher from any rule list. The rules are validated and then
    /// sorted into firing order.
    pub fn new(rules: Vec<SceneRule>) -> Result<SceneSwitcher, String> {
        let mut ordered = rules;
        let mut ids: Vec<String> = Vec::new();
        for rule in &ordered {
            validate_rule(rule)?;
            if ids.contains(&rule.id) {
                return Err(format!(
                    "the scene rule {:?} is defined twice",
                    rule.id
                ));
            }
            ids.push(rule.id.clone());
        }
        ordered.sort_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| a.id.cmp(&b.id))
        });
        let states = vec![RuleState::armed(); ordered.len()];
        Ok(SceneSwitcher {
            rules: ordered,
            states,
        })
    }

    /// Feed one observation to the switcher. At most one switch comes out of
    /// one observation.
    ///
    /// The highest-priority rule whose condition is true holds the claim.
    /// Only that claimant advances its hold timer; every other rule - even
    /// one whose condition is true and its hold already met - restarts its
    /// hold timer, so a lower-priority rule takes over only after the
    /// claimant's condition has left and the lower rule has then stayed true
    /// for a full hold period. A rule fires when it is armed and its condition
    /// has stayed true for its hold period; it disarms, and the condition
    /// must then stay false for its release period before it arms again.
    pub fn evaluate(&mut self, observation: &SceneObservation) -> Option<SceneSwitch> {
        let mut held = Vec::with_capacity(self.rules.len());
        for (rule, state) in self.rules.iter().zip(self.states.iter_mut()) {
            let condition = rule.trigger.holds(observation, state.latched);
            state.latched = condition;
            held.push(condition);
        }
        let claimant = held.iter().position(|held| *held);
        let mut winner: Option<usize> = None;
        for (index, (rule, state)) in self
            .rules
            .iter()
            .zip(self.states.iter_mut())
            .enumerate()
        {
            if held[index] {
                state.false_since = None;
                if Some(index) == claimant {
                    let since = state.true_since.get_or_insert(observation.now_ms);
                    if state.armed
                        && observation.now_ms.saturating_sub(*since) >= rule.hold_ms
                    {
                        winner = Some(index);
                    }
                } else {
                    // Masked by a higher-priority claimant: the hold timer
                    // restarts once this rule becomes the claimant.
                    state.true_since = None;
                }
            } else {
                state.true_since = None;
                let since = state.false_since.get_or_insert(observation.now_ms);
                if !state.armed
                    && observation.now_ms.saturating_sub(*since) >= rule.release_ms
                {
                    state.armed = true;
                }
            }
        }
        match winner {
            Some(index) => {
                let state = &mut self.states[index];
                state.armed = false;
                state.true_since = None;
                let rule = &self.rules[index];
                Some(SceneSwitch {
                    rule_id: rule.id.clone(),
                    scene: rule.scene.clone(),
                })
            }
            None => None,
        }
    }
}

/// The whole user configuration: the hotkey bindings, the macros and the
/// scene rules. One profile persists and loads as one JSON document.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Profile {
    pub bindings: Vec<Binding>,
    pub macros: Vec<Macro>,
    pub rules: Vec<SceneRule>,
}

impl Profile {
    /// Check the profile for internal consistency: unique strokes, macro
    /// names and rule ids, every macro reference resolvable, no macro cycle,
    /// every audio threshold ordered, every scheduled minute inside the day.
    pub fn validate(&self) -> Result<(), String> {
        let mut strokes: Vec<KeyStroke> = Vec::new();
        for binding in &self.bindings {
            if binding.stroke.key().is_empty() {
                return Err("a bound key stroke carries no key".to_owned());
            }
            if strokes.contains(&binding.stroke) {
                return Err(format!(
                    "the key stroke {} is bound twice",
                    binding.stroke
                ));
            }
            strokes.push(binding.stroke.clone());
            validate_operation_fields(&binding.operation)?;
            if let Operation::RunMacro { name } = &binding.operation {
                if !self.macros.iter().any(|m| &m.name == name) {
                    return Err(format!(
                        "the key stroke {} runs the macro {name:?}, which is not defined",
                        binding.stroke
                    ));
                }
            }
        }
        let mut names: Vec<String> = Vec::new();
        for macro_def in &self.macros {
            if macro_def.name.is_empty() {
                return Err("a macro carries no name".to_owned());
            }
            if names.contains(&macro_def.name) {
                return Err(format!("the macro {:?} is defined twice", macro_def.name));
            }
            names.push(macro_def.name.clone());
            for step in &macro_def.steps {
                validate_operation_fields(&step.operation)?;
            }
        }
        let index: Vec<(&str, &Macro)> = self
            .macros
            .iter()
            .map(|m| (m.name.as_str(), m))
            .collect();
        for macro_def in &self.macros {
            check_macro_references(macro_def, &index, &mut Vec::new())?;
        }
        let mut ids: Vec<String> = Vec::new();
        for rule in &self.rules {
            validate_rule(rule)?;
            if ids.contains(&rule.id) {
                return Err(format!("the scene rule {:?} is defined twice", rule.id));
            }
            ids.push(rule.id.clone());
        }
        Ok(())
    }

    /// Serialize the profile into its JSON document with the readable format
    /// marker and no identity fields.
    pub fn to_json(&self) -> Value {
        let bindings: Vec<Value> = self
            .bindings
            .iter()
            .map(|binding| {
                json!({
                    "stroke": binding.stroke.to_string(),
                    "operation": binding.operation.to_json(),
                })
            })
            .collect();
        let macros: Vec<Value> = self
            .macros
            .iter()
            .map(|macro_def| {
                json!({
                    "name": macro_def.name,
                    "steps": macro_def
                        .steps
                        .iter()
                        .map(|step| {
                            json!({
                                "delay_ms": step.delay_ms,
                                "operation": step.operation.to_json(),
                            })
                        })
                        .collect::<Vec<_>>(),
                })
            })
            .collect();
        let rules: Vec<Value> = self
            .rules
            .iter()
            .map(|rule| {
                json!({
                    "id": rule.id,
                    "priority": rule.priority,
                    "scene": rule.scene,
                    "hold_ms": rule.hold_ms,
                    "release_ms": rule.release_ms,
                    "trigger": rule.trigger.to_json(),
                })
            })
            .collect();
        json!({
            "format": FORMAT_MARKER,
            "bindings": bindings,
            "macros": macros,
            "rules": rules,
        })
    }

    /// Parse a validated profile from a JSON value. Accepts both the current
    /// `"hotkey-macro-profile"` marker and the legacy `"disc-hotkey-macro-profile"`
    /// marker on load.
    pub fn from_json(document: &Value) -> Result<Profile, String> {
        let format = document
            .get("format")
            .and_then(Value::as_str)
            .ok_or("the profile file carries no format marker")?;
        if format != FORMAT_MARKER && format != "disc-hotkey-macro-profile" {
            return Err(format!(
                "the profile file carries the unrecognized format marker {format:?}"
            ));
        }
        let mut profile = Profile::default();
        for value in document
            .get("bindings")
            .and_then(Value::as_array)
            .ok_or("the profile file carries no bindings array")?
        {
            profile.bindings.push(Binding {
                stroke: KeyStroke::parse(
                    value
                        .get("stroke")
                        .and_then(Value::as_str)
                        .ok_or("a binding carries no stroke text")?,
                )?,
                operation: Operation::from_json(
                    value
                        .get("operation")
                        .ok_or("a binding carries no operation")?,
                )?,
            });
        }
        for value in document
            .get("macros")
            .and_then(Value::as_array)
            .ok_or("the profile file carries no macros array")?
        {
            let name = string_field(value, "name")?;
            let mut steps: Vec<MacroStep> = Vec::new();
            for step in value
                .get("steps")
                .and_then(Value::as_array)
                .ok_or("a macro carries no steps array")?
            {
                steps.push(MacroStep {
                    delay_ms: u64_field(step, "delay_ms")?,
                    operation: Operation::from_json(
                        step.get("operation")
                            .ok_or("a macro step carries no operation")?,
                    )?,
                });
            }
            profile.macros.push(Macro { name, steps });
        }
        for value in document
            .get("rules")
            .and_then(Value::as_array)
            .ok_or("the profile file carries no rules array")?
        {
            profile.rules.push(SceneRule {
                id: string_field(value, "id")?,
                priority: i64_field(value, "priority")?,
                scene: string_field(value, "scene")?,
                hold_ms: u64_field(value, "hold_ms")?,
                release_ms: u64_field(value, "release_ms")?,
                trigger: RuleTrigger::from_json(
                    value
                        .get("trigger")
                        .ok_or("a scene rule carries no trigger")?,
                )?,
            });
        }
        profile.validate()?;
        Ok(profile)
    }

    /// Write the profile to a file: the readable format marker, every
    /// configured value, and no identity fields. The write goes through a
    /// sibling part file and an atomic rename, so a failed write never
    /// truncates the stored profile.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let document = self.to_json();
        let text = serde_json::to_string_pretty(&document)
            .map_err(|e| format!("encode the profile: {e}"))?;
        let mut part = path.as_os_str().to_os_string();
        part.push(".part");
        let part = Path::new(&part);
        fs::write(part, format!("{text}\n"))
            .map_err(|e| format!("write {}: {e}", part.display()))?;
        fs::rename(part, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
        Ok(())
    }

    /// Read a persisted profile file. A file that carries no recognizable
    /// format marker is refused rather than guessed at; unknown extra fields
    /// are ignored, so a newer file still loads.
    pub fn load(path: &Path) -> Result<Profile, String> {
        let text =
            fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let document: Value = serde_json::from_str(&text)
            .map_err(|e| format!("parse the profile file: {e}"))?;
        Self::from_json(&document)
    }
}

/// Walk the macro references below one macro. A reference to an undefined
/// macro is refused; a reference that re-enters a macro already running on
/// the current chain is refused as a cycle. A macro reachable twice through
/// different chains is not a cycle.
fn check_macro_references<'a>(
    macro_def: &Macro,
    index: &[(&str, &'a Macro)],
    running: &mut Vec<&'a str>,
) -> Result<(), String> {
    for step in &macro_def.steps {
        if let Operation::RunMacro { name } = &step.operation {
            let next = index
                .iter()
                .find(|(name_of, _)| *name_of == name.as_str())
                .map(|(_, macro_def)| *macro_def)
                .ok_or_else(|| {
                    format!(
                        "the macro {:?} runs the macro {name:?}, which is not defined",
                        macro_def.name
                    )
                })?;
            if running.contains(&next.name.as_str()) {
                return Err(format!(
                    "the macro {name:?} is re-entered while it is already running"
                ));
            }
            running.push(next.name.as_str());
            check_macro_references(next, index, running)?;
            running.pop();
        }
    }
    Ok(())
}

/// Check one rule: a non-empty id and scene, ordered audio thresholds, and
/// scheduled minutes inside the day.
/// Check the fields one operation carries: a source-addressed operation
/// needs a source it can address, and a push-to-talk source, when present,
/// must name one.
fn validate_operation_fields(operation: &Operation) -> Result<(), String> {
    match operation {
        Operation::MuteSource { source } | Operation::UnmuteSource { source }
            if source.trim().is_empty() =>
        {
            Err("a source mute operation carries no source".to_owned())
        }
        Operation::PushToTalk { source: Some(source) }
        | Operation::PushToTalkEnd { source: Some(source) }
            if source.trim().is_empty() =>
        {
            Err("a push-to-talk operation carries an empty source".to_owned())
        }
        _ => Ok(()),
    }
}

fn validate_rule(rule: &SceneRule) -> Result<(), String> {
    if rule.id.is_empty() {
        return Err("a scene rule carries no id".to_owned());
    }
    if rule.scene.is_empty() {
        return Err(format!("the scene rule {:?} names no scene", rule.id));
    }
    match &rule.trigger {
        RuleTrigger::WindowTitle { contains } => {
            if contains.is_empty() {
                return Err(format!(
                    "the scene rule {:?} watches an empty window title",
                    rule.id
                ));
            }
        }
        RuleTrigger::WindowProcess { process } => {
            if process.is_empty() {
                return Err(format!(
                    "the scene rule {:?} watches an empty process name",
                    rule.id
                ));
            }
        }
        RuleTrigger::AudioLevel { enter_at, exit_at } => {
            if !(enter_at > exit_at) {
                return Err(format!(
                    "the scene rule {:?} sets the audio entry threshold at or below the exit threshold",
                    rule.id
                ));
            }
        }
        RuleTrigger::ScheduledWindow { start, end } => {
            if *start >= MINUTES_IN_A_DAY || *end >= MINUTES_IN_A_DAY {
                return Err(format!(
                    "the scene rule {:?} schedules a minute outside the day",
                    rule.id
                ));
            }
        }
        RuleTrigger::IdleAtLeast { .. } => {}
    }
    Ok(())
}

fn string_field(value: &Value, field: &str) -> Result<String, String> {
    value
        .get(field)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            format!("the persisted field {field:?} is missing or not a string")
        })
}

/// Read an optional string field: absent or null reads as none, a present
/// value reads as given. An empty present value is kept so operation
/// validation can refuse it with the field's own message.
fn optional_string_field(value: &Value, field: &str) -> Result<Option<String>, String> {
    match value.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(other) => Err(format!(
            "the persisted field {field:?} is not a string: {}",
            other
        )),
    }
}

fn u64_field(value: &Value, field: &str) -> Result<u64, String> {
    value.get(field).and_then(Value::as_u64).ok_or_else(|| {
        format!("the persisted field {field:?} is missing or not a whole number")
    })
}

fn i64_field(value: &Value, field: &str) -> Result<i64, String> {
    value.get(field).and_then(Value::as_i64).ok_or_else(|| {
        format!("the persisted field {field:?} is missing or not a whole number")
    })
}

fn u32_field(value: &Value, field: &str) -> Result<u32, String> {
    value.get(field).and_then(Value::as_u64).and_then(|n| u32::try_from(n).ok()).ok_or_else(|| {
        format!("the persisted field {field:?} is missing or not a whole number")
    })
}

fn f64_field(value: &Value, field: &str) -> Result<f64, String> {
    value
        .get(field)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("the persisted field {field:?} is missing or not a number"))
}

/// The binding one dispatch matched: the stroke that fired and the operation
/// it carries.
#[derive(Clone, Debug, PartialEq)]
pub struct HotkeyHit {
    pub stroke: KeyStroke,
    pub operation: Operation,
}

/// The engine: one validated profile plus the live scene-switcher state.
/// Hotkey dispatch runs the bound macro or applies the bound operation
/// through the caller's sinks; scene evaluation feeds one observation at a
/// time to the switcher.
pub struct Engine {
    profile: Profile,
    switcher: SceneSwitcher,
    /// Bound push-to-talk strokes currently held down, so a modifier-first
    /// release (where a modifier is let go before the primary key) still
    /// identifies and ends the active talk.
    active_push_to_talk: std::sync::Mutex<Vec<KeyStroke>>,
}

impl Engine {
    /// Build an engine from a profile. The profile is validated first; a
    /// profile that fails is refused rather than half-loaded.
    pub fn new(profile: Profile) -> Result<Engine, String> {
        profile.validate()?;
        let switcher = SceneSwitcher::new(profile.rules.clone())?;
        Ok(Engine {
            profile,
            switcher,
            active_push_to_talk: std::sync::Mutex::new(Vec::new()),
        })
    }

    /// Load an engine from a persisted profile file.
    pub fn load(path: &Path) -> Result<Engine, String> {
        Engine::new(Profile::load(path)?)
    }

    /// Write the engine's profile back to a file.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        self.profile.save(path)
    }

    /// The profile the engine runs.
    pub fn profile(&self) -> &Profile {
        &self.profile
    }

    /// Remove a stroke from the active push-to-talk set (used when a press
    /// action fails before taking effect).
    pub fn cancel_active_push_to_talk(&self, stroke: &KeyStroke) {
        let mut active = self
            .active_push_to_talk
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        active.retain(|entry| entry != stroke);
    }

    /// Re-insert a stroke into the active push-to-talk set (used when a
    /// release action fails and must remain eligible to retry).
    pub fn restore_active_push_to_talk(&self, stroke: KeyStroke) {
        let mut active = self
            .active_push_to_talk
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if !active.contains(&stroke) {
            active.push(stroke);
        }
    }

    /// Whether releasing `stroke` ends an active push-to-talk binding
    /// (matching either the exact bound stroke or a modifier-first release of
    /// its primary key).
    pub fn matches_active_push_to_talk_release(&self, stroke: &KeyStroke) -> bool {
        let active = self
            .active_push_to_talk
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        active
            .iter()
            .any(|entry| entry == stroke || entry.key() == stroke.key())
    }

    /// Deliver one key event. A press that matches a binding applies the
    /// bound operation - running a named macro through the macro library, or
    /// applying a direct operation - and reports the hit. A release ends an
    /// active push-to-talk binding (matching either the exact bound stroke or
    /// a modifier-first release of its primary key), and otherwise reports no
    /// hit.
    pub fn dispatch(
        &self,
        event: &KeyEvent,
        act: &mut dyn FnMut(Operation),
        wait: &mut dyn FnMut(u64),
    ) -> Result<Option<HotkeyHit>, String> {
        if !event.pressed {
            // Exact match: the release stroke equals an active bound
            // push-to-talk stroke. An unmatched release must not fire.
            let exact_active = {
                let mut active = self
                    .active_push_to_talk
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                if let Some(pos) = active.iter().position(|entry| entry == &event.stroke) {
                    active.remove(pos);
                    true
                } else {
                    false
                }
            };
            if exact_active {
                for binding in &self.profile.bindings {
                    if binding.stroke == event.stroke {
                        if let Operation::PushToTalk { source } = &binding.operation {
                            let operation = Operation::PushToTalkEnd {
                                source: source.clone(),
                            };
                            let hit = HotkeyHit {
                                stroke: binding.stroke.clone(),
                                operation: operation.clone(),
                            };
                            act(operation);
                            return Ok(Some(hit));
                        }
                    }
                }
            }
            // Modifier-first release: if a push-to-talk chord on the same
            // primary key is currently active, releasing that primary key
            // still ends the talk even though modifiers are already up.
            let ended_strokes: Vec<KeyStroke> = {
                let mut active = self
                    .active_push_to_talk
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                let mut matched = Vec::new();
                active.retain(|entry| {
                    if entry.key() == event.stroke.key() {
                        matched.push(entry.clone());
                        false
                    } else {
                        true
                    }
                });
                matched
            };
            let mut first_hit = None;
            for ended_stroke in ended_strokes {
                if let Some(binding) = self
                    .profile
                    .bindings
                    .iter()
                    .find(|binding| binding.stroke == ended_stroke)
                {
                    if let Operation::PushToTalk { source } = &binding.operation {
                        let operation = Operation::PushToTalkEnd {
                            source: source.clone(),
                        };
                        if first_hit.is_none() {
                            first_hit = Some(HotkeyHit {
                                stroke: binding.stroke.clone(),
                                operation: operation.clone(),
                            });
                        }
                        act(operation);
                    }
                }
            }
            return Ok(first_hit);
        }
        let binding = match self
            .profile
            .bindings
            .iter()
            .find(|binding| binding.stroke == event.stroke)
        {
            Some(binding) => binding,
            None => return Ok(None),
        };
        if matches!(binding.operation, Operation::PushToTalk { .. }) {
            let mut active = self
                .active_push_to_talk
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if !active.contains(&binding.stroke) {
                active.push(binding.stroke.clone());
            }
        }
        let hit = HotkeyHit {
            stroke: binding.stroke.clone(),
            operation: binding.operation.clone(),
        };
        match &hit.operation {
            Operation::RunMacro { name } => self.run_macro_inner(name, &mut Vec::new(), act, wait)?,
            operation => act(operation.clone()),
        }
        Ok(Some(hit))
    }

    /// Execute a named macro directly through the caller's action and wait
    /// sinks, expanding any nested macro steps in order.
    pub fn run_macro(
        &self,
        name: &str,
        act: &mut dyn FnMut(Operation),
        wait: &mut dyn FnMut(u64),
    ) -> Result<(), String> {
        self.run_macro_inner(name, &mut Vec::new(), act, wait)
    }

    /// Evaluate one observation against the scene rules.
    pub fn evaluate(&mut self, observation: &SceneObservation) -> Option<SceneSwitch> {
        self.switcher.evaluate(observation)
    }

    fn run_macro_inner(
        &self,
        name: &str,
        running: &mut Vec<String>,
        act: &mut dyn FnMut(Operation),
        wait: &mut dyn FnMut(u64),
    ) -> Result<(), String> {
        let macro_def = self
            .profile
            .macros
            .iter()
            .find(|macro_def| macro_def.name == name)
            .ok_or_else(|| format!("the macro {name:?} is not defined"))?;
        if running.iter().any(|entry| entry == name) {
            return Err(format!(
                "the macro {name:?} re-enters itself while it is already running"
            ));
        }
        running.push(name.to_owned());
        for step in &macro_def.steps {
            if step.delay_ms > 0 {
                wait(step.delay_ms);
            }
            match &step.operation {
                Operation::RunMacro { name } => {
                    self.run_macro_inner(name, running, act, wait)?
                }
                operation => act(operation.clone()),
            }
        }
        running.pop();
        Ok(())
    }
}
