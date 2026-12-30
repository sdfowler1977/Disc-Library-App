//! Recording pause and resume control shared by every capture mode.
//!
//! The controller owns the recording state machine and the clock the
//! recording is measured against. While paused, the clock stops; the capture
//! loop, preview, replay, streaming and virtual camera keep running, but the
//! recording sinks drop what is captured. On resume the recording timeline
//! continues from the last written frame and sample, so the file holds one
//! continuous timeline that excludes the paused span.

use std::fmt;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

/// Callback invoked after [`perform_action`] transitions the recording pause
/// state. Returning `false` unregisters the observer (for example when a weak
/// reference to a finished marker session has expired).
pub type PauseObserver = Arc<dyn Fn(PauseState) -> bool + Send + Sync>;

/// Maximum length in bytes accepted for a `recording_pause` connection file path.
pub const MAX_CONNECTION_PATH_BYTES: usize = 4096;

/// The state a live recording is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauseState {
    Recording,
    Paused,
}

impl PauseState {
    pub fn as_str(self) -> &'static str {
        match self {
            PauseState::Recording => "recording",
            PauseState::Paused => "paused",
        }
    }
}

/// What the recording reports about its pause state and timing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PauseStatus {
    pub state: PauseState,
    pub pause_count: u64,
    pub paused_duration: Duration,
    pub recorded_duration: Duration,
}

impl PauseStatus {
    pub fn paused_ms(&self) -> u64 {
        self.paused_duration.as_millis() as u64
    }

    pub fn recorded_ms(&self) -> u64 {
        self.recorded_duration.as_millis() as u64
    }
}

/// The operations a pause control request can ask for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauseAction {
    Pause,
    Resume,
    Toggle,
    Status,
}

impl PauseAction {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pause" => Ok(PauseAction::Pause),
            "resume" | "unpause" => Ok(PauseAction::Resume),
            "toggle" => Ok(PauseAction::Toggle),
            "status" => Ok(PauseAction::Status),
            other => Err(format!(
                "Unknown pause action {other:?}; expected pause, resume, toggle or status"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            PauseAction::Pause => "pause",
            PauseAction::Resume => "resume",
            PauseAction::Toggle => "toggle",
            PauseAction::Status => "status",
        }
    }
}

/// One recording's pause state, pause clock and accounting.
pub struct PauseController {
    state: PauseState,
    last_transition: Instant,
    stopped_at: Option<Instant>,
    recorded_before_pause: Duration,
    paused_total: Duration,
    pause_count: u64,
    resume_keyframe_pending: bool,
    observers: Vec<PauseObserver>,
}

impl fmt::Debug for PauseController {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PauseController")
            .field("state", &self.state)
            .field("last_transition", &self.last_transition)
            .field("recorded_before_pause", &self.recorded_before_pause)
            .field("paused_total", &self.paused_total)
            .field("pause_count", &self.pause_count)
            .field("resume_keyframe_pending", &self.resume_keyframe_pending)
            .field("observers", &self.observers.len())
            .finish()
    }
}

impl Default for PauseController {
    fn default() -> Self {
        Self::new()
    }
}

impl PauseController {
    pub fn new() -> Self {
        Self::started_at(Instant::now())
    }

    pub fn started_at(now: Instant) -> Self {
        Self {
            state: PauseState::Recording,
            last_transition: now,
            stopped_at: None,
            recorded_before_pause: Duration::ZERO,
            paused_total: Duration::ZERO,
            pause_count: 0,
            resume_keyframe_pending: false,
            observers: Vec::new(),
        }
    }

    /// Exclude source discovery and the armed wait from the media timeline.
    /// Preserve the pause state and any observers attached during setup.
    pub fn begin_recording(&mut self, now: Instant) {
        self.stopped_at = None;
        self.last_transition = now;
        self.recorded_before_pause = Duration::ZERO;
        self.paused_total = Duration::ZERO;
    }

    /// Register a callback notified after [`perform_action`] transitions the
    /// controller between [`PauseState::Recording`] and [`PauseState::Paused`].
    pub fn add_observer(&mut self, observer: PauseObserver) {
        self.observers.push(observer);
    }

    pub fn is_paused(&self) -> bool {
        self.state == PauseState::Paused
    }

    pub fn pause(&mut self) -> Result<PauseStatus, String> {
        if self.state == PauseState::Paused {
            return Err("The recording is already paused".into());
        }
        let now = Instant::now();
        self.recorded_before_pause += now.saturating_duration_since(self.last_transition);
        self.last_transition = now;
        self.state = PauseState::Paused;
        self.pause_count += 1;
        self.resume_keyframe_pending = false;
        Ok(self.status_at(now))
    }

    pub fn resume(&mut self) -> Result<PauseStatus, String> {
        if self.state != PauseState::Paused {
            return Err("The recording is not paused".into());
        }
        let now = Instant::now();
        self.paused_total += now.saturating_duration_since(self.last_transition);
        self.last_transition = now;
        self.state = PauseState::Recording;
        self.resume_keyframe_pending = true;
        Ok(self.status_at(now))
    }

    /// Finish the media clock before draining encoders and publishing output.
    pub fn finish_recording(&mut self, now: Instant) {
        self.stopped_at.get_or_insert(now);
    }

    pub fn status(&self) -> PauseStatus {
        self.status_at(self.stopped_at.unwrap_or_else(Instant::now))
    }

    fn status_at(&self, now: Instant) -> PauseStatus {
        let since_transition = now.saturating_duration_since(self.last_transition);
        let recorded_duration = match self.state {
            PauseState::Recording => self.recorded_before_pause + since_transition,
            PauseState::Paused => self.recorded_before_pause,
        };
        let paused_duration = match self.state {
            PauseState::Recording => self.paused_total,
            PauseState::Paused => self.paused_total + since_transition,
        };
        PauseStatus {
            state: self.state,
            pause_count: self.pause_count,
            paused_duration,
            recorded_duration,
        }
    }

    pub fn recorded_duration(&self) -> Duration {
        self.status().recorded_duration
    }

    pub fn take_resume_keyframe(&mut self) -> bool {
        std::mem::replace(&mut self.resume_keyframe_pending, false)
    }
}

/// A compact MM:SS clock for pause and recording durations.
pub fn format_clock(duration: Duration) -> String {
    let total = duration.as_secs();
    format!("{:02}:{:02}", total / 60, total % 60)
}

/// Structured studio event kind emitted for a pause control outcome.
///
/// `Toggle` maps to the resulting recording state (`capture_paused` or
/// `capture_resumed`) so event playbooks listening for pause/resume transitions
/// fire identically for hotkeys and explicit pause/resume commands.
pub fn event_kind(action: PauseAction, state: PauseState) -> &'static str {
    match (action, state) {
        (PauseAction::Pause, _) | (PauseAction::Toggle, PauseState::Paused) => "capture_paused",
        (PauseAction::Resume, _) | (PauseAction::Toggle, PauseState::Recording) => {
            "capture_resumed"
        }
        (PauseAction::Status, _) => "capture_pause_status",
    }
}

/// The JSON receipt shared by the CLI and RPC pause commands.
pub fn status_json(status: &PauseStatus, action: Option<PauseAction>) -> serde_json::Value {
    let mut value = serde_json::json!({
        "state": status.state.as_str(),
        "paused": status.state == PauseState::Paused,
        "pause_count": status.pause_count,
        "paused_duration_ms": status.paused_ms(),
        "recorded_duration_ms": status.recorded_ms(),
    });
    if let Some(action) = action {
        value["action"] = serde_json::Value::String(action.as_str().into());
    }
    value
}

/// Human-readable lines for a pause status receipt, shared by the
/// Operations tab formatter.
pub fn format_operation_lines(response: &serde_json::Value) -> Vec<String> {
    let action = response["action"].as_str().unwrap_or("status");
    let state = response["state"].as_str().unwrap_or("recording");
    let paused = response["paused"]
        .as_bool()
        .unwrap_or(state == "paused");
    let headline = match action {
        "pause" => "Recording paused.",
        "resume" => "Recording resumed.",
        "toggle" if paused => "Recording paused.",
        "toggle" => "Recording resumed.",
        _ => "Recording status.",
    };
    let pause_count = response["pause_count"].as_u64().unwrap_or(0);
    let paused_ms = response["paused_duration_ms"]
        .as_u64()
        .or_else(|| response["paused_ms"].as_u64())
        .unwrap_or(0);
    let recorded_ms = response["recorded_duration_ms"]
        .as_u64()
        .or_else(|| response["recorded_ms"].as_u64())
        .unwrap_or(0);
    let clock = |ms: u64| {
        let total = ms / 1000;
        format!("{:02}:{:02}:{:02}", total / 3600, (total % 3600) / 60, total % 60)
    };
    vec![
        headline.to_string(),
        format!("State: {}", if paused { "Paused" } else { "Recording" }),
        format!("Pause count: {pause_count}"),
        format!("Paused duration: {}", clock(paused_ms)),
        format!("Recorded duration: {}", clock(recorded_ms)),
    ]
}

/// Apply a control request to a recording's controller.
///
/// A disabled pause setting refuses to enter the paused state, but never
/// blocks a resume of a recording that is already paused.
pub fn perform_action(
    controller: &Arc<Mutex<PauseController>>,
    action: PauseAction,
    pause_enabled: bool,
) -> Result<PauseStatus, String> {
    let (status, transitioned) = {
        let mut guard = controller
            .lock()
            .map_err(|_| "The recording pause lock failed".to_string())?;
        match action {
            PauseAction::Status => (guard.status(), None),
            PauseAction::Resume => {
                let status = guard.resume()?;
                let observers = guard.observers.clone();
                (status, Some(observers))
            }
            PauseAction::Pause => {
                if !pause_enabled {
                    return Err(
                        "Recording pause is disabled by the recording.pause_enabled setting".into(),
                    );
                }
                let status = guard.pause()?;
                let observers = guard.observers.clone();
                (status, Some(observers))
            }
            PauseAction::Toggle => {
                let status = if guard.is_paused() {
                    guard.resume()?
                } else {
                    if !pause_enabled {
                        return Err(
                            "Recording pause is disabled by the recording.pause_enabled setting"
                                .into(),
                        );
                    }
                    guard.pause()?
                };
                let observers = guard.observers.clone();
                (status, Some(observers))
            }
        }
    };
    if let Some(observers) = transitioned {
        let mut expired = Vec::new();
        for observer in observers {
            if !observer(status.state) {
                expired.push(observer);
            }
        }
        if !expired.is_empty() {
            if let Ok(mut guard) = controller.lock() {
                guard
                    .observers
                    .retain(|obs| !expired.iter().any(|dead| Arc::ptr_eq(obs, dead)));
            }
        }
    }
    Ok(status)
}

static ACTIVE: OnceLock<Mutex<Option<Weak<Mutex<PauseController>>>>> = OnceLock::new();

fn active_slot() -> &'static Mutex<Option<Weak<Mutex<PauseController>>>> {
    ACTIVE.get_or_init(|| Mutex::new(None))
}

/// Publish a recording's controller as the active one for in-process commands.
pub fn register_active(controller: &Arc<Mutex<PauseController>>) {
    if let Ok(mut slot) = active_slot().lock() {
        *slot = Some(Arc::downgrade(controller));
    }
}

/// Remove a controller from the active slot when it is still the registered one.
pub fn clear_active(controller: &Arc<Mutex<PauseController>>) {
    if let Ok(mut slot) = active_slot().lock() {
        let matches = slot
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|active| Arc::ptr_eq(&active, controller));
        if matches {
            *slot = None;
        }
    }
}

/// The active recording's controller, or an honest error when nothing records.
pub fn active_controller() -> Result<Arc<Mutex<PauseController>>, String> {
    active_slot()
        .lock()
        .map_err(|_| "The recording pause registry lock failed".to_string())?
        .as_ref()
        .and_then(Weak::upgrade)
        .ok_or_else(|| "No recording is active".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_drain_does_not_extend_the_recorded_timeline() {
        let start = Instant::now();
        let mut clock = PauseController::started_at(start);
        clock.finish_recording(start + Duration::from_secs(1));
        clock.finish_recording(start + Duration::from_secs(20));
        assert_eq!(clock.recorded_duration(), Duration::from_secs(1));
        clock.begin_recording(start + Duration::from_secs(30));
        assert_eq!(clock.recorded_duration(), Duration::ZERO);
    }

    #[test]
    fn pause_and_resume_account_for_the_paused_span() {
        let mut controller = PauseController::started_at(Instant::now());
        assert!(!controller.is_paused());
        let paused = controller.pause().unwrap();
        assert_eq!(paused.state, PauseState::Paused);
        assert_eq!(paused.pause_count, 1);
        std::thread::sleep(Duration::from_millis(20));
        let resumed = controller.resume().unwrap();
        assert_eq!(resumed.state, PauseState::Recording);
        assert!(resumed.paused_duration >= Duration::from_millis(18));
        assert!(controller.take_resume_keyframe());
        assert!(!controller.take_resume_keyframe());
    }

    #[test]
    fn invalid_transitions_are_refused() {
        let mut controller = PauseController::new();
        assert_eq!(
            controller.resume().unwrap_err(),
            "The recording is not paused"
        );
        controller.pause().unwrap();
        assert_eq!(
            controller.pause().unwrap_err(),
            "The recording is already paused"
        );
    }

    #[test]
    fn a_disabled_setting_refuses_pause_but_allows_resume() {
        let controller = Arc::new(Mutex::new(PauseController::new()));
        let error = perform_action(&controller, PauseAction::Pause, false).unwrap_err();
        assert!(error.contains("recording.pause_enabled"));
        perform_action(&controller, PauseAction::Pause, true).unwrap();
        let resumed = perform_action(&controller, PauseAction::Resume, false).unwrap();
        assert_eq!(resumed.state, PauseState::Recording);
    }

    #[test]
    fn the_registry_round_trips_the_active_controller() {
        let controller = Arc::new(Mutex::new(PauseController::new()));
        register_active(&controller);
        let active = active_controller().unwrap();
        assert!(Arc::ptr_eq(&active, &controller));
        clear_active(&controller);
    }

    #[test]
    fn event_kind_maps_toggle_to_resulting_state() {
        assert_eq!(
            event_kind(PauseAction::Pause, PauseState::Paused),
            "capture_paused"
        );
        assert_eq!(
            event_kind(PauseAction::Resume, PauseState::Recording),
            "capture_resumed"
        );
        assert_eq!(
            event_kind(PauseAction::Toggle, PauseState::Paused),
            "capture_paused"
        );
        assert_eq!(
            event_kind(PauseAction::Toggle, PauseState::Recording),
            "capture_resumed"
        );
        assert_eq!(
            event_kind(PauseAction::Status, PauseState::Paused),
            "capture_pause_status"
        );
        assert_eq!(
            event_kind(PauseAction::Status, PauseState::Recording),
            "capture_pause_status"
        );
    }
}
