//! The hands-free automation policy shared by both capture modes.
//!
//! The controller is a pure state machine: feed it one frame's analysis plus
//! whether playing content was detected, and it reports the events the engine
//! must act on - start, stop, credits preservation, the protected-playback
//! block and episode changes. No I/O, no threads, no display, so every rule
//! is testable against synthetic frames.

use super::analysis::{FrameAnalysis, VisualKind};
use super::config::BasicSettings;

/// What the controller decides to do with the recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// The picture went quiet for the configured number of frames.
    Silent,
    /// The hard duration cap was reached.
    MaxDuration,
    /// The user or the engine asked to stop.
    Manual,
}

/// Events the engine acts on after each fed frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AutomationEvent {
    None,
    Start,
    Stop(StopReason),
    /// Black picture with live audio for long enough after real recording:
    /// a protected playback window, not the end of the movie.
    ProtectedPlaybackBlocked,
    CreditsStarted,
    CreditsEnded,
    /// The playing title changed while recording.
    EpisodeChanged(String),
}

/// Where the controller believes the capture stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CapturePhase {
    #[default]
    Idle,
    Recording,
    /// End credits detected; recording is preserved, not stopped.
    InCredits,
    /// A protected playback window blocked automatic capture.
    Blocked,
}

/// Frame-count thresholds, derived once from the persisted settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutomationPolicy {
    /// Consecutive frames with playing content before auto-start.
    pub start_streak: u32,
    /// Picture-silent frames before auto-stop.
    pub stop_silent_frames: u32,
    /// Black-with-audio frames that constitute a protected window.
    pub drm_black_frames: u32,
    /// Seconds of recording that must exist before the DRM rule applies.
    pub drm_min_recorded_seconds: u32,
    /// Hard cap in frames; 0 means unlimited.
    pub max_recording_frames: u64,
    pub fps: u32,
}

impl AutomationPolicy {
    /// Derive the frame thresholds from the Basic mode settings. The parity
    /// engine used three-frame start streaks, 300-frame silence windows and a
    /// 12-frame / 12-second protected-playback rule; the streaks and the DRM
    /// rule keep those values, the silence window follows the user's seconds.
    pub fn from_basic(basic: &BasicSettings) -> Self {
        Self {
            start_streak: 3,
            stop_silent_frames: basic.silent_seconds.saturating_mul(basic.fps).max(1),
            drm_black_frames: 12,
            drm_min_recorded_seconds: 12,
            max_recording_frames: u64::from(basic.max_minutes) * u64::from(basic.fps) * 60,
            fps: basic.fps,
        }
    }
}

/// The mutable state of one capture session.
#[derive(Clone, Debug)]
pub struct AutomationState {
    pub phase: CapturePhase,
    pub recorded_frames: u64,
    pub consecutive_content_frames: u32,
    pub silent_frames: u32,
    pub black_with_audio_frames: u32,
    pub last_episode_title: Option<String>,
}

impl Default for AutomationState {
    fn default() -> Self {
        Self {
            phase: CapturePhase::Idle,
            recorded_frames: 0,
            consecutive_content_frames: 0,
            silent_frames: 0,
            black_with_audio_frames: 0,
            last_episode_title: None,
        }
    }
}

pub struct AutomationController {
    policy: AutomationPolicy,
    state: AutomationState,
}

impl AutomationController {
    pub fn new(policy: AutomationPolicy) -> Self {
        Self { policy, state: AutomationState::default() }
    }

    pub fn phase(&self) -> CapturePhase {
        self.state.phase
    }

    pub fn state(&self) -> &AutomationState {
        &self.state
    }

    /// Feed one analysed frame. `content_detected` is true when the frame pair
    /// produced a playing-picture rectangle; `episode_title` is the currently
    /// detected title, if any. Returns the event the engine must act on.
    pub fn feed(
        &mut self,
        analysis: &FrameAnalysis,
        content_detected: bool,
        episode_title: Option<&str>,
    ) -> AutomationEvent {
        // Episode tracking runs in every phase: the first sight of a title
        // anchors it, and a change while recording is an episode boundary.
        let title_changed = match (episode_title, self.state.last_episode_title.as_deref()) {
            (Some(new), Some(old)) => new != old,
            (Some(_), None) => false,
            _ => false,
        };
        if let Some(title) = episode_title {
            self.state.last_episode_title = Some(title.to_owned());
        }
        if title_changed && self.state.phase == CapturePhase::Recording {
            let title = episode_title.unwrap_or_default().to_owned();
            return AutomationEvent::EpisodeChanged(title);
        }

        match self.state.phase {
            CapturePhase::Idle => self.feed_idle(analysis, content_detected),
            CapturePhase::Recording => self.feed_recording(analysis, content_detected),
            CapturePhase::InCredits => self.feed_credits(analysis, content_detected),
            CapturePhase::Blocked => AutomationEvent::None,
        }
    }

    fn feed_idle(&mut self, analysis: &FrameAnalysis, content_detected: bool) -> AutomationEvent {
        let has_content = content_detected
            && matches!(
                analysis.visual,
                VisualKind::ActiveVideo | VisualKind::ScrollingCredits
            );
        if has_content {
            self.state.consecutive_content_frames += 1;
        } else {
            self.state.consecutive_content_frames = 0;
        }
        if self.state.consecutive_content_frames >= self.policy.start_streak {
            self.state.consecutive_content_frames = 0;
            self.state.silent_frames = 0;
            self.state.black_with_audio_frames = 0;
            self.state.recorded_frames = 0;
            self.state.phase = CapturePhase::Recording;
            AutomationEvent::Start
        } else {
            AutomationEvent::None
        }
    }

    fn feed_recording(
        &mut self,
        analysis: &FrameAnalysis,
        content_detected: bool,
    ) -> AutomationEvent {
        self.state.recorded_frames += 1;

        // Protected playback: black picture, live audio, well into a recording.
        let black_with_audio = analysis.visual == VisualKind::Black && analysis.audio_active;
        if black_with_audio {
            self.state.black_with_audio_frames += 1;
        } else {
            self.state.black_with_audio_frames = 0;
        }
        let recorded_seconds = self.state.recorded_frames / self.policy.fps.max(1) as u64;
        if self.state.black_with_audio_frames >= self.policy.drm_black_frames
            && recorded_seconds >= u64::from(self.policy.drm_min_recorded_seconds)
        {
            self.state.phase = CapturePhase::Blocked;
            return AutomationEvent::ProtectedPlaybackBlocked;
        }

        // End credits are preserved, not stopped on.
        if analysis.visual == VisualKind::ScrollingCredits {
            if self.state.phase != CapturePhase::InCredits {
                self.state.phase = CapturePhase::InCredits;
                return AutomationEvent::CreditsStarted;
            }
            return AutomationEvent::None;
        }

        // Silence gate: black or static frames without programme sound.
        let quiet = !analysis.audio_active
            && matches!(analysis.visual, VisualKind::Black | VisualKind::Static);
        if quiet {
            self.state.silent_frames += 1;
        } else {
            self.state.silent_frames = 0;
        }

        let duration_cap_hit = self.policy.max_recording_frames > 0
            && self.state.recorded_frames >= self.policy.max_recording_frames;
        if duration_cap_hit {
            self.stop();
            return AutomationEvent::Stop(StopReason::MaxDuration);
        }
        if self.state.silent_frames >= self.policy.stop_silent_frames {
            self.stop();
            return AutomationEvent::Stop(StopReason::Silent);
        }
        let _ = content_detected;
        AutomationEvent::None
    }

    fn feed_credits(&mut self, analysis: &FrameAnalysis, _content_detected: bool) -> AutomationEvent {
        self.state.recorded_frames += 1;
        // Credits end the moment real picture returns; silence still stops.
        if analysis.visual != VisualKind::ScrollingCredits {
            self.state.phase = CapturePhase::Recording;
            self.state.silent_frames = 0;
            let quiet = !analysis.audio_active
                && matches!(analysis.visual, VisualKind::Black | VisualKind::Static);
            if quiet {
                self.state.silent_frames = 1;
            }
            if self.state.silent_frames >= self.policy.stop_silent_frames {
                self.stop();
                return AutomationEvent::Stop(StopReason::Silent);
            }
            return AutomationEvent::CreditsEnded;
        }
        AutomationEvent::None
    }

    /// Stop explicitly; the engine calls this on a manual stop request.
    pub fn stop(&mut self) {
        self.state.phase = CapturePhase::Idle;
        self.state.consecutive_content_frames = 0;
        self.state.silent_frames = 0;
        self.state.black_with_audio_frames = 0;
        self.state.recorded_frames = 0;
    }

    /// Start recording immediately, bypassing the content streak; the engine
    /// calls this when the user explicitly asks to record, including when
    /// auto-start is switched off.
    pub fn force_start(&mut self) {
        self.state.phase = CapturePhase::Recording;
        self.state.consecutive_content_frames = 0;
        self.state.silent_frames = 0;
        self.state.black_with_audio_frames = 0;
        self.state.recorded_frames = 0;
    }
}

