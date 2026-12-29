//! The unified capture engine: one entry point for the two capture modes.
//!
//! The Basic mode records what plays on the screen without a pilot; the
//! Studio mode composites a scene and hands the picture to its outputs.
//! Both run behind the same handle, so the product starts and stops a
//! capture the same way whichever mode it picked.

use super::studio::recorder::LiveCaptureControl;
use crate::recording_pause::{self, PauseController, PauseStatus};
use crate::replay_buffer::ReplayBuffer;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::basic::{BasicHandle, BasicSummary};
use super::config::EngineSettings;
use super::frame::R;
use super::studio::recorder::{self, StudioHandle, StudioSummary};

/// The modes the engine runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EngineMode {
    /// Automated professional Standard mode driven by the automation policy.
    Standard,
    /// Manual Professional Studio mode: the scene compositor and its outputs.
    Studio,
}

impl EngineMode {
    /// The label the product shows for the mode.
    pub fn label(self) -> &'static str {
        match self {
            EngineMode::Standard => "Standard",
            EngineMode::Studio => "Studio",
        }
    }

    /// Every mode, in the order the product offers them.
    pub fn all() -> [EngineMode; 2] {
        [EngineMode::Standard, EngineMode::Studio]
    }
}

/// What a finished capture produced.
#[derive(Clone, Debug)]
pub struct CaptureSummary {
    /// The mode that produced the capture.
    pub mode: EngineMode,
    /// The recording file.
    pub output: PathBuf,
    /// The number of frames.
    pub frames: u64,
    /// How long the capture ran.
    pub duration_ms: u64,
    /// What produced the picture and the sound.
    pub backend: String,
    /// The chapter sidecar written beside the recording, when one was written.
    pub chapters_sidecar: Option<PathBuf>,
    /// Things that went wrong beside the recording itself, reported truthfully
    /// instead of being swallowed.
    pub warnings: Vec<String>,
}

/// A running capture, whichever mode it runs.
pub struct CaptureHandle {
    mode: EngineMode,
    inner: Inner,
    pause: Arc<Mutex<PauseController>>,
}

enum Inner {
    Basic(BasicHandle),
    Studio(StudioHandle),
}

impl CaptureHandle {
    /// A stream-only output never opens a recording file. Explicit combined
    /// capture retains its original file and streaming destinations.
    pub fn studio_output(
        settings: &EngineSettings,
        dir: &Path,
        name: &str,
        replay: Option<Arc<Mutex<ReplayBuffer>>>,
        control: Arc<Mutex<LiveCaptureControl>>,
        output: recorder::Output,
        cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    ) -> R<Self> {
        let pause = Arc::new(Mutex::new(PauseController::new()));
        let handle = recorder::start_outputs(
            settings,
            dir.to_owned(),
            name,
            replay,
            Some(control),
            Some(pause.clone()),
            output,
            cancel,
        )?;
        if output != recorder::Output::Stream {
            recording_pause::register_active(&pause);
        }
        Ok(Self {
            mode: EngineMode::Studio,
            inner: Inner::Studio(handle),
            pause,
        })
    }

    pub fn studio_monitor(&self) -> Option<recorder::Monitor> {
        match &self.inner {
            Inner::Studio(handle) => Some(handle.monitor()),
            Inner::Basic(_) => None,
        }
    }
    /// The mode this capture runs.
    pub fn mode(&self) -> EngineMode {
        self.mode
    }

    /// How long the capture has been running.
    pub fn elapsed(&self) -> Duration {
        match &self.inner {
            Inner::Basic(handle) => handle.elapsed(),
            Inner::Studio(handle) => handle.elapsed(),
        }
    }

    /// The number of frames so far.
    pub fn frames(&self) -> u64 {
        match &self.inner {
            Inner::Basic(handle) => handle.frames(),
            Inner::Studio(handle) => handle.frames(),
        }
    }

    pub fn finished(&self) -> bool {
        match &self.inner {
            Inner::Basic(handle) => handle.finished(),
            Inner::Studio(handle) => handle.finished(),
        }
    }

    /// The pause controller shared by this capture's recording sink.
    pub fn pause_controller(&self) -> Arc<Mutex<PauseController>> {
        self.pause.clone()
    }

    /// The current recording pause state and timing.
    pub fn pause_status(&self) -> R<PauseStatus> {
        self.pause
            .lock()
            .map_err(|_| "The recording pause lock failed".to_string())
            .map(|controller| controller.status())
    }

    /// Stop the capture and collect what it produced.
    pub fn stop(self) -> R<CaptureSummary> {
        let CaptureHandle { mode, inner, pause } = self;
        recording_pause::clear_active(&pause);
        match inner {
            Inner::Basic(handle) => {
                let summary: BasicSummary = handle.stop()?;
                Ok(CaptureSummary {
                    mode,
                    output: summary.output,
                    frames: summary.frames,
                    duration_ms: summary.duration_ms,
                    backend: summary.backend,
                    chapters_sidecar: None,
                    warnings: Vec::new(),
                })
            }
            Inner::Studio(handle) => {
                let summary: StudioSummary = handle.stop()?;
                Ok(CaptureSummary {
                    mode,
                    output: summary.output,
                    frames: summary.frames,
                    duration_ms: summary.duration_ms,
                    backend: summary.backend,
                    chapters_sidecar: summary.chapters_sidecar,
                    warnings: summary.warnings,
                })
            }
        }
    }
}

/// Start a capture in the chosen mode. The Basic mode names its own files
/// inside the folder; the Studio mode records the composited scene under
/// the given name.
pub fn start_capture(
    mode: EngineMode,
    settings: &EngineSettings,
    out_dir: &Path,
    name: &str,
) -> R<CaptureHandle> {
    start_capture_with_replay(mode, settings, out_dir, name, None, None)
}

pub fn start_capture_with_replay(
    mode: EngineMode,
    settings: &EngineSettings,
    out_dir: &Path,
    name: &str,
    replay: Option<Arc<Mutex<ReplayBuffer>>>,
    control: Option<Arc<Mutex<LiveCaptureControl>>>,
) -> R<CaptureHandle> {
    let pause = Arc::new(Mutex::new(PauseController::new()));
    let inner = match mode {
        EngineMode::Standard => Inner::Basic(super::basic::start_basic_capture_with_pause(
            settings,
            out_dir.to_path_buf(),
            Some(pause.clone()),
        )?),
        EngineMode::Studio => Inner::Studio(recorder::start_studio_capture_with_pause(
            settings,
            out_dir.to_path_buf(),
            name,
            replay,
            control,
            Some(pause.clone()),
        )?),
    };
    let handle = CaptureHandle { mode, inner, pause };
    recording_pause::register_active(&handle.pause);
    Ok(handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_modes_are_named_for_the_product() {
        assert_eq!(EngineMode::Standard.label(), "Standard");
        assert_eq!(EngineMode::Studio.label(), "Studio");
        assert_eq!(EngineMode::all().len(), 2);
        assert_ne!(EngineMode::Standard, EngineMode::Studio);
    }

    #[test]
    fn a_capture_reports_the_mode_it_ran() {
        let settings = EngineSettings::default();
        let dir = std::env::temp_dir().join(format!("capture-engine-mode-{}", std::process::id()));
        let outcome = start_capture(EngineMode::Standard, &settings, &dir, "mode");
        if super::super::basic::recording_supported() {
            let handle = outcome.expect("the capture starts when a display is present");
            assert_eq!(handle.mode(), EngineMode::Standard);
            let _ = handle.stop();
        } else {
            let error = outcome.err().expect("no display on this headless platform");
            assert!(
                error.contains("display") || error.contains("Windows") || error.contains("encoder"),
                "unexpected error: {error}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
