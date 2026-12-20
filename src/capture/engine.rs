//! The unified capture engine: one entry point for the two capture modes.
//!
//! The Basic mode records what plays on the screen without a pilot; the
//! Studio mode composites a scene and hands the picture to its outputs.
//! Both run behind the same handle, so the product starts and stops a
//! capture the same way whichever mode it picked.

use std::path::{Path, PathBuf};
use std::time::Duration;
use std::sync::{Arc, Mutex};
use crate::replay_buffer::ReplayBuffer;
use super::studio::recorder::LiveCaptureControl;

use super::studio::recorder::{self, StudioHandle, StudioSummary};
use super::basic::{BasicHandle, BasicSummary};
use super::config::EngineSettings;
use super::frame::R;

/// The modes the engine runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EngineMode {
    /// The Basic mode: hands-free recording driven by the automation policy.
    Basic,
    /// The Studio mode: the scene compositor and its outputs.
    Studio,
}

impl EngineMode {
    /// The label the product shows for the mode.
    pub fn label(self) -> &'static str {
        match self {
            EngineMode::Basic => "Automatic",
            EngineMode::Studio => "Studio",
        }
    }

    /// Every mode, in the order the product offers them.
    pub fn all() -> [EngineMode; 2] {
        [EngineMode::Basic, EngineMode::Studio]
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
}

/// A running capture, whichever mode it runs.
pub struct CaptureHandle {
    mode: EngineMode,
    inner: Inner,
}

enum Inner {
    Basic(BasicHandle),
    Studio(StudioHandle),
}

impl CaptureHandle {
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

    /// Stop the capture and collect what it produced.
    pub fn stop(self) -> R<CaptureSummary> {
        match self.inner {
            Inner::Basic(handle) => {
                let summary: BasicSummary = handle.stop()?;
                Ok(CaptureSummary {
                    mode: EngineMode::Basic,
                    output: summary.output,
                    frames: summary.frames,
                    duration_ms: summary.duration_ms,
                    backend: summary.backend,
                })
            }
            Inner::Studio(handle) => {
                let summary: StudioSummary = handle.stop()?;
                Ok(CaptureSummary {
                    mode: EngineMode::Studio,
                    output: summary.output,
                    frames: summary.frames,
                    duration_ms: summary.duration_ms,
                    backend: summary.backend,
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
    match mode {
        EngineMode::Basic => Ok(CaptureHandle {
            mode,
            inner: Inner::Basic(super::basic::start_basic_capture(
                settings,
                out_dir.to_path_buf(),
            )?),
        }),
        EngineMode::Studio => Ok(CaptureHandle {
            mode,
            inner: Inner::Studio(recorder::start_studio_capture_with_replay(
                settings,
                out_dir.to_path_buf(),
                name,
                replay,
                control,
            )?),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_modes_are_named_for_the_product() {
        assert_eq!(EngineMode::Basic.label(), "Automatic");
        assert_eq!(EngineMode::Studio.label(), "Studio");
        assert_eq!(EngineMode::all().len(), 2);
        assert_ne!(EngineMode::Basic, EngineMode::Studio);
    }

    #[test]
    fn a_capture_reports_the_mode_it_ran() {
        // Neither mode can record on a platform without a video encoder, so
        // the entry point refuses honestly - and refuses before it claims
        // to have started anything.
        let settings = EngineSettings::default();
        let dir = std::env::temp_dir().join("capture-engine-mode");
        let outcome = start_capture(EngineMode::Basic, &settings, &dir, "mode");
        #[cfg(not(windows))]
        {
            let error = outcome.err().expect("no encoder on this platform");
            assert!(
                error.contains("Windows") || error.contains("encoder"),
                "unexpected error: {error}"
            );
        }
        #[cfg(windows)]
        {
            let handle = outcome.expect("the capture starts");
            assert_eq!(handle.mode(), EngineMode::Basic);
            let _ = handle.stop();
        }
    }
}
