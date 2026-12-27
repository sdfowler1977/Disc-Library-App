use std::sync::{Mutex, OnceLock};
use disc_library::streaming_outputs::CameraConfig;

// ---------------------------------------------------------------------------
// Persistent process-wide virtual camera sink (shared with capture recorder)
// ---------------------------------------------------------------------------

pub(super) struct LiveVcamState {
    pub(super) camera: disc_library::streaming_outputs::VirtualCamera,
    pub(super) config: CameraConfig,
    #[cfg(windows)]
    pub(super) win_vcam: Option<disc_os_ffi::vcam_win::WindowsVirtualCamera>,
}

static LIVE_VCAM_RING: OnceLock<Mutex<Option<LiveVcamState>>> = OnceLock::new();

pub(super) fn live_vcam_slot() -> &'static Mutex<Option<LiveVcamState>> {
    LIVE_VCAM_RING.get_or_init(|| Mutex::new(None))
}

#[path = "../recording_camera.rs"]
mod recording_camera;
pub(crate) use recording_camera::publish_live_recorder_vcam_frame;
