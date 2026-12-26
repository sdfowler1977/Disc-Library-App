//! The recording and streaming paths share this process-wide camera ring.
use std::sync::{Mutex, OnceLock};

use disc_library::streaming_outputs::{CameraConfig, Frame, PixelFormat};

pub(crate) struct LiveVcamState {
    pub(crate) camera: disc_library::streaming_outputs::VirtualCamera,
    pub(crate) config: CameraConfig,
    #[cfg(windows)]
    pub(crate) win_vcam: Option<disc_os_ffi::vcam_win::WindowsVirtualCamera>,
}

static LIVE_VCAM_RING: OnceLock<Mutex<Option<LiveVcamState>>> = OnceLock::new();

pub(crate) fn live_vcam_slot() -> &'static Mutex<Option<LiveVcamState>> {
    LIVE_VCAM_RING.get_or_init(|| Mutex::new(None))
}

/// Publish a live compositor BGRA frame from `capture::studio::recorder` into
/// the shared persistent virtual camera ring so both recorder and
/// `streaming_outputs` share one live ring.
pub(crate) fn publish_live_recorder_vcam_frame(
    sequence: u64,
    width: u32,
    height: u32,
    fps: u32,
    pts_ms: u64,
    bgra: &[u8],
) {
    let Ok(config) = CameraConfig::new(
        width,
        height,
        fps.max(1),
        4,
        PixelFormat::Rgba,
        vec![PixelFormat::Rgba, PixelFormat::Nv12, PixelFormat::I420],
    ) else {
        return;
    };
    let mut rgba = Vec::with_capacity(bgra.len());
    for px in bgra.chunks_exact(4) {
        rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
    }
    let frame = Frame::new(sequence, width, height, PixelFormat::Rgba, rgba);
    let mut guard = live_vcam_slot().lock().unwrap_or_else(|e| e.into_inner());
    let needs_reinit = guard
        .as_ref()
        .is_none_or(|st| st.config.width != width || st.config.height != height);
    if needs_reinit {
        if let Ok(mut cam) = disc_library::streaming_outputs::VirtualCamera::new(config.clone()) {
            let _ = cam.start();
            *guard = Some(LiveVcamState {
                camera: cam,
                config,
                #[cfg(windows)]
                win_vcam: disc_os_ffi::vcam_win::WindowsVirtualCamera::open(width, height).ok(),
            });
        }
    }
    if let Some(st) = guard.as_mut() {
        let _ = st.camera.publish(&frame, pts_ms);
    }
}

#[cfg(test)]
#[test]
fn recorder_publishes_into_the_shared_camera_ring() {
    let _guard = crate::overrides::test_env_lock();
    let frame = [11, 22, 33, 255].repeat(64 * 48);
    publish_live_recorder_vcam_frame(0, 64, 48, 30, 0, &frame);
    let mut slot = live_vcam_slot().lock().unwrap();
    let mut state = slot.take().expect("recorder initialized the shared camera");
    assert_eq!((state.config.width, state.config.height), (64, 48));
    assert!(state.camera.published_frames() >= 1);
    assert!(state.camera.queued_frames() >= 1);
    let pixels = state.camera.take_latest().expect("published picture");
    assert_eq!(pixels.as_slice(), [33, 22, 11, 255].repeat(64 * 48));
}
