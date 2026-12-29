use disc_library::streaming_outputs::{
    publish_live_vcam_frame_with_config, CameraConfig, LiveVcamPublishReceipt, PixelFormat, R,
};

use super::{bgra_to_i420, i420_to_nv12};

/// Convert a live BGRA picture to the requested camera format and publish it
/// through the process-wide ring shared with the capture recorder.
pub(super) fn publish_frame(
    config: &CameraConfig,
    at_ms: u64,
    bgra: &[u8],
) -> R<LiveVcamPublishReceipt> {
    let pixels = match config.preferred_format {
        PixelFormat::Rgba => {
            let mut rgba = Vec::with_capacity(bgra.len());
            for px in bgra.chunks_exact(4) {
                rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
            rgba
        }
        PixelFormat::I420 => bgra_to_i420(bgra, config.width, config.height),
        PixelFormat::Nv12 => {
            let i420 = bgra_to_i420(bgra, config.width, config.height);
            i420_to_nv12(&i420, config.width, config.height)
        }
    };
    publish_live_vcam_frame_with_config(config, at_ms, pixels, bgra)
}
