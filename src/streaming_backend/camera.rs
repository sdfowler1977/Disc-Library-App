use disc_library::streaming_outputs::{self, LiveVcamPublishReceipt, R};

/// Publish a recorder frame through the same virtual camera ring used by
/// streaming outputs. The shared backend validates the frame and owns the
/// device sink and its measured receipt.
pub(crate) fn publish_live_recorder_vcam_frame(
    sequence: u64,
    width: u32,
    height: u32,
    fps: u32,
    pts_ms: u64,
    bgra: &[u8],
) -> R<LiveVcamPublishReceipt> {
    streaming_outputs::publish_live_recorder_vcam_frame(
        sequence, width, height, fps, pts_ms, bgra,
    )
}

/// Publish a recorder frame with an explicit ring capacity through the shared
/// virtual camera backend.
pub(crate) fn publish_recorder_frame(
    sequence: u64,
    width: u32,
    height: u32,
    fps: u32,
    pts_ms: u64,
    bgra: &[u8],
    buffer_frames: usize,
) -> R<LiveVcamPublishReceipt> {
    streaming_outputs::publish_recorder_frame(
        sequence,
        width,
        height,
        fps,
        pts_ms,
        bgra,
        buffer_frames,
    )
}
