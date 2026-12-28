use super::{
    publish_camera_frame, CameraConfig, LiveVcamPublishReceipt, PixelFormat, VcamRecord, R,
};

/// Publish a live compositor BGRA frame from the capture recorder into the
/// shared process-wide production virtual camera ring, validating inputs and
/// returning a measured publish receipt.
pub fn publish_live_recorder_vcam_frame(
    sequence: u64,
    width: u32,
    height: u32,
    fps: u32,
    pts_ms: u64,
    bgra: &[u8],
) -> R<LiveVcamPublishReceipt> {
    publish_recorder_frame(
        sequence,
        width,
        height,
        fps,
        pts_ms,
        bgra,
        VcamRecord::default().buffer_frames,
    )
}

/// Publish at the compositor geometry with the operator's ring depth.
pub fn publish_recorder_frame(
    sequence: u64,
    width: u32,
    height: u32,
    fps: u32,
    pts_ms: u64,
    bgra: &[u8],
    buffer_frames: usize,
) -> R<LiveVcamPublishReceipt> {
    if width == 0 || height == 0 || fps == 0 {
        return Err(format!(
            "virtual camera requires positive width, height, and fps (got {width}x{height} @ {fps} fps)"
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "virtual camera frame size overflow".to_string())?;
    if bgra.len() != expected {
        return Err(format!(
            "virtual camera BGRA payload length {} does not match {}x{}x4 ({expected})",
            bgra.len(),
            width,
            height
        ));
    }
    let config = CameraConfig::new(
        width,
        height,
        fps,
        buffer_frames,
        PixelFormat::Rgba,
        vec![PixelFormat::Rgba, PixelFormat::Nv12, PixelFormat::I420],
    )?;
    let _scratch = crate::memory_budget::BudgetLease::reserve(
        "studio.camera_conversion",
        expected as u64,
        false,
    )?;
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(expected)
        .map_err(|_| "Camera picture allocation failed")?;
    rgba.extend_from_slice(bgra);
    // Each worker owns a disjoint row band. Reuse the product pool rather
    // than spawning a new set of threads for every camera frame.
    let rows = height as usize;
    let workers = crate::media_pipeline::compute::active_pool_threads(rows);
    let stride = expected / rows;
    let bands: Vec<_> = rgba
        .chunks_mut(rows.div_ceil(workers) * stride)
        .map(std::sync::Mutex::new)
        .collect();
    crate::media_pipeline::compute::parallel_for(bands.len(), |i| {
        let mut band = bands[i].lock().unwrap_or_else(|e| e.into_inner());
        for pixel in band.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
    });
    drop(bands);
    drop(_scratch);
    publish_camera_frame(&config, pts_ms, rgba, bgra, Some(sequence))
}
