//! The single upscaling path both capture modes share.
//!
//! A Basic-mode recording and an Studio-mode composited scene frame go
//! through exactly the same hook: plan the target dimensions, convert the
//! frame to RGB24, run the configured neural model when one is loaded or the
//! built-in bicubic resize otherwise, and convert back to BGRA. No mode gets
//! a different upscaler, so a stream and a recording of the same scene always
//! end up at the same quality.

use super::frame::{Frame, R};
use crate::sr_engine::{bicubic_resize_chw, ModelBackend, SrModel};
use crate::vsr_engine::{VsrArchitecture, VsrConfig, VsrSession};
use std::sync::Arc;

/// Stateful live-capture VSR upscaler shared identically by BOTH Basic Mode
/// (automated capture) and Professional Studio Mode (OBS-grade live streaming).
///
/// Runs the exact same unified pure-Rust multi-architecture `VsrSession`
/// (`RecurrentMultiFrame`, `DeformableMamba`, `StreamingDiffusion`, `SrvggCompact`)
/// in strictly causal 0-lookahead mode with real-time latency-budget protection
/// so live OBS streams never drop frames while matching Disc/File SOTA quality.
pub struct LiveVsrUpscaler {
    model: Option<Arc<SrModel>>,
    session: VsrSession,
    live_vsr_enabled: bool,
    accelerator_frames: u64,
    last_accelerator_backend: Option<String>,
}

impl LiveVsrUpscaler {
    /// Build a live capture VSR upscaler from active `studio.json` settings
    /// without blocking on NPU hardware probes.
    pub fn from_runtime(model: Option<SrModel>) -> Self {
        let pro = crate::temporal_vsr::ProTuning::load_active();
        let profile = disc_os_ffi::compute::cached_hardware_profile();
        let live_vsr_enabled = pro.capture_live_vsr;
        let model_arc = model.map(Arc::new);
        let backend = if profile.has_discrete_gpu() {
            ModelBackend::Gpu
        } else if profile.has_npu {
            ModelBackend::Npu
        } else {
            ModelBackend::Cpu
        };
        let cfg = VsrConfig::from_pro(&pro, true);
        let session = VsrSession::new(
            cfg,
            profile,
            model_arc.clone(),
            pro.weights_path.as_deref(),
            backend,
            None,
        );
        Self {
            model: model_arc,
            session,
            live_vsr_enabled,
            accelerator_frames: 0,
            last_accelerator_backend: None,
        }
    }

    /// Update the loaded neural SR model (rebuilds the underlying VSR session
    /// cleanly while preserving live-capture causal latency budgets).
    pub fn set_model(&mut self, model: Option<SrModel>) {
        *self = Self::from_runtime(model);
    }

    /// Clear temporal feedback & rolling KV-cache state (e.g. on scene cut or stop).
    pub fn reset(&mut self) {
        self.session.reset();
    }

    /// Currently active VSR architecture on this live capture pipeline.
    pub fn active_architecture(&self) -> VsrArchitecture {
        self.session.effective_architecture()
    }

    /// Truthful label of the hardware accelerator that executed at least one
    /// live VSR frame, or `None` when every frame ran on the CPU or bypassed VSR.
    pub(crate) fn executed_accelerator_label(&self) -> Option<String> {
        if self.accelerator_frames > 0 {
            self.last_accelerator_backend.clone()
        } else {
            None
        }
    }

    /// Upscale one live captured BGRA frame causally (0-frame lookahead).
    /// Frames already at or above `target_height` pass through untouched.
    pub fn upscale_frame(&mut self, frame: &Frame, target_height: Option<u32>) -> R<Frame> {
        let Some((ow, oh)) = plan_dimensions(frame.width, frame.height, target_height)? else {
            return Ok(frame.clone());
        };
        if !self.live_vsr_enabled {
            return upscale_frame(frame, target_height, self.model.as_deref());
        }
        let rgb = bgra_to_rgb24(frame);
        let res = self.session.process_frame(
            &rgb,
            frame.width as usize,
            frame.height as usize,
            ow as usize,
            oh as usize,
        )?;
        if res.device_dispatches > 0 && res.backend_used != ModelBackend::Cpu {
            self.accelerator_frames = self.accelerator_frames.saturating_add(1);
            self.last_accelerator_backend = Some(format!(
                "live VSR {:?} ({} frames)",
                res.backend_used, self.accelerator_frames
            ));
        }
        Frame::from_bgra(ow, oh, frame.pts_ms, rgb24_to_bgra(&res.rgb))
    }
}

/// How a captured frame will be upscaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpscalePlan {
    /// Keep the captured resolution.
    Keep,
    /// Resize with the built-in bicubic filter.
    Bicubic,
    /// Run the loaded neural super-resolution model.
    Neural,
}

/// Decide the upscaling route for one frame. A target is honoured only when
/// it is larger than the native height; the engine upgrades the plan to
/// Neural as soon as a model is loaded.
pub fn plan(native_height: u32, target_height: Option<u32>, has_model: bool) -> UpscalePlan {
    match target_height {
        None => UpscalePlan::Keep,
        Some(target) if target <= native_height => UpscalePlan::Keep,
        Some(_) if has_model => UpscalePlan::Neural,
        Some(_) => UpscalePlan::Bicubic,
    }
}

/// Output dimensions for an upscale, or None when the frame should be kept as
/// captured. The width follows the native aspect ratio and is rounded to an
/// even number, as every encoder plane requires.
pub fn plan_dimensions(
    native_width: u32,
    native_height: u32,
    target_height: Option<u32>,
) -> R<Option<(u32, u32)>> {
    let Some(target) = target_height else {
        return Ok(None);
    };
    // A target that is not larger than the native height asks for no upscale;
    // the target value is moot, so it is not range-checked here.
    if target <= native_height {
        return Ok(None);
    }
    if target == 0 || target % 2 != 0 {
        return Err(format!("The upscale target {target} must be a positive even number"));
    }
    if native_width == 0 || native_height == 0 {
        return Err("Cannot upscale an empty frame".into());
    }
    let width = native_width as u64 * target as u64 / native_height as u64;
    let width = (((width + 1) / 2) * 2) as u32;
    if width < 2 {
        return Err("The upscale target is too narrow for the source aspect".into());
    }
    Ok(Some((width, target)))
}

/// Upscale one frame through the shared path. `model` is the loaded neural
/// model when the engine has one; without it the bicubic resize runs instead.
/// Frames that need no upscaling come back unchanged.
pub fn upscale_frame(frame: &Frame, target_height: Option<u32>, model: Option<&SrModel>) -> R<Frame> {
    let Some((ow, oh)) = plan_dimensions(frame.width, frame.height, target_height)? else {
        return Ok(frame.clone());
    };
    let rgb = bgra_to_rgb24(frame);
    let out_rgb = match model {
        Some(m) => m.upscale_rgb24_report(&rgb, frame.width as usize, frame.height as usize, ow as usize, oh as usize)?.0,
        None => {
            if ow as usize == (frame.width as usize).saturating_mul(2)
                && oh as usize == (frame.height as usize).saturating_mul(2)
            {
                if let Ok(Some((filtered, _backend))) = crate::sr_engine::hardware_upscale_rgb24_report(
                    &rgb, frame.width as usize, frame.height as usize,
                ) {
                    return Frame::from_bgra(ow, oh, frame.pts_ms, rgb24_to_bgra(&filtered));
                }
            }
            let src = rgb24_to_chw(&rgb, frame.width as usize, frame.height as usize);
            let dst = bicubic_resize_chw(
                &src,
                3,
                frame.height as usize,
                frame.width as usize,
                oh as usize,
                ow as usize,
            );
            chw_to_rgb24(&dst, ow as usize, oh as usize)
        }
    };
    if out_rgb.len() != ow as usize * oh as usize * 3 {
        return Err(format!(
            "The upscaler returned {} bytes, expected {}",
            out_rgb.len(),
            ow as usize * oh as usize * 3
        ));
    }
    Frame::from_bgra(ow, oh, frame.pts_ms, rgb24_to_bgra(&out_rgb))
}

/// BGRA8888 to RGB24, dropping the alpha the encoders do not carry.
pub fn bgra_to_rgb24(frame: &Frame) -> Vec<u8> {
    let mut out = Vec::with_capacity(frame.bgra.len() / 4 * 3);
    for px in frame.bgra.chunks_exact(4) {
        out.extend_from_slice(&[px[2], px[1], px[0]]);
    }
    out
}

/// RGB24 back to opaque BGRA8888.
pub fn rgb24_to_bgra(rgb: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgb.len() / 3 * 4);
    for px in rgb.chunks_exact(3) {
        out.extend_from_slice(&[px[2], px[1], px[0], 255]);
    }
    out
}

/// Interleaved RGB24 to planar CHW floats, the layout the resize filter uses.
pub fn rgb24_to_chw(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    let plane = w * h;
    let mut out = vec![0.0f32; 3 * plane];
    for i in 0..plane {
        out[i] = rgb[i * 3] as f32;
        out[plane + i] = rgb[i * 3 + 1] as f32;
        out[2 * plane + i] = rgb[i * 3 + 2] as f32;
    }
    out
}

/// Planar CHW floats back to interleaved RGB24, clamped to byte range.
pub fn chw_to_rgb24(chw: &[f32], w: usize, h: usize) -> Vec<u8> {
    let plane = w * h;
    let mut out = vec![0u8; plane * 3];
    for i in 0..plane {
        out[i * 3] = chw[i].round().clamp(0.0, 255.0) as u8;
        out[i * 3 + 1] = chw[plane + i].round().clamp(0.0, 255.0) as u8;
        out[i * 3 + 2] = chw[2 * plane + i].round().clamp(0.0, 255.0) as u8;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    fn gradient(width: u32, height: u32) -> Frame {
        let mut frame = Frame::new(width, height, 0);
        for y in 0..height {
            for x in 0..width {
                let v = (x * 255 / width.max(1)) as u8;
                frame.set_pixel(x, y, [v, v / 2, v, 255]);
            }
        }
        frame
    }

    /// Build the same minimal 2x identity model the sr_engine tests use: a
    /// zero-weight conv with zero bias, so the output is the 2x nearest-neighbour
    /// skip connection of the input.
    fn mini_model() -> SrModel {
        let w_bytes = vec![0u8; 12 * 3 * 3 * 3 * 4];
        let b_bytes = vec![0u8; 12 * 4];
        let hdr = serde_json::json!({
            "body.0.weight": { "dtype": "F32", "shape": [12, 3, 3, 3], "data_offsets": [0, w_bytes.len()] },
            "body.0.bias": { "dtype": "F32", "shape": [12], "data_offsets": [w_bytes.len(), w_bytes.len() + b_bytes.len()] }
        })
        .to_string();
        let hdr_bytes = hdr.as_bytes();
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "disc_capture_upscale_test-{}-{}-{}",
            std::process::id(),
            nonce,
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path: PathBuf = dir.join("mini.safetensors");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
            f.write_all(hdr_bytes).unwrap();
            f.write_all(&w_bytes).unwrap();
            f.write_all(&b_bytes).unwrap();
        }
        SrModel::load(&path).unwrap()
    }

    #[test]
    fn plan_picks_the_route_from_the_target_and_model() {
        assert_eq!(plan(1_080, None, false), UpscalePlan::Keep);
        assert_eq!(plan(1_080, Some(1_080), true), UpscalePlan::Keep);
        assert_eq!(plan(1_080, Some(720), true), UpscalePlan::Keep);
        assert_eq!(plan(1_080, Some(2_160), false), UpscalePlan::Bicubic);
        assert_eq!(plan(1_080, Some(2_160), true), UpscalePlan::Neural);
    }

    #[test]
    fn plan_dimensions_keep_aspect_and_even_extents() {
        assert_eq!(plan_dimensions(1_920, 1_080, None).unwrap(), None);
        assert_eq!(plan_dimensions(1_920, 1_080, Some(2_160)).unwrap(), Some((3_840, 2_160)));
        assert_eq!(plan_dimensions(1_280, 720, Some(1_440)).unwrap(), Some((2_560, 1_440)));
        // An odd aspect rounds the width to an even number.
        assert_eq!(plan_dimensions(101, 50, Some(240)).unwrap(), Some((484, 240)));
        // A target that is not larger than native keeps the frame, even when
        // the target itself would be out of range.
        assert_eq!(plan_dimensions(1_920, 1_080, Some(1_080)).unwrap(), None);
        assert_eq!(plan_dimensions(1_920, 1_080, Some(100)).unwrap(), None);
        // Invalid targets are refused when they would trigger an upscale: an
        // odd target is refused at any size.
        assert!(plan_dimensions(1_920, 1_080, Some(1_081)).is_err());
        assert!(plan_dimensions(1_920, 1_080, Some(4_321)).is_err());
        // There is no floor and no ceiling: any positive even target works,
        // from 216 to 8640 and beyond.
        assert_eq!(plan_dimensions(400, 200, Some(238)).unwrap(), Some((476, 238)));
        assert_eq!(plan_dimensions(101, 50, Some(216)).unwrap(), Some((436, 216)));
        assert_eq!(
            plan_dimensions(1_920, 1_080, Some(8_640)).unwrap(),
            Some((15_360, 8_640))
        );
        assert!(plan_dimensions(0, 0, Some(1_080)).is_err());
    }

    #[test]
    fn frames_that_need_no_upscaling_come_back_unchanged() {
        let frame = gradient(64, 64);
        let kept = upscale_frame(&frame, None, None).unwrap();
        assert_eq!(kept, frame);
        let no_downscale = upscale_frame(&frame, Some(64), None).unwrap();
        assert_eq!(no_downscale, frame);
    }

    #[test]
    fn bicubic_upscale_changes_size_and_stays_in_range() {
        let frame = gradient(160, 90);
        let out = upscale_frame(&frame, Some(240), None).unwrap();
        assert_eq!((out.width, out.height), (426, 240));
        assert_eq!(out.bgra.len(), 426 * 240 * 4);
        for px in out.bgra.chunks_exact(4) {
            assert_eq!(px[3], 255);
        }
        // A smooth gradient upscales smoothly: neighbouring output pixels
        // differ by only a few levels, no wild overshoot.
        let first_row = &out.bgra[..16 * 4];
        let reds: Vec<u8> = first_row.chunks_exact(4).map(|p| p[2]).collect();
        for pair in reds.windows(2) {
            let delta = (pair[1] as i32 - pair[0] as i32).unsigned_abs();
            assert!(delta <= 96, "bicubic overshoot too large: {delta}");
        }
    }

    #[test]
    fn neural_path_runs_when_a_model_is_loaded() {
        let model = mini_model();
        assert_eq!(model.scale, 2);
        // A 120x120 source upscaled to 240 is an exact 2x for the model, so no
        // extra resize intervenes and a solid colour must survive untouched.
        let frame = Frame::solid([0, 0, 255, 255], 120, 120, 0);
        let out = upscale_frame(&frame, Some(240), Some(&model)).unwrap();
        assert_eq!((out.width, out.height), (240, 240));
        for y in 0..240 {
            for x in 0..240 {
                assert_eq!(out.pixel(x, y), [0, 0, 255, 255]);
            }
        }
        // A gradient upscales through the same dimensions the bicubic path uses.
        let grad = gradient(120, 120);
        let via_neural = upscale_frame(&grad, Some(240), Some(&model)).unwrap();
        let via_bicubic = upscale_frame(&grad, Some(240), None).unwrap();
        assert_eq!((via_neural.width, via_neural.height), (via_bicubic.width, via_bicubic.height));
        assert_eq!((via_neural.width, via_neural.height), (240, 240));
    }

    #[test]
    fn colour_conversions_round_trip() {
        let frame = gradient(4, 4);
        let rgb = bgra_to_rgb24(&frame);
        assert_eq!(rgb.len(), 4 * 4 * 3);
        let bgra = rgb24_to_bgra(&rgb);
        assert_eq!(bgra.len(), 4 * 4 * 4);
        for i in 0..16 {
            assert_eq!(&bgra[i * 4..i * 4 + 4], &frame.bgra[i * 4..i * 4 + 4]);
        }
        let chw = rgb24_to_chw(&rgb, 4, 4);
        assert_eq!(chw.len(), 3 * 16);
        let back = chw_to_rgb24(&chw, 4, 4);
        assert_eq!(back, rgb);
        // Clamping holds for out-of-range filter output.
        let wild = [300.0f32, -20.0, 127.5];
        let clamped = chw_to_rgb24(&wild, 1, 1);
        assert_eq!(&clamped[..], &[255, 0, 128][..]);
    }

    #[test]
    fn live_vsr_upscaler_runs_causally_and_preserves_solid_frames_and_geometry() {
        let mut live = LiveVsrUpscaler::from_runtime(Some(mini_model()));
        let solid = Frame::solid([40, 120, 210, 255], 64, 48, 0);
        let out = live.upscale_frame(&solid, Some(96)).unwrap();
        assert_eq!((out.width, out.height), (128, 96));
        assert_eq!(out.pixel(64, 48), [40, 120, 210, 255]);
        // Non-upscaling target passes through untouched
        let same = live.upscale_frame(&solid, Some(48)).unwrap();
        assert_eq!(same, solid);
        // Second sequential frame advances causal temporal state cleanly
        let grad = gradient(64, 48);
        let out2 = live.upscale_frame(&grad, Some(96)).unwrap();
        assert_eq!((out2.width, out2.height), (128, 96));
        live.reset();
    }
}
