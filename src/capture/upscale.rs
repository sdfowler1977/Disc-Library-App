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
/// (automated capture) and Professional Studio Mode (live streaming & compositing).
///
/// Runs the exact same unified pure-Rust multi-architecture `VsrSession`
/// (`RecurrentMultiFrame`, `DeformableMamba`, `StreamingDiffusion`, `SrvggCompact`)
/// in strictly causal 0-lookahead mode with real-time latency-budget protection
/// so live streams never drop frames while matching Disc/File upscaling quality.
pub struct LiveVsrUpscaler {
    model: Option<Arc<SrModel>>,
    session: VsrSession,
    live_vsr_enabled: bool,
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

