//! Operating-system compute discovery and tile execution.

#[derive(Debug, Clone)]
pub struct Report {
    pub adapters: Vec<String>,
    pub npu: Result<String, String>,
    pub gpu: Result<String, String>,
    pub direct_ml: Result<String, String>,
}

#[cfg(all(windows, target_arch = "aarch64"))]
mod adapters;
#[cfg(all(windows, target_arch = "aarch64"))]
mod execution;
#[cfg(all(windows, target_arch = "aarch64"))]
mod graph;
#[cfg(all(windows, target_arch = "aarch64"))]
pub(crate) mod half;

#[cfg(all(windows, target_arch = "aarch64"))]
pub(super) struct Device {
    /// Owned DXCore adapter interface, selected from the live adapter factory.
    pub(super) adapter: *mut core::ffi::c_void,
    pub(super) npu: bool,
    pub(super) feature_level: u32,
}

#[cfg(all(windows, target_arch = "aarch64"))]
impl Drop for Device {
    fn drop(&mut self) {
        if self.adapter.is_null() {
            return;
        }
        // SAFETY: `adapter` is an owned COM interface returned by DXCore. Every
        // COM interface has IUnknown::Release at vtable slot two, and this
        // object is dropped exactly once.
        unsafe {
            let table = *(self.adapter as *mut *mut *mut core::ffi::c_void);
            let release: unsafe extern "system" fn(*mut core::ffi::c_void) -> u32 =
                core::mem::transmute(*table.add(2));
            release(self.adapter);
        }
    }
}

pub fn probe() -> Report {
    #[cfg(all(windows, target_arch = "aarch64"))]
    {
        let mut report = adapters::probe();
        for npu in [true, false] {
            let advertised = if npu {
                &mut report.npu
            } else {
                &mut report.gpu
            };
            if advertised.is_ok() {
                let mut impulse = [0.0f32; 25];
                impulse[18] = 1.0;
                let measured = dispatch(npu, &impulse, 5, 5, 1).and_then(|one| {
                    if one.len() != 25
                        || (one[12] - 0.015625).abs() > 0.01
                        || (one[18] - 0.5625).abs() > 0.02
                    {
                        return Err("device returned incorrect denoise impulse response".into());
                    }
                    dispatch(npu, &impulse, 5, 5, 2)
                });
                match measured {
                    Ok(two)
                        if two.len() == 100
                            && two[44].abs() <= 0.01
                            && two[45].abs() <= 0.01
                            && two[54].abs() <= 0.01
                            && (two[55] - 0.0625).abs() <= 0.02
                            && (two[66] - 0.5625).abs() <= 0.02 => {}
                    Ok(_) => *advertised = Err("device returned incorrect spatial phases".into()),
                    Err(error) => {
                        *advertised = Err(format!("device execution probe failed: {error}"))
                    }
                }
            }
        }
        if report.npu.is_ok() || report.gpu.is_ok() {
            report.direct_ml = Ok("graph execution verified by impulse readback".into());
        }
        report
    }
    #[cfg(not(all(windows, target_arch = "aarch64")))]
    {
        let unavailable = || Err("DirectML acceleration requires Windows ARM64".to_string());
        Report {
            adapters: Vec::new(),
            npu: unavailable(),
            gpu: unavailable(),
            direct_ml: unavailable(),
        }
    }
}

/// Execute one planar single-channel tile. A returned result represents real
/// device output; callers may perform deterministic CPU fallback on error.
pub fn dispatch(
    npu: bool,
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<Vec<f32>, String> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(pixels.len()) {
        return Err("tile dimensions do not match pixel count".to_string());
    }
    if scale != 1 && scale != 2 {
        return Err("compute scale must be 1 or 2".to_string());
    }
    if pixels.iter().any(|value| !value.is_finite()) {
        return Err("compute input contains a non-finite pixel".to_string());
    }
    #[cfg(all(windows, target_arch = "aarch64"))]
    {
        execution::dispatch(npu, pixels, width, height, scale)
    }
    #[cfg(not(all(windows, target_arch = "aarch64")))]
    {
        let _ = npu;
        Err(
            "DirectML acceleration requires Windows ARM64; use the deterministic CPU path"
                .to_string(),
        )
    }
}

/// Execute signed CHW convolution with OIHW 3×3 filters, unit stride and
/// one-pixel zero padding. A device error leaves CPU fallback to the caller.
pub fn convolve(
    npu: bool,
    pixels: &[f32],
    width: usize,
    height: usize,
    input_channels: usize,
    output_channels: usize,
    weights: &[f32],
) -> Result<Vec<f32>, String> {
    let plane = width
        .checked_mul(height)
        .ok_or("convolution dimensions overflow")?;
    let input = plane
        .checked_mul(input_channels)
        .ok_or("convolution input size overflow")?;
    let filter = output_channels
        .checked_mul(input_channels)
        .and_then(|n| n.checked_mul(9))
        .ok_or("convolution filter size overflow")?;
    if width == 0
        || height == 0
        || input_channels == 0
        || output_channels == 0
        || pixels.len() != input
        || weights.len() != filter
    {
        return Err("convolution dimensions do not match tensor lengths".into());
    }
    if pixels.iter().chain(weights).any(|v| !v.is_finite()) {
        return Err("convolution contains non-finite values".into());
    }
    #[cfg(all(windows, target_arch = "aarch64"))]
    {
        execution::convolve(
            npu,
            pixels,
            width,
            height,
            input_channels,
            output_channels,
            weights,
        )
    }
    #[cfg(not(all(windows, target_arch = "aarch64")))]
    {
        let _ = npu;
        Err("DirectML convolution requires Windows ARM64; use CPU fallback".into())
    }
}
