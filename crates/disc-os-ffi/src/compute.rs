//! Operating-system compute discovery and tile execution.

/// QNN SDK `QnnLog_Level_t` error-only log level.
pub const QNN_LOG_LEVEL_ERROR: u32 = 1;
/// QNN SDK `QnnLog_Level_t` verbose log level.
pub const QNN_LOG_LEVEL_VERBOSE: u32 = 4;
/// Environment variable that opts into verbose QNN diagnostics on stderr.
pub const QNN_LOG_ENV: &str = "DISC_LIBRARY_QNN_LOG";

/// Resolve the QNN callback log level from an optional `DISC_LIBRARY_QNN_LOG`
/// value.
///
/// Defaults to `QNN_LOG_LEVEL_ERROR` so callers piping stderr (including
/// Windows anonymous pipes with a 4 KB buffer) do not deadlock on verbose QNN
/// runtime output. Only an explicit `verbose` opt-in enables
/// `QNN_LOG_LEVEL_VERBOSE`.
pub fn qnn_log_level_for(value: Option<&str>) -> u32 {
    match value {
        Some(v) if v.trim().eq_ignore_ascii_case("verbose") => QNN_LOG_LEVEL_VERBOSE,
        _ => QNN_LOG_LEVEL_ERROR,
    }
}

/// Active QNN callback log level derived from `DISC_LIBRARY_QNN_LOG`.
pub fn qnn_log_level() -> u32 {
    let value = std::env::var(QNN_LOG_ENV).ok();
    qnn_log_level_for(value.as_deref())
}

/// Whether native C/OS stdout must be silenced during QNN/HTP calls for an
/// optional `DISC_LIBRARY_QNN_LOG` value.
///
/// Defaults to `true` so `QnnHtpPrepare` graph-preparation stage summaries
/// written directly to C `stdout` cannot corrupt JSON output on stdout. Only
/// an explicit `DISC_LIBRARY_QNN_LOG=verbose` opt-in leaves stdout unsilenced.
pub fn qnn_stdout_silence_for(value: Option<&str>) -> bool {
    qnn_log_level_for(value) != QNN_LOG_LEVEL_VERBOSE
}

/// Whether native C/OS stdout is silenced under the live `DISC_LIBRARY_QNN_LOG`
/// environment variable.
pub fn qnn_stdout_silenced() -> bool {
    let value = std::env::var(QNN_LOG_ENV).ok();
    qnn_stdout_silence_for(value.as_deref())
}

thread_local! {
    /// A worker sets this only for the lifetime of its dedicated job thread.
    /// Local interactive work keeps automatic device placement.
    pub static JOB_DEVICE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    #[cfg(windows)]
    static NPU_DETAIL: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

#[derive(Debug, Clone)]
pub struct Report {
    pub adapters: Vec<String>,
    pub devices: Vec<DeviceInfo>,
    pub npu: Result<String, String>,
    pub gpu: Result<String, String>,
    pub direct_ml: Result<String, String>,
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub id: String,
    pub name: String,
    pub backend: String,
    pub dedicated_bytes: Option<u64>,
    pub shared_bytes: Option<u64>,
}

#[cfg(windows)]
pub(crate) mod adapters;
#[cfg(target_os = "linux")]
mod driver;
#[cfg(windows)]
mod execution;
#[cfg(windows)]
mod graph;
#[cfg(windows)]
pub(crate) mod half;
#[cfg(all(test, not(windows)))]
pub(crate) mod half;
#[cfg(windows)]
pub(crate) mod interpolation;
#[cfg(all(test, not(windows)))]
pub(crate) mod interpolation;
#[cfg(any(windows, test))]
mod npu_graph;
#[cfg(any(windows, test))]
mod npu_package;
#[cfg(windows)]
mod npu_power;
#[cfg(any(windows, test))]
mod npu_provider;
#[cfg(any(windows, test))]
mod npu_tiles;
mod stdout_silence;

pub use stdout_silence::StdoutSilence;

#[cfg(windows)]
pub(super) struct Device {
    /// Owned DXCore adapter interface, selected from the live adapter factory.
    pub(super) adapter: *mut core::ffi::c_void,
    pub(super) npu: bool,
    pub(super) feature_level: u32,
}

#[cfg(windows)]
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
    #[cfg(windows)]
    {
        let mut report = adapters::probe();
        let verify_adapter = |npu: bool, device_id: &str| -> Result<(), String> {
            let _stdout_silence = npu.then(StdoutSilence::enter);
            let prev = JOB_DEVICE.with_borrow(|c| c.clone());
            JOB_DEVICE.set(Some(format!("{}:{}", if npu { "npu" } else { "gpu" }, device_id)));
            let outcome = (|| {
                let mut impulse = [0.0f32; 25];
                impulse[18] = 1.0;
                let one = dispatch(npu, &impulse, 5, 5, 1)
                    .map_err(|error| format!("device execution probe failed: {error}"))?;
                if one.len() != 25
                    || (one[12] - 0.015625).abs() > 0.01
                    || (one[18] - 0.5625).abs() > 0.02
                {
                    return Err("device returned incorrect denoise impulse response".into());
                }
                let constant = [0.5f32; 25];
                let values = dispatch(npu, &constant, 5, 5, 2)
                    .map_err(|error| format!("device bicubic probe failed: {error}"))?;
                if values.len() != 100 || !values.iter().all(|v| (*v - 0.5).abs() <= 0.02) {
                    return Err("device bicubic constant-field probe failed".into());
                }
                let mut impulse2 = [0.0f32; 25];
                impulse2[12] = 1.0;
                let output = dispatch(npu, &impulse2, 5, 5, 2)
                    .map_err(|error| format!("device bicubic impulse failed: {error}"))?;
                if output.len() != 100
                    || ![44, 45, 54, 55]
                        .iter()
                        .all(|&i| (output[i] - 0.75201416).abs() < 0.003)
                    || (output[43] - 0.19647217).abs() >= 0.003
                {
                    return Err("device bicubic impulse phases failed".into());
                }
                Ok(())
            })();
            JOB_DEVICE.set(prev);
            outcome
        };
        let mut verified = Vec::with_capacity(report.devices.len());
        let mut npu_err: Vec<String> = Vec::new();
        let mut gpu_err: Vec<String> = Vec::new();
        for device in report.devices {
            let npu = device.backend == "npu";
            match verify_adapter(npu, &device.id) {
                Ok(()) => {
                    if npu {
                        if let Some(detail) = NPU_DETAIL.with_borrow(|d| d.clone()) {
                            report.npu = Ok(format!("{}: {detail}", device.name));
                        }
                    }
                    verified.push(device)
                }
                Err(error) => {
                    if npu {
                        npu_err.push(format!("{}: {error}", device.name));
                    } else {
                        gpu_err.push(format!("{}: {error}", device.name));
                    }
                }
            }
        }
        report.npu = verified
            .iter()
            .find(|d| d.backend == "npu")
            .map(|d| {
                report
                    .npu
                    .as_ref()
                    .ok()
                    .cloned()
                    .unwrap_or_else(|| d.name.clone())
            })
            .ok_or_else(|| {
                if npu_err.is_empty() {
                    report.npu.err().unwrap_or_else(|| "NPU unavailable".into())
                } else {
                    npu_err.join("; ")
                }
            });
        report.gpu = verified
            .iter()
            .find(|d| d.backend == "gpu")
            .map(|d| d.name.clone())
            .ok_or_else(|| {
                if gpu_err.is_empty() {
                    report.gpu.err().unwrap_or_else(|| "GPU unavailable".into())
                } else {
                    gpu_err.join("; ")
                }
            });
        report.adapters = verified.iter().map(|d| d.name.clone()).collect();
        report.devices = verified;
        if report.gpu.is_ok() {
            report.direct_ml = Ok("graph execution verified by impulse readback".into());
        }
        report
    }
    #[cfg(target_os = "linux")]
    {
        let (devices, gpu) = driver::probe();
        Report {
            adapters: devices.iter().map(|device| device.name.clone()).collect(),
            devices,
            npu: Err("no supported Linux NPU execution path".into()),
            direct_ml: Err("DirectML acceleration requires Windows".into()),
            gpu,
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let unavailable = || Err("DirectML acceleration requires Windows".to_string());
        Report {
            adapters: Vec::new(),
            devices: Vec::new(),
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
    if scale == 0 {
        return Err("compute scale must be positive".to_string());
    }
    if width.checked_mul(scale).is_none() || height.checked_mul(scale).is_none() {
        return Err("compute output dimensions overflow".to_string());
    }
    if pixels.iter().any(|value| !value.is_finite()) {
        return Err("compute input contains a non-finite pixel".to_string());
    }
    #[cfg(windows)]
    {
        if npu {
            let _stdout_silence = StdoutSilence::enter();
            let device = adapters::select_npu()?;
            let (values, detail) = npu_tiles::dispatch(pixels, width, height, scale)?;
            NPU_DETAIL.set(Some(format!("device={}; {detail}", device.id)));
            Ok(values)
        } else {
            execution::dispatch(false, pixels, width, height, scale)
        }
    }
    #[cfg(target_os = "linux")]
    {
        if npu {
            Err("no supported Linux NPU execution path".into())
        } else {
            driver::dispatch(pixels, width, height, scale)
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = npu;
        Err("DirectML acceleration requires Windows; use the deterministic CPU path".to_string())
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
    #[cfg(windows)]
    {
        if npu {
            let _stdout_silence = StdoutSilence::enter();
            let device = adapters::select_npu()?;
            let (values, detail) = npu_tiles::convolve(
                pixels,
                width,
                height,
                input_channels,
                output_channels,
                weights,
            )?;
            NPU_DETAIL.set(Some(format!("device={}; {detail}", device.id)));
            Ok(values)
        } else {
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
    }
    #[cfg(target_os = "linux")]
    {
        if npu {
            Err("no supported Linux NPU execution path".into())
        } else {
            driver::convolve(
                pixels,
                width,
                height,
                input_channels,
                output_channels,
                weights,
            )
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = npu;
        Err("DirectML convolution requires Windows; use CPU fallback".into())
    }
}
