//! Optional GPU compute through the installed CUDA driver interface.
//! The device is advertised only after an actual kernel launch and readback.

use super::DeviceInfo;
#[cfg(target_os = "linux")]
use super::{interpolation, ResampleKernel};
use core::ffi::{c_char, c_int, c_void};
use std::ffi::{CStr, CString, OsString};
use std::path::PathBuf;
use std::ptr::null_mut;
use std::sync::Mutex;

type Handle = *mut c_void;
type Device = c_int;
type Address = u64;

#[cfg(target_os = "linux")]
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> Handle;
    fn dlsym(handle: Handle, name: *const u8) -> Handle;
    fn dlclose(handle: Handle) -> c_int;
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(name: *const u16) -> Handle;
    fn GetProcAddress(lib: Handle, name: *const u8) -> Handle;
    fn FreeLibrary(lib: Handle) -> c_int;
}

struct Library(Handle);
impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: The handle is acquired once by the platform loader and
        // owned by this object.
        unsafe {
            #[cfg(target_os = "linux")]
            dlclose(self.0);
            #[cfg(windows)]
            FreeLibrary(self.0);
        }
    }
}

/// Open the CUDA driver library. Linux loads `libcuda.so.1`; Windows loads
/// `nvcuda.dll`, which exports the identical driver API ABI, so the PTX
/// kernels in this module serve both hosts.
fn open_driver() -> Result<Library, String> {
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some_and(|s| s.is_empty() || s == "-1") {
        return Err("GPU disabled by CUDA_VISIBLE_DEVICES".into());
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: The path is a NUL-terminated constant and the Linux loader
        // returns an owned handle or null.
        let raw = unsafe { dlopen(c"libcuda.so.1".as_ptr(), 2) };
        if raw.is_null() {
            return Err("GPU driver unavailable".into());
        }
        Ok(Library(raw))
    }
    #[cfg(windows)]
    {
        let wide: Vec<u16> = "nvcuda.dll".encode_utf16().chain([0]).collect();
        // SAFETY: `wide` is NUL-terminated and the Windows loader returns an
        // owned module handle or null.
        let raw = unsafe { LoadLibraryW(wide.as_ptr()) };
        if raw.is_null() {
            return Err("GPU driver unavailable".into());
        }
        Ok(Library(raw))
    }
}

/// Resolve one CUDA driver entry point inside the opened library.
#[cfg(target_os = "linux")]
fn driver_symbol(library: Handle, name: &[u8]) -> Handle {
    // SAFETY: The caller passes a live library handle and a NUL-terminated name.
    unsafe { dlsym(library, name.as_ptr()) }
}

/// Resolve one CUDA driver entry point inside the opened library.
#[cfg(windows)]
fn driver_symbol(library: Handle, name: &[u8]) -> Handle {
    // SAFETY: The caller passes a live module handle and a NUL-terminated name.
    unsafe { GetProcAddress(library, name.as_ptr()) }
}

struct Api {
    _library: Library,
    init: unsafe extern "C" fn(u32) -> i32,
    count: unsafe extern "C" fn(*mut i32) -> i32,
    device: unsafe extern "C" fn(*mut Device, i32) -> i32,
    name: unsafe extern "C" fn(*mut c_char, i32, Device) -> i32,
    pci_id: unsafe extern "C" fn(*mut c_char, i32, Device) -> i32,
    total: unsafe extern "C" fn(*mut usize, Device) -> i32,
    attribute: unsafe extern "C" fn(*mut i32, i32, Device) -> i32,
    mem_info: Option<unsafe extern "C" fn(*mut usize, *mut usize) -> i32>,
    context_create: unsafe extern "C" fn(*mut Handle, u32, Device) -> i32,
    context_set_current: Option<unsafe extern "C" fn(Handle) -> i32>,
    context_destroy: unsafe extern "C" fn(Handle) -> i32,
    module_load: unsafe extern "C" fn(*mut Handle, *const c_void) -> i32,
    module_unload: unsafe extern "C" fn(Handle) -> i32,
    function: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> i32,
    alloc: unsafe extern "C" fn(*mut Address, usize) -> i32,
    free: unsafe extern "C" fn(Address) -> i32,
    upload: unsafe extern "C" fn(Address, *const c_void, usize) -> i32,
    download: unsafe extern "C" fn(*mut c_void, Address, usize) -> i32,
    launch: unsafe extern "C" fn(
        Handle,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        Handle,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32,
    sync: unsafe extern "C" fn() -> i32,
}

impl Api {
    fn open() -> Result<Self, String> {
        let library = open_driver()?;
        macro_rules! symbol { ($name:literal, $ty:ty) => {{
            // SAFETY: The symbol is looked up in a live driver library. Exact ABI type is declared below.
            let address = driver_symbol(library.0, concat!($name, "\0").as_bytes());
            if address.is_null() { return Err(format!("GPU driver lacks {}", $name)); }
            // SAFETY: CUDA driver API ABI signature matches the declared function pointer.
            unsafe { core::mem::transmute::<Handle, $ty>(address) }
        }}; }
        Ok(Self {
            init: symbol!("cuInit", unsafe extern "C" fn(u32) -> i32),
            count: symbol!("cuDeviceGetCount", unsafe extern "C" fn(*mut i32) -> i32),
            device: symbol!("cuDeviceGet", unsafe extern "C" fn(*mut Device, i32) -> i32),
            name: symbol!(
                "cuDeviceGetName",
                unsafe extern "C" fn(*mut c_char, i32, Device) -> i32
            ),
            pci_id: symbol!(
                "cuDeviceGetPCIBusId",
                unsafe extern "C" fn(*mut c_char, i32, Device) -> i32
            ),
            total: symbol!(
                "cuDeviceTotalMem_v2",
                unsafe extern "C" fn(*mut usize, Device) -> i32
            ),
            attribute: symbol!(
                "cuDeviceGetAttribute",
                unsafe extern "C" fn(*mut i32, i32, Device) -> i32
            ),
            mem_info: {
                let addr = driver_symbol(library.0, b"cuMemGetInfo_v2\0");
                if addr.is_null() {
                    None
                } else {
                    Some(unsafe {
                        core::mem::transmute::<
                            Handle,
                            unsafe extern "C" fn(*mut usize, *mut usize) -> i32,
                        >(addr)
                    })
                }
            },
            context_create: symbol!(
                "cuCtxCreate_v2",
                unsafe extern "C" fn(*mut Handle, u32, Device) -> i32
            ),
            context_set_current: {
                let addr = driver_symbol(library.0, b"cuCtxSetCurrent\0");
                if addr.is_null() {
                    None
                } else {
                    Some(unsafe {
                        core::mem::transmute::<Handle, unsafe extern "C" fn(Handle) -> i32>(addr)
                    })
                }
            },
            context_destroy: symbol!("cuCtxDestroy_v2", unsafe extern "C" fn(Handle) -> i32),
            module_load: symbol!(
                "cuModuleLoadData",
                unsafe extern "C" fn(*mut Handle, *const c_void) -> i32
            ),
            module_unload: symbol!("cuModuleUnload", unsafe extern "C" fn(Handle) -> i32),
            function: symbol!(
                "cuModuleGetFunction",
                unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> i32
            ),
            alloc: symbol!(
                "cuMemAlloc_v2",
                unsafe extern "C" fn(*mut Address, usize) -> i32
            ),
            free: symbol!("cuMemFree_v2", unsafe extern "C" fn(Address) -> i32),
            upload: symbol!(
                "cuMemcpyHtoD_v2",
                unsafe extern "C" fn(Address, *const c_void, usize) -> i32
            ),
            download: symbol!(
                "cuMemcpyDtoH_v2",
                unsafe extern "C" fn(*mut c_void, Address, usize) -> i32
            ),
            launch: symbol!(
                "cuLaunchKernel",
                unsafe extern "C" fn(
                    Handle,
                    u32,
                    u32,
                    u32,
                    u32,
                    u32,
                    u32,
                    u32,
                    Handle,
                    *mut *mut c_void,
                    *mut *mut c_void,
                ) -> i32
            ),
            sync: symbol!("cuCtxSynchronize", unsafe extern "C" fn() -> i32),
            _library: library,
        })
    }
    fn check(code: i32, operation: &str) -> Result<(), String> {
        if code == 0 {
            Ok(())
        } else {
            Err(format!("GPU {operation} failed ({code})"))
        }
    }
    fn check_current_capacity(&self, required: usize) -> Result<(), String> {
        if let Some(query) = self.mem_info {
            let (mut free, mut total) = (0usize, 0usize);
            // SAFETY: Called after creating the selected device context; output pointers are valid.
            Api::check(
                unsafe { query(&mut free, &mut total) },
                "memory pressure query",
            )?;
            if required > free {
                return Err(format!("GPU requires {required} bytes, {free} available"));
            }
        }
        Ok(())
    }
    fn check_launch_threads(&self, device: Device, threads: u32) -> Result<(), String> {
        let mut block = 0i32;
        let mut axis = 0i32;
        // SAFETY: Scalar outputs are valid; attribute 1 is max threads per block,
        // attribute 2 is max X dimension.
        unsafe {
            Api::check(
                (self.attribute)(&mut block, 1, device),
                "block thread limit",
            )?;
            Api::check((self.attribute)(&mut axis, 2, device), "block X limit")?;
        }
        if block < threads as i32 || axis < threads as i32 {
            return Err("GPU 256-thread launch unsupported by selected device".into());
        }
        Ok(())
    }
    fn devices(&self) -> Result<Vec<Device>, String> {
        // SAFETY: All pointers below refer to live stack values; driver is initialized first.
        unsafe {
            let mut count = 0;
            Self::check((self.count)(&mut count), "enumeration")?;
            if count < 1 {
                return Err("no visible GPU".into());
            }
            let mut devices = Vec::new();
            for ordinal in 0..count {
                let mut device = 0;
                if (self.device)(&mut device, ordinal) == 0 {
                    devices.push(device);
                }
            }
            if devices.is_empty() {
                return Err("no selectable GPU".into());
            }
            Ok(devices)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LinuxDriverFingerprint {
    cuda_visible: Option<OsString>,
    drm_cards: Vec<(String, Option<PathBuf>)>,
}

fn current_driver_fingerprint() -> LinuxDriverFingerprint {
    let mut drm_cards = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("card") && !name.contains('-') {
                let driver = std::fs::read_link(entry.path().join("device/driver")).ok();
                drm_cards.push((name, driver));
            }
        }
        drm_cards.sort_by(|a, b| a.0.cmp(&b.0));
    }
    LinuxDriverFingerprint {
        cuda_visible: std::env::var_os("CUDA_VISIBLE_DEVICES"),
        drm_cards,
    }
}

type VerifiedCacheEntry = (LinuxDriverFingerprint, Result<Vec<(Device, Option<u64>)>, String>);
static VERIFIED_CACHE: Mutex<Option<VerifiedCacheEntry>> = Mutex::new(None);
static METADATA_CACHE: Mutex<Option<(LinuxDriverFingerprint, Vec<DeviceInfo>)>> = Mutex::new(None);

// Reuse admission results across tiles while the host device/driver fingerprint
// is unchanged. Changes to CUDA_VISIBLE_DEVICES or /sys/class/drm invalidate
// the cache. Device loss is still reported by the current launch/readback.
fn verified_devices_with_free(api: &Api) -> Result<Vec<(Device, Option<u64>)>, String> {
    // SAFETY: Every open library needs initialization, even when admission
    // was established by an earlier handle. The driver accepts repeated calls.
    unsafe {
        Api::check((api.init)(0), "initialization")?;
    }
    let fp = current_driver_fingerprint();
    {
        let guard = VERIFIED_CACHE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((cached_fp, cached_result)) = guard.as_ref() {
            if *cached_fp == fp {
                return cached_result.clone();
            }
        }
    }
    let fresh = (|| {
        let mut verified = Vec::new();
        let mut failures = Vec::new();
        for device in api.devices()? {
            match verify_device(api, device) {
                Ok(free_bytes) => verified.push((device, free_bytes)),
                Err(error) => failures.push(format!("GPU {device}: {error}")),
            }
        }
        if verified.is_empty() {
            Err(failures.join("; "))
        } else {
            Ok(verified)
        }
    })();
    let mut guard = VERIFIED_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = Some((fp, fresh.clone()));
    // A verification pass may have changed device pressure. Cached identity
    // metadata must not retain a preceding free-memory observation.
    *METADATA_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    fresh
}

fn verified_devices(api: &Api) -> Result<Vec<Device>, String> {
    verified_devices_with_free(api).map(|entries| entries.into_iter().map(|(d, _)| d).collect())
}

fn invalidate_driver_caches() {
    super::invalidate_probe();
    *VERIFIED_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    *METADATA_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
}

fn select_device(
    api: &Api,
    devices: &[Device],
    pixels: &[f32],
    width: usize,
    height: usize,
) -> Result<Device, String> {
    if let Some(id) = super::JOB_DEVICE.with_borrow(|choice| choice.clone()) {
        let pci = id.strip_prefix("gpu:").ok_or("job did not select a GPU")?;
        return devices
            .iter()
            .copied()
            .find(|&device| {
                device_info(api, device, None)
                    .is_ok_and(|info| crate::accel::pci_bus_ids_match(&info.id, pci))
            })
            .ok_or_else(|| format!("selected device {id} unavailable"));
    }
    // Unreserved work retains content-based distribution. Admitted work must
    // supply JOB_DEVICE so the exact reserved heap executes every tile.
    let mut hash = (width as u64).wrapping_mul(0x9e3779b185ebca87) ^ height as u64;
    for value in pixels.iter().step_by((pixels.len() / 64).max(1)) {
        hash = hash.rotate_left(7) ^ value.to_bits() as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    devices
        .get((hash as usize) % devices.len())
        .copied()
        .ok_or_else(|| "no verified GPU".into())
}

fn readback_buffer(elements: usize) -> Result<Vec<f32>, String> {
    let mut values = Vec::new();
    values.try_reserve_exact(elements)
        .map_err(|_| "host readback allocation failed".to_owned())?;
    values.resize(elements, 0.0);
    Ok(values)
}

/// Storage layout of the two resampling phase buffers. The kernel is Linux
/// CUDA-only, so the layout check serves the Linux dispatch path alone.
#[cfg(target_os = "linux")]
fn resample_storage_bytes(
    pixels: usize,
    phase_weights: usize,
) -> Result<(usize, usize, usize), String> {
    let input = pixels.checked_mul(4).ok_or("GPU byte size overflow")?;
    let output = pixels
        .checked_mul(16)
        .ok_or("GPU output byte size overflow")?;
    let weights = phase_weights
        .checked_mul(4)
        .ok_or("GPU weight size overflow")?;
    input
        .checked_add(output)
        .and_then(|n| weights.checked_mul(2).and_then(|w| n.checked_add(w)))
        .ok_or("GPU storage size overflow")?;
    Ok((input, output, weights))
}

#[cfg(test)]
mod storage_tests {
    use super::classify_cuda_memory_observed;

    #[test]
    fn readback_overflow_is_local_and_recoverable() {
        assert!(super::readback_buffer(usize::MAX).is_err());
        assert_eq!(super::readback_buffer(3).unwrap(), [0.0; 3]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn resample_counts_both_phase_buffers_and_rejects_overflow() {
        let (input, output, weight) = super::resample_storage_bytes(4, 6).unwrap();
        assert_eq!((input, output, weight), (16, 64, 24));
        assert_eq!(input + output + 2 * weight, 128);
        assert!(super::resample_storage_bytes(usize::MAX / 4, 1).is_err());
        assert!(super::resample_storage_bytes(1, usize::MAX).is_err());
    }

    #[test]
    fn unknown_integration_never_spends_local_or_shared_budget() {
        assert_eq!(
            classify_cuda_memory_observed(8192, None, Some(4096)),
            (None, None, None, false)
        );
        assert_eq!(
            classify_cuda_memory_observed(8192, Some(false), Some(4096)),
            (Some(8192), None, Some(4096), false)
        );
    }
}

// Authored PTX implements the separable [1,6,1]² / 64 denoise with clamped edges.
// Each thread writes one pixel. The driver compiles this source for the selected device.
const DENOISE: &str = r#".version 6.0
.target sm_30
.address_size 64
.visible .entry denoise(
.param .u64 src, .param .u64 dst, .param .u32 width, .param .u32 height)
{
.reg .pred %p<4>;
.reg .b32 %r<30>;
.reg .b64 %rd<10>;
.reg .f32 %f<8>;
ld.param.u64 %rd1, [src]; ld.param.u64 %rd2, [dst];
ld.param.u32 %r1, [width]; ld.param.u32 %r2, [height];
mov.u32 %r3, %ctaid.x; mov.u32 %r4, %ntid.x; mov.u32 %r5, %tid.x;
mad.lo.u32 %r6, %r3, %r4, %r5;
mul.lo.u32 %r7, %r1, %r2; setp.ge.u32 %p1, %r6, %r7; @%p1 bra done;
div.u32 %r8, %r6, %r1; rem.u32 %r9, %r6, %r1;
mov.f32 %f1, 0f00000000; mov.s32 %r10, -1;
yloop:
add.s32 %r11, %r8, %r10; max.s32 %r11, %r11, 0;
sub.s32 %r12, %r2, 1; min.s32 %r11, %r11, %r12;
setp.eq.s32 %p2, %r10, 0; selp.f32 %f2, 0f40c00000, 0f3f800000, %p2;
mov.s32 %r13, -1;
xloop:
add.s32 %r14, %r9, %r13; max.s32 %r14, %r14, 0;
sub.s32 %r15, %r1, 1; min.s32 %r14, %r14, %r15;
setp.eq.s32 %p3, %r13, 0; selp.f32 %f3, 0f40c00000, 0f3f800000, %p3;
mad.lo.s32 %r16, %r11, %r1, %r14;
cvta.to.global.u64 %rd3, %rd1; mul.wide.u32 %rd4, %r16, 4; add.u64 %rd5, %rd3, %rd4;
ld.global.f32 %f4, [%rd5]; mul.f32 %f5, %f2, %f3;
mad.rn.f32 %f1, %f4, %f5, %f1;
add.s32 %r13, %r13, 1; setp.lt.s32 %p3, %r13, 2; @%p3 bra xloop;
add.s32 %r10, %r10, 1; setp.lt.s32 %p2, %r10, 2; @%p2 bra yloop;
mul.f32 %f1, %f1, 0f3c800000;
cvta.to.global.u64 %rd6, %rd2; mul.wide.u32 %rd7, %r6, 4; add.u64 %rd8, %rd6, %rd7;
st.global.f32 [%rd8], %f1;
done: ret;
}
"#;

#[cfg(target_os = "linux")]
pub(super) fn dispatch(
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<Vec<f32>, String> {
    let api = Api::open()?;
    let devices = verified_devices(&api)?;
    let device = select_device(&api, &devices, pixels, width, height)?;
    dispatch_on_device(&api, device, pixels, width, height, scale)
}

#[cfg(target_os = "linux")]
pub(super) fn dispatch_kernel(
    kernel: ResampleKernel,
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
    block_threads: u32,
) -> Result<(Vec<f32>, String), String> {
    let api = Api::open()?;
    let devices = verified_devices(&api)?;
    let device = select_device(&api, &devices, pixels, width, height)?;
    let label = device_info(&api, device, None)
        .map(|info| format!("CUDA ({})", info.name))
        .unwrap_or_else(|_| "CUDA".into());
    if scale == 1 {
        let out = dispatch_on_device(&api, device, pixels, width, height, 1)?;
        return Ok((out, label));
    }
    if scale != 2 {
        return Err("GPU kernel resampling supports scale 1 or 2; use CPU fallback".into());
    }
    let out = resample_2x_on_device(&api, device, kernel, pixels, width, height, block_threads)?;
    Ok((out, label))
}

#[cfg(target_os = "linux")]
fn resample_2x_on_device(
    api: &Api,
    device: Device,
    kernel: ResampleKernel,
    pixels: &[f32],
    width: usize,
    height: usize,
    block_threads: u32,
) -> Result<Vec<f32>, String> {
    if block_threads == 0 {
        return Err("empty driver block".into());
    }
    api.check_launch_threads(device, block_threads)?;
    let len = width
        .checked_mul(height)
        .filter(|n| *n == pixels.len() && *n > 0)
        .ok_or("invalid GPU tile dimensions")?;
    let mut width_u32 = u32::try_from(width).map_err(|_| "GPU tile width overflow")?;
    let mut height_u32 = u32::try_from(height).map_err(|_| "GPU tile height overflow")?;
    if width_u32
        .checked_mul(2)
        .is_none_or(|v| v > i32::MAX as u32)
        || height_u32
            .checked_mul(2)
            .is_none_or(|v| v > i32::MAX as u32)
    {
        return Err("GPU kernel coordinate range exceeded".into());
    }
    let output_len = len.checked_mul(4).ok_or("GPU output size overflow")?;
    let threads = u32::try_from(output_len).map_err(|_| "GPU tile too large")?;
    if threads > i32::MAX as u32 {
        return Err("GPU kernel index range exceeded".into());
    }
    let mut radius_u32 = interpolation::kernel_radius(kernel) as u32;
    let w_p0 = interpolation::kernel_phase_weights(kernel, 0, 2);
    let w_p1 = interpolation::kernel_phase_weights(kernel, 1, 2);
    if w_p0.len() != w_p1.len() {
        return Err("GPU phase weight shape mismatch".into());
    }
    let (bytes, output_bytes, w_bytes) = resample_storage_bytes(len, w_p0.len())?;
    let mut result_buf = readback_buffer(output_len)?;

    let mut context = null_mut();
    let mut module = null_mut();
    let mut input = 0;
    let mut output = 0;
    let mut d_w0 = 0;
    let mut d_w1 = 0;
    let outcome = (|| {
        // SAFETY: Driver objects are created in the current context; all transfers use bounded slices.
        unsafe {
            Api::check(
                (api.context_create)(&mut context, 0, device),
                "context creation",
            )?;
            api.check_current_capacity(
                bytes
                    .checked_add(output_bytes)
                    .and_then(|n| w_bytes.checked_mul(2).and_then(|w| n.checked_add(w)))
                    .ok_or("GPU storage size overflow")?,
            )?;
            let program =
                CString::new(RESAMPLE_2X).map_err(|_| "invalid resample kernel source")?;
            Api::check(
                (api.module_load)(&mut module, program.as_ptr().cast()),
                "resample kernel compilation",
            )?;
            let mut function = null_mut();
            Api::check(
                (api.function)(&mut function, module, c"resample_2x".as_ptr()),
                "resample kernel lookup",
            )?;
            Api::check((api.alloc)(&mut input, bytes), "input allocation")?;
            Api::check((api.alloc)(&mut output, output_bytes), "output allocation")?;
            Api::check((api.alloc)(&mut d_w0, w_bytes), "phase 0 weight allocation")?;
            Api::check((api.alloc)(&mut d_w1, w_bytes), "phase 1 weight allocation")?;
            Api::check((api.upload)(input, pixels.as_ptr().cast(), bytes), "upload")?;
            Api::check(
                (api.upload)(d_w0, w_p0.as_ptr().cast(), w_bytes),
                "phase 0 weight upload",
            )?;
            Api::check(
                (api.upload)(d_w1, w_p1.as_ptr().cast(), w_bytes),
                "phase 1 weight upload",
            )?;
            let mut args = [
                &mut input as *mut Address as *mut c_void,
                &mut output as *mut Address as *mut c_void,
                &mut d_w0 as *mut Address as *mut c_void,
                &mut d_w1 as *mut Address as *mut c_void,
                &mut width_u32 as *mut u32 as *mut c_void,
                &mut height_u32 as *mut u32 as *mut c_void,
                &mut radius_u32 as *mut u32 as *mut c_void,
            ];
            Api::check(
                (api.launch)(
                    function,
                    threads.div_ceil(block_threads),
                    1,
                    1,
                    block_threads,
                    1,
                    1,
                    0,
                    null_mut(),
                    args.as_mut_ptr(),
                    null_mut(),
                ),
                "resample dispatch",
            )?;
            Api::check((api.sync)(), "resample completion")?;
            Api::check(
                (api.download)(result_buf.as_mut_ptr().cast(), output, output_bytes),
                "resample readback",
            )?;
            if result_buf.iter().any(|v| !v.is_finite()) {
                return Err("GPU returned non-finite pixels".into());
            }
            Ok(result_buf)
        }
    })();
    // SAFETY: Each nonzero device address and non-null handle was created above and is owned here.
    unsafe {
        if d_w1 != 0 {
            (api.free)(d_w1);
        }
        if d_w0 != 0 {
            (api.free)(d_w0);
        }
        if output != 0 {
            (api.free)(output);
        }
        if input != 0 {
            (api.free)(input);
        }
        if !module.is_null() {
            (api.module_unload)(module);
        }
        if !context.is_null() {
            (api.context_destroy)(context);
        }
    }
    if outcome.is_err() {
        invalidate_driver_caches();
    }
    outcome
}

fn dispatch_on_device(
    api: &Api,
    device: Device,
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<Vec<f32>, String> {
    api.check_launch_threads(device, 256)?;
    if scale != 1 && scale != 2 {
        return Err("GPU scale unavailable; use CPU fallback".into());
    }
    let len = width
        .checked_mul(height)
        .filter(|n| *n == pixels.len() && *n > 0)
        .ok_or("invalid GPU tile dimensions")?;
    let mut width = u32::try_from(width).map_err(|_| "GPU tile width overflow")?;
    let mut height = u32::try_from(height).map_err(|_| "GPU tile height overflow")?;
    if width
        .checked_mul(scale as u32)
        .is_none_or(|v| v > i32::MAX as u32)
        || height
            .checked_mul(scale as u32)
            .is_none_or(|v| v > i32::MAX as u32)
    {
        return Err("GPU kernel coordinate range exceeded".into());
    }
    let output_len = len
        .checked_mul(scale)
        .and_then(|n| n.checked_mul(scale))
        .ok_or("GPU output size overflow")?;
    let threads = u32::try_from(output_len).map_err(|_| "GPU tile too large")?;
    if threads > i32::MAX as u32 {
        return Err("GPU kernel index range exceeded".into());
    }
    let bytes = len.checked_mul(4).ok_or("GPU byte size overflow")?;
    let output_bytes = output_len
        .checked_mul(4)
        .ok_or("GPU output byte size overflow")?;
    let mut context = null_mut();
    let mut module = null_mut();
    let mut input = 0;
    let mut output = 0;
    let result = (|| {
        // SAFETY: Driver objects are created in the current context; all transfers use bounded host slices.
        unsafe {
            Api::check(
                (api.context_create)(&mut context, 0, device),
                "context creation",
            )?;
            api.check_current_capacity(
                bytes
                    .checked_add(output_bytes)
                    .ok_or("GPU storage size overflow")?,
            )?;
            let program = CString::new(if scale == 1 { DENOISE } else { BICUBIC })
                .map_err(|_| "invalid kernel source")?;
            Api::check(
                (api.module_load)(&mut module, program.as_ptr().cast()),
                "kernel compilation",
            )?;
            let mut function = null_mut();
            Api::check(
                (api.function)(
                    &mut function,
                    module,
                    if scale == 1 { c"denoise" } else { c"bicubic" }.as_ptr(),
                ),
                "kernel lookup",
            )?;
            Api::check((api.alloc)(&mut input, bytes), "input allocation")?;
            Api::check((api.alloc)(&mut output, output_bytes), "output allocation")?;
            Api::check((api.upload)(input, pixels.as_ptr().cast(), bytes), "upload")?;
            let mut args = [
                &mut input as *mut Address as *mut c_void,
                &mut output as *mut Address as *mut c_void,
                &mut width as *mut u32 as *mut c_void,
                &mut height as *mut u32 as *mut c_void,
            ];
            Api::check(
                (api.launch)(
                    function,
                    threads.div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    null_mut(),
                    args.as_mut_ptr(),
                    null_mut(),
                ),
                "dispatch",
            )?;
            Api::check((api.sync)(), "completion")?;
            let mut result = readback_buffer(output_len)?;
            Api::check(
                (api.download)(result.as_mut_ptr().cast(), output, output_bytes),
                "readback",
            )?;
            if result.iter().any(|v| !v.is_finite()) {
                return Err("GPU returned non-finite pixels".into());
            }
            Ok(result)
        }
    })();
    // SAFETY: Each nonzero device address and non-null handle was created above and is owned here.
    unsafe {
        if output != 0 {
            (api.free)(output);
        }
        if input != 0 {
            (api.free)(input);
        }
        if !module.is_null() {
            (api.module_unload)(module);
        }
        if !context.is_null() {
            (api.context_destroy)(context);
        }
    }
    if result.is_err() {
        invalidate_driver_caches();
    }
    result
}

#[cfg(target_os = "linux")]
pub(super) fn probe() -> (Vec<DeviceInfo>, Result<String, String>) {
    let fp = current_driver_fingerprint();
    let measured = (|| {
        let api = Api::open()?;
        let mut devices = Vec::new();
        for (device, _) in verified_devices_with_free(&api)? {
            let free_bytes = query_free_vram_in_context(&api, device);
            if let Ok(info) = device_info(&api, device, free_bytes) {
                devices.push(info);
            }
        }
        if devices.is_empty() {
            return Err("verified GPU identity unavailable".into());
        }
        Ok(devices)
    })();
    match measured {
        Ok(devices) => {
            let mut guard = METADATA_CACHE
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = Some((
                fp,
                devices
                    .iter()
                    .cloned()
                    .map(|mut info| {
                        info.available_bytes = None;
                        info
                    })
                    .collect(),
            ));
            (devices, Ok("GPU kernels verified by readback".into()))
        }
        Err(error) => (Vec::new(), Err(error)),
    }
}

/// Lightweight, context-free GPU metadata query cached behind the host
/// hardware fingerprint. Never creates CUDA contexts, compiles PTX, or
/// launches verification kernels.
#[cfg(target_os = "linux")]
pub(super) fn measure_devices() -> Vec<DeviceInfo> {
    let fp = current_driver_fingerprint();
    {
        let guard = METADATA_CACHE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((cached_fp, cached_devices)) = guard.as_ref() {
            if *cached_fp == fp {
                return cached_devices.clone();
            }
        }
    }
    let devices = (|| -> Result<Vec<DeviceInfo>, String> {
        let api = Api::open()?;
        // SAFETY: Driver initialization is context-free and idempotent.
        unsafe {
            Api::check((api.init)(0), "initialization")?;
        }
        let mut out = Vec::new();
        for device in api.devices()? {
            // Context-free metadata has no live free-memory observation.
            if let Ok(info) = device_info(&api, device, None) {
                out.push(info);
            }
        }
        Ok(out)
    })()
    .unwrap_or_default();
    let mut guard = METADATA_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = Some((fp, devices.clone()));
    devices
}

/// Observe current device pressure independently of cached identity metadata.
/// A failed context query remains unknown, never interpreted as all memory free.
pub(crate) fn measure_devices_fresh() -> Vec<DeviceInfo> {
    let Ok(api) = Api::open() else {
        return Vec::new();
    };
    // SAFETY: Driver initialization is context-free and idempotent.
    if unsafe { Api::check((api.init)(0), "initialization") }.is_err() {
        return Vec::new();
    }
    let Ok(devices) = api.devices() else {
        return Vec::new();
    };
    devices
        .into_iter()
        .filter_map(|device| {
            let free = query_free_vram_in_context(&api, device);
            device_info(&api, device, free).ok()
        })
        .collect()
}

/// Classify a CUDA device's total memory into discrete vs unified/coherent
/// fields based on `CU_DEVICE_ATTRIBUTE_INTEGRATED` (`18`).
pub(crate) fn classify_cuda_memory(
    total_bytes: u64,
    integrated: bool,
    free_bytes: Option<u64>,
) -> (Option<u64>, Option<u64>, Option<u64>, bool) {
    if integrated {
        (None, Some(total_bytes), None, true)
    } else {
        (
            Some(total_bytes),
            None,
            free_bytes.map(|free| free.min(total_bytes)),
            false,
        )
    }
}

fn classify_cuda_memory_observed(
    total_bytes: u64,
    integrated: Option<bool>,
    free_bytes: Option<u64>,
) -> (Option<u64>, Option<u64>, Option<u64>, bool) {
    match integrated {
        Some(integrated) => classify_cuda_memory(total_bytes, integrated, free_bytes),
        None => (None, None, None, false),
    }
}

fn device_info(api: &Api, device: Device, free_bytes: Option<u64>) -> Result<DeviceInfo, String> {
    let mut name = [0 as c_char; 256];
    let mut pci_id = [0 as c_char; 32];
    let mut total = 0usize;
    // CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X = 2, MAX_BLOCK_DIM_Y = 3,
    // MAX_BLOCK_DIM_Z = 4; CU_DEVICE_ATTRIBUTE_INTEGRATED = 18.
    let mut block_dims = [0i32; 3];
    let mut integrated = 0i32;
    let integration_known;
    // SAFETY: Driver writes within the fixed buffer and scalar outputs.
    unsafe {
        Api::check(
            (api.name)(name.as_mut_ptr(), name.len() as i32, device),
            "device name",
        )?;
        Api::check((api.total)(&mut total, device), "memory query")?;
        Api::check(
            (api.pci_id)(pci_id.as_mut_ptr(), pci_id.len() as i32, device),
            "PCI identity",
        )?;
        for (extent, attribute) in block_dims.iter_mut().zip([2i32, 3, 4]) {
            // A failed or negative figure leaves the axis unmeasured,
            // recorded as zero rather than guessed.
            if (api.attribute)(extent, attribute, device) != 0 || *extent < 0 {
                *extent = 0;
            }
        }
        integration_known = (api.attribute)(&mut integrated, 18, device) == 0;
    }
    name[name.len() - 1] = 0;
    pci_id[pci_id.len() - 1] = 0;
    // SAFETY: The final byte above guarantees termination within the buffer.
    let name = unsafe { CStr::from_ptr(name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    // SAFETY: The final byte above guarantees termination within the buffer.
    let id = unsafe { CStr::from_ptr(pci_id.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    let (dedicated_bytes, shared_bytes, available_bytes, unified) = classify_cuda_memory_observed(
        total as u64,
        integration_known.then_some(integrated != 0),
        free_bytes,
    );
    Ok(DeviceInfo {
        name,
        id,
        backend: "gpu".into(),
        dedicated_bytes,
        shared_bytes,
        available_bytes,
        unified,
        vector_bytes: 0,
        workgroup: (
            block_dims[0] as u32,
            block_dims[1] as u32,
            block_dims[2] as u32,
        ),
    })
}

fn query_free_vram_in_context(api: &Api, device: Device) -> Option<u64> {
    let mem_info = api.mem_info?;
    let mut context = null_mut();
    let mut free = 0usize;
    let mut total = 0usize;
    let ok = unsafe {
        if (api.context_create)(&mut context, 0, device) != 0 || context.is_null() {
            return None;
        }
        let status = mem_info(&mut free, &mut total);
        let _ = (api.context_destroy)(context);
        status == 0
    };
    ok.then_some(free as u64)
}

fn verify_device(api: &Api, device: Device) -> Result<Option<u64>, String> {
    let mut impulse = [0.0f32; 25];
    impulse[18] = 1.0;
    let result = dispatch_on_device(api, device, &impulse, 5, 5, 1)?;
    if (result[12] - 0.015625).abs() > 0.01 || (result[18] - 0.5625).abs() > 0.02 {
        return Err("GPU readback failed impulse verification".into());
    }
    let enlarged = dispatch_on_device(api, device, &[1.0; 4], 2, 2, 2)?;
    if enlarged.len() != 16 || enlarged.iter().any(|v| (v - 1.0).abs() > 0.001) {
        return Err("GPU bicubic readback failed constant preservation".into());
    }
    let mut source = [0.0f32; 25];
    source[12] = 1.0;
    let enlarged = dispatch_on_device(api, device, &source, 5, 5, 2)?;
    if enlarged.len() != 100
        || (enlarged[44] - 0.75201416).abs() > 0.001
        || (enlarged[45] - 0.75201416).abs() > 0.001
        || (enlarged[43] - 0.19647217).abs() > 0.001
        || (enlarged[54] - 0.75201416).abs() > 0.001
    {
        return Err("GPU bicubic readback failed impulse phases".into());
    }
    let mut weights = [0.0f32; 9];
    weights[4] = 2.0;
    let filtered = convolve_on_device(api, device, &[1.0, 2.0, 3.0, 4.0], 2, 2, 1, 1, &weights)?;
    if filtered.len() != 4
        || filtered
            .iter()
            .zip([2.0, 4.0, 6.0, 8.0])
            .any(|(a, b)| (a - b).abs() > 0.001)
    {
        return Err("GPU convolution readback failed coefficient verification".into());
    }
    Ok(query_free_vram_in_context(api, device))
}

#[cfg(target_os = "linux")]
pub(super) fn convolve(
    pixels: &[f32],
    width: usize,
    height: usize,
    input_channels: usize,
    output_channels: usize,
    weights: &[f32],
) -> Result<Vec<f32>, String> {
    let api = Api::open()?;
    let devices = verified_devices(&api)?;
    let device = select_device(&api, &devices, pixels, width, height)?;
    convolve_on_device(
        &api,
        device,
        pixels,
        width,
        height,
        input_channels,
        output_channels,
        weights,
    )
}

fn convolve_on_device(
    api: &Api,
    device: Device,
    pixels: &[f32],
    width: usize,
    height: usize,
    input_channels: usize,
    output_channels: usize,
    weights: &[f32],
) -> Result<Vec<f32>, String> {
    let plane = width
        .checked_mul(height)
        .ok_or("convolution plane overflow")?;
    let input_len = plane
        .checked_mul(input_channels)
        .ok_or("convolution input overflow")?;
    let output_len = plane
        .checked_mul(output_channels)
        .ok_or("convolution output overflow")?;
    let weight_len = input_channels
        .checked_mul(output_channels)
        .and_then(|n| n.checked_mul(9))
        .ok_or("convolution weight overflow")?;
    if plane == 0
        || input_channels == 0
        || output_channels == 0
        || pixels.len() != input_len
        || weights.len() != weight_len
    {
        return Err("convolution shape mismatch".into());
    }
    let mut width = u32::try_from(width).map_err(|_| "GPU width overflow")?;
    let mut height = u32::try_from(height).map_err(|_| "GPU height overflow")?;
    let mut input_channels = u32::try_from(input_channels).map_err(|_| "GPU channel overflow")?;
    let mut output_channels = u32::try_from(output_channels).map_err(|_| "GPU channel overflow")?;
    let threads = u32::try_from(output_len).map_err(|_| "GPU output count overflow")?;
    if width > i32::MAX as u32
        || height > i32::MAX as u32
        || input_len > i32::MAX as usize
        || output_len > i32::MAX as usize
        || weight_len > i32::MAX as usize
    {
        return Err("GPU convolution kernel index range exceeded".into());
    }
    let input_bytes = input_len.checked_mul(4).ok_or("GPU input bytes overflow")?;
    let output_bytes = output_len
        .checked_mul(4)
        .ok_or("GPU output bytes overflow")?;
    let weight_bytes = weight_len
        .checked_mul(4)
        .ok_or("GPU weight bytes overflow")?;
    let mut context = null_mut();
    let mut module = null_mut();
    let mut input = 0;
    let mut output = 0;
    let mut coefficients = 0;
    let result = (|| {
        // SAFETY: The context owns all device allocations; pointers refer to bounded live slices.
        unsafe {
            Api::check(
                (api.context_create)(&mut context, 0, device),
                "context creation",
            )?;
            api.check_current_capacity(
                input_bytes
                    .checked_add(output_bytes)
                    .and_then(|n| n.checked_add(weight_bytes))
                    .ok_or("GPU convolution storage overflow")?,
            )?;
            let program = CString::new(CONVOLUTION).map_err(|_| "invalid kernel source")?;
            Api::check(
                (api.module_load)(&mut module, program.as_ptr().cast()),
                "kernel compilation",
            )?;
            let mut function = null_mut();
            Api::check(
                (api.function)(&mut function, module, c"convolution".as_ptr()),
                "kernel lookup",
            )?;
            Api::check((api.alloc)(&mut input, input_bytes), "input allocation")?;
            Api::check((api.alloc)(&mut output, output_bytes), "output allocation")?;
            Api::check(
                (api.alloc)(&mut coefficients, weight_bytes),
                "weight allocation",
            )?;
            Api::check(
                (api.upload)(input, pixels.as_ptr().cast(), input_bytes),
                "input upload",
            )?;
            Api::check(
                (api.upload)(coefficients, weights.as_ptr().cast(), weight_bytes),
                "weight upload",
            )?;
            let mut args = [
                &mut input as *mut Address as *mut c_void,
                &mut output as *mut Address as *mut c_void,
                &mut coefficients as *mut Address as *mut c_void,
                &mut width as *mut u32 as *mut c_void,
                &mut height as *mut u32 as *mut c_void,
                &mut input_channels as *mut u32 as *mut c_void,
                &mut output_channels as *mut u32 as *mut c_void,
            ];
            Api::check(
                (api.launch)(
                    function,
                    threads.div_ceil(256),
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    null_mut(),
                    args.as_mut_ptr(),
                    null_mut(),
                ),
                "convolution dispatch",
            )?;
            Api::check((api.sync)(), "convolution completion")?;
            let mut result = readback_buffer(output_len)?;
            Api::check(
                (api.download)(result.as_mut_ptr().cast(), output, output_bytes),
                "convolution readback",
            )?;
            if result.iter().any(|v| !v.is_finite()) {
                return Err("GPU returned non-finite convolution".into());
            }
            Ok(result)
        }
    })();
    // SAFETY: Each nonzero address and non-null handle was created above and is released once.
    unsafe {
        if coefficients != 0 {
            (api.free)(coefficients);
        }
        if output != 0 {
            (api.free)(output);
        }
        if input != 0 {
            (api.free)(input);
        }
        if !module.is_null() {
            (api.module_unload)(module);
        }
        if !context.is_null() {
            (api.context_destroy)(context);
        }
    }
    result
}

// Separable 2× resampling kernel for Nearest, Bilinear, Bicubic, and Lanczos3
// with clamp-to-edge borders and caller-supplied phase-0 / phase-1 tap weights.
#[cfg(target_os = "linux")]
const RESAMPLE_2X: &str = r#".version 6.0
.target sm_30
.address_size 64
.visible .entry resample_2x(
.param .u64 src, .param .u64 dst, .param .u64 w_p0, .param .u64 w_p1,
.param .u32 width, .param .u32 height, .param .u32 radius)
{
.reg .pred %p<6>;
.reg .b32 %r<32>;
.reg .b64 %rd<14>;
.reg .f32 %f<8>;
ld.param.u64 %rd1,[src]; ld.param.u64 %rd2,[dst];
ld.param.u64 %rd3,[w_p0]; ld.param.u64 %rd4,[w_p1];
ld.param.u32 %r1,[width]; ld.param.u32 %r2,[height]; ld.param.u32 %r3,[radius];
mov.u32 %r4,%ctaid.x; mov.u32 %r5,%ntid.x; mov.u32 %r6,%tid.x;
mad.lo.u32 %r7,%r4,%r5,%r6;
mul.lo.u32 %r8,%r1,%r2; shl.b32 %r8,%r8,2;
setp.ge.u32 %p1,%r7,%r8; @%p1 bra done;
shl.b32 %r9,%r1,1; div.u32 %r10,%r7,%r9; rem.u32 %r11,%r7,%r9;
shr.u32 %r12,%r11,1; shr.u32 %r13,%r10,1;
and.b32 %r14,%r11,1; and.b32 %r15,%r10,1;
setp.eq.u32 %p2,%r14,0; selp.u64 %rd5,%rd3,%rd4,%p2;
setp.eq.u32 %p3,%r15,0; selp.u64 %rd6,%rd3,%rd4,%p3;
shl.b32 %r16,%r3,1; add.u32 %r16,%r16,1;
sub.s32 %r17,%r1,1; sub.s32 %r18,%r2,1;
mov.f32 %f1,0f00000000;
mov.u32 %r19,0;
yloop:
mul.wide.u32 %rd7,%r19,4; add.u64 %rd8,%rd6,%rd7;
ld.global.f32 %f2,[%rd8];
add.s32 %r20,%r13,%r19; sub.s32 %r20,%r20,%r3;
max.s32 %r20,%r20,0; min.s32 %r20,%r20,%r18;
mov.f32 %f3,0f00000000;
mov.u32 %r21,0;
xloop:
mul.wide.u32 %rd9,%r21,4; add.u64 %rd10,%rd5,%rd9;
ld.global.f32 %f4,[%rd10];
add.s32 %r22,%r12,%r21; sub.s32 %r22,%r22,%r3;
max.s32 %r22,%r22,0; min.s32 %r22,%r22,%r17;
mad.lo.s32 %r23,%r20,%r1,%r22;
mul.wide.u32 %rd11,%r23,4; add.u64 %rd12,%rd1,%rd11;
ld.global.f32 %f5,[%rd12];
mad.rn.f32 %f3,%f5,%f4,%f3;
add.u32 %r21,%r21,1; setp.lt.u32 %p4,%r21,%r16; @%p4 bra xloop;
mad.rn.f32 %f1,%f3,%f2,%f1;
add.u32 %r19,%r19,1; setp.lt.u32 %p5,%r19,%r16; @%p5 bra yloop;
mul.wide.u32 %rd11,%r7,4; add.u64 %rd12,%rd2,%rd11;
st.global.f32 [%rd12],%f1;
done: ret;
}
"#;

// Two fractional phases of Catmull-Rom at half-pixel aligned 2× output.
const BICUBIC: &str = r#".version 6.0
.target sm_30
.address_size 64
.visible .entry bicubic(
.param .u64 src, .param .u64 dst, .param .u32 width, .param .u32 height)
{
.reg .pred %p<8>;
.reg .b32 %r<40>;
.reg .b64 %rd<10>;
.reg .f32 %f<12>;
ld.param.u64 %rd1,[src]; ld.param.u64 %rd2,[dst];
ld.param.u32 %r1,[width]; ld.param.u32 %r2,[height];
mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x;
mad.lo.u32 %r6,%r3,%r4,%r5;
mul.lo.u32 %r7,%r1,%r2; mul.lo.u32 %r7,%r7,4;
setp.ge.u32 %p1,%r6,%r7; @%p1 bra done;
mul.lo.u32 %r8,%r1,2; div.u32 %r9,%r6,%r8; rem.u32 %r10,%r6,%r8;
shr.u32 %r11,%r10,1; shr.u32 %r12,%r9,1;
and.b32 %r13,%r10,1; and.b32 %r14,%r9,1;
setp.eq.u32 %p2,%r13,0; setp.eq.u32 %p3,%r14,0;
sub.s32 %r11,%r11,1; @!%p2 add.s32 %r11,%r11,1;
sub.s32 %r12,%r12,1; @!%p3 add.s32 %r12,%r12,1;
mov.f32 %f1,0f00000000;
mov.s32 %r15,0;
yloop:
setp.eq.s32 %p4,%r15,0; @%p4 mov.f32 %f2,0fbd900000;
setp.eq.s32 %p4,%r15,1; @%p4 mov.f32 %f2,0f3f5e0000;
setp.eq.s32 %p4,%r15,2; @%p4 mov.f32 %f2,0f3e680000;
setp.eq.s32 %p4,%r15,3; @%p4 mov.f32 %f2,0fbcc00000;
@!%p3 bra yready;
setp.eq.s32 %p4,%r15,0; @%p4 mov.f32 %f2,0fbcc00000;
setp.eq.s32 %p4,%r15,1; @%p4 mov.f32 %f2,0f3e680000;
setp.eq.s32 %p4,%r15,2; @%p4 mov.f32 %f2,0f3f5e0000;
setp.eq.s32 %p4,%r15,3; @%p4 mov.f32 %f2,0fbd900000;
yready:
add.s32 %r16,%r12,%r15; sub.s32 %r16,%r16,1;
max.s32 %r16,%r16,0; sub.s32 %r17,%r2,1; min.s32 %r16,%r16,%r17;
mov.s32 %r18,0;
xloop:
setp.eq.s32 %p4,%r18,0; @%p4 mov.f32 %f3,0fbd900000;
setp.eq.s32 %p4,%r18,1; @%p4 mov.f32 %f3,0f3f5e0000;
setp.eq.s32 %p4,%r18,2; @%p4 mov.f32 %f3,0f3e680000;
setp.eq.s32 %p4,%r18,3; @%p4 mov.f32 %f3,0fbcc00000;
@!%p2 bra xready;
setp.eq.s32 %p4,%r18,0; @%p4 mov.f32 %f3,0fbcc00000;
setp.eq.s32 %p4,%r18,1; @%p4 mov.f32 %f3,0f3e680000;
setp.eq.s32 %p4,%r18,2; @%p4 mov.f32 %f3,0f3f5e0000;
setp.eq.s32 %p4,%r18,3; @%p4 mov.f32 %f3,0fbd900000;
xready:
add.s32 %r19,%r11,%r18; sub.s32 %r19,%r19,1;
max.s32 %r19,%r19,0; sub.s32 %r20,%r1,1; min.s32 %r19,%r19,%r20;
mad.lo.s32 %r21,%r16,%r1,%r19;
mul.wide.u32 %rd3,%r21,4; add.u64 %rd4,%rd1,%rd3;
ld.global.f32 %f4,[%rd4]; mul.f32 %f5,%f2,%f3;
mad.rn.f32 %f1,%f4,%f5,%f1;
add.s32 %r18,%r18,1; setp.lt.s32 %p5,%r18,4; @%p5 bra xloop;
add.s32 %r15,%r15,1; setp.lt.s32 %p5,%r15,4; @%p5 bra yloop;
mul.wide.u32 %rd5,%r6,4; add.u64 %rd6,%rd2,%rd5;
st.global.f32 [%rd6],%f1;
done: ret;
}
"#;

const CONVOLUTION: &str = r#".version 6.0
.target sm_30
.address_size 64
.visible .entry convolution(
.param .u64 src, .param .u64 dst, .param .u64 weights,
.param .u32 width, .param .u32 height, .param .u32 input_channels,
.param .u32 output_channels)
{
.reg .pred %p<6>;
.reg .b32 %r<40>;
.reg .b64 %rd<10>;
.reg .f32 %f<5>;
ld.param.u64 %rd1,[src]; ld.param.u64 %rd2,[dst]; ld.param.u64 %rd3,[weights];
ld.param.u32 %r1,[width]; ld.param.u32 %r2,[height];
ld.param.u32 %r3,[input_channels]; ld.param.u32 %r4,[output_channels];
mov.u32 %r5,%ctaid.x; mov.u32 %r6,%ntid.x; mov.u32 %r7,%tid.x;
mad.lo.u32 %r8,%r5,%r6,%r7;
mul.lo.u32 %r9,%r1,%r2; mul.lo.u32 %r10,%r9,%r4;
setp.ge.u32 %p1,%r8,%r10; @%p1 bra done;
div.u32 %r11,%r8,%r9; rem.u32 %r12,%r8,%r9;
div.u32 %r13,%r12,%r1; rem.u32 %r14,%r12,%r1;
mov.f32 %f1,0f00000000; mov.u32 %r15,0;
cloop:
mov.s32 %r16,-1;
yloop:
add.s32 %r17,%r13,%r16; setp.lt.s32 %p2,%r17,0; @%p2 bra ynext;
setp.ge.s32 %p2,%r17,%r2; @%p2 bra ynext;
mov.s32 %r18,-1;
xloop:
add.s32 %r19,%r14,%r18; setp.lt.s32 %p3,%r19,0; @%p3 bra xnext;
setp.ge.s32 %p3,%r19,%r1; @%p3 bra xnext;
mul.lo.u32 %r20,%r15,%r9; mad.lo.s32 %r20,%r17,%r1,%r20;
add.s32 %r20,%r20,%r19;
mul.wide.u32 %rd4,%r20,4; add.u64 %rd5,%rd1,%rd4;
ld.global.f32 %f2,[%rd5];
mad.lo.u32 %r21,%r11,%r3,%r15; mul.lo.u32 %r21,%r21,9;
add.s32 %r22,%r16,1; mad.lo.u32 %r21,%r22,3,%r21;
add.s32 %r22,%r18,1; add.u32 %r21,%r21,%r22;
mul.wide.u32 %rd6,%r21,4; add.u64 %rd7,%rd3,%rd6;
ld.global.f32 %f3,[%rd7]; mad.rn.f32 %f1,%f2,%f3,%f1;
xnext:
add.s32 %r18,%r18,1; setp.lt.s32 %p4,%r18,2; @%p4 bra xloop;
ynext:
add.s32 %r16,%r16,1; setp.lt.s32 %p4,%r16,2; @%p4 bra yloop;
add.u32 %r15,%r15,1; setp.lt.u32 %p4,%r15,%r3; @%p4 bra cloop;
mul.wide.u32 %rd8,%r8,4; add.u64 %rd9,%rd2,%rd8;
st.global.f32 [%rd9],%f1;
done: ret;
}
"#;

// Forward-compatible PTX (sm_50+) shared-memory tiled (16x16 + 1px halo = 18x18)
// fused 3x3 zero-padded convolution + bias + optional per-channel PReLU.
// Cuts global VRAM reads by 9x with zero div/rem in the inner loop and
// JIT-compiles on NVIDIA RTX 3090 (sm_86), RTX 4090 (sm_89), RTX 5090 (sm_120),
// and future GPUs.
#[cfg(target_os = "linux")]
const CONV3X3_BIAS_PRELU: &str = r#".version 6.4
.target sm_50
.address_size 64
.visible .entry conv3x3_bias_prelu(
.param .u64 src, .param .u64 dst, .param .u64 weights,
.param .u64 bias, .param .u64 prelu,
.param .u32 width, .param .u32 height,
.param .u32 input_channels, .param .u32 output_channels,
.param .u32 has_prelu, .param .u32 prelu_per_channel)
{
.shared .align 4 .f32 tile[324];
.reg .pred %p<8>;
.reg .b32 %r<36>;
.reg .b64 %rd<16>;
.reg .f32 %f<20>;
ld.param.u64 %rd1,[src]; ld.param.u64 %rd2,[dst]; ld.param.u64 %rd3,[weights];
ld.param.u64 %rd10,[bias]; ld.param.u64 %rd11,[prelu];
ld.param.u32 %r1,[width]; ld.param.u32 %r2,[height];
ld.param.u32 %r3,[input_channels]; ld.param.u32 %r4,[output_channels];
ld.param.u32 %r25,[has_prelu]; ld.param.u32 %r26,[prelu_per_channel];
mov.u32 %r5,%tid.x; mov.u32 %r6,%tid.y;
mov.u32 %r7,%ctaid.x; shl.b32 %r7,%r7,4;
mov.u32 %r8,%ctaid.y; shl.b32 %r8,%r8,4;
mov.u32 %r9,%ctaid.z;
setp.ge.u32 %p1,%r9,%r4; @%p1 bra done;
add.u32 %r10,%r7,%r5;
add.u32 %r11,%r8,%r6;
shl.b32 %r12,%r6,4; add.u32 %r12,%r12,%r5;
mul.lo.u32 %r13,%r1,%r2;
mul.wide.u32 %rd12,%r9,4; add.u64 %rd13,%rd10,%rd12;
ld.global.f32 %f0,[%rd13];
mov.u32 %r14,0;
cloop:
mul.lo.u32 %r15,%r14,%r13; mul.wide.u32 %rd4,%r15,4; add.u64 %rd14,%rd1,%rd4;
mov.u32 %r16,%r12;
load_loop:
setp.ge.u32 %p1,%r16,324; @%p1 bra load_done;
div.u32 %r17,%r16,18; rem.u32 %r18,%r16,18;
add.s32 %r19,%r8,%r17; sub.s32 %r19,%r19,1;
add.s32 %r20,%r7,%r18; sub.s32 %r20,%r20,1;
mov.f32 %f1,0f00000000;
setp.lt.s32 %p2,%r19,0; @%p2 bra store_tile;
setp.ge.s32 %p2,%r19,%r2; @%p2 bra store_tile;
setp.lt.s32 %p2,%r20,0; @%p2 bra store_tile;
setp.ge.s32 %p2,%r20,%r1; @%p2 bra store_tile;
mad.lo.s32 %r21,%r19,%r1,%r20;
mul.wide.u32 %rd5,%r21,4; add.u64 %rd6,%rd14,%rd5;
ld.global.f32 %f1,[%rd6];
store_tile:
mov.u64 %rd7,tile; mul.wide.u32 %rd8,%r16,4; add.u64 %rd7,%rd7,%rd8;
st.shared.f32 [%rd7],%f1;
add.u32 %r16,%r16,256;
bra load_loop;
load_done:
bar.sync 0;
mad.lo.u32 %r23,%r9,%r3,%r14; mul.lo.u32 %r23,%r23,9;
mul.wide.u32 %rd5,%r23,4; add.u64 %rd6,%rd3,%rd5;
ld.global.f32 %f10,[%rd6+0];
ld.global.f32 %f11,[%rd6+4];
ld.global.f32 %f12,[%rd6+8];
ld.global.f32 %f13,[%rd6+12];
ld.global.f32 %f14,[%rd6+16];
ld.global.f32 %f15,[%rd6+20];
ld.global.f32 %f16,[%rd6+24];
ld.global.f32 %f17,[%rd6+28];
ld.global.f32 %f18,[%rd6+32];
mad.lo.u32 %r24,%r6,18,%r5;
mov.u64 %rd7,tile; mul.wide.u32 %rd8,%r24,4; add.u64 %rd7,%rd7,%rd8;
ld.shared.f32 %f2,[%rd7+0];   fma.rn.f32 %f0,%f2,%f10,%f0;
ld.shared.f32 %f2,[%rd7+4];   fma.rn.f32 %f0,%f2,%f11,%f0;
ld.shared.f32 %f2,[%rd7+8];   fma.rn.f32 %f0,%f2,%f12,%f0;
ld.shared.f32 %f2,[%rd7+72];  fma.rn.f32 %f0,%f2,%f13,%f0;
ld.shared.f32 %f2,[%rd7+76];  fma.rn.f32 %f0,%f2,%f14,%f0;
ld.shared.f32 %f2,[%rd7+80];  fma.rn.f32 %f0,%f2,%f15,%f0;
ld.shared.f32 %f2,[%rd7+144]; fma.rn.f32 %f0,%f2,%f16,%f0;
ld.shared.f32 %f2,[%rd7+148]; fma.rn.f32 %f0,%f2,%f17,%f0;
ld.shared.f32 %f2,[%rd7+152]; fma.rn.f32 %f0,%f2,%f18,%f0;
bar.sync 0;
add.u32 %r14,%r14,1; setp.lt.u32 %p3,%r14,%r3; @%p3 bra cloop;
setp.ge.u32 %p4,%r10,%r1; @%p4 bra done;
setp.ge.u32 %p4,%r11,%r2; @%p4 bra done;
setp.eq.u32 %p5,%r25,0; @%p5 bra store;
setp.ge.f32 %p6,%f0,0f00000000; @%p6 bra store;
setp.eq.u32 %p7,%r26,0;
selp.u32 %r27,0,%r9,%p7;
mul.wide.u32 %rd14,%r27,4; add.u64 %rd15,%rd11,%rd14;
ld.global.f32 %f4,[%rd15];
mul.f32 %f0,%f0,%f4;
store:
mad.lo.u32 %r28,%r9,%r13,%r10;
mad.lo.u32 %r28,%r11,%r1,%r28;
mul.wide.u32 %rd8,%r28,4; add.u64 %rd9,%rd2,%rd8;
st.global.f32 [%rd9],%f0;
done: ret;
}
"#;

#[cfg(target_os = "linux")]
struct CachedCudaLayer {
    weights: Address,
    bias: Address,
    prelu: Address,
    in_channels: u32,
    out_channels: u32,
    has_prelu: u32,
    prelu_per_channel: u32,
}

#[cfg(target_os = "linux")]
struct CachedCudaModel {
    api: Api,
    device: Device,
    context: Handle,
    module: Handle,
    kernel: Handle,
    model_key: [u64; 2],
    layers: Vec<CachedCudaLayer>,
    buf_a: Address,
    buf_b: Address,
    buf_bytes: usize,
}

// SAFETY: Access to CachedCudaModel is serialized behind CUDA_MODEL_CACHE Mutex,
// and `cuCtxSetCurrent` binds the context to the executing thread before every
// CUDA driver call.
#[cfg(target_os = "linux")]
unsafe impl Send for CachedCudaModel {}

#[cfg(target_os = "linux")]
impl Drop for CachedCudaModel {
    fn drop(&mut self) {
        unsafe {
            if let Some(set_ctx) = self.api.context_set_current {
                let _ = set_ctx(self.context);
            }
            if self.buf_a != 0 {
                let _ = (self.api.free)(self.buf_a);
            }
            if self.buf_b != 0 {
                let _ = (self.api.free)(self.buf_b);
            }
            for layer in &self.layers {
                if layer.weights != 0 {
                    let _ = (self.api.free)(layer.weights);
                }
                if layer.bias != 0 {
                    let _ = (self.api.free)(layer.bias);
                }
                if layer.prelu != 0 {
                    let _ = (self.api.free)(layer.prelu);
                }
            }
            if !self.module.is_null() {
                let _ = (self.api.module_unload)(self.module);
            }
            if !self.context.is_null() {
                let _ = (self.api.context_destroy)(self.context);
            }
        }
    }
}

// Per-device cache map so multi-GPU rigs (e.g. dual RTX 3090 / 4090 / 5090)
// keep each GPU's weights and ping-pong VRAM resident concurrently with zero
// cross-GPU mutex contention.
#[cfg(target_os = "linux")]
type CudaDeviceSlot = std::sync::Arc<std::sync::Mutex<Option<CachedCudaModel>>>;
#[cfg(target_os = "linux")]
static CUDA_MODEL_CACHE: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<Device, CudaDeviceSlot>>,
> = std::sync::OnceLock::new();

#[cfg(target_os = "linux")]
fn cuda_device_slot(device: Device) -> Result<CudaDeviceSlot, String> {
    let mut map = CUDA_MODEL_CACHE
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
        .lock()
        .map_err(|_| "CUDA model cache lock poisoned")?;
    Ok(std::sync::Arc::clone(
        map.entry(device)
            .or_insert_with(|| std::sync::Arc::new(std::sync::Mutex::new(None))),
    ))
}

#[cfg(target_os = "linux")]
impl CachedCudaModel {
    fn open(
        device: Device,
        layers: &[super::ModelLayer<'_>],
        model_key: [u64; 2],
    ) -> Result<Self, String> {
        let api = Api::open()?;
        let _ = verified_devices(&api)?;
        let mut context = null_mut();
        let mut module = null_mut();
        let mut kernel = null_mut();
        unsafe {
            Api::check(
                (api.context_create)(&mut context, 0, device),
                "model context creation",
            )?;
            let program =
                CString::new(CONV3X3_BIAS_PRELU).map_err(|_| "invalid fused PTX kernel")?;
            if let Err(err) = Api::check(
                (api.module_load)(&mut module, program.as_ptr().cast()),
                "fused kernel compilation",
            ) {
                let _ = (api.context_destroy)(context);
                return Err(err);
            }
            if let Err(err) = Api::check(
                (api.function)(&mut kernel, module, c"conv3x3_bias_prelu".as_ptr()),
                "fused kernel lookup",
            ) {
                let _ = (api.module_unload)(module);
                let _ = (api.context_destroy)(context);
                return Err(err);
            }
        }
        let mut model = Self {
            api,
            device,
            context,
            module,
            kernel,
            model_key,
            layers: Vec::with_capacity(layers.len()),
            buf_a: 0,
            buf_b: 0,
            buf_bytes: 0,
        };
        for layer in layers {
            let w_bytes = layer
                .weights
                .len()
                .checked_mul(4)
                .ok_or("CUDA weight byte overflow")?;
            let b_bytes = layer
                .bias
                .len()
                .checked_mul(4)
                .ok_or("CUDA bias byte overflow")?;
            let mut d_w = 0u64;
            let mut d_b = 0u64;
            let mut d_p = 0u64;
            let mut has_prelu = 0u32;
            let mut prelu_per_channel = 0u32;
            unsafe {
                Api::check((model.api.alloc)(&mut d_w, w_bytes), "layer weight alloc")?;
                Api::check(
                    (model.api.upload)(d_w, layer.weights.as_ptr().cast(), w_bytes),
                    "layer weight upload",
                )?;
                Api::check((model.api.alloc)(&mut d_b, b_bytes), "layer bias alloc")?;
                Api::check(
                    (model.api.upload)(d_b, layer.bias.as_ptr().cast(), b_bytes),
                    "layer bias upload",
                )?;
                if let Some(alpha) = layer.prelu {
                    let p_bytes = alpha
                        .len()
                        .checked_mul(4)
                        .ok_or("CUDA prelu byte overflow")?;
                    Api::check((model.api.alloc)(&mut d_p, p_bytes), "layer prelu alloc")?;
                    Api::check(
                        (model.api.upload)(d_p, alpha.as_ptr().cast(), p_bytes),
                        "layer prelu upload",
                    )?;
                    has_prelu = 1;
                    prelu_per_channel = u32::from(alpha.len() > 1);
                }
            }
            model.layers.push(CachedCudaLayer {
                weights: d_w,
                bias: d_b,
                prelu: d_p,
                in_channels: u32::try_from(layer.in_channels)
                    .map_err(|_| "CUDA input channels exceed u32")?,
                out_channels: u32::try_from(layer.out_channels)
                    .map_err(|_| "CUDA output channels exceed u32")?,
                has_prelu,
                prelu_per_channel,
            });
        }
        Ok(model)
    }

    fn ensure_ping_pong(&mut self, required_bytes: usize) -> Result<(), String> {
        if self.buf_bytes >= required_bytes && self.buf_a != 0 && self.buf_b != 0 {
            return Ok(());
        }
        // Respect co-resident GPU workloads (e.g. Strata on dual RTX 3090s):
        // cap ping-pong buffers to <= 50% of currently free VRAM when queryable.
        if let Some(mem_info) = self.api.mem_info {
            let mut free = 0usize;
            let mut total = 0usize;
            if unsafe { mem_info(&mut free, &mut total) } == 0 {
                let needed = required_bytes.saturating_mul(2);
                if needed > free / 2 {
                    return Err(format!(
                        "CUDA model activation buffers ({needed} B) exceed 50% of free VRAM ({free} B)"
                    ));
                }
            }
        }
        unsafe {
            if self.buf_a != 0 {
                let _ = (self.api.free)(self.buf_a);
                self.buf_a = 0;
            }
            if self.buf_b != 0 {
                let _ = (self.api.free)(self.buf_b);
                self.buf_b = 0;
            }
            self.buf_bytes = 0;
            Api::check(
                (self.api.alloc)(&mut self.buf_a, required_bytes),
                "ping-pong A alloc",
            )?;
            if let Err(err) = Api::check(
                (self.api.alloc)(&mut self.buf_b, required_bytes),
                "ping-pong B alloc",
            ) {
                let _ = (self.api.free)(self.buf_a);
                self.buf_a = 0;
                return Err(err);
            }
        }
        self.buf_bytes = required_bytes;
        Ok(())
    }

    fn run(
        &mut self,
        pixels: &[f32],
        width: usize,
        height: usize,
        output_channels: usize,
    ) -> Result<Vec<f32>, String> {
        let plane = width.checked_mul(height).ok_or("CUDA plane overflow")?;
        let max_c = self
            .layers
            .iter()
            .map(|l| l.in_channels.max(l.out_channels) as usize)
            .max()
            .unwrap_or(1);
        let max_bytes = plane
            .checked_mul(max_c)
            .and_then(|n| n.checked_mul(4))
            .ok_or("CUDA activation buffer overflow")?;
        let in_bytes = pixels
            .len()
            .checked_mul(4)
            .ok_or("CUDA input bytes overflow")?;
        let out_len = plane
            .checked_mul(output_channels)
            .ok_or("CUDA output len overflow")?;
        let out_bytes = out_len
            .checked_mul(4)
            .ok_or("CUDA output bytes overflow")?;
        let mut w_u32 = u32::try_from(width).map_err(|_| "CUDA width overflow")?;
        let mut h_u32 = u32::try_from(height).map_err(|_| "CUDA height overflow")?;

        unsafe {
            if let Some(set_ctx) = self.api.context_set_current {
                Api::check(set_ctx(self.context), "context bind")?;
            }
        }
        self.ensure_ping_pong(max_bytes)?;

        unsafe {
            Api::check(
                (self.api.upload)(self.buf_a, pixels.as_ptr().cast(), in_bytes),
                "model input upload",
            )?;
            let mut src_buf = self.buf_a;
            let mut dst_buf = self.buf_b;
            for layer in &self.layers {
                let mut d_w = layer.weights;
                let mut d_b = layer.bias;
                let mut d_p = layer.prelu;
                let mut in_c = layer.in_channels;
                let mut out_c = layer.out_channels;
                let mut has_p = layer.has_prelu;
                let mut p_per_c = layer.prelu_per_channel;
                let grid_x = w_u32.div_ceil(16);
                let grid_y = h_u32.div_ceil(16);
                let mut args = [
                    &mut src_buf as *mut Address as *mut c_void,
                    &mut dst_buf as *mut Address as *mut c_void,
                    &mut d_w as *mut Address as *mut c_void,
                    &mut d_b as *mut Address as *mut c_void,
                    &mut d_p as *mut Address as *mut c_void,
                    &mut w_u32 as *mut u32 as *mut c_void,
                    &mut h_u32 as *mut u32 as *mut c_void,
                    &mut in_c as *mut u32 as *mut c_void,
                    &mut out_c as *mut u32 as *mut c_void,
                    &mut has_p as *mut u32 as *mut c_void,
                    &mut p_per_c as *mut u32 as *mut c_void,
                ];
                Api::check(
                    (self.api.launch)(
                        self.kernel,
                        grid_x,
                        grid_y,
                        out_c,
                        16,
                        16,
                        1,
                        0,
                        null_mut(),
                        args.as_mut_ptr(),
                        null_mut(),
                    ),
                    "fused conv3x3_bias_prelu dispatch",
                )?;
                core::mem::swap(&mut src_buf, &mut dst_buf);
            }
            Api::check((self.api.sync)(), "fused model completion")?;
            let mut result = readback_buffer(out_len)?;
            Api::check(
                (self.api.download)(result.as_mut_ptr().cast(), src_buf, out_bytes),
                "model output readback",
            )?;
            if result.iter().any(|v| !v.is_finite()) {
                return Err("CUDA fused model returned non-finite output".into());
            }
            Ok(result)
        }
    }
}

/// Execute an entire 3x3 conv + bias + PReLU neural super-resolution model on
/// a verified Linux NVIDIA GPU (RTX 3090 / 4090 / 5090 / future GPUs) with
/// persistent VRAM-resident weights and ping-pong intermediate activations.
#[cfg(target_os = "linux")]
pub(super) fn convolve_model(
    pixels: &[f32],
    width: usize,
    height: usize,
    layers: &[super::ModelLayer<'_>],
    output_channels: usize,
    model_key: [u64; 2],
) -> Result<Vec<f32>, String> {
    let api = Api::open()?;
    let devices = verified_devices(&api)?;
    let device = select_device(&api, &devices, pixels, width, height)?;
    let slot = cuda_device_slot(device)?;
    let mut cache = slot
        .lock()
        .map_err(|_| "CUDA device model cache lock poisoned")?;
    let reuse = cache
        .as_ref()
        .is_some_and(|m| m.device == device && m.model_key == model_key && m.layers.len() == layers.len());
    if !reuse {
        *cache = None;
        *cache = Some(CachedCudaModel::open(device, layers, model_key)?);
    }
    cache
        .as_mut()
        .expect("cached CUDA model initialized")
        .run(pixels, width, height, output_channels)
}

/// 16x16 shared-memory tiled SGEMM (`C[m x n] = A[m x k] * B[k x n]`) for
/// pure-Rust DiT attention projections, SwiGLU FFNs, and Mamba SSM layers on
/// Linux NVIDIA GPUs (RTX 3090 / 4090 / 5090 / DGX Spark GB10, `sm_50+`).
const TILED_GEMM_F32: &str = r#".version 6.0
.target sm_50
.address_size 64
.visible .entry gemm_f32(
    .param .u64 a_ptr,
    .param .u64 b_ptr,
    .param .u64 c_ptr,
    .param .u32 m,
    .param .u32 k,
    .param .u32 n
) {
.shared .align 4 .f32 tile_a[256];
.shared .align 4 .f32 tile_b[256];
.reg .pred %p<8>;
.reg .b32 %r<24>;
.reg .b64 %rd<16>;
.reg .f32 %f<6>;
ld.param.u64 %rd1,[a_ptr]; ld.param.u64 %rd2,[b_ptr]; ld.param.u64 %rd3,[c_ptr];
ld.param.u32 %r1,[m]; ld.param.u32 %r2,[k]; ld.param.u32 %r3,[n];
mov.u32 %r4,%tid.x; mov.u32 %r5,%tid.y;
mov.u32 %r6,%ctaid.x; shl.b32 %r6,%r6,4; add.u32 %r6,%r6,%r4;
mov.u32 %r7,%ctaid.y; shl.b32 %r7,%r7,4; add.u32 %r7,%r7,%r5;
shl.b32 %r8,%r5,4; add.u32 %r8,%r8,%r4;
mov.f32 %f0,0f00000000;
mov.u32 %r9,0;
kloop:
setp.ge.u32 %p1,%r9,%r2; @%p1 bra kdone;
add.u32 %r10,%r9,%r4;
mov.f32 %f1,0f00000000;
setp.lt.u32 %p2,%r7,%r1; setp.lt.u32 %p3,%r10,%r2; and.pred %p2,%p2,%p3;
@!%p2 bra store_a;
mad.lo.u32 %r11,%r7,%r2,%r10;
mul.wide.u32 %rd4,%r11,4; add.u64 %rd5,%rd1,%rd4;
ld.global.f32 %f1,[%rd5];
store_a:
mov.u64 %rd6,tile_a; mul.wide.u32 %rd7,%r8,4; add.u64 %rd6,%rd6,%rd7;
st.shared.f32 [%rd6],%f1;
add.u32 %r12,%r9,%r5;
mov.f32 %f2,0f00000000;
setp.lt.u32 %p4,%r12,%r2; setp.lt.u32 %p5,%r6,%r3; and.pred %p4,%p4,%p5;
@!%p4 bra store_b;
mad.lo.u32 %r13,%r12,%r3,%r6;
mul.wide.u32 %rd8,%r13,4; add.u64 %rd9,%rd2,%rd8;
ld.global.f32 %f2,[%rd9];
store_b:
mov.u64 %rd10,tile_b; mul.wide.u32 %rd11,%r8,4; add.u64 %rd10,%rd10,%rd11;
st.shared.f32 [%rd10],%f2;
bar.sync 0;
mov.u32 %r14,0;
inner:
shl.b32 %r15,%r5,4; add.u32 %r15,%r15,%r14;
mov.u64 %rd6,tile_a; mul.wide.u32 %rd7,%r15,4; add.u64 %rd6,%rd6,%rd7;
ld.shared.f32 %f3,[%rd6];
shl.b32 %r16,%r14,4; add.u32 %r16,%r16,%r4;
mov.u64 %rd10,tile_b; mul.wide.u32 %rd11,%r16,4; add.u64 %rd10,%rd10,%rd11;
ld.shared.f32 %f4,[%rd10];
fma.rn.f32 %f0,%f3,%f4,%f0;
add.u32 %r14,%r14,1; setp.lt.u32 %p6,%r14,16; @%p6 bra inner;
bar.sync 0;
add.u32 %r9,%r9,16;
bra kloop;
kdone:
setp.ge.u32 %p7,%r7,%r1; @%p7 bra done;
setp.ge.u32 %p7,%r6,%r3; @%p7 bra done;
mad.lo.u32 %r17,%r7,%r3,%r6;
mul.wide.u32 %rd12,%r17,4; add.u64 %rd13,%rd3,%rd12;
st.global.f32 [%rd13],%f0;
done: ret;
}
"#;

/// 9-tap bilinear deformable alignment kernel over CHW features `[c][h][w]`
/// with per-tap offsets `[18][h][w]` (`dy_k, dx_k`) and modulation masks
/// `[9][h][w]` (`alpha_k`), used by pure-Rust BasicVSR++/MambaVSR alignment.
#[cfg(target_os = "linux")]
const DEFORMABLE_ALIGN_F32: &str = r#".version 6.0
.target sm_50
.address_size 64
.visible .entry deformable_align_f32(
    .param .u64 feat_ptr,
    .param .u64 off_ptr,
    .param .u64 mask_ptr,
    .param .u64 out_ptr,
    .param .u32 channels,
    .param .u32 height,
    .param .u32 width
) {
.reg .pred %p<6>;
.reg .b32 %r<28>;
.reg .b64 %rd<18>;
.reg .f32 %f<24>;
ld.param.u64 %rd1,[feat_ptr]; ld.param.u64 %rd2,[off_ptr];
ld.param.u64 %rd3,[mask_ptr]; ld.param.u64 %rd4,[out_ptr];
ld.param.u32 %r1,[channels]; ld.param.u32 %r2,[height]; ld.param.u32 %r3,[width];
mov.u32 %r4,%ctaid.x; shl.b32 %r4,%r4,4; mov.u32 %r5,%tid.x; add.u32 %r4,%r4,%r5;
mov.u32 %r6,%ctaid.y; shl.b32 %r6,%r6,4; mov.u32 %r7,%tid.y; add.u32 %r6,%r6,%r7;
mov.u32 %r8,%ctaid.z;
setp.ge.u32 %p1,%r4,%r3; @%p1 bra done;
setp.ge.u32 %p1,%r6,%r2; @%p1 bra done;
setp.ge.u32 %p1,%r8,%r1; @%p1 bra done;
mul.lo.u32 %r9,%r2,%r3;
mad.lo.u32 %r10,%r6,%r3,%r4;
mul.lo.u32 %r11,%r8,%r9;
mul.wide.u32 %rd5,%r11,4; add.u64 %rd6,%rd1,%rd5;
cvt.rn.f32.u32 %f1,%r4;
cvt.rn.f32.u32 %f2,%r6;
sub.u32 %r12,%r3,1; cvt.rn.f32.u32 %f3,%r12;
sub.u32 %r13,%r2,1; cvt.rn.f32.u32 %f4,%r13;
mov.f32 %f0,0f00000000;
mov.f32 %f22,0f00000000;
mov.u32 %r14,0;
tap_loop:
shl.b32 %r15,%r14,1;
mad.lo.u32 %r16,%r15,%r9,%r10;
mul.wide.u32 %rd7,%r16,4; add.u64 %rd8,%rd2,%rd7;
ld.global.f32 %f5,[%rd8];
add.u32 %r17,%r16,%r9;
mul.wide.u32 %rd7,%r17,4; add.u64 %rd8,%rd2,%rd7;
ld.global.f32 %f6,[%rd8];
mad.lo.u32 %r18,%r14,%r9,%r10;
mul.wide.u32 %rd7,%r18,4; add.u64 %rd8,%rd3,%rd7;
ld.global.f32 %f7,[%rd8];
add.f32 %f8,%f2,%f5;
add.f32 %f9,%f1,%f6;
max.f32 %f8,%f8,0f00000000; min.f32 %f8,%f8,%f4;
max.f32 %f9,%f9,0f00000000; min.f32 %f9,%f9,%f3;
cvt.rmi.s32.f32 %r19,%f8;
cvt.rmi.s32.f32 %r20,%f9;
cvt.rn.f32.s32 %f10,%r19; sub.f32 %f11,%f8,%f10;
cvt.rn.f32.s32 %f12,%r20; sub.f32 %f13,%f9,%f12;
add.s32 %r21,%r19,1; min.s32 %r21,%r21,%r13;
add.s32 %r22,%r20,1; min.s32 %r22,%r22,%r12;
mad.lo.s32 %r23,%r19,%r3,%r20; mul.wide.u32 %rd9,%r23,4; add.u64 %rd10,%rd6,%rd9; ld.global.f32 %f14,[%rd10];
mad.lo.s32 %r24,%r19,%r3,%r22; mul.wide.u32 %rd9,%r24,4; add.u64 %rd10,%rd6,%rd9; ld.global.f32 %f15,[%rd10];
mad.lo.s32 %r25,%r21,%r3,%r20; mul.wide.u32 %rd9,%r25,4; add.u64 %rd10,%rd6,%rd9; ld.global.f32 %f16,[%rd10];
mad.lo.s32 %r26,%r21,%r3,%r22; mul.wide.u32 %rd9,%r26,4; add.u64 %rd10,%rd6,%rd9; ld.global.f32 %f17,[%rd10];
sub.f32 %f18,0f3f800000,%f13;
mul.f32 %f19,%f14,%f18; fma.rn.f32 %f19,%f15,%f13,%f19;
mul.f32 %f20,%f16,%f18; fma.rn.f32 %f20,%f17,%f13,%f20;
sub.f32 %f21,0f3f800000,%f11;
mul.f32 %f21,%f19,%f21; fma.rn.f32 %f21,%f20,%f11,%f21;
fma.rn.f32 %f0,%f21,%f7,%f0;
add.f32 %f22,%f22,%f7;
add.u32 %r14,%r14,1; setp.lt.u32 %p2,%r14,9; @%p2 bra tap_loop;
max.f32 %f22,%f22,0f38d1b717;
div.rn.f32 %f0,%f0,%f22;
add.u32 %r27,%r11,%r10;
mul.wide.u32 %rd11,%r27,4; add.u64 %rd12,%rd4,%rd11;
st.global.f32 [%rd12],%f0;
done: ret;
}
"#;

pub(super) fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Result<Vec<f32>, String> {
    let api = Api::open()?;
    let devices = verified_devices(&api)?;
    let device = select_device(&api, &devices, a, m, n)?;
    let mut m_u32 = u32::try_from(m).map_err(|_| "CUDA matmul m overflow")?;
    let mut k_u32 = u32::try_from(k).map_err(|_| "CUDA matmul k overflow")?;
    let mut n_u32 = u32::try_from(n).map_err(|_| "CUDA matmul n overflow")?;
    let a_bytes = a.len().checked_mul(4).ok_or("CUDA matmul A overflow")?;
    let b_bytes = b.len().checked_mul(4).ok_or("CUDA matmul B overflow")?;
    let c_len = m.checked_mul(n).ok_or("CUDA matmul C overflow")?;
    let c_bytes = c_len.checked_mul(4).ok_or("CUDA matmul C bytes overflow")?;

    let mut context = null_mut();
    let mut module = null_mut();
    let mut d_a = 0;
    let mut d_b = 0;
    let mut d_c = 0;
    let res = (|| {
        unsafe {
            Api::check((api.context_create)(&mut context, 0, device), "matmul ctx")?;
            let prog = CString::new(TILED_GEMM_F32).map_err(|_| "invalid matmul PTX")?;
            Api::check((api.module_load)(&mut module, prog.as_ptr().cast()), "matmul load")?;
            let mut func = null_mut();
            Api::check((api.function)(&mut func, module, c"gemm_f32".as_ptr()), "matmul fn")?;
            Api::check((api.alloc)(&mut d_a, a_bytes), "matmul alloc A")?;
            Api::check((api.alloc)(&mut d_b, b_bytes), "matmul alloc B")?;
            Api::check((api.alloc)(&mut d_c, c_bytes), "matmul alloc C")?;
            Api::check((api.upload)(d_a, a.as_ptr().cast(), a_bytes), "matmul upload A")?;
            Api::check((api.upload)(d_b, b.as_ptr().cast(), b_bytes), "matmul upload B")?;
            let mut args = [
                &mut d_a as *mut Address as *mut c_void,
                &mut d_b as *mut Address as *mut c_void,
                &mut d_c as *mut Address as *mut c_void,
                &mut m_u32 as *mut u32 as *mut c_void,
                &mut k_u32 as *mut u32 as *mut c_void,
                &mut n_u32 as *mut u32 as *mut c_void,
            ];
            Api::check(
                (api.launch)(
                    func,
                    n_u32.div_ceil(16),
                    m_u32.div_ceil(16),
                    1,
                    16,
                    16,
                    1,
                    0,
                    null_mut(),
                    args.as_mut_ptr(),
                    null_mut(),
                ),
                "matmul launch",
            )?;
            Api::check((api.sync)(), "matmul sync")?;
            let mut out = readback_buffer(c_len)?;
            Api::check((api.download)(out.as_mut_ptr().cast(), d_c, c_bytes), "matmul download")?;
            Ok(out)
        }
    })();
    unsafe {
        if d_c != 0 { let _ = (api.free)(d_c); }
        if d_b != 0 { let _ = (api.free)(d_b); }
        if d_a != 0 { let _ = (api.free)(d_a); }
        if !module.is_null() { let _ = (api.module_unload)(module); }
        if !context.is_null() { let _ = (api.context_destroy)(context); }
    }
    res
}

#[cfg(target_os = "linux")]
pub(super) fn deformable_align(
    features: &[f32],
    offsets: &[f32],
    masks: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, String> {
    let api = Api::open()?;
    let devices = verified_devices(&api)?;
    let device = select_device(&api, &devices, features, width, height)?;
    let mut c_u32 = u32::try_from(channels).map_err(|_| "CUDA deform c overflow")?;
    let mut h_u32 = u32::try_from(height).map_err(|_| "CUDA deform h overflow")?;
    let mut w_u32 = u32::try_from(width).map_err(|_| "CUDA deform w overflow")?;
    let f_bytes = features.len().checked_mul(4).ok_or("CUDA deform feat overflow")?;
    let o_bytes = offsets.len().checked_mul(4).ok_or("CUDA deform off overflow")?;
    let m_bytes = masks.len().checked_mul(4).ok_or("CUDA deform mask overflow")?;

    let mut context = null_mut();
    let mut module = null_mut();
    let mut d_f = 0;
    let mut d_o = 0;
    let mut d_m = 0;
    let mut d_out = 0;
    let res = (|| {
        unsafe {
            Api::check((api.context_create)(&mut context, 0, device), "deform ctx")?;
            let prog = CString::new(DEFORMABLE_ALIGN_F32).map_err(|_| "invalid deform PTX")?;
            Api::check((api.module_load)(&mut module, prog.as_ptr().cast()), "deform load")?;
            let mut func = null_mut();
            Api::check(
                (api.function)(&mut func, module, c"deformable_align_f32".as_ptr()),
                "deform fn",
            )?;
            Api::check((api.alloc)(&mut d_f, f_bytes), "deform alloc feat")?;
            Api::check((api.alloc)(&mut d_o, o_bytes), "deform alloc off")?;
            Api::check((api.alloc)(&mut d_m, m_bytes), "deform alloc mask")?;
            Api::check((api.alloc)(&mut d_out, f_bytes), "deform alloc out")?;
            Api::check((api.upload)(d_f, features.as_ptr().cast(), f_bytes), "deform upload feat")?;
            Api::check((api.upload)(d_o, offsets.as_ptr().cast(), o_bytes), "deform upload off")?;
            Api::check((api.upload)(d_m, masks.as_ptr().cast(), m_bytes), "deform upload mask")?;
            let mut args = [
                &mut d_f as *mut Address as *mut c_void,
                &mut d_o as *mut Address as *mut c_void,
                &mut d_m as *mut Address as *mut c_void,
                &mut d_out as *mut Address as *mut c_void,
                &mut c_u32 as *mut u32 as *mut c_void,
                &mut h_u32 as *mut u32 as *mut c_void,
                &mut w_u32 as *mut u32 as *mut c_void,
            ];
            Api::check(
                (api.launch)(
                    func,
                    w_u32.div_ceil(16),
                    h_u32.div_ceil(16),
                    c_u32,
                    16,
                    16,
                    1,
                    0,
                    null_mut(),
                    args.as_mut_ptr(),
                    null_mut(),
                ),
                "deform launch",
            )?;
            Api::check((api.sync)(), "deform sync")?;
            let mut out = readback_buffer(features.len())?;
            Api::check((api.download)(out.as_mut_ptr().cast(), d_out, f_bytes), "deform download")?;
            Ok(out)
        }
    })();
    unsafe {
        if d_out != 0 { let _ = (api.free)(d_out); }
        if d_m != 0 { let _ = (api.free)(d_m); }
        if d_o != 0 { let _ = (api.free)(d_o); }
        if d_f != 0 { let _ = (api.free)(d_f); }
        if !module.is_null() { let _ = (api.module_unload)(module); }
        if !context.is_null() { let _ = (api.context_destroy)(context); }
    }
    res
}
