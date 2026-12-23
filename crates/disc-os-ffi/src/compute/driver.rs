//! Optional Linux GPU compute through the installed kernel driver interface.
//! The device is advertised only after an actual kernel launch and readback.

use super::DeviceInfo;
use core::ffi::{c_char, c_int, c_void};
use std::ffi::{CStr, CString};
use std::ptr::null_mut;

type Handle = *mut c_void;
type Device = c_int;
type Address = u64;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> Handle;
    fn dlsym(handle: Handle, name: *const u8) -> Handle;
    fn dlclose(handle: Handle) -> c_int;
}

struct Library(Handle);
impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: The handle is acquired once by dlopen and owned by this object.
        unsafe {
            dlclose(self.0);
        }
    }
}

struct Api {
    _library: Library,
    init: unsafe extern "C" fn(u32) -> i32,
    count: unsafe extern "C" fn(*mut i32) -> i32,
    device: unsafe extern "C" fn(*mut Device, i32) -> i32,
    name: unsafe extern "C" fn(*mut c_char, i32, Device) -> i32,
    pci_id: unsafe extern "C" fn(*mut c_char, i32, Device) -> i32,
    total: unsafe extern "C" fn(*mut usize, Device) -> i32,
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
        if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some_and(|s| s.is_empty() || s == "-1") {
            return Err("GPU disabled by CUDA_VISIBLE_DEVICES".into());
        }
        // SAFETY: NUL-terminated constant, Linux loader returns an owned handle or null.
        let raw = unsafe { dlopen(c"libcuda.so.1".as_ptr(), 2) };
        if raw.is_null() {
            return Err("GPU driver unavailable".into());
        }
        let library = Library(raw);
        macro_rules! symbol { ($name:literal, $ty:ty) => {{
            // SAFETY: The symbol is looked up in a live driver library. Exact ABI type is declared below.
            let address = unsafe { dlsym(library.0, concat!($name, "\0").as_ptr()) };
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
            mem_info: {
                let addr = unsafe { dlsym(library.0, b"cuMemGetInfo_v2\0".as_ptr()) };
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
                let addr = unsafe { dlsym(library.0, b"cuCtxSetCurrent\0".as_ptr()) };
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

// Reuse admission results across tiles. Device loss is still reported by
// the current launch/readback, never converted into a successful receipt.
fn verified_devices(api: &Api) -> Result<&'static [Device], String> {
    static VERIFIED: std::sync::OnceLock<Result<Vec<Device>, String>> = std::sync::OnceLock::new();
    // SAFETY: Every open library needs initialization, even when admission
    // was established by an earlier handle. The driver accepts repeated calls.
    unsafe {
        Api::check((api.init)(0), "initialization")?;
    }
    VERIFIED
        .get_or_init(|| {
            let mut verified = Vec::new();
            let mut failures = Vec::new();
            for device in api.devices()? {
                match verify_device(api, device) {
                    Ok(()) => verified.push(device),
                    Err(error) => failures.push(format!("GPU {device}: {error}")),
                }
            }
            if verified.is_empty() {
                Err(failures.join("; "))
            } else {
                Ok(verified)
            }
        })
        .as_deref()
        .map_err(Clone::clone)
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
            .find(|&device| device_info(api, device).is_ok_and(|info| info.id == pci))
            .ok_or_else(|| format!("selected device {id} unavailable"));
    }
    // Stable content/shape placement spreads distinct tiles across verified devices.
    let mut hash = (width as u64).wrapping_mul(0x9e3779b185ebca87) ^ height as u64;
    for value in pixels.iter().step_by((pixels.len() / 64).max(1)) {
        hash = hash.rotate_left(7) ^ value.to_bits() as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    Ok(devices[(hash as usize) % devices.len()])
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

pub(super) fn dispatch(
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<Vec<f32>, String> {
    let api = Api::open()?;
    let devices = verified_devices(&api)?;
    let device = select_device(&api, devices, pixels, width, height)?;
    dispatch_on_device(&api, device, pixels, width, height, scale)
}

fn dispatch_on_device(
    api: &Api,
    device: Device,
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<Vec<f32>, String> {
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
            let mut result = vec![0.0f32; output_len];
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
    result
}

pub(super) fn probe() -> (Vec<DeviceInfo>, Result<String, String>) {
    let measured = (|| {
        let api = Api::open()?;
        let mut devices = Vec::new();
        for &device in verified_devices(&api)? {
            if let Ok(info) = device_info(&api, device) {
                devices.push(info);
            }
        }
        if devices.is_empty() {
            return Err("verified GPU identity unavailable".into());
        }
        Ok(devices)
    })();
    match measured {
        Ok(devices) => (devices, Ok("GPU kernels verified by readback".into())),
        Err(error) => (Vec::new(), Err(error)),
    }
}

fn device_info(api: &Api, device: Device) -> Result<DeviceInfo, String> {
    let mut name = [0 as c_char; 256];
    let mut pci_id = [0 as c_char; 32];
    let mut total = 0usize;
    // SAFETY: Driver writes within the fixed buffer and scalar output.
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
    Ok(DeviceInfo {
        name,
        id,
        backend: "gpu".into(),
        dedicated_bytes: Some(total as u64),
        shared_bytes: None,
    })
}

fn verify_device(api: &Api, device: Device) -> Result<(), String> {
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
    Ok(())
}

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
    let device = select_device(&api, devices, pixels, width, height)?;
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
            let mut result = vec![0.0f32; output_len];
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

struct CachedCudaLayer {
    weights: Address,
    bias: Address,
    prelu: Address,
    in_channels: u32,
    out_channels: u32,
    has_prelu: u32,
    prelu_per_channel: u32,
}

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
unsafe impl Send for CachedCudaModel {}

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
type CudaDeviceSlot = std::sync::Arc<std::sync::Mutex<Option<CachedCudaModel>>>;
static CUDA_MODEL_CACHE: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<Device, CudaDeviceSlot>>,
> = std::sync::OnceLock::new();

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
            let mut result = vec![0.0f32; out_len];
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
    let device = select_device(&api, devices, pixels, width, height)?;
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
