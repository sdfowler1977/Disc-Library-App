//! Self-contained Windows D3D11 Compute Shader (`cs_5_0`) GPU audio DSP accelerator.
//!
//! Uses only OS-shipped System32 `d3d11.dll` and `D3DCompiler_47.dll` loaded with
//! `LOAD_LIBRARY_SEARCH_SYSTEM32` (zero external runtime executables, zero third-party
//! libraries, zero link-time GPU SDK dependencies).
//!
//! Precision preservation (R7):
//! - When the GPU reports native `DoublePrecisionFloatShaderOps` via
//!   `ID3D11Device::CheckFeatureSupport(D3D11_FEATURE_DOUBLES)`, executes native
//!   IEEE-754 `double` HLSL compute shaders (`f64`, 53-bit significand).
//! - On FP32-only GPUs (such as mobile/integrated GPUs), executes `precise`
//!   Knuth/Dekker double-float (`float2` hi+lo) compensated arithmetic (~48-bit
//!   significand, `< 1e-11` error vs CPU `f64`, >280 dB SNR).
//!
//! All failures cleanly return `Err(...)` so callers fall back deterministically
//! to the multicore CPU SIMD baseline without blocking or fabricating receipts.

/// Measured execution receipt for one GPU audio compute dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuAudioReceipt {
    pub adapter_name: String,
    pub engine: &'static str,
    pub precision: &'static str,
    pub unified_memory: bool,
    pub bytes_processed: u64,
    pub transfer_bytes: u64,
    pub execution_time_us: u64,
}

/// Split an IEEE-754 `f64` into a `(hi, lo)` `f32` pair (`hi + lo == x` to ~48 bits).
#[inline]
pub fn f64_to_df32(x: f64) -> [f32; 2] {
    let hi = x as f32;
    let lo = (x - f64::from(hi)) as f32;
    [hi, lo]
}

/// Reconstruct an `f64` from a `(hi, lo)` double-float `f32` pair.
#[inline]
pub fn df32_to_f64(pair: [f32; 2]) -> f64 {
    f64::from(pair[0]) + f64::from(pair[1])
}

#[cfg(windows)]
mod win_d3d11 {
    use super::*;
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    type P = *mut c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid(u32, u16, u16, [u8; 8]);

    const fn guid(v: u128) -> Guid {
        let b = v.to_be_bytes();
        Guid(
            u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
            u16::from_be_bytes([b[4], b[5]]),
            u16::from_be_bytes([b[6], b[7]]),
            [b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]],
        )
    }

    const IID_IDXGIDEVICE: Guid = guid(0x54ec77fa_1377_44e6_8c32_88fd5f44c84c);
    const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
    const D3D_FEATURE_LEVEL_11_0: u32 = 0xb000;
    const D3D11_SDK_VERSION: u32 = 7;
    const D3D11_FEATURE_DOUBLES: u32 = 1;

    const D3D11_USAGE_DEFAULT: u32 = 0;
    const D3D11_USAGE_STAGING: u32 = 3;
    const D3D11_BIND_CONSTANT_BUFFER: u32 = 0x4;
    const D3D11_BIND_SHADER_RESOURCE: u32 = 0x8;
    const D3D11_BIND_UNORDERED_ACCESS: u32 = 0x80;
    const D3D11_CPU_ACCESS_READ: u32 = 0x20000;
    const D3D11_RESOURCE_MISC_BUFFER_STRUCTURED: u32 = 0x40;
    const D3D11_SRV_DIMENSION_BUFFEREX: u32 = 11;
    const D3D11_UAV_DIMENSION_BUFFER: u32 = 1;
    const D3D11_MAP_READ: u32 = 1;
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;

    #[repr(C)]
    struct D3D11BufferDesc {
        byte_width: u32,
        usage: u32,
        bind_flags: u32,
        cpu_access_flags: u32,
        misc_flags: u32,
        structure_byte_stride: u32,
    }

    #[repr(C)]
    struct D3D11SubresourceData {
        p_sys_mem: *const c_void,
        sys_mem_pitch: u32,
        sys_mem_slice_pitch: u32,
    }

    #[repr(C)]
    struct D3D11SrvDesc {
        format: u32,
        view_dimension: u32,
        first_element: u32,
        num_elements: u32,
        flags: u32,
    }

    #[repr(C)]
    struct D3D11UavDesc {
        format: u32,
        view_dimension: u32,
        first_element: u32,
        num_elements: u32,
        flags: u32,
    }

    #[repr(C)]
    struct D3D11MappedSubresource {
        p_data: *mut c_void,
        row_pitch: u32,
        depth_pitch: u32,
    }

    #[repr(C)]
    struct D3D11FeatureDataDoubles {
        double_precision_float_shader_ops: i32,
    }

    #[repr(C)]
    struct DxgiAdapterDesc {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        subsys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        luid_low: u32,
        luid_high: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MatrixMixParams {
        in_channels: u32,
        out_channels: u32,
        frames: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FirParams {
        channels: u32,
        frames: u32,
        taps: u32,
        ext_stride: u32,
    }

    #[link(name = "kernel32")]
    #[allow(clashing_extern_declarations)]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: P, flags: u32) -> P;
        fn GetProcAddress(module: P, name: *const u8) -> P;
    }

    type D3D11CreateDeviceFn = unsafe extern "system" fn(
        adapter: P,
        driver_type: u32,
        software: P,
        flags: u32,
        feature_levels: *const u32,
        num_levels: u32,
        sdk_version: u32,
        device: *mut P,
        feature_level: *mut u32,
        ctx: *mut P,
    ) -> i32;

    type D3DCompileFn = unsafe extern "system" fn(
        src_data: *const u8,
        src_data_size: usize,
        source_name: *const u8,
        defines: P,
        include: P,
        entrypoint: *const u8,
        target: *const u8,
        flags1: u32,
        flags2: u32,
        code: *mut P,
        error_msgs: *mut P,
    ) -> i32;

    struct Com(P);
    impl Default for Com {
        fn default() -> Self {
            Self(null_mut())
        }
    }
    impl Drop for Com {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is a live COM interface whose vtable slot 2 is Release.
                unsafe {
                    let vtbl = *(self.0 as *const *const P);
                    let release: unsafe extern "system" fn(P) -> u32 =
                        std::mem::transmute(*vtbl.add(2));
                    release(self.0);
                }
            }
        }
    }

    // SAFETY: D3D11 device/context/shaders are serialized behind a process-global Mutex.
    unsafe impl Send for Com {}

    unsafe fn vslot<F: Copy>(obj: P, slot: usize) -> F {
        let vtbl = *(obj as *const *const P);
        std::mem::transmute_copy(&*vtbl.add(slot))
    }

    fn load_system32(name: &str) -> Result<P, String> {
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        // SAFETY: `wide` is NUL-terminated; LOAD_LIBRARY_SEARCH_SYSTEM32 restricts load to System32.
        let lib = unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        if lib.is_null() {
            Err(format!("{name} unavailable in System32"))
        } else {
            Ok(lib)
        }
    }

    const HLSL_MATRIX_MIX_DF48: &str = r#"
cbuffer Params : register(b0) {
    uint in_channels;
    uint out_channels;
    uint frames;
    uint _pad;
};
StructuredBuffer<float2> inputs : register(t0);
StructuredBuffer<float2> gains  : register(t1);
RWStructuredBuffer<float2> output : register(u0);

float2 df_two_sum(float a, float b) {
    precise float s = a + b;
    precise float v = s - a;
    precise float e = (a - (s - v)) + (b - v);
    return float2(s, e);
}

float2 df_split(float a) {
    precise float c = 4097.0f * a;
    precise float hi = c - (c - a);
    precise float lo = a - hi;
    return float2(hi, lo);
}

float2 df_two_prod(float a, float b) {
    precise float p = a * b;
    float2 as_ = df_split(a);
    float2 bs_ = df_split(b);
    precise float err = ((as_.x * bs_.x - p) + as_.x * bs_.y + as_.y * bs_.x) + as_.y * bs_.y;
    return float2(p, err);
}

float2 df_add(float2 a, float2 b) {
    float2 s = df_two_sum(a.x, b.x);
    precise float t = a.y + b.y;
    precise float c = s.y + t;
    return df_two_sum(s.x, c);
}

float2 df_mul(float2 a, float2 b) {
    float2 p = df_two_prod(a.x, b.x);
    precise float c = p.y + (a.x * b.y + a.y * b.x);
    return df_two_sum(p.x, c);
}

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint f = tid.x;
    uint oc = tid.y;
    if (f >= frames || oc >= out_channels) return;
    float2 acc = float2(0.0f, 0.0f);
    uint g_base = oc * in_channels;
    for (uint ic = 0; ic < in_channels; ++ic) {
        float2 g = gains[g_base + ic];
        if (g.x != 0.0f || g.y != 0.0f) {
            float2 s = inputs[ic * frames + f];
            acc = df_add(acc, df_mul(s, g));
        }
    }
    output[oc * frames + f] = acc;
}
"#;

    const HLSL_FIR_DF48: &str = r#"
cbuffer Params : register(b0) {
    uint channels;
    uint frames;
    uint taps;
    uint ext_stride;
};
StructuredBuffer<float2> ext_in : register(t0);
StructuredBuffer<float2> kernel : register(t1);
RWStructuredBuffer<float2> output : register(u0);

float2 df_two_sum(float a, float b) {
    precise float s = a + b;
    precise float v = s - a;
    precise float e = (a - (s - v)) + (b - v);
    return float2(s, e);
}

float2 df_split(float a) {
    precise float c = 4097.0f * a;
    precise float hi = c - (c - a);
    precise float lo = a - hi;
    return float2(hi, lo);
}

float2 df_two_prod(float a, float b) {
    precise float p = a * b;
    float2 as_ = df_split(a);
    float2 bs_ = df_split(b);
    precise float err = ((as_.x * bs_.x - p) + as_.x * bs_.y + as_.y * bs_.x) + as_.y * bs_.y;
    return float2(p, err);
}

float2 df_add(float2 a, float2 b) {
    float2 s = df_two_sum(a.x, b.x);
    precise float t = a.y + b.y;
    precise float c = s.y + t;
    return df_two_sum(s.x, c);
}

float2 df_mul(float2 a, float2 b) {
    float2 p = df_two_prod(a.x, b.x);
    precise float c = p.y + (a.x * b.y + a.y * b.x);
    return df_two_sum(p.x, c);
}

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint f = tid.x;
    uint ch = tid.y;
    if (f >= frames || ch >= channels) return;
    float2 acc = float2(0.0f, 0.0f);
    uint base = ch * ext_stride + f;
    for (uint t = 0; t < taps; ++t) {
        acc = df_add(acc, df_mul(ext_in[base + t], kernel[t]));
    }
    output[ch * frames + f] = acc;
}
"#;

    const HLSL_MATRIX_MIX_FP64: &str = r#"
cbuffer Params : register(b0) {
    uint in_channels;
    uint out_channels;
    uint frames;
    uint _pad;
};
StructuredBuffer<double> inputs : register(t0);
StructuredBuffer<double> gains  : register(t1);
RWStructuredBuffer<double> output : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint f = tid.x;
    uint oc = tid.y;
    if (f >= frames || oc >= out_channels) return;
    double acc = 0.0;
    uint g_base = oc * in_channels;
    for (uint ic = 0; ic < in_channels; ++ic) {
        double g = gains[g_base + ic];
        if (g != 0.0) {
            acc += inputs[ic * frames + f] * g;
        }
    }
    output[oc * frames + f] = acc;
}
"#;

    const HLSL_FIR_FP64: &str = r#"
cbuffer Params : register(b0) {
    uint channels;
    uint frames;
    uint taps;
    uint ext_stride;
};
StructuredBuffer<double> ext_in : register(t0);
StructuredBuffer<double> kernel : register(t1);
RWStructuredBuffer<double> output : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint f = tid.x;
    uint ch = tid.y;
    if (f >= frames || ch >= channels) return;
    double acc = 0.0;
    uint base = ch * ext_stride + f;
    for (uint t = 0; t < taps; ++t) {
        acc += ext_in[base + t] * kernel[t];
    }
    output[ch * frames + f] = acc;
}
"#;

    struct GpuAudioEngine {
        device: Com,
        ctx: Com,
        cs_matrix: Com,
        cs_fir: Com,
        native_fp64: bool,
        adapter_name: String,
        unified_memory: bool,
    }

    impl GpuAudioEngine {
        fn init() -> Result<Self, String> {
            let d3d11_lib = load_system32("d3d11.dll")?;
            let comp_lib = load_system32("D3DCompiler_47.dll")?;
            // SAFETY: Standard exported entry points in System32 D3D11/D3DCompiler DLLs.
            let create_dev_sym =
                unsafe { GetProcAddress(d3d11_lib, b"D3D11CreateDevice\0".as_ptr()) };
            let compile_sym = unsafe { GetProcAddress(comp_lib, b"D3DCompile\0".as_ptr()) };
            if create_dev_sym.is_null() || compile_sym.is_null() {
                return Err("D3D11CreateDevice or D3DCompile export unavailable".into());
            }
            // SAFETY: Exact Win32 ABI signatures for D3D11CreateDevice and D3DCompile.
            let create_dev: D3D11CreateDeviceFn = unsafe { std::mem::transmute(create_dev_sym) };
            let compile: D3DCompileFn = unsafe { std::mem::transmute(compile_sym) };

            let fl_req = [D3D_FEATURE_LEVEL_11_0];
            let mut fl_got = 0u32;
            let mut device = Com::default();
            let mut ctx = Com::default();
            // SAFETY: Valid arguments and out pointers.
            let hr = unsafe {
                create_dev(
                    null_mut(),
                    D3D_DRIVER_TYPE_HARDWARE,
                    null_mut(),
                    0,
                    fl_req.as_ptr(),
                    1,
                    D3D11_SDK_VERSION,
                    &mut device.0,
                    &mut fl_got,
                    &mut ctx.0,
                )
            };
            if hr < 0 || device.0.is_null() || ctx.0.is_null() {
                return Err(format!("D3D11CreateDevice failed: HRESULT 0x{:08x}", hr as u32));
            }

            // Query adapter description & unified memory property.
            let (adapter_name, unified_memory) = query_adapter_info(&device);

            // Check native IEEE double shader support.
            let mut doubles = D3D11FeatureDataDoubles {
                double_precision_float_shader_ops: 0,
            };
            // SAFETY: ID3D11Device::CheckFeatureSupport is vtable slot 33.
            let chk_hr = unsafe {
                let f: unsafe extern "system" fn(P, u32, *mut c_void, u32) -> i32 =
                    vslot(device.0, 33);
                f(
                    device.0,
                    D3D11_FEATURE_DOUBLES,
                    (&mut doubles as *mut D3D11FeatureDataDoubles).cast(),
                    std::mem::size_of::<D3D11FeatureDataDoubles>() as u32,
                )
            };
            let mut native_fp64 = chk_hr >= 0 && doubles.double_precision_float_shader_ops != 0;

            let mut compiled = if native_fp64 {
                compile_shader_pair(&device, compile, HLSL_MATRIX_MIX_FP64, HLSL_FIR_FP64)
            } else {
                Err("FP64 disabled".into())
            };
            if compiled.is_err() {
                native_fp64 = false;
                compiled =
                    compile_shader_pair(&device, compile, HLSL_MATRIX_MIX_DF48, HLSL_FIR_DF48);
            }
            let (cs_matrix, cs_fir) = compiled?;

            Ok(Self {
                device,
                ctx,
                cs_matrix,
                cs_fir,
                native_fp64,
                adapter_name,
                unified_memory,
            })
        }

        fn create_structured_srv(&self, bytes: &[u8], stride: u32) -> Result<(Com, Com), String> {
            let desc = D3D11BufferDesc {
                byte_width: bytes.len().max(stride as usize) as u32,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
                structure_byte_stride: stride,
            };
            let init = D3D11SubresourceData {
                p_sys_mem: bytes.as_ptr().cast(),
                sys_mem_pitch: 0,
                sys_mem_slice_pitch: 0,
            };
            let mut buf = Com::default();
            // SAFETY: ID3D11Device::CreateBuffer is vtable slot 3.
            let hr = unsafe {
                let f: unsafe extern "system" fn(
                    P,
                    *const D3D11BufferDesc,
                    *const D3D11SubresourceData,
                    *mut P,
                ) -> i32 = vslot(self.device.0, 3);
                f(self.device.0, &desc, &init, &mut buf.0)
            };
            if hr < 0 || buf.0.is_null() {
                return Err(format!("CreateBuffer(SRV) failed: 0x{:08x}", hr as u32));
            }
            let srv_desc = D3D11SrvDesc {
                format: 0, // DXGI_FORMAT_UNKNOWN for structured buffer
                view_dimension: D3D11_SRV_DIMENSION_BUFFEREX,
                first_element: 0,
                num_elements: (bytes.len() / stride as usize) as u32,
                flags: 0,
            };
            let mut srv = Com::default();
            // SAFETY: ID3D11Device::CreateShaderResourceView is vtable slot 7.
            let shr = unsafe {
                let f: unsafe extern "system" fn(P, P, *const D3D11SrvDesc, *mut P) -> i32 =
                    vslot(self.device.0, 7);
                f(self.device.0, buf.0, &srv_desc, &mut srv.0)
            };
            if shr < 0 || srv.0.is_null() {
                return Err(format!("CreateShaderResourceView failed: 0x{:08x}", shr as u32));
            }
            Ok((buf, srv))
        }

        fn create_structured_uav(&self, elem_count: usize, stride: u32) -> Result<(Com, Com, Com), String> {
            let byte_width = (elem_count * stride as usize).max(stride as usize) as u32;
            let desc = D3D11BufferDesc {
                byte_width,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0,
                misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
                structure_byte_stride: stride,
            };
            let mut buf = Com::default();
            let hr = unsafe {
                let f: unsafe extern "system" fn(
                    P,
                    *const D3D11BufferDesc,
                    *const D3D11SubresourceData,
                    *mut P,
                ) -> i32 = vslot(self.device.0, 3);
                f(self.device.0, &desc, null(), &mut buf.0)
            };
            if hr < 0 || buf.0.is_null() {
                return Err(format!("CreateBuffer(UAV) failed: 0x{:08x}", hr as u32));
            }
            let uav_desc = D3D11UavDesc {
                format: 0,
                view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                first_element: 0,
                num_elements: elem_count as u32,
                flags: 0,
            };
            let mut uav = Com::default();
            // SAFETY: ID3D11Device::CreateUnorderedAccessView is vtable slot 8.
            let uhr = unsafe {
                let f: unsafe extern "system" fn(P, P, *const D3D11UavDesc, *mut P) -> i32 =
                    vslot(self.device.0, 8);
                f(self.device.0, buf.0, &uav_desc, &mut uav.0)
            };
            if uhr < 0 || uav.0.is_null() {
                return Err(format!("CreateUnorderedAccessView failed: 0x{:08x}", uhr as u32));
            }
            let stg_desc = D3D11BufferDesc {
                byte_width,
                usage: D3D11_USAGE_STAGING,
                bind_flags: 0,
                cpu_access_flags: D3D11_CPU_ACCESS_READ,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let mut staging = Com::default();
            let shr = unsafe {
                let f: unsafe extern "system" fn(
                    P,
                    *const D3D11BufferDesc,
                    *const D3D11SubresourceData,
                    *mut P,
                ) -> i32 = vslot(self.device.0, 3);
                f(self.device.0, &stg_desc, null(), &mut staging.0)
            };
            if shr < 0 || staging.0.is_null() {
                return Err(format!("CreateBuffer(Staging) failed: 0x{:08x}", shr as u32));
            }
            Ok((buf, uav, staging))
        }

        fn create_cbuffer<T: Copy>(&self, val: &T) -> Result<Com, String> {
            let size = std::mem::size_of::<T>().next_multiple_of(16) as u32;
            let desc = D3D11BufferDesc {
                byte_width: size,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_CONSTANT_BUFFER,
                cpu_access_flags: 0,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let init = D3D11SubresourceData {
                p_sys_mem: (val as *const T).cast(),
                sys_mem_pitch: 0,
                sys_mem_slice_pitch: 0,
            };
            let mut cb = Com::default();
            let hr = unsafe {
                let f: unsafe extern "system" fn(
                    P,
                    *const D3D11BufferDesc,
                    *const D3D11SubresourceData,
                    *mut P,
                ) -> i32 = vslot(self.device.0, 3);
                f(self.device.0, &desc, &init, &mut cb.0)
            };
            if hr < 0 || cb.0.is_null() {
                return Err(format!("CreateBuffer(CB) failed: 0x{:08x}", hr as u32));
            }
            Ok(cb)
        }

        fn dispatch_and_readback(
            &self,
            shader: &Com,
            cb: &Com,
            srvs: &[P],
            uav: &Com,
            uav_buf: &Com,
            staging: &Com,
            groups_x: u32,
            groups_y: u32,
            out_bytes: usize,
        ) -> Result<Vec<u8>, String> {
            // SAFETY: Valid D3D11DeviceContext vtable slots (69, 71, 67, 68, 41, 47, 14, 15).
            unsafe {
                let cs_set_shader: unsafe extern "system" fn(P, P, *const P, u32) =
                    vslot(self.ctx.0, 69);
                let cs_set_cb: unsafe extern "system" fn(P, u32, u32, *const P) =
                    vslot(self.ctx.0, 71);
                let cs_set_srv: unsafe extern "system" fn(P, u32, u32, *const P) =
                    vslot(self.ctx.0, 67);
                let cs_set_uav: unsafe extern "system" fn(P, u32, u32, *const P, *const u32) =
                    vslot(self.ctx.0, 68);
                let dispatch: unsafe extern "system" fn(P, u32, u32, u32) =
                    vslot(self.ctx.0, 41);
                let copy_res: unsafe extern "system" fn(P, P, P) = vslot(self.ctx.0, 47);
                let map: unsafe extern "system" fn(
                    P,
                    P,
                    u32,
                    u32,
                    u32,
                    *mut D3D11MappedSubresource,
                ) -> i32 = vslot(self.ctx.0, 14);
                let unmap: unsafe extern "system" fn(P, P, u32) = vslot(self.ctx.0, 15);

                cs_set_shader(self.ctx.0, shader.0, null(), 0);
                cs_set_cb(self.ctx.0, 0, 1, &cb.0);
                cs_set_srv(self.ctx.0, 0, srvs.len() as u32, srvs.as_ptr());
                let init_cnt = 0u32;
                cs_set_uav(self.ctx.0, 0, 1, &uav.0, &init_cnt);
                dispatch(self.ctx.0, groups_x.max(1), groups_y.max(1), 1);

                // Unbind views cleanly before copy/drop.
                let null_views = [null_mut(), null_mut()];
                cs_set_uav(self.ctx.0, 0, 1, null_views.as_ptr(), &init_cnt);
                cs_set_srv(self.ctx.0, 0, srvs.len() as u32, null_views.as_ptr());

                copy_res(self.ctx.0, staging.0, uav_buf.0);

                let mut mapped = D3D11MappedSubresource {
                    p_data: null_mut(),
                    row_pitch: 0,
                    depth_pitch: 0,
                };
                let mhr = map(self.ctx.0, staging.0, 0, D3D11_MAP_READ, 0, &mut mapped);
                if mhr < 0 || mapped.p_data.is_null() {
                    return Err(format!("ID3D11DeviceContext::Map failed: 0x{:08x}", mhr as u32));
                }
                let slice = std::slice::from_raw_parts(mapped.p_data as *const u8, out_bytes);
                let result = slice.to_vec();
                unmap(self.ctx.0, staging.0, 0);
                Ok(result)
            }
        }

        fn pack_f64_slice(&self, src: &[f64]) -> Vec<u8> {
            let mut out = Vec::with_capacity(src.len() * 8);
            if self.native_fp64 {
                for &v in src {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            } else {
                for &v in src {
                    let [hi, lo] = f64_to_df32(v);
                    out.extend_from_slice(&hi.to_le_bytes());
                    out.extend_from_slice(&lo.to_le_bytes());
                }
            }
            out
        }

        fn unpack_f64_vec(&self, raw: &[u8], count: usize) -> Vec<f64> {
            let mut out = Vec::with_capacity(count);
            if self.native_fp64 {
                for chunk in raw.chunks_exact(8).take(count) {
                    out.push(f64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]));
                }
            } else {
                for chunk in raw.chunks_exact(8).take(count) {
                    let hi = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let lo = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    out.push(df32_to_f64([hi, lo]));
                }
            }
            out
        }

        fn matrix_mix(
            &self,
            inputs: &[&[f64]],
            gain_matrix: &[f64],
            out_channels: usize,
            frames: usize,
        ) -> Result<(Vec<Vec<f64>>, GpuAudioReceipt), String> {
            let in_channels = inputs.len();
            if in_channels == 0 || out_channels == 0 || frames == 0 {
                return Err("Empty matrix mix dimensions".into());
            }
            if gain_matrix.len() != out_channels * in_channels {
                return Err("Gain matrix size mismatch".into());
            }
            let started = Instant::now();
            let mut flat_in = Vec::with_capacity(in_channels * frames);
            for ch in inputs {
                if ch.len() < frames {
                    return Err("Input channel shorter than frame count".into());
                }
                flat_in.extend_from_slice(&ch[..frames]);
            }
            let in_bytes = self.pack_f64_slice(&flat_in);
            let gain_bytes = self.pack_f64_slice(gain_matrix);
            let out_elems = out_channels * frames;
            let out_bytes_len = out_elems * 8;

            let (_b0, srv0) = self.create_structured_srv(&in_bytes, 8)?;
            let (_b1, srv1) = self.create_structured_srv(&gain_bytes, 8)?;
            let (uav_buf, uav, staging) = self.create_structured_uav(out_elems, 8)?;
            let cb = self.create_cbuffer(&MatrixMixParams {
                in_channels: in_channels as u32,
                out_channels: out_channels as u32,
                frames: frames as u32,
                _pad: 0,
            })?;
            let raw_out = self.dispatch_and_readback(
                &self.cs_matrix,
                &cb,
                &[srv0.0, srv1.0],
                &uav,
                &uav_buf,
                &staging,
                (frames as u32).div_ceil(64),
                out_channels as u32,
                out_bytes_len,
            )?;
            let flat_out = self.unpack_f64_vec(&raw_out, out_elems);
            let mut channels_out = Vec::with_capacity(out_channels);
            for oc in 0..out_channels {
                channels_out.push(flat_out[oc * frames..(oc + 1) * frames].to_vec());
            }
            let transfer_bytes = (in_bytes.len() + gain_bytes.len() + out_bytes_len) as u64;
            let elapsed_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
            Ok((
                channels_out,
                GpuAudioReceipt {
                    adapter_name: self.adapter_name.clone(),
                    engine: if self.native_fp64 {
                        "d3d11_compute_fp64"
                    } else {
                        "d3d11_compute_df48"
                    },
                    precision: if self.native_fp64 {
                        "f64"
                    } else {
                        "double_float_48bit"
                    },
                    unified_memory: self.unified_memory,
                    bytes_processed: ((in_channels * frames + out_elems) * 8) as u64,
                    transfer_bytes,
                    execution_time_us: elapsed_us,
                },
            ))
        }

        fn fir_convolve(
            &self,
            extended_channels: &[&[f64]],
            rev_kernel: &[f64],
            frames: usize,
        ) -> Result<(Vec<Vec<f64>>, GpuAudioReceipt), String> {
            let channels = extended_channels.len();
            let taps = rev_kernel.len();
            if channels == 0 || frames == 0 || taps == 0 {
                return Err("Empty FIR convolution dimensions".into());
            }
            let ext_stride = frames + taps - 1;
            let started = Instant::now();
            let mut flat_ext = Vec::with_capacity(channels * ext_stride);
            for ch in extended_channels {
                if ch.len() < ext_stride {
                    return Err("Extended FIR channel shorter than frames + taps - 1".into());
                }
                flat_ext.extend_from_slice(&ch[..ext_stride]);
            }
            let ext_bytes = self.pack_f64_slice(&flat_ext);
            let kern_bytes = self.pack_f64_slice(rev_kernel);
            let out_elems = channels * frames;
            let out_bytes_len = out_elems * 8;

            let (_b0, srv0) = self.create_structured_srv(&ext_bytes, 8)?;
            let (_b1, srv1) = self.create_structured_srv(&kern_bytes, 8)?;
            let (uav_buf, uav, staging) = self.create_structured_uav(out_elems, 8)?;
            let cb = self.create_cbuffer(&FirParams {
                channels: channels as u32,
                frames: frames as u32,
                taps: taps as u32,
                ext_stride: ext_stride as u32,
            })?;
            let raw_out = self.dispatch_and_readback(
                &self.cs_fir,
                &cb,
                &[srv0.0, srv1.0],
                &uav,
                &uav_buf,
                &staging,
                (frames as u32).div_ceil(64),
                channels as u32,
                out_bytes_len,
            )?;
            let flat_out = self.unpack_f64_vec(&raw_out, out_elems);
            let mut channels_out = Vec::with_capacity(channels);
            for ch in 0..channels {
                channels_out.push(flat_out[ch * frames..(ch + 1) * frames].to_vec());
            }
            let transfer_bytes = (ext_bytes.len() + kern_bytes.len() + out_bytes_len) as u64;
            let elapsed_us = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
            Ok((
                channels_out,
                GpuAudioReceipt {
                    adapter_name: self.adapter_name.clone(),
                    engine: if self.native_fp64 {
                        "d3d11_compute_fp64"
                    } else {
                        "d3d11_compute_df48"
                    },
                    precision: if self.native_fp64 {
                        "f64"
                    } else {
                        "double_float_48bit"
                    },
                    unified_memory: self.unified_memory,
                    bytes_processed: ((channels * ext_stride + out_elems) * 8) as u64,
                    transfer_bytes,
                    execution_time_us: elapsed_us,
                },
            ))
        }
    }

    fn compile_one_cs(device: &Com, compile: D3DCompileFn, src: &str) -> Result<Com, String> {
        let mut blob = Com::default();
        let mut errs = Com::default();
        // SAFETY: Valid UTF-8 shader source, NUL-terminated entrypoint & target strings, valid out pointers.
        let hr = unsafe {
            compile(
                src.as_ptr(),
                src.len(),
                null(),
                null_mut(),
                null_mut(),
                b"main\0".as_ptr(),
                b"cs_5_0\0".as_ptr(),
                1 << 15, // D3DCOMPILE_OPTIMIZATION_LEVEL3
                0,
                &mut blob.0,
                &mut errs.0,
            )
        };
        if hr < 0 || blob.0.is_null() {
            let msg = if !errs.0.is_null() {
                // SAFETY: ID3DBlob GetBufferPointer (slot 3) and GetBufferSize (slot 4).
                unsafe {
                    let ptr_fn: unsafe extern "system" fn(P) -> *const u8 = vslot(errs.0, 3);
                    let len_fn: unsafe extern "system" fn(P) -> usize = vslot(errs.0, 4);
                    let p = ptr_fn(errs.0);
                    let n = len_fn(errs.0);
                    if !p.is_null() && n > 0 {
                        String::from_utf8_lossy(std::slice::from_raw_parts(p, n)).into_owned()
                    } else {
                        format!("HRESULT 0x{:08x}", hr as u32)
                    }
                }
            } else {
                format!("HRESULT 0x{:08x}", hr as u32)
            };
            return Err(format!("HLSL cs_5_0 compile failed: {msg}"));
        }
        let (code_ptr, code_len) = unsafe {
            let ptr_fn: unsafe extern "system" fn(P) -> *const c_void = vslot(blob.0, 3);
            let len_fn: unsafe extern "system" fn(P) -> usize = vslot(blob.0, 4);
            (ptr_fn(blob.0), len_fn(blob.0))
        };
        let mut cs = Com::default();
        // SAFETY: ID3D11Device::CreateComputeShader is vtable slot 18.
        let chr = unsafe {
            let f: unsafe extern "system" fn(P, *const c_void, usize, P, *mut P) -> i32 =
                vslot(device.0, 18);
            f(device.0, code_ptr, code_len, null_mut(), &mut cs.0)
        };
        if chr < 0 || cs.0.is_null() {
            return Err(format!("CreateComputeShader failed: 0x{:08x}", chr as u32));
        }
        Ok(cs)
    }

    fn compile_shader_pair(
        device: &Com,
        compile: D3DCompileFn,
        matrix_src: &str,
        fir_src: &str,
    ) -> Result<(Com, Com), String> {
        let cs_matrix = compile_one_cs(device, compile, matrix_src)?;
        let cs_fir = compile_one_cs(device, compile, fir_src)?;
        Ok((cs_matrix, cs_fir))
    }

    fn query_adapter_info(device: &Com) -> (String, bool) {
        let mut dxgi_dev = Com::default();
        // SAFETY: IUnknown::QueryInterface is vtable slot 0.
        let qi_hr = unsafe {
            let f: unsafe extern "system" fn(P, *const Guid, *mut P) -> i32 = vslot(device.0, 0);
            f(device.0, &IID_IDXGIDEVICE, &mut dxgi_dev.0)
        };
        if qi_hr < 0 || dxgi_dev.0.is_null() {
            return ("D3D11 Hardware GPU".into(), false);
        }
        let mut adapter = Com::default();
        // SAFETY: IDXGIDevice::GetAdapter is vtable slot 7.
        let ahr = unsafe {
            let f: unsafe extern "system" fn(P, *mut P) -> i32 = vslot(dxgi_dev.0, 7);
            f(dxgi_dev.0, &mut adapter.0)
        };
        if ahr < 0 || adapter.0.is_null() {
            return ("D3D11 Hardware GPU".into(), false);
        }
        let mut desc = DxgiAdapterDesc {
            description: [0u16; 128],
            vendor_id: 0,
            device_id: 0,
            subsys_id: 0,
            revision: 0,
            dedicated_video_memory: 0,
            dedicated_system_memory: 0,
            shared_system_memory: 0,
            luid_low: 0,
            luid_high: 0,
        };
        // SAFETY: IDXGIAdapter::GetDesc is vtable slot 8.
        let dhr = unsafe {
            let f: unsafe extern "system" fn(P, *mut DxgiAdapterDesc) -> i32 = vslot(adapter.0, 8);
            f(adapter.0, &mut desc)
        };
        if dhr < 0 {
            return ("D3D11 Hardware GPU".into(), false);
        }
        let end = desc
            .description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.description.len());
        let name = String::from_utf16_lossy(&desc.description[..end])
            .trim()
            .to_owned();
        let unified = desc.dedicated_video_memory <= 256 * 1024 * 1024
            && desc.shared_system_memory > desc.dedicated_video_memory;
        (
            if name.is_empty() {
                "D3D11 Hardware GPU".into()
            } else {
                name
            },
            unified,
        )
    }

    fn engine() -> Result<&'static Mutex<GpuAudioEngine>, String> {
        static ENGINE: OnceLock<Result<Mutex<GpuAudioEngine>, String>> = OnceLock::new();
        match ENGINE.get_or_init(|| GpuAudioEngine::init().map(Mutex::new)) {
            Ok(m) => Ok(m),
            Err(e) => Err(e.clone()),
        }
    }

    pub fn is_available() -> bool {
        engine().is_ok()
    }

    pub fn gpu_matrix_mix(
        inputs: &[&[f64]],
        gain_matrix: &[f64],
        out_channels: usize,
        frames: usize,
    ) -> Result<(Vec<Vec<f64>>, GpuAudioReceipt), String> {
        let lock = engine()?;
        let guard = lock
            .lock()
            .map_err(|_| "GPU audio compute engine mutex poisoned".to_string())?;
        guard.matrix_mix(inputs, gain_matrix, out_channels, frames)
    }

    pub fn gpu_fir_convolve(
        extended_channels: &[&[f64]],
        rev_kernel: &[f64],
        frames: usize,
    ) -> Result<(Vec<Vec<f64>>, GpuAudioReceipt), String> {
        let lock = engine()?;
        let guard = lock
            .lock()
            .map_err(|_| "GPU audio compute engine mutex poisoned".to_string())?;
        guard.fir_convolve(extended_channels, rev_kernel, frames)
    }
}

/// True when a hardware GPU compute audio DSP engine is initialized and ready.
pub fn is_available() -> bool {
    #[cfg(windows)]
    {
        win_d3d11::is_available()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Execute multichannel matrix / bus summing on the GPU compute shader:
/// `out[oc][f] = sum_ic gain_matrix[oc * in_ch + ic] * inputs[ic][f]`.
pub fn gpu_matrix_mix(
    inputs: &[&[f64]],
    gain_matrix: &[f64],
    out_channels: usize,
    frames: usize,
) -> Result<(Vec<Vec<f64>>, GpuAudioReceipt), String> {
    #[cfg(windows)]
    {
        win_d3d11::gpu_matrix_mix(inputs, gain_matrix, out_channels, frames)
    }
    #[cfg(not(windows))]
    {
        let _ = (inputs, gain_matrix, out_channels, frames);
        Err("GPU audio compute engine is unavailable on this platform".into())
    }
}

/// Execute multichannel linear-phase FIR convolution on the GPU compute shader:
/// `out[ch][f] = sum_t extended_channels[ch][f + t] * rev_kernel[t]`.
pub fn gpu_fir_convolve(
    extended_channels: &[&[f64]],
    rev_kernel: &[f64],
    frames: usize,
) -> Result<(Vec<Vec<f64>>, GpuAudioReceipt), String> {
    #[cfg(windows)]
    {
        win_d3d11::gpu_fir_convolve(extended_channels, rev_kernel, frames)
    }
    #[cfg(not(windows))]
    {
        let _ = (extended_channels, rev_kernel, frames);
        Err("GPU audio compute engine is unavailable on this platform".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_float_pair_preserves_f64_precision_beyond_fp32() {
        for x in [0.123_456_789_012_345, -1.0 / 3.0, std::f64::consts::PI, 1e-7] {
            let pair = f64_to_df32(x);
            let recon = df32_to_f64(pair);
            assert!(
                (recon - x).abs() < 1e-13,
                "double-float round-trip drift too large for {x}: got {recon}"
            );
        }
    }

    #[test]
    fn gpu_matrix_mix_and_fir_match_cpu_f64_within_studio_precision() {
        if !is_available() {
            return;
        }
        let frames = 512usize;
        let in0: Vec<f64> = (0..frames).map(|i| ((i as f64) * 0.031).sin() * 0.7).collect();
        let in1: Vec<f64> = (0..frames).map(|i| ((i as f64) * 0.073).cos() * 0.5).collect();
        let in2: Vec<f64> = (0..frames).map(|i| ((i as f64) * 0.019).sin() * 0.3).collect();
        let gains = [0.75, 0.25, -0.5, 0.2, 0.8, 0.4]; // 2x3 matrix
        let (gpu_out, receipt) = gpu_matrix_mix(&[&in0, &in1, &in2], &gains, 2, frames)
            .expect("live GPU matrix mix");
        assert!(receipt.transfer_bytes > 0);
        assert!(receipt.bytes_processed > 0);
        assert!(!receipt.adapter_name.is_empty());
        let mut max_err = 0.0f64;
        for f in 0..frames {
            let ref0 = 0.75 * in0[f] + 0.25 * in1[f] - 0.5 * in2[f];
            let ref1 = 0.2 * in0[f] + 0.8 * in1[f] + 0.4 * in2[f];
            max_err = max_err
                .max((gpu_out[0][f] - ref0).abs())
                .max((gpu_out[1][f] - ref1).abs());
        }
        assert!(
            max_err < 1e-11,
            "GPU matrix mix error vs f64 too large: {max_err} (adapter={}, engine={})",
            receipt.adapter_name,
            receipt.engine
        );

        // Linear-phase FIR convolution check (65 taps across 2 channels).
        let taps = 65usize;
        let ext0: Vec<f64> = (0..frames + taps - 1)
            .map(|i| ((i as f64) * 0.05).sin())
            .collect();
        let ext1: Vec<f64> = (0..frames + taps - 1)
            .map(|i| ((i as f64) * 0.09).cos())
            .collect();
        let kernel: Vec<f64> = (0..taps)
            .map(|t| {
                let d = t as f64 - 32.0;
                if d == 0.0 {
                    0.5
                } else {
                    (0.5 * std::f64::consts::PI * d).sin() / (std::f64::consts::PI * d)
                }
            })
            .collect();
        let (fir_gpu, fir_rcpt) =
            gpu_fir_convolve(&[&ext0, &ext1], &kernel, frames).expect("live GPU FIR");
        assert!(fir_rcpt.transfer_bytes > 0);
        let mut max_fir_err = 0.0f64;
        for f in 0..frames {
            let mut r0 = 0.0;
            let mut r1 = 0.0;
            for t in 0..taps {
                r0 += ext0[f + t] * kernel[t];
                r1 += ext1[f + t] * kernel[t];
            }
            max_fir_err = max_fir_err
                .max((fir_gpu[0][f] - r0).abs())
                .max((fir_gpu[1][f] - r1).abs());
        }
        assert!(
            max_fir_err < 1e-10,
            "GPU FIR convolution error vs f64 too large: {max_fir_err}"
        );
    }
}
