// Stream capture: DXGI Desktop Duplication (D3D11) + WASAPI Audio Loopback
// + Windows Media Foundation H.264/AAC MP4 SinkWriter with QPC wall-clock A/V sync.

use crate::disc::R;
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Clone, Debug)]
pub struct CaptureSource {
    pub id: String,
    pub label: String,
    pub hwnd: isize,
}

pub struct CaptureHandle {
    stop: Arc<AtomicBool>,
    started: Instant,
    frames: Arc<AtomicU64>,
    _output: PathBuf,
    worker: Option<JoinHandle<R<CaptureSummary>>>,
}

#[derive(Clone, Debug)]
pub struct CaptureSummary {
    pub output: PathBuf,
    pub frames: u64,
    pub duration_ms: u64,
    pub backend: String,
}

impl CaptureHandle {
    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }
    pub fn frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }
    pub fn stop(mut self) -> R<CaptureSummary> {
        self.stop.store(true, Ordering::SeqCst);
        match self.worker.take() {
            Some(j) => j.join().map_err(|_| "Capture worker panicked".to_string())?,
            None => Err("Capture already stopped".into()),
        }
    }
}

/// Convert BGRA8888 (top-down, w*h*4) to NV12 (Y plane w*h + interleaved UV plane w*h/2).
pub fn bgra_to_nv12(bgra: &[u8], w: usize, h: usize, nv12: &mut [u8]) {
    let y_len = w * h;
    let (y_plane, uv_plane) = nv12.split_at_mut(y_len);
    for y in 0..h {
        let row = y * w * 4;
        let y_row = y * w;
        for x in 0..w {
            let p = row + x * 4;
            let b = bgra[p] as i32;
            let g = bgra[p + 1] as i32;
            let r = bgra[p + 2] as i32;
            let yy = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
            y_plane[y_row + x] = yy.clamp(16, 235) as u8;
        }
        if y % 2 == 0 {
            let uv_row = (y / 2) * w;
            let row2 = (y + 1).min(h - 1) * w * 4;
            for x in (0..w).step_by(2) {
                let p00 = row + x * 4;
                let p01 = row + (x + 1).min(w - 1) * 4;
                let p10 = row2 + x * 4;
                let p11 = row2 + (x + 1).min(w - 1) * 4;
                let b = (bgra[p00] as i32 + bgra[p01] as i32 + bgra[p10] as i32 + bgra[p11] as i32) >> 2;
                let g = (bgra[p00 + 1] as i32 + bgra[p01 + 1] as i32 + bgra[p10 + 1] as i32 + bgra[p11 + 1] as i32) >> 2;
                let r = (bgra[p00 + 2] as i32 + bgra[p01 + 2] as i32 + bgra[p10 + 2] as i32 + bgra[p11 + 2] as i32) >> 2;
                let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
                let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
                uv_plane[uv_row + x] = u.clamp(16, 240) as u8;
                uv_plane[uv_row + x + 1] = v.clamp(16, 240) as u8;
            }
        }
    }
}

/// Linearly resample interleaved 16-bit stereo PCM from src_rate Hz to dst_rate Hz.
pub fn resample_stereo_i16(src: &[i16], src_rate: u32, dst_rate: u32) -> Vec<i16> {
    if src.len() < 2 || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return src.to_vec();
    }
    let src_frames = src.len() / 2;
    let dst_frames = (((src_frames as u64) * (dst_rate as u64) + (src_rate as u64 / 2))
        / (src_rate as u64))
        .max(1) as usize;
    let mut out = Vec::with_capacity(dst_frames * 2);
    let ratio = src_rate as f64 / dst_rate as f64;
    for i in 0..dst_frames {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(src_frames - 1);
        let next = (idx + 1).min(src_frames - 1);
        let frac = pos - idx as f64;
        let l = src[idx * 2] as f64 * (1.0 - frac) + src[next * 2] as f64 * frac;
        let r = src[idx * 2 + 1] as f64 * (1.0 - frac) + src[next * 2 + 1] as f64 * frac;
        out.push(l.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16);
        out.push(r.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16);
    }
    out
}

/// Convert QPC tick delta to Media Foundation 100-nanosecond (HNS) units.
pub fn qpc_delta_to_hns(delta_ticks: i64, freq: i64) -> i64 {
    if delta_ticks <= 0 || freq <= 0 {
        return 0;
    }
    ((delta_ticks as i128 * 10_000_000) / (freq as i128)) as i64
}

#[cfg(not(windows))]
pub fn list_sources() -> Vec<CaptureSource> {
    vec![CaptureSource {
        id: "screen:0".into(),
        label: "Primary Display".into(),
        hwnd: 0,
    }]
}

#[cfg(not(windows))]
pub fn start_capture(_source: &CaptureSource, _out: PathBuf, _fps: u32) -> R<CaptureHandle> {
    Err("DXGI/WASAPI stream capture requires Windows".into())
}

#[cfg(windows)]
mod win {
    use super::*;
    use std::ffi::c_void;

    type H = isize;
    type P = *mut c_void;
    const fn nil() -> P {
        std::ptr::null_mut()
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct G(u32, u16, u16, [u8; 8]);
    const fn g(v: u128) -> G {
        let b = v.to_be_bytes();
        G(
            u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
            u16::from_be_bytes([b[4], b[5]]),
            u16::from_be_bytes([b[6], b[7]]),
            [b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]],
        )
    }
    const fn kind(id: u32) -> G {
        G(id, 0x0000, 0x0010, [0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71])
    }

    // Media Foundation GUIDs
    const MAJOR: G = g(0x48eba18ef8c94687bf110a74c9f96a8f);
    const SUB: G = g(0xf7e34c9a42e84714b74bcb29d72c35e5);
    const SIZE: G = g(0x1652c33dd6b24012b83472030849a37d);
    const RATE: G = g(0xc459a2e83d2c4e44b132fee5156c7bb0);
    const PAR: G = g(0xc6376a1e8d0a4027be456d9a0ad39bb6);
    const INT: G = g(0xe2724bb8e6764806b4b2a8d6efb44ccd);
    const BPS: G = g(0x20332624fb0d4d9ebd0dcbf6786c102e);
    const CHANNELS: G = g(0x37e48bf5645e4c5b89deada9e29b696a);
    const HZ: G = g(0x5faeeae702904c319e8ac534f68d9dba);
    const BITS: G = g(0xf2deb57f40fa4764aa33ed4f2d1ff669);
    const BYTES: G = g(0x1aab75c8cfef451cab95ac034b8e1731);
    const HW: G = g(0xa634a91c822b41b9a4944de4643612b0);
    const VID: G = kind(0x73646976);
    const AUD: G = kind(0x73647561);
    const NV12: G = kind(u32::from_le_bytes(*b"NV12"));
    const H264: G = kind(u32::from_le_bytes(*b"H264"));
    const PCM: G = kind(1);
    const AAC: G = kind(0x1610);

    // DXGI / D3D11 / WASAPI GUIDs
    const IID_IDXGIDEVICE: G = g(0x54ec77fa137744e68c3288fd5f44c84c);
    const IID_IDXGI_OUTPUT1: G = g(0x00cddea8939b4b83a340a685226666cc);
    const IID_ID3D11_TEXTURE2D: G = g(0x6f15aaf2d2084e899ab4489535d34f9c);
    const CLSID_MMDEVICE_ENUMERATOR: G = g(0xbcde0395e52f467c8e3d_c4579291692e);
    const IID_IMMDEVICE_ENUMERATOR: G = g(0xa95664d296144f35a746_de8db63617e6);
    const IID_IAUDIO_CLIENT: G = g(0x1cb9ad4cdbfa4c32b178_c2f568a703b2);
    const IID_IAUDIO_CAPTURE_CLIENT: G = g(0xc8adbd64e71e48a0a4de_185c395cd317);

    const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
    const AUDCLNT_STREAMFLAGS_LOOPBACK: u32 = 0x0002_0000;
    const DXGI_ERROR_WAIT_TIMEOUT: i32 = 0x887A_0027u32 as i32;
    const DXGI_ERROR_ACCESS_LOST: i32 = 0x887A_0026u32 as i32;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Rect {
        l: i32,
        t: i32,
        r: i32,
        b: i32,
    }

    #[repr(C)]
    struct BitmapInfoHeader {
        size: u32,
        width: i32,
        height: i32,
        planes: u16,
        bit_count: u16,
        compression: u32,
        size_image: u32,
        x_ppm: i32,
        y_ppm: i32,
        clr_used: u32,
        clr_important: u32,
    }

    #[repr(C)]
    struct WaveFormatEx {
        format_tag: u16,
        channels: u16,
        samples_per_sec: u32,
        avg_bytes_per_sec: u32,
        block_align: u16,
        bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct D3D11Texture2DDesc {
        width: u32,
        height: u32,
        mip_levels: u32,
        array_size: u32,
        format: u32,
        sample_count: u32,
        sample_quality: u32,
        usage: u32,
        bind_flags: u32,
        cpu_access_flags: u32,
        misc_flags: u32,
    }

    #[repr(C)]
    struct D3D11MappedSubresource {
        p_data: *const u8,
        row_pitch: u32,
        depth_pitch: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct DxgiOutduplFrameInfo {
        last_present_time: i64,
        last_mouse_update_time: i64,
        accumulated_frames: u32,
        rects_coalesced: i32,
        protected_content_masked_out: i32,
        pointer_x: i32,
        pointer_y: i32,
        pointer_visible: i32,
        total_metadata_buffer_size: u32,
        pointer_shape_buffer_size: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn QueryPerformanceFrequency(freq: *mut i64) -> i32;
        fn QueryPerformanceCounter(count: *mut i64) -> i32;
    }
    #[link(name = "user32")]
    extern "system" {
        fn GetSystemMetrics(i: i32) -> i32;
        fn GetDC(w: H) -> H;
        fn ReleaseDC(w: H, dc: H) -> i32;
        fn GetWindowRect(w: H, r: *mut Rect) -> i32;
        fn IsWindowVisible(w: H) -> i32;
        fn GetWindowTextW(w: H, buf: *mut u16, max: i32) -> i32;
        fn EnumWindows(cb: unsafe extern "system" fn(H, isize) -> i32, lparam: isize) -> i32;
        fn PrintWindow(w: H, dc: H, flags: u32) -> i32;
    }
    #[link(name = "gdi32")]
    extern "system" {
        fn CreateCompatibleDC(dc: H) -> H;
        fn DeleteDC(dc: H) -> i32;
        fn CreateCompatibleBitmap(dc: H, w: i32, h: i32) -> H;
        fn SelectObject(dc: H, obj: H) -> H;
        fn DeleteObject(obj: H) -> i32;
        fn BitBlt(dst: H, x: i32, y: i32, w: i32, h: i32, src: H, sx: i32, sy: i32, rop: u32) -> i32;
        fn GetDIBits(dc: H, bmp: H, start: u32, lines: u32, bits: P, bmi: *mut BitmapInfoHeader, usage: u32) -> i32;
    }
    #[link(name = "d3d11")]
    extern "system" {
        fn D3D11CreateDevice(
            adapter: P,
            driver_type: u32,
            software: H,
            flags: u32,
            feature_levels: *const u32,
            num_levels: u32,
            sdk_version: u32,
            device: *mut P,
            feature_level: *mut u32,
            ctx: *mut P,
        ) -> i32;
    }
    #[link(name = "ole32")]
    extern "system" {
        fn CoInitializeEx(a: P, f: u32) -> i32;
        fn CoUninitialize();
        fn CoCreateInstance(c: *const u8, u: H, f: u32, i: *const u8, o: *mut H) -> i32;
        fn CoTaskMemFree(p: *mut u16);
    }
    #[link(name = "mfplat")]
    extern "system" {
        fn MFStartup(ver: u32, flags: u32) -> i32;
        fn MFShutdown() -> i32;
        fn MFCreateAttributes(p: *mut P, n: u32) -> i32;
        fn MFCreateMediaType(p: *mut P) -> i32;
        fn MFCreateSample(p: *mut P) -> i32;
        fn MFCreateMemoryBuffer(max_len: u32, p: *mut P) -> i32;
    }
    #[link(name = "mfreadwrite")]
    extern "system" {
        fn MFCreateSinkWriterFromURL(w: *const u16, stream: P, attr: P, p: *mut P) -> i32;
    }

    fn qpc_freq() -> i64 {
        let mut f = 0i64;
        unsafe { QueryPerformanceFrequency(&mut f) };
        f.max(1)
    }
    fn qpc_now() -> i64 {
        let mut c = 0i64;
        unsafe { QueryPerformanceCounter(&mut c) };
        c
    }

    struct Com(P);
    impl Default for Com {
        fn default() -> Self {
            Self(nil())
        }
    }
    impl Drop for Com {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let vtbl = *(self.0 as *const *const P);
                    let rel: unsafe extern "system" fn(P) -> u32 = std::mem::transmute(*vtbl.add(2));
                    rel(self.0);
                }
            }
        }
    }

    macro_rules! vcall {
        ($obj:expr, $idx:expr $(, $ty:ty => $arg:expr)*) => {
            unsafe {
                let vtbl = *($obj.0 as *const *const P);
                let f: unsafe extern "system" fn(P $(, $ty)*) -> i32 = std::mem::transmute(*vtbl.add($idx));
                f($obj.0 $(, $arg)*)
            }
        };
    }

    macro_rules! vcall_void {
        ($obj:expr, $idx:expr $(, $ty:ty => $arg:expr)*) => {
            unsafe {
                let vtbl = *($obj.0 as *const *const P);
                let f: unsafe extern "system" fn(P $(, $ty)*) = std::mem::transmute(*vtbl.add($idx));
                f($obj.0 $(, $arg)*)
            }
        };
    }

    fn ck(hr: i32, ctx: &str) -> R<()> {
        if hr < 0 {
            Err(format!("{ctx}: HRESULT 0x{:08x}", hr as u32))
        } else {
            Ok(())
        }
    }

    unsafe extern "system" fn enum_win_cb(hwnd: H, lparam: isize) -> i32 {
        if IsWindowVisible(hwnd) == 0 {
            return 1;
        }
        let mut buf = [0u16; 256];
        let len = GetWindowTextW(hwnd, buf.as_mut_ptr(), 255);
        if len <= 0 {
            return 1;
        }
        let title = String::from_utf16_lossy(&buf[..len as usize]).trim().to_string();
        if title.is_empty() || title == "Program Manager" {
            return 1;
        }
        let mut r = Rect::default();
        if GetWindowRect(hwnd, &mut r) == 0 || (r.r - r.l) < 160 || (r.b - r.t) < 120 {
            return 1;
        }
        let list = &mut *(lparam as *mut Vec<CaptureSource>);
        list.push(CaptureSource {
            id: format!("hwnd:{hwnd}"),
            label: title,
            hwnd,
        });
        1
    }

    pub fn list_sources() -> Vec<CaptureSource> {
        let w = unsafe { GetSystemMetrics(0) };
        let h = unsafe { GetSystemMetrics(1) };
        let mut list = vec![CaptureSource {
            id: "monitor:0".into(),
            label: format!("Primary Display ({w}x{h}) — DXGI"),
            hwnd: 0,
        }];
        unsafe {
            EnumWindows(enum_win_cb, (&mut list as *mut Vec<CaptureSource>) as isize);
        }
        list
    }

    /// Real DXGI Desktop Duplication session kept alive across the capture loop.
    struct DxgiDuplicator {
        dev: Com,
        ctx: Com,
        dup: Com,
        staging: Com,
        width: usize,
        height: usize,
    }

    impl DxgiDuplicator {
        fn open() -> R<Self> {
            let mut dev = Com::default();
            let mut ctx = Com::default();
            let mut fl = 0u32;
            ck(
                unsafe {
                    D3D11CreateDevice(
                        nil(),
                        1, // D3D_DRIVER_TYPE_HARDWARE
                        0,
                        0,
                        std::ptr::null(),
                        0,
                        7, // D3D11_SDK_VERSION
                        &mut dev.0,
                        &mut fl,
                        &mut ctx.0,
                    )
                },
                "D3D11CreateDevice",
            )?;
            let mut dxgi_dev = Com::default();
            ck(
                vcall!(dev, 0, *const G => &IID_IDXGIDEVICE, *mut P => &mut dxgi_dev.0),
                "QI IDXGIDevice",
            )?;
            let mut adapter = Com::default();
            ck(
                vcall!(dxgi_dev, 7, *mut P => &mut adapter.0),
                "IDXGIDevice::GetAdapter",
            )?;
            let mut output = Com::default();
            ck(
                vcall!(adapter, 7, u32 => 0, *mut P => &mut output.0),
                "IDXGIAdapter::EnumOutputs(0)",
            )?;
            let mut output1 = Com::default();
            ck(
                vcall!(output, 0, *const G => &IID_IDXGI_OUTPUT1, *mut P => &mut output1.0),
                "QI IDXGIOutput1",
            )?;
            let mut dup = Com::default();
            ck(
                vcall!(output1, 22, P => dev.0, *mut P => &mut dup.0),
                "IDXGIOutput1::DuplicateOutput",
            )?;
            Ok(Self {
                dev,
                ctx,
                dup,
                staging: Com::default(),
                width: 0,
                height: 0,
            })
        }

        /// Acquire the next desktop frame via IDXGIOutputDuplication::AcquireNextFrame.
        /// Returns Ok(true) if a new frame was copied into bgra_out, Ok(false) on timeout (screen unchanged).
        fn acquire_bgra(&mut self, timeout_ms: u32, dst_w: usize, dst_h: usize, bgra_out: &mut [u8]) -> R<bool> {
            let mut info = DxgiOutduplFrameInfo::default();
            let mut res = Com::default();
            let hr = vcall!(
                self.dup,
                8,
                u32 => timeout_ms,
                *mut DxgiOutduplFrameInfo => &mut info,
                *mut P => &mut res.0
            );
            if hr == DXGI_ERROR_WAIT_TIMEOUT {
                return Ok(false);
            }
            if hr == DXGI_ERROR_ACCESS_LOST {
                return Err("DXGI_ACCESS_LOST".into());
            }
            ck(hr, "IDXGIOutputDuplication::AcquireNextFrame")?;

            let mut tex = Com::default();
            let qi_hr = vcall!(res, 0, *const G => &IID_ID3D11_TEXTURE2D, *mut P => &mut tex.0);
            if qi_hr < 0 || tex.0.is_null() {
                let _ = vcall!(self.dup, 14);
                return ck(qi_hr, "QI ID3D11Texture2D").map(|_| false);
            }

            let mut desc = D3D11Texture2DDesc::default();
            vcall_void!(tex, 10, *mut D3D11Texture2DDesc => &mut desc);
            let tw = desc.width as usize;
            let th = desc.height as usize;

            if self.staging.0.is_null() || self.width != tw || self.height != th {
                let mut sdesc = desc;
                sdesc.mip_levels = 1;
                sdesc.array_size = 1;
                sdesc.sample_count = 1;
                sdesc.sample_quality = 0;
                sdesc.usage = 3; // D3D11_USAGE_STAGING
                sdesc.bind_flags = 0;
                sdesc.cpu_access_flags = 0x20000; // D3D11_CPU_ACCESS_READ
                sdesc.misc_flags = 0;
                let mut st = Com::default();
                let chr = vcall!(
                    self.dev,
                    5,
                    *const D3D11Texture2DDesc => &sdesc,
                    P => nil(),
                    *mut P => &mut st.0
                );
                if chr < 0 {
                    let _ = vcall!(self.dup, 14);
                    return ck(chr, "ID3D11Device::CreateTexture2D(staging)").map(|_| false);
                }
                self.staging = st;
                self.width = tw;
                self.height = th;
            }

            // ID3D11DeviceContext::CopyResource (vtable 47)
            vcall_void!(self.ctx, 47, P => self.staging.0, P => tex.0);

            // ID3D11DeviceContext::Map (vtable 14): D3D11_MAP_READ = 1
            let mut mapped = D3D11MappedSubresource {
                p_data: std::ptr::null(),
                row_pitch: 0,
                depth_pitch: 0,
            };
            let mhr = vcall!(
                self.ctx,
                14,
                P => self.staging.0,
                u32 => 0,
                u32 => 1,
                u32 => 0,
                *mut D3D11MappedSubresource => &mut mapped
            );
            if mhr < 0 || mapped.p_data.is_null() {
                let _ = vcall!(self.dup, 14);
                return ck(mhr, "ID3D11DeviceContext::Map").map(|_| false);
            }

            let copy_w = dst_w.min(tw);
            let copy_h = dst_h.min(th);
            let pitch = mapped.row_pitch as usize;
            unsafe {
                for y in 0..copy_h {
                    let src_row = mapped.p_data.add(y * pitch);
                    let dst_row = bgra_out.as_mut_ptr().add(y * dst_w * 4);
                    std::ptr::copy_nonoverlapping(src_row, dst_row, copy_w * 4);
                }
            }
            // ID3D11DeviceContext::Unmap (vtable 15)
            vcall_void!(self.ctx, 15, P => self.staging.0, u32 => 0);
            // IDXGIOutputDuplication::ReleaseFrame (vtable 14)
            let _ = vcall!(self.dup, 14);
            Ok(true)
        }
    }

    struct WasapiLoopback {
        client: Com,
        capture: Com,
        channels: u16,
        sample_rate: u32,
        bits: u16,
        is_float: bool,
    }

    impl WasapiLoopback {
        fn open() -> Option<Self> {
            let mut enumerator = Com::default();
            let hr = unsafe {
                CoCreateInstance(
                    &CLSID_MMDEVICE_ENUMERATOR as *const G as *const u8,
                    0,
                    23,
                    &IID_IMMDEVICE_ENUMERATOR as *const G as *const u8,
                    &mut enumerator.0 as *mut P as *mut H,
                )
            };
            if hr < 0 || enumerator.0.is_null() {
                return None;
            }
            let mut device = Com::default();
            if vcall!(enumerator, 4, u32 => 0, u32 => 0, *mut P => &mut device.0) < 0 {
                return None;
            }
            let mut client = Com::default();
            if vcall!(device, 3, *const G => &IID_IAUDIO_CLIENT, u32 => 23, P => nil(), *mut P => &mut client.0) < 0 {
                return None;
            }
            let mut fmt_ptr: P = nil();
            if vcall!(client, 8, *mut P => &mut fmt_ptr) < 0 || fmt_ptr.is_null() {
                return None;
            }
            let (channels, sample_rate, bits, is_float) = unsafe {
                let w = &*(fmt_ptr as *const WaveFormatEx);
                let is_f = w.format_tag == 3 || (w.format_tag == 0xFFFE && w.bits_per_sample == 32);
                (w.channels, w.samples_per_sec, w.bits_per_sample, is_f)
            };
            let init_hr = vcall!(
                client,
                3,
                u32 => AUDCLNT_SHAREMODE_SHARED,
                u32 => AUDCLNT_STREAMFLAGS_LOOPBACK,
                i64 => 10_000_000,
                i64 => 0,
                P => fmt_ptr,
                P => nil()
            );
            unsafe { CoTaskMemFree(fmt_ptr as *mut u16) };
            if init_hr < 0 {
                return None;
            }
            let mut capture = Com::default();
            if vcall!(client, 14, *const G => &IID_IAUDIO_CAPTURE_CLIENT, *mut P => &mut capture.0) < 0 {
                return None;
            }
            if vcall!(client, 10) < 0 {
                return None;
            }
            Some(Self {
                client,
                capture,
                channels,
                sample_rate,
                bits,
                is_float,
            })
        }

        /// Drain available WASAPI loopback audio and return stereo 16-bit PCM resampled to 48 kHz.
        fn read_stereo_48k_pcm(&self) -> Vec<u8> {
            let mut stereo_src: Vec<i16> = Vec::new();
            loop {
                let mut pkt_len = 0u32;
                if vcall!(self.capture, 5, *mut u32 => &mut pkt_len) < 0 || pkt_len == 0 {
                    break;
                }
                let mut data_ptr: P = nil();
                let mut num_frames = 0u32;
                let mut flags = 0u32;
                let mut dev_pos = 0u64;
                let mut qpc_pos = 0u64;
                let hr = vcall!(
                    self.capture,
                    3,
                    *mut P => &mut data_ptr,
                    *mut u32 => &mut num_frames,
                    *mut u32 => &mut flags,
                    *mut u64 => &mut dev_pos,
                    *mut u64 => &mut qpc_pos
                );
                if hr < 0 {
                    break;
                }
                let silent = (flags & 2) != 0 || data_ptr.is_null();
                let ch = self.channels.max(1) as usize;
                if silent {
                    stereo_src.resize(stereo_src.len() + num_frames as usize * 2, 0i16);
                } else if self.is_float && self.bits == 32 {
                    let floats = unsafe {
                        std::slice::from_raw_parts(data_ptr as *const f32, num_frames as usize * ch)
                    };
                    for f in 0..num_frames as usize {
                        let l = (floats[f * ch].clamp(-1.0, 1.0) * 32767.0) as i16;
                        let r = (floats[f * ch + (1.min(ch - 1))].clamp(-1.0, 1.0) * 32767.0) as i16;
                        stereo_src.push(l);
                        stereo_src.push(r);
                    }
                } else if self.bits == 16 {
                    let samples = unsafe {
                        std::slice::from_raw_parts(data_ptr as *const i16, num_frames as usize * ch)
                    };
                    for f in 0..num_frames as usize {
                        let l = samples[f * ch];
                        let r = samples[f * ch + (1.min(ch - 1))];
                        stereo_src.push(l);
                        stereo_src.push(r);
                    }
                }
                let _ = vcall!(self.capture, 4, u32 => num_frames);
            }
            if stereo_src.is_empty() {
                return Vec::new();
            }
            let resampled = resample_stereo_i16(&stereo_src, self.sample_rate, 48000);
            let mut out = Vec::with_capacity(resampled.len() * 2);
            for s in resampled {
                out.extend_from_slice(&s.to_le_bytes());
            }
            out
        }
    }

    impl Drop for WasapiLoopback {
        fn drop(&mut self) {
            let _ = vcall!(self.client, 11);
        }
    }

    fn set_u32(t: &Com, k: G, v: u32) -> R<()> {
        ck(vcall!(t, 21, *const G => &k, u32 => v), "MF SetUINT32")
    }
    fn set_pair(t: &Com, k: G, hi: u32, lo: u32) -> R<()> {
        ck(
            vcall!(t, 22, *const G => &k, u64 => ((hi as u64) << 32) | (lo as u64)),
            "MF SetUINT64",
        )
    }
    fn set_guid(t: &Com, k: G, v: G) -> R<()> {
        ck(vcall!(t, 24, *const G => &k, *const G => &v), "MF SetGUID")
    }

    fn capture_window_bgra(hwnd: H, w: i32, h: i32, out_bgra: &mut [u8]) -> R<()> {
        unsafe {
            let src_dc = GetDC(hwnd);
            if src_dc == 0 {
                return Err("GetDC failed".into());
            }
            let mem_dc = CreateCompatibleDC(src_dc);
            let bmp = CreateCompatibleBitmap(src_dc, w, h);
            let old = SelectObject(mem_dc, bmp);
            if hwnd != 0 {
                let ok = PrintWindow(hwnd, mem_dc, 2);
                if ok == 0 {
                    BitBlt(mem_dc, 0, 0, w, h, src_dc, 0, 0, 0x00CC0020);
                }
            } else {
                BitBlt(mem_dc, 0, 0, w, h, src_dc, 0, 0, 0x00CC0020);
            }
            let mut bmi = BitmapInfoHeader {
                size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                width: w,
                height: -h,
                planes: 1,
                bit_count: 32,
                compression: 0,
                size_image: 0,
                x_ppm: 0,
                y_ppm: 0,
                clr_used: 0,
                clr_important: 0,
            };
            GetDIBits(
                mem_dc,
                bmp,
                0,
                h as u32,
                out_bgra.as_mut_ptr() as P,
                &mut bmi,
                0,
            );
            SelectObject(mem_dc, old);
            DeleteObject(bmp);
            DeleteDC(mem_dc);
            ReleaseDC(hwnd, src_dc);
        }
        Ok(())
    }

    pub fn start_capture(source: &CaptureSource, out: PathBuf, fps: u32) -> R<CaptureHandle> {
        let fps = fps.clamp(5, 60);
        let hwnd = source.hwnd;
        let (raw_w, raw_h) = if hwnd != 0 {
            let mut r = Rect::default();
            unsafe { GetWindowRect(hwnd, &mut r) };
            ((r.r - r.l).max(64), (r.b - r.t).max(64))
        } else {
            unsafe { (GetSystemMetrics(0).max(64), GetSystemMetrics(1).max(64)) }
        };
        let w = (raw_w as usize) & !1;
        let h = (raw_h as usize) & !1;

        let stop = Arc::new(AtomicBool::new(false));
        let frames = Arc::new(AtomicU64::new(0));
        let stop_c = stop.clone();
        let frames_c = frames.clone();
        let out_c = out.clone();

        let worker = thread::spawn(move || -> R<CaptureSummary> {
            unsafe {
                let _ = CoInitializeEx(nil(), 0);
                ck(MFStartup(0x0002_0070, 0), "MFStartup")?;
            }
            struct Guard;
            impl Drop for Guard {
                fn drop(&mut self) {
                    unsafe {
                        let _ = MFShutdown();
                        CoUninitialize();
                    }
                }
            }
            let _guard = Guard;

            // Use real DXGI Desktop Duplication for monitor capture (hwnd == 0).
            // Use PrintWindow only when the user specifically picked a single window (hwnd != 0).
            let mut dxgi = if hwnd == 0 {
                DxgiDuplicator::open().ok()
            } else {
                None
            };
            let backend = if dxgi.is_some() {
                "DXGI Desktop Duplication (D3D11) + WASAPI Loopback + Media Foundation H.264/AAC"
            } else if hwnd != 0 {
                "Win32 Window Capture + WASAPI Loopback + Media Foundation H.264/AAC"
            } else {
                "Win32 Display Capture + WASAPI Loopback + Media Foundation H.264/AAC"
            };

            let wasapi = WasapiLoopback::open();

            // Create Media Foundation MP4 SinkWriter
            let mut attr = Com::default();
            ck(unsafe { MFCreateAttributes(&mut attr.0, 2) }, "MFCreateAttributes")?;
            set_u32(&attr, HW, 1)?;

            let mut wide: Vec<u16> = out_c.to_string_lossy().encode_utf16().collect();
            wide.push(0);
            let mut writer = Com::default();
            ck(
                unsafe { MFCreateSinkWriterFromURL(wide.as_ptr(), nil(), attr.0, &mut writer.0) },
                "MFCreateSinkWriterFromURL",
            )?;

            // Output video stream (H.264)
            let mut v_out = Com::default();
            ck(unsafe { MFCreateMediaType(&mut v_out.0) }, "MFCreateMediaType v_out")?;
            set_guid(&v_out, MAJOR, VID)?;
            set_guid(&v_out, SUB, H264)?;
            set_u32(&v_out, BPS, 8_000_000)?;
            set_u32(&v_out, INT, 2)?;
            set_pair(&v_out, SIZE, w as u32, h as u32)?;
            set_pair(&v_out, RATE, fps, 1)?;
            set_pair(&v_out, PAR, 1, 1)?;
            let mut v_stream = 0u32;
            ck(vcall!(writer, 3, P => v_out.0, *mut u32 => &mut v_stream), "AddStream v")?;

            // Input video stream (NV12)
            let mut v_in = Com::default();
            ck(unsafe { MFCreateMediaType(&mut v_in.0) }, "MFCreateMediaType v_in")?;
            set_guid(&v_in, MAJOR, VID)?;
            set_guid(&v_in, SUB, NV12)?;
            set_u32(&v_in, INT, 2)?;
            set_pair(&v_in, SIZE, w as u32, h as u32)?;
            set_pair(&v_in, RATE, fps, 1)?;
            set_pair(&v_in, PAR, 1, 1)?;
            ck(vcall!(writer, 4, u32 => v_stream, P => v_in.0, P => nil()), "SetInputMediaType v")?;

            // Output audio stream (AAC 48kHz stereo 192kbps)
            let mut a_out = Com::default();
            ck(unsafe { MFCreateMediaType(&mut a_out.0) }, "MFCreateMediaType a_out")?;
            set_guid(&a_out, MAJOR, AUD)?;
            set_guid(&a_out, SUB, AAC)?;
            set_u32(&a_out, CHANNELS, 2)?;
            set_u32(&a_out, HZ, 48000)?;
            set_u32(&a_out, BITS, 16)?;
            set_u32(&a_out, BYTES, 24000)?;
            let mut a_stream = 0u32;
            ck(vcall!(writer, 3, P => a_out.0, *mut u32 => &mut a_stream), "AddStream a")?;

            // Input audio stream (PCM 48kHz 16-bit stereo)
            let mut a_in = Com::default();
            ck(unsafe { MFCreateMediaType(&mut a_in.0) }, "MFCreateMediaType a_in")?;
            set_guid(&a_in, MAJOR, AUD)?;
            set_guid(&a_in, SUB, PCM)?;
            set_u32(&a_in, CHANNELS, 2)?;
            set_u32(&a_in, HZ, 48000)?;
            set_u32(&a_in, BITS, 16)?;
            set_u32(&a_in, BYTES, 48000 * 4)?;
            ck(vcall!(writer, 4, u32 => a_stream, P => a_in.0, P => nil()), "SetInputMediaType a")?;

            ck(vcall!(writer, 5), "BeginWriting")?;

            let mut bgra = vec![0u8; w * h * 4];
            let mut nv12 = vec![0u8; w * h * 3 / 2];
            let frame_dur_hns: i64 = 10_000_000 / fps as i64;
            let frame_interval = Duration::from_nanos(1_000_000_000 / fps as u64);
            let timeout_ms = (1000 / fps).clamp(8, 33);
            let freq = qpc_freq();
            let qpc_start = qpc_now();
            let start_time = Instant::now();
            let mut v_idx: u64 = 0;
            let mut last_v_ts: i64 = -1;
            let mut audio_samples_written: u64 = 0;
            let mut have_frame = false;

            // Prime first frame via DXGI before loop so static screens still produce a real frame immediately
            if let Some(ref mut d) = dxgi {
                if let Ok(true) = d.acquire_bgra(100, w, h, &mut bgra) {
                    have_frame = true;
                }
            }

            while !stop_c.load(Ordering::Relaxed) {
                let tick = Instant::now();

                if let Some(ref mut d) = dxgi {
                    match d.acquire_bgra(timeout_ms, w, h, &mut bgra) {
                        Ok(true) => {
                            have_frame = true;
                        }
                        Ok(false) => {
                            // Screen unchanged during timeout — reuse last DXGI frame if we have one,
                            // or grab one initial frame if desktop has not presented yet.
                            if !have_frame {
                                let _ = capture_window_bgra(0, w as i32, h as i32, &mut bgra);
                                have_frame = true;
                            }
                        }
                        Err(e) if e == "DXGI_ACCESS_LOST" => {
                            dxgi = DxgiDuplicator::open().ok();
                        }
                        Err(_) => {}
                    }
                } else {
                    capture_window_bgra(hwnd, w as i32, h as i32, &mut bgra)?;
                }

                // Stamp EVERY video frame with real QPC wall-clock HNS timestamp!
                let now_hns = qpc_delta_to_hns(qpc_now() - qpc_start, freq);
                let v_ts = if v_idx == 0 {
                    0
                } else {
                    now_hns.max(last_v_ts + 1)
                };
                last_v_ts = v_ts;

                bgra_to_nv12(&bgra, w, h, &mut nv12);

                let mut v_buf = Com::default();
                ck(unsafe { MFCreateMemoryBuffer(nv12.len() as u32, &mut v_buf.0) }, "MFCreateMemoryBuffer v")?;
                let mut raw: P = nil();
                let mut max_len = 0u32;
                let mut cur_len = 0u32;
                ck(vcall!(v_buf, 3, *mut P => &mut raw, *mut u32 => &mut max_len, *mut u32 => &mut cur_len), "Lock v")?;
                unsafe { std::ptr::copy_nonoverlapping(nv12.as_ptr(), raw as *mut u8, nv12.len()) };
                let _ = vcall!(v_buf, 4);
                ck(vcall!(v_buf, 6, u32 => nv12.len() as u32), "SetCurrentLength v")?;

                let mut v_sample = Com::default();
                ck(unsafe { MFCreateSample(&mut v_sample.0) }, "MFCreateSample v")?;
                ck(vcall!(v_sample, 42, P => v_buf.0), "AddBuffer v")?;
                ck(vcall!(v_sample, 36, i64 => v_ts), "SetSampleTime v")?;
                ck(vcall!(v_sample, 38, i64 => frame_dur_hns), "SetSampleDuration v")?;
                ck(vcall!(writer, 6, u32 => v_stream, P => v_sample.0), "WriteSample v")?;

                // Drain WASAPI loopback audio (resampled to 48 kHz stereo i16) and keep locked to QPC wall-clock
                let mut pcm = if let Some(ref wa) = wasapi {
                    wa.read_stereo_48k_pcm()
                } else {
                    Vec::new()
                };
                let target_samples = ((now_hns.max(0) as u64 + frame_dur_hns as u64) * 48000) / 10_000_000;
                if pcm.is_empty() && audio_samples_written < target_samples {
                    let missing = (target_samples - audio_samples_written).min(48000 / 2) as usize;
                    if missing > 0 {
                        pcm = vec![0u8; missing * 4];
                    }
                }
                if !pcm.is_empty() {
                    let sample_frames = (pcm.len() / 4) as u64;
                    let mut a_buf = Com::default();
                    ck(unsafe { MFCreateMemoryBuffer(pcm.len() as u32, &mut a_buf.0) }, "MFCreateMemoryBuffer a")?;
                    let mut a_raw: P = nil();
                    let mut a_max = 0u32;
                    let mut a_cur = 0u32;
                    ck(vcall!(a_buf, 3, *mut P => &mut a_raw, *mut u32 => &mut a_max, *mut u32 => &mut a_cur), "Lock a")?;
                    unsafe { std::ptr::copy_nonoverlapping(pcm.as_ptr(), a_raw as *mut u8, pcm.len()) };
                    let _ = vcall!(a_buf, 4);
                    ck(vcall!(a_buf, 6, u32 => pcm.len() as u32), "SetCurrentLength a")?;

                    let mut a_sample = Com::default();
                    ck(unsafe { MFCreateSample(&mut a_sample.0) }, "MFCreateSample a")?;
                    ck(vcall!(a_sample, 42, P => a_buf.0), "AddBuffer a")?;
                    let a_ts = (audio_samples_written * 10_000_000 / 48000) as i64;
                    let a_dur = (sample_frames * 10_000_000 / 48000) as i64;
                    ck(vcall!(a_sample, 36, i64 => a_ts), "SetSampleTime a")?;
                    ck(vcall!(a_sample, 38, i64 => a_dur), "SetSampleDuration a")?;
                    ck(vcall!(writer, 6, u32 => a_stream, P => a_sample.0), "WriteSample a")?;
                    audio_samples_written += sample_frames;
                }

                v_idx += 1;
                frames_c.store(v_idx, Ordering::Relaxed);
                let spent = tick.elapsed();
                if spent < frame_interval {
                    thread::sleep(frame_interval - spent);
                }
            }

            ck(vcall!(writer, 11), "Finalize capture MP4")?;
            // Tag audio track with ISO 639-2 language code via mp4_mux
            let _ = crate::mp4_mux::tag_mp4_audio_tracks(
                &out_c,
                &[crate::mp4_mux::AudioTrackTag {
                    language_iso639_2: "eng".into(),
                    is_default: true,
                    alternate_group: 1,
                }],
            );
            Ok(CaptureSummary {
                output: out_c,
                frames: v_idx,
                duration_ms: start_time.elapsed().as_millis() as u64,
                backend: backend.into(),
            })
        });

        Ok(CaptureHandle {
            stop,
            started: Instant::now(),
            frames,
            _output: out,
            worker: Some(worker),
        })
    }
}

#[cfg(windows)]
pub use win::{list_sources, start_capture};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bgra_to_nv12_converts_pure_colors() {
        let mut bgra = vec![0u8; 4 * 4 * 4];
        for px in bgra.chunks_exact_mut(4) {
            px[0] = 255;
            px[1] = 255;
            px[2] = 255;
            px[3] = 255;
        }
        let mut nv12 = vec![0u8; 4 * 4 * 3 / 2];
        bgra_to_nv12(&bgra, 4, 4, &mut nv12);
        assert!(nv12[..16].iter().all(|&y| y == 235));
        assert!(nv12[16..].iter().all(|&uv| uv == 128));
    }

    #[test]
    fn resample_stereo_i16_scales_44100_to_48000() {
        // 1 second of 44.1 kHz stereo ramp
        let mut src = Vec::with_capacity(44100 * 2);
        for i in 0..44100 {
            let v = ((i as i32 * 30000 / 44100) - 15000) as i16;
            src.push(v);
            src.push(-v);
        }
        let dst = resample_stereo_i16(&src, 44100, 48000);
        assert_eq!(dst.len(), 48000 * 2);
        // Endpoints and midpoint preserve polarity and magnitude
        assert!((dst[0] - src[0]).abs() <= 2);
        assert!((dst[1] - src[1]).abs() <= 2);
        assert!((dst[dst.len() - 2] - src[src.len() - 2]).abs() <= 10);
    }

    #[test]
    fn qpc_delta_to_hns_exact_wall_clock() {
        assert_eq!(qpc_delta_to_hns(10_000_000, 10_000_000), 10_000_000);
        assert_eq!(qpc_delta_to_hns(30_000_000, 10_000_000), 30_000_000);
        assert_eq!(qpc_delta_to_hns(0, 10_000_000), 0);
    }
}
