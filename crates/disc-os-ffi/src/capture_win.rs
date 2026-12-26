//! Thin safe Win32 DXGI/WASAPI/GDI/MF capture wrappers. Capture orchestration lives in src/capture.rs.
//!
//! Display sources are enumerated across every DXGI adapter and output. A source hwnd of
//! 0 selects the default (primary) display; a negative hwnd `-i` selects display `i` in
//! `enumerate_displays()` order. Windows Graphics Capture (WGC) sessions expose zero-copy
//! `WgcFrameLease` D3D11 texture handles with QPC monotonic timestamps so hardware encoders
//! can consume GPU textures directly instead of forcing a GPU-to-CPU staging readback.
use std::{
    cell::RefCell,
    path::PathBuf,
    sync::{atomic::{AtomicBool, AtomicU64}, Arc},
    thread::JoinHandle,
    time::Instant,
};
pub type R<T> = Result<T, String>;
#[derive(Clone, Debug)]
pub struct CaptureSource { pub id: String, pub label: String, pub hwnd: isize }
pub struct CaptureHandle {
    pub stop: Arc<AtomicBool>,
    pub started: Instant,
    pub frames: Arc<AtomicU64>,
    pub _output: PathBuf,
    pub worker: Option<JoinHandle<R<CaptureSummary>>>,
}
#[derive(Clone, Debug)]
pub struct CaptureSummary { pub output: PathBuf, pub frames: u64, pub duration_ms: u64, pub backend: String }

use std::ffi::c_void;

use crate::encode_settings::{
    allocate_two_pass_window_bitrates, measure_picture_complexity, AudioTrackSettings,
    EncodeAudioCodec, EncodePixelFormat, EncodeVideoCodec, MfEncoderReceipt, TwoPassFrameStat,
    VideoEncodeSettings, WindowsMfRateControlPlan,
};

pub(crate) type H = isize;
pub(crate) type P = *mut c_void;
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
const MF_SINK_WRITER_D3D_MANAGER: G = g(0xec822da2e1e94b29a0d8563c719f5269);
const GUID_NULL: G = g(0);
const IID_ICODECAPI: G = g(0x901db4c731ce41a285dc8fa0bf41b8da);
const CODECAPI_AV_ENC_COMMON_RATE_CONTROL_MODE: G = g(0x1c0608e9370c47108a58cb6181c42423);
const CODECAPI_AV_ENC_COMMON_MEAN_BIT_RATE: G = g(0xf722237421444815b550a37f8e12ee52);
const CODECAPI_AV_ENC_COMMON_MAX_BIT_RATE: G = g(0x9651eae439b94ebf85efd7f444ec7465);
const CODECAPI_AV_ENC_COMMON_BUFFER_SIZE: G = g(0x0db96574b6a44c8b81063773de0310cd);
const CODECAPI_AV_ENC_COMMON_QUALITY: G = g(0xfcbf57a37ea54b0c964469b40c39c391);
const CODECAPI_AV_ENC_COMMON_QUALITY_VS_SPEED: G = g(0x98332df803cd476b89fa3f9e442dec9f);
const CODECAPI_AV_ENC_VIDEO_ENCODE_QP: G = g(0x2cb5696b23fb4ce1a0f9ef5b90fd55ca);
const CODECAPI_AV_ENC_VIDEO_ENCODE_FRAME_TYPE_QP: G = g(0xaa70b610e03f450cad0707314e639ce7);
const CODECAPI_AV_ENC_VIDEO_MIN_QP: G = g(0x0ee22c6aa37c4568b5f19d4c2b3ab886);
const CODECAPI_AV_ENC_VIDEO_MAX_QP: G = g(0x3daf6f66a6a745e0a8e5f2743f46a3a2);
const CODECAPI_AV_ENC_MPV_DEFAULT_B_PICTURE_COUNT: G = g(0x8d390aacdc5c4200b57f814d04babab2);
const CODECAPI_AV_ENC_MPV_GOP_SIZE: G = g(0x95f31b2695a441aa9303246a7fc6eef1);
const CODECAPI_AV_ENC_VIDEO_MAX_KEYFRAME_DISTANCE: G = g(0x2987123aba934704b489ec1e5f25292c);
const CODECAPI_AV_ENC_VIDEO_FORCE_KEY_FRAME: G = g(0x398c1b988353475a9ef28f265d260345);
const IID_ID3D10_MULTITHREAD: G = g(0x9b7e4e00342c4106a19f4f2704f689f0);
const IID_IMF2DBUFFER: G = g(0x7dc9d5f99ed944ec9bbf0600bb589fbb);
const VID: G = kind(0x73646976);
const AUD: G = kind(0x73647561);
const PCM: G = kind(1);
// Encoder configuration attributes: the profile and level the encoder is
// held to, the largest spacing between two key pictures, and the H.264 rate
// control modes attribute the product's own encoder path carries. The GUIDs
// are the same ones media_mf and the re-encode path use.
const PROFILE: G = g(0xad76a80b2d5c4e0bb37564e520137036);
const KEYFRAME: G = g(0xc16eb52b73a1476f8d62839d6a020652);
const RC_MODES: G = g(0x705177d845cb11e0ac7db91ce0d72085);
// H.264 High profile (profile_idc 100): the profile an editor takes without
// a transcode, so a capture records into an edit-ready stream.
const H264_PROFILE_HIGH: u32 = 100;

// DXGI / D3D11 / WASAPI / WinRT GUIDs
const IID_IDXGIDEVICE: G = g(0x54ec77fa137744e68c3288fd5f44c84c);
const IID_IDXGI_OUTPUT1: G = g(0x00cddea8939b4b83a340a685226666cc);
const IID_IDXGIFACTORY1: G = g(0x770aae78f26f4dbaa829253c83d1b387);
const IID_ID3D11_TEXTURE2D: G = g(0x6f15aaf2d2084e899ab4489535d34f9c);
const CLSID_MMDEVICE_ENUMERATOR: G = g(0xbcde0395e52f467c8e3d_c4579291692e);
const IID_IMMDEVICE_ENUMERATOR: G = g(0xa95664d296144f35a746_de8db63617e6);
const IID_IAUDIO_CLIENT: G = g(0x1cb9ad4cdbfa4c32b178_c2f568a703b2);
const IID_IAUDIO_CAPTURE_CLIENT: G = g(0xc8adbd64e71e48a0a4de_185c395cd317);
// Windows Graphics Capture interfaces (WinRT C ABI). IGraphicsCaptureItemInterop and the
// *Statics interfaces are what RoGetActivationFactory hands back for their runtime classes.
const IID_IGRAPHICS_CAPTURE_ITEM_INTEROP: G = g(0x3628e81b3cac4c60b7f423ce0e0c3356);
const IID_IGRAPHICS_CAPTURE_ITEM: G = g(0x79c3f95b31f74ec2a464632ef5d30760);
const IID_ID3D11_CAPTURE_FRAME_POOL: G = g(0x24eb6d221975422e82e7780dbd8ddf24);
const IID_ID3D11_CAPTURE_FRAME_POOL_STATICS: G = g(0x7784056a67aa4d53ae541088d5a8ca21);
const IID_GRAPHICS_CAPTURE_SESSION2: G = g(0x2c39ae407d2e5044804e8b6799d4cf9e);
const IID_GRAPHICS_CAPTURE_SESSION_STATICS: G = g(0x2224a540597449aab2320882536f4cb5);
const IID_ICLOSABLE: G = g(0x30d5a8297fa4402683bbd75bae4ea99e);

const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
const AUDCLNT_STREAMFLAGS_LOOPBACK: u32 = 0x0002_0000;
const DXGI_ERROR_WAIT_TIMEOUT: i32 = 0x887A_0027u32 as i32;
const DXGI_ERROR_ACCESS_LOST: i32 = 0x887A_0026u32 as i32;
const DXGI_ERROR_NOT_FOUND: i32 = 0x887A_0002u32 as i32;
const CO_E_NOTINITIALIZED: i32 = 0x8004_01F0u32 as i32;
// WinRT runtime class names used with RoGetActivationFactory.
const WGC_ITEM_CLASS: &str = "Windows.Graphics.Capture.GraphicsCaptureItem";
const WGC_POOL_CLASS: &str = "Windows.Graphics.Capture.Direct3D11CaptureFramePool";
const WGC_SESSION_CLASS: &str = "Windows.Graphics.Capture.GraphicsCaptureSession";
// DirectXPixelFormat::B8G8R8A8UIntNormalized matches the BGRA8888 pipeline everywhere else here.
const WGC_PIXEL_FORMAT_BGRA: i32 = 87;
// Frame pool depth: enough slack for a hardware encoder to lag one frame behind.
const WGC_POOL_BUFFERS: i32 = 3;
// MONITOR_DPI_TYPE::MDT_EFFECTIVE_DPI
const MDT_EFFECTIVE_DPI: i32 = 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Rect {
    pub(crate) l: i32,
    pub(crate) t: i32,
    pub(crate) r: i32,
    pub(crate) b: i32,
}

#[repr(C)]
pub(crate) struct BitmapInfoHeader {
    pub(crate) size: u32,
    pub(crate) width: i32,
    pub(crate) height: i32,
    pub(crate) planes: u16,
    pub(crate) bit_count: u16,
    pub(crate) compression: u32,
    pub(crate) size_image: u32,
    pub(crate) x_ppm: i32,
    pub(crate) y_ppm: i32,
    pub(crate) clr_used: u32,
    pub(crate) clr_important: u32,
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

// DXGI_OUTPUT_DESC: 32 WCHARs of device name, the virtual-screen RECT, attached flag,
// rotation, and the HMONITOR handle (WGC CreateForMonitor and per-monitor DPI need it).
#[repr(C)]
#[derive(Default)]
struct DxgiOutputDesc {
    device_name: [u16; 32],
    desktop: Rect,
    attached: i32,
    rotation: i32,
    monitor: H,
}

// DXGI_ADAPTER_DESC1: description first, then ids, memory sizes, LUID and adapter flags
// (DXGI_ADAPTER_FLAG: REMOVED = 1, SOFTWARE = 2, ARRAY = 4). Manual Default because
// std only implements Default for arrays up to 32 elements.
#[repr(C)]
struct DxgiAdapterDesc1 {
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
    flags: u32,
}

impl Default for DxgiAdapterDesc1 {
    fn default() -> Self {
        Self {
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
            flags: 0,
        }
    }
}

// WinRT SizeInt32, passed by value to frame pool Create and returned by get_Size/get_ContentSize.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SizeI32 {
    width: i32,
    height: i32,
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
#[link(name = "dxgi")]
extern "system" {
    fn CreateDXGIFactory1(riid: *const u8, factory: *mut P) -> i32;
}
#[link(name = "runtimeobject")]
extern "system" {
    fn RoGetActivationFactory(class: P, iid: *const u8, factory: *mut P) -> i32;
    fn WindowsCreateString(source: *const u16, length: u32, out: *mut P) -> i32;
    fn WindowsDeleteString(s: P) -> i32;
}
#[link(name = "shcore")]
extern "system" {
    fn GetDpiForMonitor(monitor: H, dpi_type: i32, dpi_x: *mut u32, dpi_y: *mut u32) -> i32;
}
#[link(name = "ole32")]
extern "system" {
    fn CoInitializeEx(a: P, f: u32) -> i32;
    fn CoUninitialize();
    fn CoCreateInstance(c: *const u8, u: H, f: u32, i: *const u8, o: *mut H) -> i32;
    fn CoTaskMemFree(p: *mut u16);
    fn PropVariantClear(value: P) -> i32;
}
#[link(name = "mfplat")]
extern "system" {
    fn MFStartup(ver: u32, flags: u32) -> i32;
    fn MFShutdown() -> i32;
    fn MFCreateAttributes(p: *mut P, n: u32) -> i32;
    fn MFCreateMediaType(p: *mut P) -> i32;
    fn MFCreateSample(p: *mut P) -> i32;
    fn MFCreateMemoryBuffer(max_len: u32, p: *mut P) -> i32;
    fn MFCreateDXGIDeviceManager(reset_token: *mut u32, device_manager: *mut P) -> i32;
    fn MFCreateDXGISurfaceBuffer(
        riid: *const G,
        punk_surface: P,
        subresource_index: u32,
        bottom_up_when_linear: i32,
        buffer: *mut P,
    ) -> i32;
}
#[link(name = "mfreadwrite")]
extern "system" {
    fn MFCreateSinkWriterFromURL(w: *const u16, stream: P, attr: P, p: *mut P) -> i32;
}

pub fn qpc_freq() -> i64 {
    let mut f = 0i64;
    // SAFETY: f is a valid writable i64 for the QPC frequency output.
    unsafe { QueryPerformanceFrequency(&mut f) };
    f.max(1)
}
pub fn qpc_now() -> i64 {
    let mut c = 0i64;
    // SAFETY: c is a valid writable i64 for the QPC counter output.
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
            // SAFETY: self.0 points to a live COM object whose vtable slot 2 is Release;
            // this drops exactly one reference acquired by the owning AddRef.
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
            // SAFETY: the caller guarantees $obj.0 is a live COM object and $idx is a
            // valid vtable slot for the interface it points to; arguments match the slot's
            // signature, and the HRESULT return is checked by ck() or compared by the caller.
            let vtbl = *($obj.0 as *const *const P);
            let f: unsafe extern "system" fn(P $(, $ty)*) -> i32 = std::mem::transmute(*vtbl.add($idx));
            f($obj.0 $(, $arg)*)
        }
    };
}

macro_rules! vcall_void {
    ($obj:expr, $idx:expr $(, $ty:ty => $arg:expr)*) => {
        unsafe {
            // SAFETY: the caller guarantees $obj.0 is a live COM object and $idx is a
            // valid vtable slot for the interface it points to; arguments match the slot's
            // signature and the void return needs no checking.
            let vtbl = *($obj.0 as *const *const P);
            let f: unsafe extern "system" fn(P $(, $ty)*) = std::mem::transmute(*vtbl.add($idx));
            f($obj.0 $(, $arg)*)
        }
    };
}

/// AddRef a COM pointer and wrap it in a second owning Com.
fn com_addref(c: &Com) -> Com {
    // SAFETY: c points to a live COM object; vtable slot 1 is AddRef, which increments
    // the refcount so the returned Com can release exactly once on drop.
    let _ = vcall!(c, 1);
    Com(c.0)
}

fn ck(hr: i32, ctx: &str) -> R<()> {
    if hr < 0 {
        Err(format!("{ctx}: HRESULT 0x{:08x}", hr as u32))
    } else {
        Ok(())
    }
}

unsafe extern "system" fn enum_win_cb(hwnd: H, lparam: isize) -> i32 {
    // SAFETY: EnumWindows invokes this callback with a valid HWND and the lparam we passed
    // to EnumWindows; IsWindowVisible and GetWindowTextW take scalar/pointer arguments only.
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

/// Decode a source hwnd into a display index: 0 means the default (primary) display,
/// a negative hwnd `-i` means display `i` in enumerate_displays() order. Positive hwnds
/// are window handles and map to no display.
fn display_index_for_hwnd(hwnd: H) -> Option<usize> {
    if hwnd == 0 {
        Some(0)
    } else if hwnd < 0 {
        Some((-hwnd) as usize)
    } else {
        None
    }
}

fn wide_to_string(buf: &[u16]) -> String {
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end]).trim().to_string()
}

/// Effective desktop scale for a monitor as a percentage (100 = 96 DPI); 100 when unknown.
fn monitor_scale_percent(monitor: H) -> u32 {
    if monitor == 0 {
        return 100;
    }
    let mut dx = 0u32;
    let mut dy = 0u32;
    // SAFETY: monitor is a live HMONITOR from DXGI_OUTPUT_DESC; dx and dy are valid
    // writable u32 out pointers and MDT_EFFECTIVE_DPI is a valid MONITOR_DPI_TYPE.
    let hr = unsafe { GetDpiForMonitor(monitor, MDT_EFFECTIVE_DPI, &mut dx, &mut dy) };
    if hr >= 0 && dx > 0 {
        (((dx as u64) * 100 + 48) / 96) as u32
    } else {
        100
    }
}

fn create_dxgi_factory() -> R<Com> {
    let mut factory = Com::default();
    // SAFETY: factory.0 is a valid out pointer for the new factory object and the IID
    // points at a live GUID.
    ck(
        unsafe { CreateDXGIFactory1(&IID_IDXGIFACTORY1 as *const G as *const u8, &mut factory.0) },
        "CreateDXGIFactory1",
    )?;
    Ok(factory)
}

/// RoGetActivationFactory for a WinRT runtime class, requesting `iid` directly. This is
/// the canonical raw-C dispatch for both *Statics interfaces and IGraphicsCaptureItemInterop:
/// the activation factory is QI'd for the requested interface. Requires a COM apartment on
/// the calling thread (MfSession::start provides one); initialises one if absent.
fn winrt_factory(class: &str, iid: &G) -> R<Com> {
    let wide: Vec<u16> = class.encode_utf16().chain(std::iter::once(0u16)).collect();
    let mut hstring: P = nil();
    // SAFETY: wide is a NUL-terminated UTF-16 buffer, length excludes the NUL, and
    // hstring.0 is a valid out pointer for the new HSTRING handle.
    ck(unsafe { WindowsCreateString(wide.as_ptr(), class.len() as u32, &mut hstring) }, "WindowsCreateString")?;
    let mut factory = Com::default();
    // SAFETY: hstring is a live HSTRING, iid points at a live GUID and factory.0 is a
    // valid out pointer for the activation factory interface.
    let mut hr = unsafe { RoGetActivationFactory(hstring, iid as *const G as *const u8, &mut factory.0) };
    if hr == CO_E_NOTINITIALIZED {
        // SAFETY: null reserved pointer and COINIT_MULTITHREADED (0) are valid CoInitializeEx
        // arguments; the call only initialises the current thread's apartment.
        unsafe { CoInitializeEx(nil(), 0) };
        // SAFETY: identical arguments to the attempt above, retried after the apartment exists.
        hr = unsafe { RoGetActivationFactory(hstring, iid as *const G as *const u8, &mut factory.0) };
    }
    // SAFETY: hstring was created by WindowsCreateString and is not referenced afterwards.
    unsafe { WindowsDeleteString(hstring) };
    ck(hr, "RoGetActivationFactory")?;
    Ok(factory)
}

/// One enumerated display with the COM pointers needed to re-open it.
struct RawDisplay {
    adapter: Com,
    output: Com,
    info: DisplayInfo,
}

/// A display (one DXGI output attached to the desktop) in physical pixels.
#[derive(Clone, Debug)]
pub struct DisplayInfo {
    /// The Win32 device name, e.g. `\\.\DISPLAY2`.
    pub device_name: String,
    /// The GPU adapter description the output is attached to.
    pub adapter_description: String,
    /// HMONITOR handle for WGC CreateForMonitor and per-monitor DPI queries.
    pub monitor: H,
    /// Desktop bounds in virtual-screen physical pixels.
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
    /// True for the default capture target (the display containing the virtual-screen origin).
    pub primary: bool,
    /// DXGI_MODE_ROTATION of the output.
    pub rotation: i32,
    /// Effective desktop scale as a percentage (100 = 96 DPI).
    pub scale_percent: u32,
    /// Adapter position in IDXGIFactory1::EnumAdapters1 order.
    pub adapter_index: u32,
    /// Output position in IDXGIAdapter::EnumOutputs order.
    pub output_index: u32,
}

impl DisplayInfo {
    /// Width in physical pixels.
    pub fn width(&self) -> i32 {
        (self.right - self.left).max(0)
    }
    /// Height in physical pixels.
    pub fn height(&self) -> i32 {
        (self.bottom - self.top).max(0)
    }
}

/// Enumerate every attached output across every DXGI adapter, primary display first.
/// This replaces the old primary-monitor-only EnumOutputs(0) capture: callers select a
/// display by index, and the negative-hwnd source encoding maps onto this order.
pub fn enumerate_displays() -> R<Vec<DisplayInfo>> {
    Ok(enum_displays_raw()?.into_iter().map(|rd| rd.info).collect())
}

/// The display at `index` in enumerate_displays() order (0 = primary).
pub fn display_at(index: usize) -> Option<DisplayInfo> {
    enum_displays_raw().ok()?.into_iter().nth(index).map(|rd| rd.info)
}

fn enum_displays_raw() -> R<Vec<RawDisplay>> {
    let factory = create_dxgi_factory()?;
    let mut out: Vec<RawDisplay> = Vec::new();
    let mut adapter_idx = 0u32;
    loop {
        let mut adapter = Com::default();
        // IDXGIFactory1 inherits IDXGIFactory (which inherits IDXGIObject: 7 slots), and
        // adds EnumAdapters1 at vtable slot 12.
        let hr = vcall!(factory, 12, u32 => adapter_idx, *mut P => &mut adapter.0);
        if hr == DXGI_ERROR_NOT_FOUND {
            break;
        }
        ck(hr, "IDXGIFactory1::EnumAdapters1")?;
        let my_adapter_idx = adapter_idx;
        adapter_idx += 1;
        // IDXGIAdapter1 adds GetDesc1 at vtable slot 10 (after EnumOutputs=7, GetDesc=8,
        // CheckInterfaceSupport=9 on IDXGIAdapter).
        let mut adesc = DxgiAdapterDesc1::default();
        let adesc_hr = vcall!(adapter, 10, *mut DxgiAdapterDesc1 => &mut adesc);
        if adesc_hr >= 0 && (adesc.flags & 0b11) != 0 {
            // Removed or software-only adapters (e.g. the basic render driver) carry no
            // capturable outputs; skip them.
            continue;
        }
        let adapter_name = if adesc_hr >= 0 {
            wide_to_string(&adesc.description)
        } else {
            format!("adapter {my_adapter_idx}")
        };
        let mut output_idx = 0u32;
        loop {
            let mut output = Com::default();
            // IDXGIAdapter::EnumOutputs is vtable slot 7; IDXGIOutput::GetDesc is slot 7
            // (IDXGIOutput inherits IDXGIObject: 7 slots).
            let hr = vcall!(adapter, 7, u32 => output_idx, *mut P => &mut output.0);
            if hr == DXGI_ERROR_NOT_FOUND {
                break;
            }
            ck(hr, "IDXGIAdapter::EnumOutputs")?;
            let my_output_idx = output_idx;
            output_idx += 1;
            let mut odesc = DxgiOutputDesc::default();
            ck(vcall!(output, 7, *mut DxgiOutputDesc => &mut odesc), "IDXGIOutput::GetDesc")?;
            if odesc.attached == 0 {
                continue;
            }
            out.push(RawDisplay {
                adapter: com_addref(&adapter),
                output: com_addref(&output),
                info: DisplayInfo {
                    device_name: wide_to_string(&odesc.device_name),
                    adapter_description: adapter_name.clone(),
                    monitor: odesc.monitor,
                    left: odesc.desktop.l,
                    top: odesc.desktop.t,
                    right: odesc.desktop.r,
                    bottom: odesc.desktop.b,
                    primary: false,
                    rotation: odesc.rotation,
                    scale_percent: monitor_scale_percent(odesc.monitor),
                    adapter_index: my_adapter_idx,
                    output_index: my_output_idx,
                },
            });
        }
    }
    // The default capture target — the display whose desktop coordinates contain the
    // virtual-screen origin, else the first attached output — sorts first. list_sources
    // and the negative-hwnd display encoding both key off this order.
    let primary_pos = out
        .iter()
        .position(|rd| rd.info.left <= 0 && 0 < rd.info.right && rd.info.top <= 0 && 0 < rd.info.bottom);
    let target = primary_pos.unwrap_or(0);
    if target > 0 {
        let d = out.remove(target);
        out.insert(0, d);
    }
    if let Some(first) = out.first_mut() {
        first.info.primary = true;
    }
    Ok(out)
}

pub fn list_sources() -> Vec<CaptureSource> {
    let mut list: Vec<CaptureSource> = Vec::new();
    if let Ok(displays) = enumerate_displays() {
        for (i, d) in displays.iter().enumerate() {
            // Index 0 keeps the legacy hwnd 0 (DXGI desktop duplication) encoding; every
            // other display is addressed by the negative index encoding.
            let hwnd: H = if i == 0 { 0 } else { -(i as H) };
            let label = if i == 0 {
                format!("Primary Display ({}x{}) — DXGI", d.width(), d.height())
            } else {
                format!("Display {} ({}x{}) — DXGI", i + 1, d.width(), d.height())
            };
            list.push(CaptureSource { id: format!("monitor:{i}"), label, hwnd });
        }
    }
    if list.is_empty() {
        // Enumeration unavailable: keep the legacy single primary entry shape.
        // SAFETY: GetSystemMetrics takes a scalar index and no pointers.
        let w = unsafe { GetSystemMetrics(0) };
        let h = unsafe { GetSystemMetrics(1) };
        list.push(CaptureSource {
            id: "monitor:0".into(),
            label: format!("Primary Display ({w}x{h}) — DXGI"),
            hwnd: 0,
        });
    }
    // SAFETY: lparam points at a live Vec<CaptureSource> that outlives the enumeration,
    // and EnumWindows invokes enum_win_cb once per top-level window on this thread.
    unsafe {
        EnumWindows(enum_win_cb, (&mut list as *mut Vec<CaptureSource>) as isize);
    }
    list
}

/// Create a D3D11 device and immediate context, optionally pinned to a specific
/// IDXGIAdapter so desktop duplication targets the adapter that drives the display.
fn create_device(adapter: Option<&Com>) -> R<(Com, Com)> {
    let mut dev = Com::default();
    let mut ctx = Com::default();
    let mut fl = 0u32;
    let adapter_ptr = match adapter {
        Some(a) => a.0,
        None => nil(),
    };
    // SAFETY: D3D11CreateDevice takes a nullable IDXGIAdapter pointer, scalar driver type
    // and flag arguments, a null feature-level array, and valid out pointers for the new
    // device and context objects.
    ck(
        unsafe {
            D3D11CreateDevice(
                adapter_ptr,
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
    Ok((dev, ctx))
}

/// Real DXGI Desktop Duplication session kept alive across the capture loop.
pub struct DxgiDuplicator {
    dev: Com,
    ctx: Com,
    dup: Com,
    staging: Com,
    width: usize,
    height: usize,
}

impl DxgiDuplicator {
    /// Open the default capture target: the primary display via full DXGI enumeration,
    /// falling back to the legacy default-adapter path when enumeration or per-adapter
    /// device creation fails.
    pub fn open() -> R<Self> {
        match Self::open_at(0) {
            Ok(d) => Ok(d),
            Err(_) => Self::open_default_adapter(),
        }
    }

    /// Open the display at `index` in enumerate_displays() order (0 = primary).
    pub fn open_at(index: usize) -> R<Self> {
        let displays = enum_displays_raw()?;
        let RawDisplay { adapter, output, .. } = displays
            .into_iter()
            .nth(index)
            .ok_or_else(|| format!("display index {index} out of range"))?;
        let (dev, ctx) = create_device(Some(&adapter))?;
        Self::duplicate(dev, ctx, &output)
    }

    /// Legacy path: default D3D11 adapter, its first output. Preserved verbatim so the
    /// DXGI capture keeps working on systems where per-adapter enumeration fails.
    fn open_default_adapter() -> R<Self> {
        let (dev, ctx) = create_device(None)?;
        let mut dxgi_dev = Com::default();
        // IDXGIDevice inherits IDXGIObject (7 slots), so QI is slot 0.
        ck(
            vcall!(dev, 0, *const G => &IID_IDXGIDEVICE, *mut P => &mut dxgi_dev.0),
            "QI IDXGIDevice",
        )?;
        let mut adapter = Com::default();
        // IDXGIDevice::GetAdapter is vtable slot 7 (after the 7-slot IDXGIObject base).
        ck(
            vcall!(dxgi_dev, 7, *mut P => &mut adapter.0),
            "IDXGIDevice::GetAdapter",
        )?;
        let mut output = Com::default();
        // IDXGIAdapter::EnumOutputs is vtable slot 7.
        ck(
            vcall!(adapter, 7, u32 => 0, *mut P => &mut output.0),
            "IDXGIAdapter::EnumOutputs(0)",
        )?;
        Self::duplicate(dev, ctx, &output)
    }

    fn duplicate(dev: Com, ctx: Com, output: &Com) -> R<Self> {
        let mut output1 = Com::default();
        ck(
            vcall!(output, 0, *const G => &IID_IDXGI_OUTPUT1, *mut P => &mut output1.0),
            "QI IDXGIOutput1",
        )?;
        let mut dup = Com::default();
        // IDXGIOutput1::DuplicateOutput is vtable slot 22 (after the 19-slot IDXGIOutput
        // base plus GetDisplayModeList1=19, FindDisplayModeList1=20, GetDisplaySurfaceData1=21).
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
    pub fn acquire_bgra(&mut self, timeout_ms: u32, dst_w: usize, dst_h: usize, bgra_out: &mut [u8]) -> R<bool> {
        let mut info = DxgiOutduplFrameInfo::default();
        let mut res = Com::default();
        // IDXGIOutputDuplication::AcquireNextFrame is vtable slot 8.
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
        // ID3D11Texture2D::GetDesc is vtable slot 10 (ID3D11DeviceChild base: QI=0,
        // AddRef=1, Release=2, GetDevice=3, GetPrivateData=4, SetPrivateData=5,
        // SetPrivateDataInterface=6; GetDesc=10 on the texture's own vtable).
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
            // ID3D11Device::CreateTexture2D is vtable slot 5 (ID3D11Device inherits IUnknown:
            // CreateBuffer=3, CreateTexture1D=4, CreateTexture2D=5).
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
        // SAFETY: Map returned a readable staging surface of at least copy_h rows with
        // row_pitch bytes of stride, and bgra_out holds at least copy_h * dst_w * 4 bytes;
        // each row copies copy_w * 4 non-overlapping bytes.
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

/// A leased WGC frame. The pool buffer stays alive — and GPU-resident — for as long as
/// this handle is held, so a hardware encoder can consume `texture_raw()` directly and
/// the GPU-to-CPU staging readback is bypassed entirely.
pub struct WgcFrameLease {
    /// Held only for its lifetime: the frame reference keeps the pool buffer (and its
    /// texture) valid for hardware encoding; nothing reads it directly.
    #[allow(dead_code)]
    frame: Com,
    texture: Com,
    /// Captured content width in pixels (may be smaller than the texture while a window resizes).
    pub content_width: u32,
    /// Captured content height in pixels.
    pub content_height: u32,
    /// The frame's SystemRelativeTime in 100 ns ticks (WinRT TimeSpan).
    pub system_time_100ns: i64,
    /// QueryPerformanceCounter stamp taken when the frame was acquired (monotonic).
    pub qpc: i64,
}

impl WgcFrameLease {
    /// Raw ID3D11Texture2D pointer — the zero-copy handle for hardware encoding. Valid
    /// while this lease is held; the frame pool recycles the buffer afterwards.
    pub fn texture_raw(&self) -> P {
        self.texture.0
    }
}

/// Windows Graphics Capture session: a D3D11 frame pool plus a capture session over one
/// window or one display, started on open. Frames arrive as zero-copy `WgcFrameLease`
/// handles; `next_bgra` provides the CPU-readback mirror of the DXGI path. Requires a COM
/// apartment on the calling thread (MfSession::start provides one).
pub struct WgcSession {
    dev: Com,
    ctx: Com,
    pool: Com,
    session: Com,
    /// Held only for its lifetime: the capture item keeps the capture region pinned for
    /// the session; nothing reads it directly.
    #[allow(dead_code)]
    item: Com,
    staging: Com,
    width: usize,
    height: usize,
}

/// True when the OS supports Windows Graphics Capture.
impl WgcSession {
    pub fn is_supported() -> bool {
        let statics = match winrt_factory(WGC_SESSION_CLASS, &IID_GRAPHICS_CAPTURE_SESSION_STATICS) {
            Ok(s) => s,
            Err(_) => return false,
        };
        let mut ok = false;
        // IGraphicsCaptureSessionStatics inherits IInspectable (6 slots), so IsSupported
        // sits at vtable slot 6 and writes a WinRT boolean.
        let hr = vcall!(statics, 6, *mut bool => &mut ok);
        hr >= 0 && ok
    }
}

impl WgcSession {
    /// Open a capture session: a window when `hwnd > 0`, otherwise the display selected
    /// by the source encoding (0 = primary, negative `-i` = display index `i`).
    pub fn open(hwnd: H) -> R<Self> {
        if !Self::is_supported() {
            return Err("Windows Graphics Capture unavailable".into());
        }
        let interop = winrt_factory(WGC_ITEM_CLASS, &IID_IGRAPHICS_CAPTURE_ITEM_INTEROP)?;
        let mut item = Com::default();
        let mut adapter: Option<Com> = None;
        match display_index_for_hwnd(hwnd) {
            None => {
                // IGraphicsCaptureItemInterop inherits IUnknown (3 slots), so
                // CreateForWindow sits at vtable slot 3 and the item IID goes out-parameter.
                ck(
                    vcall!(interop, 3, H => hwnd, *const G => &IID_IGRAPHICS_CAPTURE_ITEM, *mut P => &mut item.0),
                    "IGraphicsCaptureItemInterop::CreateForWindow",
                )?;
            }
            Some(idx) => {
                let displays = enum_displays_raw()?;
                let RawDisplay { adapter: adp, output: _out, info } = displays
                    .into_iter()
                    .nth(idx)
                    .ok_or_else(|| format!("display index {idx} out of range"))?;
                // CreateForMonitor sits at vtable slot 4 and takes the HMONITOR handle.
                ck(
                    vcall!(interop, 4, H => info.monitor, *const G => &IID_IGRAPHICS_CAPTURE_ITEM, *mut P => &mut item.0),
                    "IGraphicsCaptureItemInterop::CreateForMonitor",
                )?;
                adapter = Some(adp);
            }
        }
        // IGraphicsCaptureItem inherits IInspectable (6 slots), so get_Size sits at slot 7
        // and returns a WinRT SizeInt32 describing the capture region in physical pixels.
        let mut size = SizeI32::default();
        ck(vcall!(item, 7, *mut SizeI32 => &mut size), "IGraphicsCaptureItem::get_Size")?;
        let pw = ((size.width.max(2) as usize) + 1) & !1;
        let ph = ((size.height.max(2) as usize) + 1) & !1;
        let (dev, ctx) = match adapter {
            Some(adp) => create_device(Some(&adp))?,
            None => create_device(None)?,
        };
        let pool_statics = winrt_factory(WGC_POOL_CLASS, &IID_ID3D11_CAPTURE_FRAME_POOL_STATICS)?;
        let mut pool = Com::default();
        // IDirect3D11CaptureFramePoolStatics inherits IInspectable (6 slots), so Create
        // sits at slot 6 with (ID3D11Device, DirectXPixelFormat, numberOfBuffers, SizeInt32).
        let pool_size = SizeI32 { width: pw as i32, height: ph as i32 };
        ck(
            vcall!(
                pool_statics,
                6,
                P => dev.0,
                i32 => WGC_PIXEL_FORMAT_BGRA,
                i32 => WGC_POOL_BUFFERS,
                SizeI32 => pool_size,
                *mut P => &mut pool.0
            ),
            "Direct3D11CaptureFramePoolStatics::Create",
        )?;
        // Defensive QI: confirm the statics handout really is a frame pool (same IID, so
        // this always succeeds and only costs an AddRef).
        let mut pool_qi = Com::default();
        ck(
            vcall!(pool, 0, *const G => &IID_ID3D11_CAPTURE_FRAME_POOL, *mut P => &mut pool_qi.0),
            "QI Direct3D11CaptureFramePool",
        )?;
        let mut session = Com::default();
        // Direct3D11CaptureFramePool inherits IInspectable (6 slots) and adds Recreate=6,
        // TryGetNextFrame=7, FrameArrived=8, RemoveFrameArrived=9, CreateCaptureSession=10.
        ck(
            vcall!(pool, 10, P => item.0, *mut P => &mut session.0),
            "Direct3D11CaptureFramePool::CreateCaptureSession",
        )?;
        // GraphicsCaptureSession inherits IInspectable (6 slots), so StartCapture is slot 6.
        ck(vcall!(session, 6), "GraphicsCaptureSession::StartCapture")?;
        // Match desktop-duplication cursor semantics where the OS allows it (best effort).
        // IGraphicsCaptureSession2 inherits IInspectable (6 slots): get_IsCursorCaptureEnabled=6,
        // put_IsCursorCaptureEnabled=7 on its own QI'd vtable.
        let mut session2 = Com::default();
        if vcall!(session, 0, *const G => &IID_GRAPHICS_CAPTURE_SESSION2, *mut P => &mut session2.0) >= 0
            && !session2.0.is_null()
        {
            let _ = vcall!(session2, 7, bool => true);
        }
        Ok(Self {
            dev,
            ctx,
            pool,
            session,
            item,
            staging: Com::default(),
            width: pw,
            height: ph,
        })
    }

    /// Capture region width in physical pixels.
    pub fn width(&self) -> usize {
        self.width
    }
    /// Capture region height in physical pixels.
    pub fn height(&self) -> usize {
        self.height
    }
    /// Raw ID3D11Device pointer backing the frame pool (for encoder interop).
    pub fn device_raw(&self) -> P {
        self.dev.0
    }
    /// Raw ID3D11DeviceContext pointer (for encoder interop).
    pub fn context_raw(&self) -> P {
        self.ctx.0
    }

    /// The next captured frame as a zero-copy lease, or Ok(None) when no new frame has
    /// arrived. Holding the lease keeps the pool buffer GPU-resident and valid.
    pub fn try_next_frame(&mut self) -> R<Option<WgcFrameLease>> {
        let mut frame_ptr: P = nil();
        let hr = vcall!(self.pool, 7, *mut P => &mut frame_ptr);
        if hr < 0 {
            return ck(hr, "Direct3D11CaptureFramePool::TryGetNextFrame").map(|_| None);
        }
        if frame_ptr.is_null() {
            return Ok(None);
        }
        let frame = Com(frame_ptr);
        let mut surface = Com::default();
        // IDirect3D11CaptureFrame inherits IInspectable (6 slots): get_Surface=6,
        // get_SystemRelativeTime=7, get_ContentSize=8. The surface is statically
        // IDirect3DSurface; the concrete object is an ID3D11Texture2D.
        ck(vcall!(frame, 6, *mut P => &mut surface.0), "Direct3D11CaptureFrame::get_Surface")?;
        let mut texture = Com::default();
        ck(
            vcall!(surface, 0, *const G => &IID_ID3D11_TEXTURE2D, *mut P => &mut texture.0),
            "QI ID3D11Texture2D",
        )?;
        let mut system_time = 0i64;
        let _ = vcall!(frame, 7, *mut i64 => &mut system_time);
        let mut content = SizeI32::default();
        let _ = vcall!(frame, 8, *mut SizeI32 => &mut content);
        let mut tdesc = D3D11Texture2DDesc::default();
        vcall_void!(texture, 10, *mut D3D11Texture2DDesc => &mut tdesc);
        let content_width = if content.width > 0 { content.width as u32 } else { tdesc.width };
        let content_height = if content.height > 0 { content.height as u32 } else { tdesc.height };
        Ok(Some(WgcFrameLease {
            frame,
            texture,
            content_width,
            content_height,
            system_time_100ns: system_time,
            qpc: qpc_now(),
        }))
    }

    /// CPU-readback mirror of DxgiDuplicator::acquire_bgra: Ok(true) when a new frame was
    /// copied into bgra_out, Ok(false) when no new frame has arrived. Callers that only
    /// need GPU-side pixels should use try_next_frame and skip this readback entirely.
    pub fn next_bgra(&mut self, dst_w: usize, dst_h: usize, bgra_out: &mut [u8]) -> R<bool> {
        let lease = match self.try_next_frame()? {
            Some(l) => l,
            None => return Ok(false),
        };
        let mut desc = D3D11Texture2DDesc::default();
        vcall_void!(lease.texture, 10, *mut D3D11Texture2DDesc => &mut desc);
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
                return ck(chr, "ID3D11Device::CreateTexture2D(staging)").map(|_| false);
            }
            self.staging = st;
            self.width = tw;
            self.height = th;
        }

        vcall_void!(self.ctx, 47, P => self.staging.0, P => lease.texture.0);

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
            return ck(mhr, "ID3D11DeviceContext::Map").map(|_| false);
        }

        let copy_w = dst_w.min(tw);
        let copy_h = dst_h.min(th);
        let pitch = mapped.row_pitch as usize;
        // SAFETY: Map returned a readable staging surface of at least copy_h rows with
        // row_pitch bytes of stride, and bgra_out holds at least copy_h * dst_w * 4 bytes;
        // each row copies copy_w * 4 non-overlapping bytes.
        unsafe {
            for y in 0..copy_h {
                let src_row = mapped.p_data.add(y * pitch);
                let dst_row = bgra_out.as_mut_ptr().add(y * dst_w * 4);
                std::ptr::copy_nonoverlapping(src_row, dst_row, copy_w * 4);
            }
        }
        vcall_void!(self.ctx, 15, P => self.staging.0, u32 => 0);
        drop(lease);
        Ok(true)
    }
}

impl Drop for WgcSession {
    fn drop(&mut self) {
        // Deterministic shutdown: close the session and the frame pool via IClosable.
        // IClosable inherits IInspectable (6 slots), so Close sits at vtable slot 6.
        close_iclosable(&self.session);
        close_iclosable(&self.pool);
    }
}

fn close_iclosable(c: &Com) {
    if c.0.is_null() {
        return;
    }
    let mut closable = Com::default();
    if vcall!(c, 0, *const G => &IID_ICLOSABLE, *mut P => &mut closable.0) >= 0 && !closable.0.is_null() {
        let _ = vcall!(closable, 6);
    }
}

pub struct WasapiLoopback {
    client: Com,
    capture: Com,
    channels: u16,
    sample_rate: u32,
    bits: u16,
    is_float: bool,
}

impl WasapiLoopback {
    pub fn open() -> Option<Self> {
        let mut enumerator = Com::default();
        // SAFETY: CoCreateInstance takes a class GUID, scalar aggregation/clsctx arguments,
        // an interface GUID and an out pointer for the new object.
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
        // SAFETY: fmt_ptr points at a CoTaskMemAlloc'd WAVEFORMATEX that outlives this read
        // (it is freed below after the format fields are copied out).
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
        // SAFETY: fmt_ptr was allocated by the audio client via CoTaskMemAlloc and is freed
        // exactly once here.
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
    pub fn read_stereo_48k_pcm(&self, resample_stereo_i16: fn(&[i16], u32, u32) -> Vec<i16>) -> Vec<u8> {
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
                // SAFETY: data_ptr points at num_frames * ch contiguous f32 samples owned by
                // the capture client for the duration of this packet read.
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
                // SAFETY: data_ptr points at num_frames * ch contiguous i16 samples owned by
                // the capture client for the duration of this packet read.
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

/// Real Windows WASAPI default microphone capture (`eCapture` endpoint, shared mode,
/// resampled to 48 kHz stereo i16 PCM with automatic mono-to-stereo duplication).
pub struct WasapiMicCapture {
    client: Com,
    capture: Com,
    channels: u16,
    sample_rate: u32,
    bits: u16,
    is_float: bool,
}

impl WasapiMicCapture {
    /// Open the system default capture (microphone) endpoint, trying `eCommunications`
    /// first and falling back to `eConsole`. Returns `None` cleanly if no microphone
    /// hardware is attached or permissions are denied.
    pub fn open() -> Option<Self> {
        let mut enumerator = Com::default();
        // SAFETY: CoCreateInstance takes a class GUID, scalar clsctx, interface GUID and out pointer.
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
        // EDataFlow::eCapture = 1; try ERole::eCommunications (2) then ERole::eConsole (0).
        let mut device = Com::default();
        if vcall!(enumerator, 4, u32 => 1, u32 => 2, *mut P => &mut device.0) < 0
            || device.0.is_null()
        {
            device = Com::default();
            if vcall!(enumerator, 4, u32 => 1, u32 => 0, *mut P => &mut device.0) < 0
                || device.0.is_null()
            {
                return None;
            }
        }
        let mut client = Com::default();
        if vcall!(device, 3, *const G => &IID_IAUDIO_CLIENT, u32 => 23, P => nil(), *mut P => &mut client.0)
            < 0
        {
            return None;
        }
        let mut fmt_ptr: P = nil();
        if vcall!(client, 8, *mut P => &mut fmt_ptr) < 0 || fmt_ptr.is_null() {
            return None;
        }
        // SAFETY: fmt_ptr points to a CoTaskMemAlloc'd WAVEFORMATEX freed immediately after Initialize.
        let (channels, sample_rate, bits, is_float) = unsafe {
            let w = &*(fmt_ptr as *const WaveFormatEx);
            let is_f = w.format_tag == 3 || (w.format_tag == 0xFFFE && w.bits_per_sample == 32);
            (w.channels, w.samples_per_sec, w.bits_per_sample, is_f)
        };
        // streamFlags = 0 (direct microphone capture, NOT loopback).
        let init_hr = vcall!(
            client,
            3,
            u32 => AUDCLNT_SHAREMODE_SHARED,
            u32 => 0u32,
            i64 => 10_000_000,
            i64 => 0,
            P => fmt_ptr,
            P => nil()
        );
        // SAFETY: fmt_ptr was allocated by GetMixFormat via CoTaskMemAlloc.
        unsafe { CoTaskMemFree(fmt_ptr as *mut u16) };
        if init_hr < 0 {
            return None;
        }
        let mut capture = Com::default();
        if vcall!(client, 14, *const G => &IID_IAUDIO_CAPTURE_CLIENT, *mut P => &mut capture.0) < 0
        {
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

    /// Drain available WASAPI microphone audio and return stereo 16-bit PCM resampled to 48 kHz.
    pub fn read_stereo_48k_pcm(
        &self,
        resample_stereo_i16: fn(&[i16], u32, u32) -> Vec<i16>,
    ) -> Vec<u8> {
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
                // SAFETY: data_ptr points at num_frames * ch contiguous f32 samples for this packet.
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
                // SAFETY: data_ptr points at num_frames * ch contiguous i16 samples for this packet.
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
        let resampled = resample_stereo_i16(&stereo_src, self.sample_rate, 48_000);
        let mut out = Vec::with_capacity(resampled.len() * 2);
        for s in resampled {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }
}

impl Drop for WasapiMicCapture {
    fn drop(&mut self) {
        let _ = vcall!(self.client, 11);
    }
}

fn set_u32(t: &Com, k: G, v: u32) -> R<()> {
    ck(vcall!(t, 21, *const G => &k, u32 => v), "MF SetUINT32")
}
fn set_u64(t: &Com, k: G, v: u64) -> R<()> {
    ck(vcall!(t, 22, *const G => &k, u64 => v), "MF SetUINT64")
}
fn set_pair(t: &Com, k: G, hi: u32, lo: u32) -> R<()> {
    set_u64(t, k, ((hi as u64) << 32) | (lo as u64))
}
fn set_guid(t: &Com, k: G, v: G) -> R<()> {
    ck(vcall!(t, 24, *const G => &k, *const G => &v), "MF SetGUID")
}

#[repr(C)]
#[derive(Default)]
struct CodecApiVariant {
    vt: u16,
    w1: u16,
    w2: u16,
    w3: u16,
    val: u64,
    #[cfg(target_pointer_width = "64")]
    pad: u64,
}

impl CodecApiVariant {
    fn u32(v: u32) -> Self {
        Self {
            vt: 19, // VT_UI4
            w1: 0,
            w2: 0,
            w3: 0,
            val: u64::from(v),
            #[cfg(target_pointer_width = "64")]
            pad: 0,
        }
    }

    fn u64(v: u64) -> Self {
        Self {
            vt: 21, // VT_UI8
            w1: 0,
            w2: 0,
            w3: 0,
            val: v,
            #[cfg(target_pointer_width = "64")]
            pad: 0,
        }
    }
}

fn codec_api_set(api: &Com, key: &G, val: CodecApiVariant) -> bool {
    if api.0.is_null() {
        return false;
    }
    // SAFETY: slot 9 on ICodecAPI is SetValue(const GUID*, VARIANT*).
    vcall!(
        api,
        9,
        *const G => key,
        *const CodecApiVariant => &val
    ) >= 0
}

fn codec_api_get_u32(api: &Com, key: &G) -> Option<u32> {
    if api.0.is_null() {
        return None;
    }
    let mut val = CodecApiVariant::default();
    // SAFETY: slot 8 on ICodecAPI is GetValue(const GUID*, VARIANT*).
    let hr = vcall!(
        api,
        8,
        *const G => key,
        *mut CodecApiVariant => &mut val
    );
    if hr < 0 {
        return None;
    }
    let parsed = match val.vt {
        3 | 19 => Some(val.val as u32), // VT_I4 | VT_UI4
        20 | 21 => u32::try_from(val.val).ok(), // VT_I8 | VT_UI8
        _ => None,
    };
    // SAFETY: val was initialized by ICodecAPI::GetValue; PropVariantClear frees any payload.
    unsafe {
        let _ = PropVariantClear((&mut val as *mut CodecApiVariant).cast());
    }
    parsed
}

/// Capture frame size: the window rect for a window source, otherwise the selected
/// display's physical bounds (hwnd 0 = primary display, negative hwnd = display index).
/// Returning the display's own bounds — not the whole virtual screen — is what keeps
/// secondary-monitor captures free of black gaps.
pub fn source_dimensions(hwnd: H) -> (i32, i32) {
    let _ = crate::capture_devices::set_dpi_awareness();
    if let Some(idx) = display_index_for_hwnd(hwnd) {
        if let Some(d) = display_at(idx) {
            return ((d.right - d.left).max(64), (d.bottom - d.top).max(64));
        }
        // Enumeration unavailable: fall back to the legacy virtual-screen metrics.
        // SAFETY: GetSystemMetrics takes a scalar index and no pointers.
        unsafe { (GetSystemMetrics(0).max(64), GetSystemMetrics(1).max(64)) }
    } else {
        let mut r = Rect::default();
        // SAFETY: r is a valid writable Rect; an invalid HWND makes GetWindowRect return 0 without writing out of bounds.
        unsafe { GetWindowRect(hwnd, &mut r) };
        ((r.r - r.l).max(64), (r.b - r.t).max(64))
    }
}

/// Grab `w` x `h` BGRA pixels for a source: PrintWindow for a window (hwnd > 0), or a
/// BitBlt of the selected display's own region from the virtual-screen DC for display
/// sources (hwnd == 0 primary, hwnd < 0 display index).
pub fn capture_window_bgra(hwnd: H, w: i32, h: i32, out_bgra: &mut [u8]) -> R<()> {
    let _ = crate::capture_devices::set_dpi_awareness();
    let (dc_target, sx, sy) = match display_index_for_hwnd(hwnd) {
        Some(idx) => {
            let (l, t) = display_at(idx).map(|d| (d.left, d.top)).unwrap_or((0, 0));
            (0, l, t)
        }
        None => (hwnd, 0, 0),
    };
    // SAFETY: GetDC/CreateCompatibleDC/CreateCompatibleBitmap/SelectObject/BitBlt/GetDIBits
    // take scalar handle arguments; out_bgra holds at least w * h * 4 bytes for the DIB read.
    unsafe {
        let src_dc = GetDC(dc_target);
        if src_dc == 0 {
            return Err("GetDC failed".into());
        }
        let mem_dc = CreateCompatibleDC(src_dc);
        let bmp = CreateCompatibleBitmap(src_dc, w, h);
        let old = SelectObject(mem_dc, bmp);
        if hwnd > 0 {
            let ok = PrintWindow(hwnd, mem_dc, 2);
            if ok == 0 {
                BitBlt(mem_dc, 0, 0, w, h, src_dc, 0, 0, 0x00CC0020);
            }
        } else {
            BitBlt(mem_dc, 0, 0, w, h, src_dc, sx, sy, 0x00CC0020);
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
        ReleaseDC(dc_target, src_dc);
    }
    for px in out_bgra.chunks_exact_mut(4) {
        px[3] = 0xFF;
    }
    Ok(())
}

/// Join a capture worker thread.
pub fn join_worker(worker: Option<std::thread::JoinHandle<R<CaptureSummary>>>) -> R<CaptureSummary> {
    match worker {
        Some(j) => j.join().map_err(|_| "Capture worker panicked".to_string())?,
        None => Err("Capture already stopped".into()),
    }
}

/// COM + Media Foundation initialization for the capture thread; shut down on drop.
pub struct MfSession;
impl MfSession {
    pub fn start() -> R<Self> {
        // SAFETY: null reserved pointer and COINIT_MULTITHREADED (0) are valid CoInitializeEx arguments.
        unsafe {
            let _ = CoInitializeEx(nil(), 0);
        }
        // SAFETY: MFStartup takes scalar version and flag arguments.
        ck(unsafe { MFStartup(0x0002_0070, 0) }, "MFStartup")?;
        Ok(Self)
    }
}
impl Drop for MfSession {
    fn drop(&mut self) {
        // SAFETY: pairs the MFStartup and CoInitializeEx calls made by MfSession::start on this thread.
        unsafe {
            let _ = MFShutdown();
            CoUninitialize();
        }
    }
}

struct PendingTwoPassFrame {
    picture: Vec<u8>,
    ts: i64,
    dur: i64,
    stat: TwoPassFrameStat,
}

struct TwoPassLookaheadState {
    width: u32,
    height: u32,
    pixel_format: EncodePixelFormat,
    max_window_frames: usize,
    max_window_bytes: Option<usize>,
    target_bps: u32,
    max_bps: u32,
    all_intra: bool,
    queued_bytes: usize,
    prev_picture: Option<Vec<u8>>,
    queue: Vec<PendingTwoPassFrame>,
}

/// Media Foundation MP4 sink writer: one video stream and any number of
/// audio tracks, every one of them configured from runtime settings rather
/// than from a constant baked into the writer.
pub struct Mp4SinkWriter {
    attr: Com,
    writer: Com,
    dxgi_manager: Com,
    v_stream: u32,
    a_streams: Vec<u32>,
    all_intra: bool,
    receipt: RefCell<Option<MfEncoderReceipt>>,
    two_pass: RefCell<Option<TwoPassLookaheadState>>,
}

fn wide_path(out: &std::path::Path) -> Vec<u16> {
    let mut wide: Vec<u16> = out.to_string_lossy().encode_utf16().collect();
    wide.push(0);
    return wide;
}

impl Mp4SinkWriter {
    pub fn create() -> R<Self> {
        let mut attr = Com::default();
        // SAFETY: attr.0 is a valid out pointer for the new attributes object.
        ck(unsafe { MFCreateAttributes(&mut attr.0, 4) }, "MFCreateAttributes")?;
        Ok(Self {
            attr,
            writer: Com::default(),
            dxgi_manager: Com::default(),
            v_stream: 0,
            a_streams: Vec::new(),
            all_intra: false,
            receipt: RefCell::new(None),
            two_pass: RefCell::new(None),
        })
    }

    /// Truthful receipt describing the planned and driver-accepted Windows
    /// Media Foundation encoder configuration and 2-pass analysis counters.
    pub fn encoder_receipt(&self) -> Option<MfEncoderReceipt> {
        self.receipt.borrow().clone()
    }
    pub fn enable_hardware_transforms(&self) -> R<()> {
        set_u32(&self.attr, HW, 1)
    }
    /// Bind a live `ID3D11Device*` (e.g. from `WgcSession::device_raw()`) via
    /// `IMFDXGIDeviceManager` + `MF_SINK_WRITER_D3D_MANAGER` BEFORE `open_url`,
    /// enabling zero-copy GPU `ID3D11Texture2D` writes via `write_video_d3d11_texture`.
    ///
    /// # Safety
    /// `d3d11_device` must be a live `ID3D11Device*` valid for the lifetime of this writer.
    pub unsafe fn attach_d3d11_device(&mut self, d3d11_device: P) -> R<()> {
        if d3d11_device.is_null() {
            return Err("Null ID3D11Device for Mp4SinkWriter".into());
        }
        // Enable D3D11 multithread protection before sharing with Media Foundation
        // without wrapping borrowed `d3d11_device` in an owning `Com`.
        let mut mt = Com::default();
        let qi_hr = {
            let vtbl = *(d3d11_device as *const *const P);
            let qi: unsafe extern "system" fn(P, *const G, *mut P) -> i32 =
                std::mem::transmute(*vtbl);
            qi(d3d11_device, &IID_ID3D10_MULTITHREAD, &mut mt.0)
        };
        if qi_hr >= 0 && !mt.0.is_null() {
            let _ = vcall!(mt, 5, i32 => 1);
        }
        let mut token: u32 = 0;
        let mut mgr = Com::default();
        ck(
            MFCreateDXGIDeviceManager(&mut token, &mut mgr.0),
            "MFCreateDXGIDeviceManager(SinkWriter)",
        )?;
        ck(
            vcall!(mgr, 7, P => d3d11_device, u32 => token),
            "IMFDXGIDeviceManager::ResetDevice(SinkWriter)",
        )?;
        // IMFAttributes::SetUnknown is slot 27.
        ck(
            vcall!(self.attr, 27, *const G => &MF_SINK_WRITER_D3D_MANAGER, P => mgr.0),
            "SetUnknown MF_SINK_WRITER_D3D_MANAGER",
        )?;
        self.dxgi_manager = mgr;
        Ok(())
    }
    pub fn open_url(&mut self, out: &std::path::Path) -> R<()> {
        let wide = wide_path(out);
        // SAFETY: wide is a NUL-terminated UTF-16 path, attr is a live attributes object, and writer is a valid out pointer.
        ck(
            unsafe { MFCreateSinkWriterFromURL(wide.as_ptr(), nil(), self.attr.0, &mut self.writer.0) },
            "MFCreateSinkWriterFromURL",
        )
    }
    fn media_type(ctx: &str) -> R<Com> {
        let mut t = Com::default();
        // SAFETY: t.0 is a valid out pointer for the new media type object.
        ck(unsafe { MFCreateMediaType(&mut t.0) }, ctx)?;
        Ok(t)
    }
    fn build_encoding_parameters(plan: &WindowsMfRateControlPlan) -> R<Com> {
        let mut params = Com::default();
        // SAFETY: params.0 is a valid out pointer for IMFAttributes.
        ck(
            unsafe { MFCreateAttributes(&mut params.0, 12) },
            "MFCreateAttributes enc_params",
        )?;
        let _ = set_u32(
            &params,
            CODECAPI_AV_ENC_COMMON_RATE_CONTROL_MODE,
            plan.codecapi_rc_mode.as_u32(),
        );
        let is_quality_mode = matches!(
            plan.codecapi_rc_mode,
            crate::encode_settings::WindowsMfCodecApiRateMode::Quality
        );
        if !is_quality_mode {
            let _ = set_u32(
                &params,
                CODECAPI_AV_ENC_COMMON_MEAN_BIT_RATE,
                plan.mean_bitrate_bps,
            );
        }
        if let Some(max_bps) = plan.max_bitrate_bps {
            let _ = set_u32(&params, CODECAPI_AV_ENC_COMMON_MAX_BIT_RATE, max_bps);
        }
        if let Some(buf_bytes) = plan.buffer_size_bytes {
            let _ = set_u32(&params, CODECAPI_AV_ENC_COMMON_BUFFER_SIZE, buf_bytes);
        }
        if let Some(quality) = plan.quality_0_100 {
            let _ = set_u32(&params, CODECAPI_AV_ENC_COMMON_QUALITY, quality);
        }
        // Only pass QP bounds in pEncodingParameters when min_qp < max_qp and min_qp > 0;
        // Microsoft's H.264 MFT rejects SetInputMediaType(enc_params) when MinQP == MaxQP
        // or MinQP == 0 in pEncodingParameters, which otherwise drops Quality mode entirely.
        if let (Some(min_qp), Some(max_qp)) = (plan.min_qp, plan.max_qp) {
            if min_qp >= 1 && max_qp > min_qp {
                let _ = set_u32(&params, CODECAPI_AV_ENC_VIDEO_MIN_QP, min_qp);
                let _ = set_u32(&params, CODECAPI_AV_ENC_VIDEO_MAX_QP, max_qp);
            }
        }
        let _ = set_u32(
            &params,
            CODECAPI_AV_ENC_COMMON_QUALITY_VS_SPEED,
            plan.quality_vs_speed,
        );
        let _ = set_u32(
            &params,
            CODECAPI_AV_ENC_MPV_DEFAULT_B_PICTURE_COUNT,
            plan.bframes,
        );
        if plan.keyframe_interval > 0 {
            let _ = set_u32(&params, CODECAPI_AV_ENC_MPV_GOP_SIZE, plan.keyframe_interval);
        }
        Ok(params)
    }

    fn query_video_codec_api(&self) -> Option<Com> {
        if self.writer.0.is_null() {
            return None;
        }
        let mut api = Com::default();
        // SAFETY: slot 12 on IMFSinkWriter is GetServiceForStream.
        let hr = vcall!(
            self.writer,
            12,
            u32 => self.v_stream,
            *const G => &GUID_NULL,
            *const G => &IID_ICODECAPI,
            *mut P => &mut api.0
        );
        if hr >= 0 && !api.0.is_null() {
            Some(api)
        } else {
            None
        }
    }

    fn apply_codec_api_plan(&self, plan: &WindowsMfRateControlPlan, receipt: &mut MfEncoderReceipt) {
        let Some(api) = self.query_video_codec_api() else {
            return;
        };
        receipt.codec_api_available = true;
        receipt.rejected_properties.clear();
        let mut record = |name: &str, ok: bool| -> bool {
            if !ok {
                receipt.rejected_properties.push(name.to_owned());
            }
            ok
        };
        receipt.rate_control_mode_applied = record(
            "AVEncCommonRateControlMode",
            codec_api_set(
                &api,
                &CODECAPI_AV_ENC_COMMON_RATE_CONTROL_MODE,
                CodecApiVariant::u32(plan.codecapi_rc_mode.as_u32()),
            ),
        );
        let is_quality_mode = matches!(
            plan.codecapi_rc_mode,
            crate::encode_settings::WindowsMfCodecApiRateMode::Quality
        );
        if !is_quality_mode {
            receipt.mean_bitrate_applied = record(
                "AVEncCommonMeanBitRate",
                codec_api_set(
                    &api,
                    &CODECAPI_AV_ENC_COMMON_MEAN_BIT_RATE,
                    CodecApiVariant::u32(plan.mean_bitrate_bps),
                ),
            );
        }
        if let Some(max_bps) = plan.max_bitrate_bps {
            receipt.max_bitrate_applied = record(
                "AVEncCommonMaxBitRate",
                codec_api_set(
                    &api,
                    &CODECAPI_AV_ENC_COMMON_MAX_BIT_RATE,
                    CodecApiVariant::u32(max_bps),
                ),
            );
        }
        if let Some(buf_bytes) = plan.buffer_size_bytes {
            receipt.buffer_size_applied = record(
                "AVEncCommonBufferSize",
                codec_api_set(
                    &api,
                    &CODECAPI_AV_ENC_COMMON_BUFFER_SIZE,
                    CodecApiVariant::u32(buf_bytes),
                ),
            );
        }
        if let Some(quality) = plan.quality_0_100 {
            receipt.quality_applied = record(
                "AVEncCommonQuality",
                codec_api_set(
                    &api,
                    &CODECAPI_AV_ENC_COMMON_QUALITY,
                    CodecApiVariant::u32(quality),
                ),
            );
        }
        if let Some(qp) = plan.encode_qp {
            receipt.encode_qp_applied = record(
                "AVEncVideoEncodeQP",
                codec_api_set(
                    &api,
                    &CODECAPI_AV_ENC_VIDEO_ENCODE_QP,
                    CodecApiVariant::u64(qp),
                ),
            );
        }
        if let Some(ft_qp) = plan.frame_type_qp {
            receipt.frame_type_qp_applied = record(
                "AVEncVideoEncodeFrameTypeQP",
                codec_api_set(
                    &api,
                    &CODECAPI_AV_ENC_VIDEO_ENCODE_FRAME_TYPE_QP,
                    CodecApiVariant::u64(ft_qp),
                ),
            );
        }
        if let Some(min_qp) = plan.min_qp {
            receipt.min_qp_applied = record(
                "AVEncVideoMinQP",
                codec_api_set(
                    &api,
                    &CODECAPI_AV_ENC_VIDEO_MIN_QP,
                    CodecApiVariant::u32(min_qp),
                ),
            );
        }
        if let Some(max_qp) = plan.max_qp {
            receipt.max_qp_applied = record(
                "AVEncVideoMaxQP",
                codec_api_set(
                    &api,
                    &CODECAPI_AV_ENC_VIDEO_MAX_QP,
                    CodecApiVariant::u32(max_qp),
                ),
            );
        }
        receipt.quality_vs_speed_applied = record(
            "AVEncCommonQualityVsSpeed",
            codec_api_set(
                &api,
                &CODECAPI_AV_ENC_COMMON_QUALITY_VS_SPEED,
                CodecApiVariant::u32(plan.quality_vs_speed),
            ),
        );
        receipt.bframes_applied = record(
            "AVEncMPVDefaultBPictureCount",
            codec_api_set(
                &api,
                &CODECAPI_AV_ENC_MPV_DEFAULT_B_PICTURE_COUNT,
                CodecApiVariant::u32(plan.bframes),
            ),
        );
        if plan.keyframe_interval > 0 {
            receipt.gop_size_applied = record(
                "AVEncMPVGOPSize",
                codec_api_set(
                    &api,
                    &CODECAPI_AV_ENC_MPV_GOP_SIZE,
                    CodecApiVariant::u32(plan.keyframe_interval),
                ),
            );
            receipt.max_keyframe_distance_applied = record(
                "AVEncVideoMaxKeyframeDistance",
                codec_api_set(
                    &api,
                    &CODECAPI_AV_ENC_VIDEO_MAX_KEYFRAME_DISTANCE,
                    CodecApiVariant::u32(plan.keyframe_interval),
                ),
            );
        }
        // Read back key rate-control and GOP properties from ICodecAPI to verify
        // the encoder transform did not silently ignore or coerce our requests.
        receipt.rate_control_mode_readback =
            codec_api_get_u32(&api, &CODECAPI_AV_ENC_COMMON_RATE_CONTROL_MODE);
        receipt.mean_bitrate_readback =
            codec_api_get_u32(&api, &CODECAPI_AV_ENC_COMMON_MEAN_BIT_RATE);
        receipt.max_bitrate_readback =
            codec_api_get_u32(&api, &CODECAPI_AV_ENC_COMMON_MAX_BIT_RATE);
        receipt.quality_readback = codec_api_get_u32(&api, &CODECAPI_AV_ENC_COMMON_QUALITY);
        receipt.gop_size_readback = codec_api_get_u32(&api, &CODECAPI_AV_ENC_MPV_GOP_SIZE);
    }

    /// Add the video output stream and set the picture type and full `ICodecAPI`
    /// rate-control/GOP configuration entirely from runtime settings.
    ///
    /// Configures distinct Windows Media Foundation semantics for CBR, 1-pass
    /// VBR (peak-constrained or unconstrained), 2-pass VBR (live rolling lookahead
    /// complexity analysis + dynamic complexity-weighted bit allocation), CQP,
    /// CRF, lossless, and all-intra mezzanine streams. Verifies encoder
    /// acceptance immediately when `ICodecAPI` is live (and again in
    /// `begin_writing` for deferred MFT instantiation) so requested rate-control
    /// settings are never silently ignored.
    pub fn configure_video(&mut self, settings: &VideoEncodeSettings) -> R<()> {
        let plan = settings.mf_rate_control_plan();
        let mut receipt = MfEncoderReceipt::from_plan(plan);
        let v_out = Self::media_type("MFCreateMediaType v_out")?;
        set_guid(&v_out, MAJOR, VID)?;
        set_guid(&v_out, SUB, kind(settings.codec.fourcc()))?;
        set_u32(&v_out, BPS, plan.mean_bitrate_bps)?;
        set_u32(&v_out, INT, 2)?;
        set_pair(&v_out, SIZE, settings.width, settings.height)?;
        set_pair(&v_out, RATE, settings.fps, 1)?;
        set_pair(&v_out, PAR, 1, 1)?;
        let is_quality_mode = matches!(
            plan.codecapi_rc_mode,
            crate::encode_settings::WindowsMfCodecApiRateMode::Quality
        );
        if !is_quality_mode {
            set_u32(&v_out, RC_MODES, plan.mf_rc_mode_flag)?;
        }
        if plan.keyframe_interval > 0 {
            set_u32(&v_out, KEYFRAME, plan.keyframe_interval)?;
        }
        if matches!(
            settings.codec,
            EncodeVideoCodec::H264 | EncodeVideoCodec::H264Intra
        ) {
            set_u32(&v_out, PROFILE, H264_PROFILE_HIGH)?;
        }
        let mut v_stream = 0u32;
        ck(vcall!(self.writer, 3, P => v_out.0, *mut u32 => &mut v_stream), "AddStream v")?;
        self.v_stream = v_stream;
        let v_in = Self::media_type("MFCreateMediaType v_in")?;
        set_guid(&v_in, MAJOR, VID)?;
        set_guid(&v_in, SUB, kind(settings.pixel_format.fourcc()))?;
        set_u32(&v_in, INT, 2)?;
        set_pair(&v_in, SIZE, settings.width, settings.height)?;
        set_pair(&v_in, RATE, settings.fps, 1)?;
        set_pair(&v_in, PAR, 1, 1)?;

        let enc_params = Self::build_encoding_parameters(&plan)?;
        let set_with_params = vcall!(
            self.writer,
            4,
            u32 => v_stream,
            P => v_in.0,
            P => enc_params.0
        );
        if set_with_params >= 0 {
            receipt.encoding_params_accepted = true;
        } else {
            ck(
                vcall!(self.writer, 4, u32 => v_stream, P => v_in.0, P => nil()),
                "SetInputMediaType v",
            )?;
        }

        // Apply every planned ICodecAPI property directly onto the instantiated
        // encoder MFT and verify acceptance + readback before allowing encode.
        self.apply_codec_api_plan(&plan, &mut receipt);
        if receipt.codec_api_available {
            let verify_res = receipt.verify_requested_settings();
            *self.receipt.borrow_mut() = Some(receipt);
            verify_res?;
        } else {
            *self.receipt.borrow_mut() = Some(receipt);
        }
        self.all_intra = plan.keyframe_interval == 1;
        *self.two_pass.borrow_mut() = if plan.two_pass_lookahead {
            Some(TwoPassLookaheadState {
                width: settings.width,
                height: settings.height,
                pixel_format: settings.pixel_format,
                max_window_frames: (plan.lookahead_window_frames as usize).max(4),
                max_window_bytes: plan.two_pass_window_max_bytes,
                target_bps: plan.mean_bitrate_bps,
                max_bps: plan.max_bitrate_bps.unwrap_or(plan.mean_bitrate_bps),
                all_intra: plan.keyframe_interval == 1,
                queued_bytes: 0,
                prev_picture: None,
                queue: Vec::new(),
            })
        } else {
            None
        };
        Ok(())
    }
    /// Add one output stream per audio track and set the PCM input type each
    /// takes.
    ///
    /// Every track carries its own codec, sample rate, channel count, depth
    /// and rate, all from the runtime settings; the number of tracks is a
    /// runtime value, never a fixed ceiling. The input type of every track is
    /// the captured PCM, so the same audio feeds every track and each track's
    /// own encoder holds it at the rate and codec that track names.
    pub fn configure_audio_tracks(&mut self, tracks: &[AudioTrackSettings]) -> R<()> {
        if tracks.is_empty() {
            return Ok(());
        }
        for track in tracks {
            let a_out = Self::media_type("MFCreateMediaType a_out")?;
            set_guid(&a_out, MAJOR, AUD)?;
            set_guid(&a_out, SUB, kind(track.codec.fourcc()))?;
            set_u32(&a_out, CHANNELS, track.channels)?;
            set_u32(&a_out, HZ, track.sample_rate)?;
            // A compressed track carries sixteen bit samples; an uncompressed
            // track carries the depth the runtime settings name.
            let bits = match track.codec {
                EncodeAudioCodec::Aac => 16,
                EncodeAudioCodec::Pcm => track.bits_per_sample,
            };
            set_u32(&a_out, BITS, bits)?;
            set_u32(&a_out, BYTES, u32::try_from(track.bytes_per_second()).unwrap_or(u32::MAX))?;
            let mut a_stream = 0u32;
            ck(
                vcall!(self.writer, 3, P => a_out.0, *mut u32 => &mut a_stream),
                "AddStream a",
            )?;
            self.a_streams.push(a_stream);
            // The input type is the captured PCM itself - two channels at
            // forty eight kHz sixteen bits - whatever the track holds it at:
            // the same audio feeds every track, and each track's own encoder
            // resamples and holds it at the rate and codec that track names.
            let a_in = Self::media_type("MFCreateMediaType a_in")?;
            set_guid(&a_in, MAJOR, AUD)?;
            set_guid(&a_in, SUB, PCM)?;
            set_u32(&a_in, CHANNELS, 2)?;
            set_u32(&a_in, HZ, 48000)?;
            set_u32(&a_in, BITS, 16)?;
            set_u32(&a_in, BYTES, 48000 * 4)?;
            ck(
                vcall!(self.writer, 4, u32 => a_stream, P => a_in.0, P => nil()),
                "SetInputMediaType a",
            )?;
        }
        Ok(())
    }
    pub fn begin_writing(&self) -> R<()> {
        ck(vcall!(self.writer, 5), "BeginWriting")?;
        // Some Windows Media Foundation versions instantiate the video MFT only
        // on BeginWriting; apply the ICodecAPI plan if it was not yet live, and
        // enforce truthful rate-control verification before any frame is written.
        let need_apply = self
            .receipt
            .borrow()
            .as_ref()
            .is_some_and(|r| !r.codec_api_available);
        if need_apply {
            if let Some(ref mut receipt) = *self.receipt.borrow_mut() {
                let plan = receipt.plan;
                self.apply_codec_api_plan(&plan, receipt);
            }
        }
        if let Some(ref receipt) = *self.receipt.borrow() {
            receipt.verify_requested_settings()?;
        }
        Ok(())
    }
    fn sample_from_bytes(data: &[u8], ts: i64, dur: i64, tag: &str) -> R<Com> {
        let mut buf = Com::default();
        // SAFETY: buf.0 is a valid out pointer for the new memory buffer.
        ck(unsafe { MFCreateMemoryBuffer(data.len() as u32, &mut buf.0) }, &format!("MFCreateMemoryBuffer {tag}"))?;
        let mut raw: P = nil();
        let mut max_len = 0u32;
        let mut cur_len = 0u32;
        ck(vcall!(buf, 3, *mut P => &mut raw, *mut u32 => &mut max_len, *mut u32 => &mut cur_len), &format!("Lock {tag}"))?;
        // SAFETY: Lock returned a buffer of at least data.len() writable bytes (max_len), and it does not overlap data.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), raw as *mut u8, data.len()) };
        let _ = vcall!(buf, 4);
        ck(vcall!(buf, 6, u32 => data.len() as u32), &format!("SetCurrentLength {tag}"))?;
        let mut sample = Com::default();
        // SAFETY: sample.0 is a valid out pointer for the new sample object.
        ck(unsafe { MFCreateSample(&mut sample.0) }, &format!("MFCreateSample {tag}"))?;
        ck(vcall!(sample, 42, P => buf.0), &format!("AddBuffer {tag}"))?;
        ck(vcall!(sample, 36, i64 => ts), &format!("SetSampleTime {tag}"))?;
        ck(vcall!(sample, 38, i64 => dur), &format!("SetSampleDuration {tag}"))?;
        Ok(sample)
    }

    fn write_video_direct(&self, picture: &[u8], ts: i64, dur: i64) -> R<()> {
        if self.all_intra {
            let _ = self.request_keyframe();
        }
        let sample = Self::sample_from_bytes(picture, ts, dur, "v")?;
        ck(vcall!(self.writer, 6, u32 => self.v_stream, P => sample.0), "WriteSample v")
    }

    fn flush_two_pass_window(&self) -> R<()> {
        let (frames, target_bps, max_bps, all_intra) = {
            let mut guard = self.two_pass.borrow_mut();
            let Some(ref mut state) = *guard else {
                return Ok(());
            };
            if state.queue.is_empty() {
                return Ok(());
            }
            state.queued_bytes = 0;
            (
                std::mem::take(&mut state.queue),
                state.target_bps,
                state.max_bps,
                state.all_intra,
            )
        };
        let stats: Vec<TwoPassFrameStat> = frames.iter().map(|f| f.stat).collect();
        let allocated_bps = allocate_two_pass_window_bitrates(&stats, target_bps, max_bps);
        let api = self.query_video_codec_api();
        let mut last_bps = target_bps;
        let mut scene_cuts = 0u64;
        let mut updates_applied = 0u64;
        let mut updates_rejected = 0u64;
        for (frame, bps) in frames.into_iter().zip(allocated_bps.into_iter()) {
            last_bps = bps;
            if let Some(ref api) = api {
                let mean_ok = codec_api_set(
                    api,
                    &CODECAPI_AV_ENC_COMMON_MEAN_BIT_RATE,
                    CodecApiVariant::u32(bps),
                );
                let max_ok = codec_api_set(
                    api,
                    &CODECAPI_AV_ENC_COMMON_MAX_BIT_RATE,
                    CodecApiVariant::u32(max_bps),
                );
                if mean_ok && max_ok {
                    updates_applied += 1;
                } else {
                    updates_rejected += 1;
                }
            }
            if frame.stat.scene_cut && !all_intra {
                let _ = self.request_keyframe();
                scene_cuts += 1;
            }
            self.write_video_direct(&frame.picture, frame.ts, frame.dur)?;
        }
        if let Some(ref mut receipt) = *self.receipt.borrow_mut() {
            receipt.two_pass_frames_analyzed = receipt
                .two_pass_frames_analyzed
                .saturating_add(stats.len() as u64);
            receipt.two_pass_windows_allocated =
                receipt.two_pass_windows_allocated.saturating_add(1);
            receipt.two_pass_scene_cuts_flagged =
                receipt.two_pass_scene_cuts_flagged.saturating_add(scene_cuts);
            receipt.two_pass_last_allocated_bps = last_bps;
            receipt.two_pass_bitrate_updates_applied = receipt
                .two_pass_bitrate_updates_applied
                .saturating_add(updates_applied);
            receipt.two_pass_bitrate_updates_rejected = receipt
                .two_pass_bitrate_updates_rejected
                .saturating_add(updates_rejected);
        }
        if api.is_some() && updates_applied == 0 && updates_rejected > 0 {
            return Err(format!(
                "Windows Media Foundation encoder rejected all {updates_rejected} live 2-pass VBR dynamic bitrate updates"
            ));
        }
        Ok(())
    }

    /// Write one picture to the video stream.
    ///
    /// The bytes are the picture in the format the input type was set to, so
    /// a ten bit stream carries one sixteen bit word per sample. When live 2-pass
    /// VBR lookahead is configured, buffers the lookahead window (bounded by
    /// `max_window_bytes` in Standard/Performance modes and uncapped in YOLO
    /// mode until physical allocation bounds), analyzes Pass-1 spatial/temporal
    /// complexity and scene cuts, and runs Pass-2 bit allocation strictly
    /// clamped within `[floor, max_bitrate]` before encode.
    pub fn write_video(&self, picture: &[u8], ts: i64, dur: i64) -> R<()> {
        let (should_flush, queued_after) = {
            let mut guard = self.two_pass.borrow_mut();
            if let Some(ref mut state) = *guard {
                let stat = measure_picture_complexity(
                    picture,
                    state.prev_picture.as_deref(),
                    state.width,
                    state.height,
                    state.pixel_format,
                );
                let mut copy = Vec::new();
                copy.try_reserve_exact(picture.len()).map_err(|_| {
                    format!(
                        "Live 2-pass lookahead queue exhausted available memory allocating {} bytes ({} bytes already queued)",
                        picture.len(),
                        state.queued_bytes
                    )
                })?;
                copy.extend_from_slice(picture);
                let mut prev_copy = Vec::new();
                prev_copy
                    .try_reserve_exact(picture.len())
                    .map_err(|_| "Live 2-pass lookahead exhausted memory for reference frame".to_owned())?;
                prev_copy.extend_from_slice(picture);
                state.prev_picture = Some(prev_copy);
                state.queued_bytes = state.queued_bytes.saturating_add(copy.len());
                let queued_now = state.queued_bytes;
                state.queue.push(PendingTwoPassFrame {
                    picture: copy,
                    ts,
                    dur,
                    stat,
                });
                let cap_hit = state
                    .max_window_bytes
                    .is_some_and(|cap| state.queued_bytes >= cap);
                (state.queue.len() >= state.max_window_frames || cap_hit, queued_now)
            } else {
                drop(guard);
                return self.write_video_direct(picture, ts, dur);
            }
        };
        if let Some(ref mut receipt) = *self.receipt.borrow_mut() {
            if queued_after > receipt.two_pass_peak_queued_bytes {
                receipt.two_pass_peak_queued_bytes = queued_after;
            }
        }
        if should_flush {
            self.flush_two_pass_window()?;
        }
        Ok(())
    }
    /// Zero-copy GPU video frame write: wraps an NV12/P010 `ID3D11Texture2D*`
    /// directly via `MFCreateDXGISurfaceBuffer` and submits it to the hardware
    /// SinkWriter without copying pixels to CPU RAM.
    ///
    /// # Safety
    /// `nv12_texture` must be a live `ID3D11Texture2D*` on the device bound via `attach_d3d11_device`.
    pub unsafe fn write_video_d3d11_texture(&self, nv12_texture: P, ts: i64, dur: i64) -> R<()> {
        if nv12_texture.is_null() {
            return Err("Null NV12 D3D11 texture".into());
        }
        if self.all_intra {
            let _ = self.request_keyframe();
        }
        let mut buf = Com::default();
        ck(
            MFCreateDXGISurfaceBuffer(&IID_ID3D11_TEXTURE2D, nv12_texture, 0, 0, &mut buf.0),
            "MFCreateDXGISurfaceBuffer(SinkWriter)",
        )?;
        let mut buf2d = Com::default();
        if vcall!(buf, 0, *const G => &IID_IMF2DBUFFER, *mut P => &mut buf2d.0) >= 0 && !buf2d.0.is_null() {
            let mut contig: u32 = 0;
            if vcall!(buf2d, 7, *mut u32 => &mut contig) >= 0 && contig > 0 {
                let _ = vcall!(buf, 6, u32 => contig);
            }
        }
        let mut sample = Com::default();
        ck(MFCreateSample(&mut sample.0), "MFCreateSample DXGI SinkWriter")?;
        ck(vcall!(sample, 42, P => buf.0), "AddBuffer DXGI SinkWriter")?;
        ck(vcall!(sample, 36, i64 => ts), "SetSampleTime DXGI SinkWriter")?;
        ck(vcall!(sample, 38, i64 => dur), "SetSampleDuration DXGI SinkWriter")?;
        ck(
            vcall!(self.writer, 6, u32 => self.v_stream, P => sample.0),
            "WriteSample DXGI v",
        )
    }
    /// Write one block of captured PCM to every audio track.
    ///
    /// The same audio feeds every track; each track's own encoder holds it at
    /// the rate, codec and channel count that track was configured with.
    pub fn write_audio(&self, pcm: &[u8], ts: i64, dur: i64) -> R<()> {
        for (i, stream) in self.a_streams.iter().enumerate() {
            let sample = Self::sample_from_bytes(pcm, ts, dur, &format!("a{i}"))?;
            ck(
                vcall!(self.writer, 6, u32 => *stream, P => sample.0),
                &format!("WriteSample a{i}"),
            )?;
        }
        Ok(())
    }
    /// Request an immediate IDR keyframe on the video encoder MFT via
    /// `IMFSinkWriter::GetServiceForStream(..., IID_ICODECAPI)` and
    /// `CODECAPI_AVEncVideoForceKeyFrame`.
    pub fn request_keyframe(&self) -> bool {
        let Some(api) = self.query_video_codec_api() else {
            return false;
        };
        codec_api_set(
            &api,
            &CODECAPI_AV_ENC_VIDEO_FORCE_KEY_FRAME,
            CodecApiVariant::u32(1),
        )
    }
    pub fn finalize(&self) -> R<()> {
        self.flush_two_pass_window()?;
        ck(vcall!(self.writer, 11), "Finalize capture MP4")
    }
}

/// Safe zero-copy Windows Graphics Capture -> GPU `ID3D11VideoProcessor`
/// (BGRA -> NV12/P010 in VRAM) -> Hardware Media Foundation `Mp4SinkWriter`
/// or `MfLiveVideoEncoder` pipeline (zero `unsafe` required by callers in `src/`).
pub struct WgcZeroCopyPipeline {
    wgc: WgcSession,
    processor: crate::media_mf::D3d11BgraToVideoProcessor,
    last_lease: Option<WgcFrameLease>,
}

impl WgcZeroCopyPipeline {
    /// Open WGC on `hwnd` (0 = primary, `-i` = display `i`, `>0` = window),
    /// bind `sink_writer` to the WGC D3D11 device via `IMFDXGIDeviceManager`,
    /// and prepare the GPU `ID3D11VideoProcessor` for `(dst_w, dst_h)`.
    pub fn open_for_sink_writer(
        hwnd: H,
        sink_writer: &mut Mp4SinkWriter,
        dst_w: u32,
        dst_h: u32,
        fps: u32,
        pixel_format: crate::media_mf::PixelFormat,
    ) -> R<Self> {
        let wgc = WgcSession::open(hwnd)?;
        let src_w = wgc.width() as u32;
        let src_h = wgc.height() as u32;
        // SAFETY: `wgc.device_raw()` is a live ID3D11Device kept alive by `self.wgc`.
        let processor = unsafe {
            crate::media_mf::D3d11BgraToVideoProcessor::new(
                wgc.device_raw(),
                src_w,
                src_h,
                dst_w,
                dst_h,
                fps.max(1),
                pixel_format,
            )?
        };
        // SAFETY: bind `sink_writer` to `wgc`'s D3D11 device before `open_url`.
        unsafe { sink_writer.attach_d3d11_device(wgc.device_raw())? };
        Ok(Self {
            wgc,
            processor,
            last_lease: None,
        })
    }

    /// Capture the next WGC GPU texture (or reuse the latest GPU texture when the
    /// desktop is static), convert BGRA -> NV12/P010 in VRAM, and submit zero-copy
    /// directly to `sink_writer`. Returns `Ok(true)` if a GPU frame was written,
    /// or `Ok(false)` before the very first WGC frame arrives.
    pub fn write_next_to_sink_writer(
        &mut self,
        sink_writer: &Mp4SinkWriter,
        ts_hns: i64,
        dur_hns: i64,
    ) -> R<bool> {
        if let Some(fresh) = self.wgc.try_next_frame()? {
            self.last_lease = Some(fresh);
        }
        let Some(ref lease) = self.last_lease else {
            return Ok(false);
        };
        // SAFETY: `lease.texture_raw()` is GPU-resident on `self.wgc`'s device while `last_lease` is held.
        let nv12_tex = unsafe { self.processor.convert_bgra_texture(lease.texture_raw())? };
        // SAFETY: `nv12_tex` is GPU-resident on the device bound to `sink_writer`.
        unsafe { sink_writer.write_video_d3d11_texture(nv12_tex, ts_hns, dur_hns)? };
        Ok(true)
    }

    /// Open a zero-copy hardware live encoder (`MfLiveVideoEncoder`) sharing this
    /// WGC session's `ID3D11Device` via `IMFDXGIDeviceManager`.
    pub fn open_live_encoder(
        &self,
        codec: crate::media_mf::VideoCodec,
        pixel_format: crate::media_mf::PixelFormat,
        dst_w: u32,
        dst_h: u32,
        fps: u32,
        bitrate_kbps: u32,
        gop_frames: u32,
    ) -> R<crate::media_mf::MfLiveVideoEncoder> {
        // SAFETY: `self.wgc.device_raw()` is a live ID3D11Device; `open_codec_d3d11` AddRefs it.
        unsafe {
            crate::media_mf::MfLiveVideoEncoder::open_codec_d3d11(
                self.wgc.device_raw(),
                codec,
                pixel_format,
                dst_w,
                dst_h,
                fps,
                bitrate_kbps,
                gop_frames,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_hwnd_encoding_maps_displays_and_windows() {
        assert_eq!(display_index_for_hwnd(0), Some(0));
        assert_eq!(display_index_for_hwnd(-1), Some(1));
        assert_eq!(display_index_for_hwnd(-12), Some(12));
        assert_eq!(display_index_for_hwnd(1), None);
        assert_eq!(display_index_for_hwnd(0x000B_0000), None);
    }

    #[test]
    fn display_info_size_matches_bounds() {
        let d = DisplayInfo {
            device_name: "\\\\.\\DISPLAY2".into(),
            adapter_description: "GPU".into(),
            monitor: 0,
            left: 1920,
            top: -200,
            right: 4480,
            bottom: 760,
            primary: false,
            rotation: 0,
            scale_percent: 100,
            adapter_index: 0,
            output_index: 1,
        };
        assert_eq!(d.width(), 2560);
        assert_eq!(d.height(), 960);
    }

    #[test]
    fn wgc_iids_match_the_documented_guid_layouts() {
        assert_eq!(IID_IDXGIFACTORY1.0, 0x770aae78);
        assert_eq!(IID_IGRAPHICS_CAPTURE_ITEM_INTEROP.0, 0x3628e81b);
        assert_eq!(IID_IGRAPHICS_CAPTURE_ITEM.0, 0x79c3f95b);
        assert_eq!(IID_ID3D11_CAPTURE_FRAME_POOL.0, 0x24eb6d22);
        assert_eq!(IID_ID3D11_CAPTURE_FRAME_POOL_STATICS.0, 0x7784056a);
        assert_eq!(IID_GRAPHICS_CAPTURE_SESSION2.0, 0x2c39ae40);
        assert_eq!(IID_GRAPHICS_CAPTURE_SESSION_STATICS.0, 0x2224a540);
        assert_eq!(IID_ICLOSABLE.0, 0x30d5a829);
    }

    #[test]
    fn pool_size_rounds_up_to_even_pixels() {
        let round = |v: i32| ((v.max(2) as usize) + 1) & !1;
        assert_eq!(round(1919), 1920);
        assert_eq!(round(1920), 1920);
        assert_eq!(round(1), 2);
    }

    #[test]
    fn mf_sink_writer_honors_all_rate_control_modes_and_two_pass_vbr_live() {
        use crate::encode_settings::{
            cfr_frame_duration_hns, cfr_frame_timestamp_hns, EncodeRateControl,
            EncodeResourceMode, WindowsMfCodecApiRateMode,
        };
        let _mf = MfSession::start().expect("MFStartup");
        // Build 12 320x240 NV12 frames with rich spatial texture and a sharp scene
        // cut halfway through so rate-control modes (CBR low vs high, CQP QP=12 vs
        // QP=38, 2-pass VBR Pass-1 complexity analysis + Pass-2 allocation) produce
        // clearly measurable bitstream differences.
        let w = 320u32;
        let h = 240u32;
        let fps = 30u32;
        let y_len = (w * h) as usize;
        let uv_len = y_len / 2;

        let mut frames: Vec<Vec<u8>> = Vec::with_capacity(12);
        for i in 0..12usize {
            let mut nv12 = vec![128u8; y_len + uv_len];
            for row in 0..h as usize {
                for col in 0..w as usize {
                    nv12[row * w as usize + col] = if i < 6 {
                        let hash = ((row.wrapping_mul(31) ^ col.wrapping_mul(17) ^ i.wrapping_mul(13)) & 0x3F) as u8;
                        (32 + (i * 4) as u8).wrapping_add(hash / 4)
                    } else {
                        let hash = ((row.wrapping_mul(131) ^ col.wrapping_mul(97) ^ i.wrapping_mul(53)) & 0xFF) as u8;
                        16u8.saturating_add(hash.min(219))
                    };
                }
            }
            frames.push(nv12);
        }

        let cases: &[(&str, VideoEncodeSettings, WindowsMfCodecApiRateMode)] = &[
            (
                "cbr_low",
                VideoEncodeSettings {
                    width: w,
                    height: h,
                    fps,
                    bitrate_bps: 300_000,
                    max_bitrate_bps: Some(300_000),
                    rate_control: EncodeRateControl::ConstantBitrate,
                    rate_control_passes: 1,
                    crf_quality: None,
                    lookahead_frames: 4,
                    bframes: 0,
                    keyframe_interval_frames: 30,
                    codec: EncodeVideoCodec::H264,
                    pixel_format: EncodePixelFormat::Nv12,
                    resource_mode: EncodeResourceMode::Standard,
                },
                WindowsMfCodecApiRateMode::Cbr,
            ),
            (
                "cbr_high",
                VideoEncodeSettings {
                    width: w,
                    height: h,
                    fps,
                    bitrate_bps: 3_000_000,
                    max_bitrate_bps: Some(3_000_000),
                    rate_control: EncodeRateControl::ConstantBitrate,
                    rate_control_passes: 1,
                    crf_quality: None,
                    lookahead_frames: 4,
                    bframes: 0,
                    keyframe_interval_frames: 30,
                    codec: EncodeVideoCodec::H264,
                    pixel_format: EncodePixelFormat::Nv12,
                    resource_mode: EncodeResourceMode::Standard,
                },
                WindowsMfCodecApiRateMode::Cbr,
            ),
            (
                "vbr1_peak",
                VideoEncodeSettings {
                    width: w,
                    height: h,
                    fps,
                    bitrate_bps: 1_500_000,
                    max_bitrate_bps: Some(3_000_000),
                    rate_control: EncodeRateControl::VariableBitrate,
                    rate_control_passes: 1,
                    crf_quality: None,
                    lookahead_frames: 4,
                    bframes: 2,
                    keyframe_interval_frames: 30,
                    codec: EncodeVideoCodec::H264,
                    pixel_format: EncodePixelFormat::Nv12,
                    resource_mode: EncodeResourceMode::Standard,
                },
                WindowsMfCodecApiRateMode::PeakConstrainedVbr,
            ),
            (
                "vbr2",
                VideoEncodeSettings {
                    width: w,
                    height: h,
                    fps,
                    bitrate_bps: 1_500_000,
                    max_bitrate_bps: Some(3_000_000),
                    rate_control: EncodeRateControl::VariableBitrate2Pass,
                    rate_control_passes: 2,
                    crf_quality: None,
                    lookahead_frames: 6,
                    bframes: 2,
                    keyframe_interval_frames: 30,
                    codec: EncodeVideoCodec::H264,
                    pixel_format: EncodePixelFormat::Nv12,
                    resource_mode: EncodeResourceMode::Standard,
                },
                WindowsMfCodecApiRateMode::PeakConstrainedVbr,
            ),
            (
                "cqp_high_q",
                VideoEncodeSettings {
                    width: w,
                    height: h,
                    fps,
                    bitrate_bps: 2_000_000,
                    max_bitrate_bps: None,
                    rate_control: EncodeRateControl::ConstantQuantizer,
                    rate_control_passes: 1,
                    crf_quality: Some(12),
                    lookahead_frames: 0,
                    bframes: 0,
                    keyframe_interval_frames: 30,
                    codec: EncodeVideoCodec::H264,
                    pixel_format: EncodePixelFormat::Nv12,
                    resource_mode: EncodeResourceMode::Standard,
                },
                WindowsMfCodecApiRateMode::Quality,
            ),
            (
                "cqp_low_q",
                VideoEncodeSettings {
                    width: w,
                    height: h,
                    fps,
                    bitrate_bps: 2_000_000,
                    max_bitrate_bps: None,
                    rate_control: EncodeRateControl::ConstantQuantizer,
                    rate_control_passes: 1,
                    crf_quality: Some(38),
                    lookahead_frames: 0,
                    bframes: 0,
                    keyframe_interval_frames: 30,
                    codec: EncodeVideoCodec::H264,
                    pixel_format: EncodePixelFormat::Nv12,
                    resource_mode: EncodeResourceMode::Standard,
                },
                WindowsMfCodecApiRateMode::Quality,
            ),
            (
                "crf",
                VideoEncodeSettings {
                    width: w,
                    height: h,
                    fps,
                    bitrate_bps: 2_000_000,
                    max_bitrate_bps: Some(4_000_000),
                    rate_control: EncodeRateControl::ConstantRateFactor,
                    rate_control_passes: 1,
                    crf_quality: Some(18),
                    lookahead_frames: 4,
                    bframes: 2,
                    keyframe_interval_frames: 30,
                    codec: EncodeVideoCodec::H264,
                    pixel_format: EncodePixelFormat::Nv12,
                    resource_mode: EncodeResourceMode::Standard,
                },
                WindowsMfCodecApiRateMode::Quality,
            ),
            (
                "lossless",
                VideoEncodeSettings {
                    width: w,
                    height: h,
                    fps,
                    bitrate_bps: 4_000_000,
                    max_bitrate_bps: None,
                    rate_control: EncodeRateControl::Lossless,
                    rate_control_passes: 1,
                    crf_quality: Some(0),
                    lookahead_frames: 0,
                    bframes: 0,
                    keyframe_interval_frames: 30,
                    codec: EncodeVideoCodec::H264,
                    pixel_format: EncodePixelFormat::Nv12,
                    resource_mode: EncodeResourceMode::Standard,
                },
                WindowsMfCodecApiRateMode::Quality,
            ),
            (
                "h264_intra",
                VideoEncodeSettings {
                    width: w,
                    height: h,
                    fps,
                    bitrate_bps: 3_000_000,
                    max_bitrate_bps: Some(5_000_000),
                    rate_control: EncodeRateControl::VariableBitrate,
                    rate_control_passes: 1,
                    crf_quality: None,
                    lookahead_frames: 0,
                    bframes: 3,
                    keyframe_interval_frames: 60,
                    codec: EncodeVideoCodec::H264Intra,
                    pixel_format: EncodePixelFormat::Nv12,
                    resource_mode: EncodeResourceMode::Standard,
                },
                WindowsMfCodecApiRateMode::PeakConstrainedVbr,
            ),
        ];

        let dir = std::env::temp_dir().join(format!(
            "disc-mf-rc-test-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let mut sizes: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();

        for (label, cfg, expected_rc) in cases {
            let out = dir.join(format!("{label}.mp4"));
            let _ = std::fs::remove_file(&out);
            let mut sink = Mp4SinkWriter::create().expect("create Mp4SinkWriter");
            sink.open_url(&out).expect("open_url");
            sink.configure_video(cfg)
                .unwrap_or_else(|e| panic!("configure_video({label}) failed: {e}"));
            sink.begin_writing()
                .unwrap_or_else(|e| panic!("begin_writing({label}) failed: {e}"));
            for (idx, frame) in frames.iter().enumerate() {
                let ts = cfr_frame_timestamp_hns(idx as u64, fps);
                let dur = cfr_frame_duration_hns(idx as u64, fps);
                sink.write_video(frame, ts, dur)
                    .unwrap_or_else(|e| panic!("write_video({label}, {idx}) failed: {e}"));
            }
            sink.finalize()
                .unwrap_or_else(|e| panic!("finalize({label}) failed: {e}"));

            let receipt = sink.encoder_receipt().expect("encoder_receipt present");
            receipt
                .verify_requested_settings()
                .unwrap_or_else(|e| panic!("{label}: receipt verification failed: {e}"));
            assert_eq!(receipt.plan.codecapi_rc_mode, *expected_rc, "mode {label}");
            assert!(receipt.codec_api_available, "{label}: ICodecAPI must be live");
            assert!(receipt.rate_control_mode_applied, "{label}: rate control mode must be applied");
            if let Some(actual_rc) = receipt.rate_control_mode_readback {
                assert_eq!(actual_rc, expected_rc.as_u32(), "{label}: ICodecAPI readback mismatch");
            }
            match cfg.effective_rate_control() {
                EncodeRateControl::ConstantBitrate => {
                    assert!(receipt.mean_bitrate_applied, "{label}: mean bitrate must be applied");
                    assert!(receipt.encoding_params_accepted, "{label}: encoding params must be accepted");
                }
                EncodeRateControl::VariableBitrate => {
                    assert!(receipt.mean_bitrate_applied);
                    assert!(receipt.max_bitrate_applied);
                }
                EncodeRateControl::VariableBitrate2Pass => {
                    assert_eq!(receipt.plan.passes, 2);
                    assert!(receipt.plan.two_pass_lookahead);
                    assert!(receipt.mean_bitrate_applied);
                    assert!(receipt.max_bitrate_applied);
                    assert_eq!(receipt.two_pass_frames_analyzed, frames.len() as u64);
                    assert!(receipt.two_pass_windows_allocated >= 1);
                    assert!(receipt.two_pass_scene_cuts_flagged >= 1);
                    assert!(receipt.two_pass_last_allocated_bps <= 3_000_000);
                    assert_eq!(receipt.two_pass_bitrate_updates_applied, frames.len() as u64);
                    assert_eq!(receipt.two_pass_bitrate_updates_rejected, 0);
                    assert!(receipt.two_pass_peak_queued_bytes > 0);
                }
                EncodeRateControl::ConstantQuantizer => {
                    assert!(receipt.encode_qp_applied, "{label}: CQP EncodeQP must be applied");
                    assert!(receipt.min_qp_applied && receipt.max_qp_applied, "{label}: CQP Min/MaxQP must be applied");
                }
                EncodeRateControl::ConstantRateFactor => {
                    assert!(receipt.quality_applied, "{label}: CRF quality must be applied");
                    assert!(receipt.min_qp_applied && receipt.max_qp_applied, "{label}: CRF QP bounds must be applied");
                    assert!(receipt.max_bitrate_applied, "{label}: CRF max bitrate must be applied");
                }
                EncodeRateControl::Lossless => {
                    assert!(receipt.quality_applied, "{label}: Lossless quality=100 must be applied");
                    assert!(receipt.encode_qp_applied, "{label}: Lossless EncodeQP=0 must be applied");
                    assert!(receipt.min_qp_applied && receipt.max_qp_applied, "{label}: Lossless Min/MaxQP=0 must be applied");
                }
            }
            if *label == "h264_intra" {
                assert_eq!(receipt.plan.keyframe_interval, 1);
                assert_eq!(receipt.plan.bframes, 0);
                assert!(receipt.gop_size_applied, "h264_intra: GOP=1 must be applied");
            }
            let bytes = std::fs::read(&out).expect("read output mp4");
            assert!(bytes.len() > 256, "{label}: output MP4 too small ({} bytes)", bytes.len());
            assert!(
                bytes.windows(4).any(|w| w == b"ftyp")
                    && bytes.windows(4).any(|w| w == b"moov")
                    && bytes.windows(4).any(|w| w == b"mdat"),
                "{label}: output is not a finalized MP4"
            );
            sizes.insert(*label, bytes.len());
            let _ = std::fs::remove_file(&out);
        }

        // Verify actual bitstream size responds to requested rate-control parameters
        // rather than ignoring them and emitting identical defaults.
        assert!(
            sizes["cbr_high"] > sizes["cbr_low"],
            "3 Mbps CBR ({}) must exceed 300 kbps CBR ({})",
            sizes["cbr_high"],
            sizes["cbr_low"]
        );
        assert!(
            sizes["cqp_high_q"] > sizes["cqp_low_q"],
            "CQP QP=12 ({}) must exceed CQP QP=38 ({})",
            sizes["cqp_high_q"],
            sizes["cqp_low_q"]
        );
        assert!(
            sizes["lossless"] > sizes["cqp_high_q"],
            "Lossless ({}) must exceed CQP QP=12 ({})",
            sizes["lossless"],
            sizes["cqp_high_q"]
        );
        assert!(
            sizes["h264_intra"] > sizes["vbr1_peak"],
            "All-Intra ({}) must exceed inter-coded VBR ({})",
            sizes["h264_intra"],
            sizes["vbr1_peak"]
        );

        // Verify YOLO resource mode lifts the 64 MiB live 2-pass lookahead queue ceiling.
        let yolo_w = 1920u32;
        let yolo_h = 1080u32;
        let frame_1080p_bytes = (yolo_w * yolo_h * 3 / 2) as usize; // 3,110,400 bytes (~2.97 MiB)
        let mut frame_1080p = vec![96u8; frame_1080p_bytes];
        for row in 0..yolo_h as usize {
            let v = ((row * 3) % 240) as u8;
            frame_1080p[row * yolo_w as usize..(row + 1) * yolo_w as usize].fill(v);
        }
        let yolo_out = dir.join("vbr2_yolo_uncapped.mp4");
        let _ = std::fs::remove_file(&yolo_out);
        let yolo_cfg = VideoEncodeSettings {
            width: yolo_w,
            height: yolo_h,
            fps: 30,
            bitrate_bps: 6_000_000,
            max_bitrate_bps: Some(9_000_000),
            rate_control: EncodeRateControl::VariableBitrate2Pass,
            rate_control_passes: 2,
            crf_quality: None,
            lookahead_frames: 24, // 24 * 3.11 MB = 74.6 MiB > 64 MiB Standard cap
            bframes: 0,
            keyframe_interval_frames: 30,
            codec: EncodeVideoCodec::H264,
            pixel_format: EncodePixelFormat::Nv12,
            resource_mode: EncodeResourceMode::Yolo,
        };
        let mut yolo_sink = Mp4SinkWriter::create().expect("create YOLO Mp4SinkWriter");
        yolo_sink.open_url(&yolo_out).expect("open YOLO out");
        yolo_sink.configure_video(&yolo_cfg).expect("configure YOLO vbr2");
        yolo_sink.begin_writing().expect("begin YOLO writing");
        for idx in 0..24u64 {
            let ts = cfr_frame_timestamp_hns(idx, 30);
            let dur = cfr_frame_duration_hns(idx, 30);
            yolo_sink.write_video(&frame_1080p, ts, dur).expect("write YOLO 1080p frame");
        }
        yolo_sink.finalize().expect("finalize YOLO mp4");
        let yolo_receipt = yolo_sink.encoder_receipt().expect("YOLO receipt");
        assert_eq!(yolo_receipt.two_pass_window_cap_bytes, None);
        assert!(
            yolo_receipt.two_pass_peak_queued_bytes > 64 * 1024 * 1024,
            "YOLO live 2-pass queue must exceed 64 MiB without artificial flush cap, peaked at {} bytes",
            yolo_receipt.two_pass_peak_queued_bytes
        );
        assert_eq!(yolo_receipt.two_pass_windows_allocated, 1);
        assert_eq!(yolo_receipt.two_pass_frames_analyzed, 24);
        let _ = std::fs::remove_file(&yolo_out);
        let _ = std::fs::remove_dir_all(&dir);
    }
}