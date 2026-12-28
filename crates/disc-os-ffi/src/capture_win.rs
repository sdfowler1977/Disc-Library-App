//! Thin safe Win32 DXGI/WASAPI/GDI/MF capture wrappers. Capture orchestration lives in src/capture.rs.
//!
//! Display sources are enumerated across every DXGI adapter and output. A source hwnd of
//! 0 selects the default (primary) display; a negative hwnd `-i` selects display `i` in
//! `enumerate_displays()` order. Windows Graphics Capture (WGC) sessions expose zero-copy
//! `WgcFrameLease` D3D11 texture handles with QPC monotonic timestamps so hardware encoders
//! can consume GPU textures directly instead of forcing a GPU-to-CPU staging readback.
use std::{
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
    AudioTrackSettings, EncodeAudioCodec, EncodeRateControl, EncodeVideoCodec, VideoEncodeSettings,
};

pub(crate) type H = isize;
pub(crate) type P = *mut c_void;
const fn nil() -> P {
    std::ptr::null_mut()
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct G(u32, u16, u16, [u8; 8]);
pub(crate) const fn g(v: u128) -> G {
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
const RC_VARIABLE: u32 = 0x01;
const RC_CONSTANT: u32 = 0x02;
// H.264 High profile (profile_idc 100): the baseline profile an NLE edits without
// a transcode, so a capture records into an ingest-ready stream.
const H264_PROFILE_HIGH: u32 = 100;

// DXGI / D3D11 / WASAPI / WinRT GUIDs
const IID_IDXGIDEVICE: G = g(0x54ec77fa137744e68c3288fd5f44c84c);
const IID_IDXGI_OUTPUT1: G = g(0x00cddea8939b4b83a340a685226666cc);
const IID_IDXGIFACTORY1: G = g(0x770aae78f26f4dbaa829253c83d1b387);
const IID_ID3D11_TEXTURE2D: G = g(0x6f15aaf2d2084e899ab4489535d34f9c);
const CLSID_MMDEVICE_ENUMERATOR: G = g(0xbcde0395e52f467c8e3d_c4579291692e);
const IID_IMMDEVICE_ENUMERATOR: G = g(0xa95664d296144f35a746_de8db63617e6);
const IID_IMMENDPOINT: G = g(0x1be09788689440898586_9a2a6c265ac5);
pub(crate) const IID_IAUDIO_CLIENT: G = g(0x1cb9ad4cdbfa4c32b178_c2f568a703b2);
const IID_IAUDIO_CAPTURE_CLIENT: G = g(0xc8adbd64e71e48a0a4de_185c395cd317);
const IID_IUNKNOWN: G = g(0x0000000000000000c000_000000000046);
const IID_IAGILE_OBJECT: G = g(0x94ea2b94e9cc49e0c0ff_ee64ca8f5b90);
const IID_IACTIVATE_AUDIO_INTERFACE_COMPLETION_HANDLER: G =
    g(0x41d949ab9862444a80f6_c261334da5eb);
// Windows Graphics Capture interfaces (WinRT C ABI). IGraphicsCaptureItemInterop and the
// *Statics interfaces are what RoGetActivationFactory hands back for their runtime classes.
const IID_IGRAPHICS_CAPTURE_ITEM_INTEROP: G = g(0x3628e81b3cac4c60b7f423ce0e0c3356);
const IID_IGRAPHICS_CAPTURE_ITEM: G = g(0x79c3f95b31f74ec2a464632ef5d30760);
const IID_ID3D11_CAPTURE_FRAME_POOL: G = g(0x24eb6d221975422e82e7780dbd8ddf24);
const IID_ID3D11_CAPTURE_FRAME_POOL_STATICS: G = g(0x7784056a67aa4d53ae541088d5a8ca21);
const IID_GRAPHICS_CAPTURE_SESSION2: G = g(0x2c39ae407d2e5044804e8b6799d4cf9e);
const IID_GRAPHICS_CAPTURE_SESSION_STATICS: G = g(0x2224a540597449aab2320882536f4cb5);
const IID_ICLOSABLE: G = g(0x30d5a8297fa4402683bbd75bae4ea99e);

pub(crate) const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
pub(crate) const AUDCLNT_STREAMFLAGS_LOOPBACK: u32 = 0x0002_0000;
const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
const AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;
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

// WAVEFORMATEX is packed in the system ABI, including when a driver
// allocates just the 18-byte base format without extension bytes.
#[repr(C, packed)]
pub(crate) struct WaveFormatEx {
    format_tag: u16,
    channels: u16,
    samples_per_sec: u32,
    avg_bytes_per_sec: u32,
    block_align: u16,
    bits_per_sample: u16,
    cb_size: u16,
}

impl WaveFormatEx {
    #[cfg(test)]
    pub(crate) fn stereo_float(sample_rate: u32) -> Self {
        Self::pcm_float(sample_rate, 2)
    }

    pub(crate) fn pcm_float(sample_rate: u32, channels: u16) -> Self {
        let block_align = channels.saturating_mul(4);
        Self {
            format_tag: 3,
            channels,
            samples_per_sec: sample_rate,
            avg_bytes_per_sec: sample_rate.saturating_mul(u32::from(block_align)),
            block_align,
            bits_per_sample: 32,
            cb_size: 0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<WaveFormatEx>() == 18);
const _: () = assert!(std::mem::size_of::<WaveFormatExtensible>() == 40);

/// KSDATAFORMAT_SUBTYPE_PCM `{00000001-0000-0010-8000-00aa00389b71}`
const KSDATAFORMAT_SUBTYPE_PCM: G = G(0x0000_0001, 0x0000, 0x0010, [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]);

/// Standard Windows speaker bitmask for common channel counts (0 when custom / >8ch).
pub(crate) fn wasapi_channel_mask_for_channels(channels: u16) -> u32 {
    match channels {
        1 => 0x0004, // SPEAKER_FRONT_CENTER
        2 => 0x0003, // SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT
        3 => 0x0007, // FL | FR | FC
        4 => 0x0033, // FL | FR | BL | BR
        5 => 0x0037, // FL | FR | FC | BL | BR
        6 => 0x003F, // 5.1
        7 => 0x013F, // 6.1
        8 => 0x063F, // 7.1
        _ => 0,
    }
}

/// Construct a `WAVEFORMATEXTENSIBLE` requesting an exact `(sample_rate, channels, format)`
/// from WASAPI shared mode (`AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM`).
pub(crate) fn build_wasapi_wave_format(
    sample_rate: u32,
    channels: u16,
    format: crate::audio_input::SampleFormat,
) -> WaveFormatExtensible {
    let ch = channels.max(1);
    let rate = sample_rate.max(1);
    let bytes_per_sample = format.bytes_per_sample() as u16;
    let block_align = ch.saturating_mul(bytes_per_sample);
    let bits = format.bits_per_sample();
    let sub_format = if format.is_float() {
        KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
    } else {
        KSDATAFORMAT_SUBTYPE_PCM
    };
    WaveFormatExtensible {
        format: WaveFormatEx {
            format_tag: 0xFFFE,
            channels: ch,
            samples_per_sec: rate,
            avg_bytes_per_sec: rate.saturating_mul(u32::from(block_align)),
            block_align,
            bits_per_sample: bits,
            cb_size: 22,
        },
        valid_bits_per_sample: bits,
        channel_mask: wasapi_channel_mask_for_channels(ch),
        sub_format,
    }
}

#[repr(C)]
pub(crate) struct WaveFormatExtensible {
    format: WaveFormatEx,
    valid_bits_per_sample: u16,
    channel_mask: u32,
    sub_format: G,
}

impl WaveFormatExtensible {
    pub(crate) fn pcm_float(sample_rate: u32, channels: u16, channel_mask: u32) -> Self {
        let block_align = channels.saturating_mul(4);
        Self {
            format: WaveFormatEx {
                format_tag: 0xFFFE,
                channels,
                samples_per_sec: sample_rate,
                avg_bytes_per_sec: sample_rate.saturating_mul(u32::from(block_align)),
                block_align,
                bits_per_sample: 32,
                cb_size: 22,
            },
            valid_bits_per_sample: 32,
            channel_mask,
            sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
        }
    }
}

/// KSDATAFORMAT_SUBTYPE_IEEE_FLOAT `{00000003-0000-0010-8000-00aa00389b71}`
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: G = G(0x0000_0003, 0x0000, 0x0010, [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]);

/// Inspect a WASAPI `WAVEFORMATEX` / `WAVEFORMATEXTENSIBLE` buffer returned by
/// `IAudioClient::GetMixFormat`, extracting `(channels, sample_rate, bits, is_float, channel_mask)`.
unsafe fn parse_wasapi_mix_format(fmt_ptr: P) -> (u16, u32, u16, bool, u32) {
    let (channels, sample_rate, bits, _valid_bits, is_float, channel_mask) =
        parse_wasapi_mix_format_full(fmt_ptr);
    (channels, sample_rate, bits, is_float, channel_mask)
}

/// Inspect a WASAPI `WAVEFORMATEX` / `WAVEFORMATEXTENSIBLE` buffer, also
/// returning `valid_bits_per_sample` so 24-bit-in-32-bit streams are detected.
unsafe fn parse_wasapi_mix_format_full(fmt_ptr: P) -> (u16, u32, u16, u16, bool, u32) {
    let w = &*(fmt_ptr as *const WaveFormatEx);
    let (valid_bits, is_float, channel_mask) = if w.format_tag == 0xFFFE && w.cb_size >= 22 {
        let ext = &*(fmt_ptr as *const WaveFormatExtensible);
        let sub = ext.sub_format;
        let is_f = sub.0 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.0
            && sub.1 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.1
            && sub.2 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.2
            && sub.3 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.3;
        let vb = if ext.valid_bits_per_sample > 0 {
            ext.valid_bits_per_sample
        } else {
            w.bits_per_sample
        };
        (vb, is_f, ext.channel_mask)
    } else {
        (w.bits_per_sample, w.format_tag == 3, 0u32)
    };
    (
        w.channels.max(1),
        w.samples_per_sec.max(1),
        w.bits_per_sample,
        valid_bits,
        is_float,
        channel_mask,
    )
}

/// Decode one WASAPI capture packet of `frames` frames across all native device
/// channels into lossless normalized `f64` samples in `[-1.0, 1.0)`, preserving
/// full 24-bit packed, 24-in-32, 32-bit integer, and 32-bit IEEE float detail.
pub fn decode_wasapi_packet_f64(
    raw: &[u8],
    channels: usize,
    bits: u16,
    _valid_bits: u16,
    is_float: bool,
    frames: usize,
    silent: bool,
    out: &mut Vec<f64>,
) {
    let ch = channels.max(1);
    let total_samples = frames.saturating_mul(ch);
    if total_samples == 0 {
        return;
    }
    if silent {
        out.resize(out.len() + total_samples, 0.0f64);
        return;
    }
    out.reserve(total_samples);
    if is_float && bits == 32 {
        for chunk in raw.chunks_exact(4).take(total_samples) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            out.push(f64::from(v));
        }
    } else if bits == 16 {
        for chunk in raw.chunks_exact(2).take(total_samples) {
            let s = i16::from_le_bytes([chunk[0], chunk[1]]);
            out.push(f64::from(s) / 32_768.0);
        }
    } else if bits == 24 {
        for chunk in raw.chunks_exact(3).take(total_samples) {
            let sign = if (chunk[2] & 0x80) != 0 { 0xFF } else { 0x00 };
            let s24 = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], sign]);
            out.push(f64::from(s24) / 8_388_608.0);
        }
    } else if bits == 32 {
        // Covers both 32-bit PCM and 24-bit-in-32-bit left-aligned WASAPI PCM.
        for chunk in raw.chunks_exact(4).take(total_samples) {
            let s32 = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            out.push(f64::from(s32) / 2_147_483_648.0);
        }
    } else {
        out.resize(out.len() + total_samples, 0.0f64);
    }
}

/// Decode one WASAPI capture packet of `frames` frames across ALL native
/// device channels (supporting 32-bit IEEE float, 32-bit PCM, 24-bit packed PCM,
/// and 16-bit PCM without folding surround channels to stereo).
pub fn decode_wasapi_packet_multichannel(
    raw: &[u8],
    channels: usize,
    bits: u16,
    is_float: bool,
    frames: usize,
    silent: bool,
    out: &mut Vec<i16>,
) {
    let ch = channels.max(1);
    let total_samples = frames.saturating_mul(ch);
    if total_samples == 0 {
        return;
    }
    if silent {
        out.resize(out.len() + total_samples, 0i16);
        return;
    }
    out.reserve(total_samples);
    if is_float && bits == 32 {
        for chunk in raw.chunks_exact(4).take(total_samples) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let scaled = (v.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            out.push(scaled);
        }
    } else if bits == 16 {
        for chunk in raw.chunks_exact(2).take(total_samples) {
            out.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
    } else if bits == 24 {
        for chunk in raw.chunks_exact(3).take(total_samples) {
            // Top 16 bits of signed 24-bit little-endian sample.
            out.push(i16::from_le_bytes([chunk[1], chunk[2]]));
        }
    } else if bits == 32 {
        for chunk in raw.chunks_exact(4).take(total_samples) {
            let s32 = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            out.push((s32 >> 16) as i16);
        }
    } else {
        out.resize(out.len() + total_samples, 0i16);
    }
}

fn fold_multichannel_to_stereo_i16(samples: &[i16], ch: usize) -> Vec<i16> {
    let ch = ch.clamp(1, 8);
    if ch == 2 {
        return samples.to_vec();
    }
    let frames = samples.len() / ch;
    let mut stereo = Vec::with_capacity(frames * 2);
    for frame in samples.chunks_exact(ch) {
        let l = frame[0];
        let r = frame[1.min(ch - 1)];
        stereo.push(l);
        stereo.push(r);
    }
    stereo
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
    fn CreateEventW(attrs: P, manual_reset: i32, initial_state: i32, name: *const u16) -> P;
    fn SetEvent(event: P) -> i32;
    fn WaitForSingleObject(handle: P, millis: u32) -> u32;
    fn LoadLibraryExW(name: *const u16, file: P, flags: u32) -> P;
    fn GetProcAddress(module: P, name: *const u8) -> P;
}
use crate::win_kernel::CloseHandle;
#[link(name = "user32")]
extern "system" {
    fn GetSystemMetrics(i: i32) -> i32;
    fn GetDC(w: H) -> H;
    fn ReleaseDC(w: H, dc: H) -> i32;
    fn GetWindowRect(w: H, r: *mut Rect) -> i32;
    fn IsWindowVisible(w: H) -> i32;
    fn GetWindowTextW(w: H, buf: *mut u16, max: i32) -> i32;
    fn GetWindowThreadProcessId(w: H, pid: *mut u32) -> u32;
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
    pub(crate) fn CoInitializeEx(a: P, f: u32) -> i32;
    pub(crate) fn CoUninitialize();
    fn CoCreateInstance(c: *const u8, u: H, f: u32, i: *const u8, o: *mut H) -> i32;
    pub(crate) fn CoTaskMemFree(p: *mut u16);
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

pub(crate) struct Com(pub(crate) P);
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

pub(crate) use vcall;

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

pub(crate) fn ck(hr: i32, ctx: &str) -> R<()> {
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

pub(crate) fn audio_endpoints() -> R<Com> {
    let mut enumerator = Com::default();
    // SAFETY: both GUIDs are static and the output owns the returned reference.
    let hr = unsafe {
        CoCreateInstance(
            &CLSID_MMDEVICE_ENUMERATOR as *const G as *const u8,
            0,
            23,
            &IID_IMMDEVICE_ENUMERATOR as *const G as *const u8,
            &mut enumerator.0 as *mut P as *mut H,
        )
    };
    ck(hr, "Audio device enumerator")?;
    if enumerator.0.is_null() {
        return Err("No audio device enumerator".into());
    }
    Ok(enumerator)
}

pub(crate) fn audio_capture_service(client: &Com) -> R<Com> {
    let mut capture = Com::default();
    ck(
        vcall!(client, 14, *const G => &IID_IAUDIO_CAPTURE_CLIENT, *mut P => &mut capture.0),
        "IAudioClient::GetService",
    )?;
    if capture.0.is_null() {
        return Err("No audio capture service".into());
    }
    Ok(capture)
}

pub struct WasapiLoopback {
    client: Com,
    capture: Com,
    channels: u16,
    sample_rate: u32,
    bits: u16,
    is_float: bool,
    channel_mask: u32,
}

impl WasapiLoopback {
    pub fn open() -> Option<Self> {
        let enumerator = audio_endpoints().ok()?;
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
        // SAFETY: fmt_ptr points at a CoTaskMemAlloc'd WAVEFORMATEX/WAVEFORMATEXTENSIBLE
        // that outlives this read (freed below after Initialize).
        let (channels, sample_rate, bits, is_float, channel_mask) =
            unsafe { parse_wasapi_mix_format(fmt_ptr) };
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
        let capture = audio_capture_service(&client).ok()?;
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
            channel_mask,
        })
    }

    /// Native captured channel count reported by the WASAPI device mix format (`1..=8`).
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Windows `WAVEFORMATEXTENSIBLE::dwChannelMask` speaker bitmask (0 when unspecified).
    pub fn channel_mask(&self) -> u32 {
        self.channel_mask
    }

    /// Native device sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn drain_native_i16(&self) -> Vec<i16> {
        let mut native_src: Vec<i16> = Vec::new();
        let ch = usize::from(self.channels.clamp(1, 8));
        let bytes_per_sample = usize::from((self.bits / 8).max(1));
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
            let raw_len = (num_frames as usize)
                .saturating_mul(ch)
                .saturating_mul(bytes_per_sample);
            if silent || raw_len == 0 {
                decode_wasapi_packet_multichannel(
                    &[],
                    ch,
                    self.bits,
                    self.is_float,
                    num_frames as usize,
                    true,
                    &mut native_src,
                );
            } else {
                // SAFETY: data_ptr points at num_frames * ch * (bits/8) contiguous bytes owned
                // by the capture client until ReleaseBuffer below.
                let raw = unsafe { std::slice::from_raw_parts(data_ptr as *const u8, raw_len) };
                decode_wasapi_packet_multichannel(
                    raw,
                    ch,
                    self.bits,
                    self.is_float,
                    num_frames as usize,
                    false,
                    &mut native_src,
                );
            }
            let _ = vcall!(self.capture, 4, u32 => num_frames);
        }
        native_src
    }

    /// Drain available WASAPI loopback audio preserving ALL native device channels (`1..=8`)
    /// resampled to 48 kHz 16-bit interleaved PCM. Returns `(captured_channels, pcm_le_bytes)`.
    pub fn read_multichannel_48k_pcm(
        &self,
        resample_multi_i16: fn(&[i16], usize, u32, u32) -> Vec<i16>,
    ) -> (u16, Vec<u8>) {
        let ch = self.channels.clamp(1, 8);
        let native_src = self.drain_native_i16();
        if native_src.is_empty() {
            return (ch, Vec::new());
        }
        let resampled = resample_multi_i16(&native_src, usize::from(ch), self.sample_rate, 48_000);
        let mut out = Vec::with_capacity(resampled.len() * 2);
        for s in resampled {
            out.extend_from_slice(&s.to_le_bytes());
        }
        (ch, out)
    }

    /// Drain available WASAPI loopback audio and return stereo 16-bit PCM resampled to 48 kHz.
    pub fn read_stereo_48k_pcm(&self, resample_stereo_i16: fn(&[i16], u32, u32) -> Vec<i16>) -> Vec<u8> {
        let native_src = self.drain_native_i16();
        if native_src.is_empty() {
            return Vec::new();
        }
        let stereo_src = fold_multichannel_to_stereo_i16(&native_src, usize::from(self.channels));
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

/// Real Windows WASAPI microphone / capture interface (`eCapture` endpoint, shared mode,
/// capturing native hardware channels or autoconverted requested formats without
/// truncating 24-bit/32-bit/float32 input).
pub struct WasapiMicCapture {
    client: Com,
    capture: Com,
    channels: u16,
    sample_rate: u32,
    bits: u16,
    valid_bits: u16,
    is_float: bool,
    channel_mask: u32,
    device_label: String,
}

impl WasapiMicCapture {
    /// Resolve a user-selected capture endpoint by its exact device ID.
    /// A missing or render-only endpoint must never select the default mic.
    pub fn open_endpoint(id: &str) -> Option<Self> {
        Self::open_endpoint_with_format(id, 0, 0, crate::audio_input::SampleFormat::S16Le)
    }

    /// Resolve a user-selected capture endpoint by its exact device ID,
    /// requesting an explicit `(sample_rate, channels, format)` via WASAPI
    /// shared-mode autoconversion when non-zero parameters are requested.
    pub fn open_endpoint_with_format(
        id: &str,
        sample_rate: u32,
        channels: u16,
        format: crate::audio_input::SampleFormat,
    ) -> Option<Self> {
        if id.is_empty() || id.contains('\0') {
            return None;
        }
        let enumerator = audio_endpoints().ok()?;
        let wide: Vec<u16> = id.encode_utf16().chain(std::iter::once(0)).collect();
        let mut device = Com::default();
        if vcall!(enumerator, 5, *const u16 => wide.as_ptr(), *mut P => &mut device.0) < 0
            || device.0.is_null()
        {
            return None;
        }
        let mut endpoint = Com::default();
        if vcall!(device, 0, *const G => &IID_IMMENDPOINT, *mut P => &mut endpoint.0) < 0
            || endpoint.0.is_null()
        {
            return None;
        }
        let mut flow = 0u32;
        if vcall!(endpoint, 3, *mut u32 => &mut flow) < 0 || flow != 1 {
            return None;
        }
        Self::open_device_with_format(device, id.to_owned(), sample_rate, channels, Some(format))
    }

    /// Open the system default capture (microphone/multichannel interface) endpoint, trying
    /// `eConsole` first and falling back to `eCommunications`. Returns `None` cleanly if no
    /// capture hardware is attached or permissions are denied.
    pub fn open() -> Option<Self> {
        Self::open_default_with_format(0, 0, crate::audio_input::SampleFormat::S16Le)
    }

    /// Open the system default capture endpoint requesting an explicit
    /// `(sample_rate, channels, format)`.
    pub fn open_default_with_format(
        sample_rate: u32,
        channels: u16,
        format: crate::audio_input::SampleFormat,
    ) -> Option<Self> {
        let enumerator = audio_endpoints().ok()?;
        // EDataFlow::eCapture = 1; try ERole::eConsole (0) first, matching
        // default_capture_endpoint_id(), then ERole::eCommunications (2).
        let mut device = Com::default();
        for role in [0u32, 2u32] {
            let mut candidate = Com::default();
            if vcall!(enumerator, 4, u32 => 1, u32 => role, *mut P => &mut candidate.0) >= 0
                && !candidate.0.is_null()
            {
                device = candidate;
                break;
            }
        }
        if device.0.is_null() {
            return None;
        }
        let label = endpoint_id(&device).unwrap_or_else(|| "default capture endpoint".to_owned());
        let requested_fmt = if sample_rate > 0 || channels > 0 {
            Some(format)
        } else {
            None
        };
        Self::open_device_with_format(device, label, sample_rate, channels, requested_fmt)
    }

    fn activate_audio_client(device: &Com) -> Option<Com> {
        let mut client = Com::default();
        if vcall!(
            device,
            3,
            *const G => &IID_IAUDIO_CLIENT,
            u32 => 23,
            P => nil(),
            *mut P => &mut client.0
        ) < 0
            || client.0.is_null()
        {
            return None;
        }
        Some(client)
    }

    fn open_device_with_format(
        device: Com,
        device_label: String,
        requested_rate: u32,
        requested_channels: u16,
        requested_format: Option<crate::audio_input::SampleFormat>,
    ) -> Option<Self> {
        let mut client = Self::activate_audio_client(&device)?;
        let mut fmt_ptr: P = nil();
        if vcall!(client, 8, *mut P => &mut fmt_ptr) < 0 || fmt_ptr.is_null() {
            return None;
        }
        // SAFETY: fmt_ptr points to a CoTaskMemAlloc'd WAVEFORMATEX/WAVEFORMATEXTENSIBLE
        // freed before returning from this function.
        let (mix_ch, mix_rate, mix_bits, mix_valid_bits, mix_float, mix_mask) =
            unsafe { parse_wasapi_mix_format_full(fmt_ptr) };

        let wants_custom = requested_rate > 0
            || requested_channels > 0
            || requested_format.is_some();

        let mut opened_channels = mix_ch;
        let mut opened_rate = mix_rate;
        let mut opened_bits = mix_bits;
        let mut opened_valid_bits = mix_valid_bits;
        let mut opened_float = mix_float;
        let mut opened_mask = mix_mask;
        let mut initialized = false;

        if wants_custom {
            let target_rate = if requested_rate > 0 {
                requested_rate
            } else {
                mix_rate
            };
            let target_ch = if requested_channels > 0 {
                requested_channels
            } else {
                mix_ch
            };
            let primary_fmt = requested_format.unwrap_or_else(|| {
                crate::audio_input::SampleFormat::from_bits(mix_bits, mix_valid_bits, mix_float)
            });
            let mut candidates = vec![primary_fmt];
            // If the audio engine rejects packed 24-bit/integer autoconversion,
            // fall back to 32-bit IEEE float autoconversion at the requested
            // channel count and sample rate so channel count and 24-bit+
            // precision are both preserved.
            if primary_fmt != crate::audio_input::SampleFormat::F32Le {
                candidates.push(crate::audio_input::SampleFormat::F32Le);
            }
            let flags = AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            for (attempt_idx, cand_fmt) in candidates.into_iter().enumerate() {
                if attempt_idx > 0 {
                    let Some(fresh) = Self::activate_audio_client(&device) else {
                        break;
                    };
                    client = fresh;
                }
                let wf = build_wasapi_wave_format(target_rate, target_ch, cand_fmt);
                let hr = vcall!(
                    client,
                    3,
                    u32 => AUDCLNT_SHAREMODE_SHARED,
                    u32 => flags,
                    i64 => 10_000_000,
                    i64 => 0,
                    P => &wf as *const WaveFormatExtensible as P,
                    P => nil()
                );
                if hr >= 0 {
                    opened_channels = target_ch;
                    opened_rate = target_rate;
                    opened_bits = cand_fmt.bits_per_sample();
                    opened_valid_bits = cand_fmt.bits_per_sample();
                    opened_float = cand_fmt.is_float();
                    opened_mask = wf.channel_mask;
                    initialized = true;
                    break;
                }
            }
            if !initialized {
                // Re-activate a clean IAudioClient before falling back to GetMixFormat.
                if let Some(fresh) = Self::activate_audio_client(&device) {
                    client = fresh;
                }
            }
        }

        if !initialized {
            // streamFlags = 0 (direct microphone/interface capture in mix format).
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
        } else {
            // SAFETY: fmt_ptr was allocated by GetMixFormat via CoTaskMemAlloc.
            unsafe { CoTaskMemFree(fmt_ptr as *mut u16) };
        }

        let capture = audio_capture_service(&client).ok()?;
        if vcall!(client, 10) < 0 {
            return None;
        }
        Some(Self {
            client,
            capture,
            channels: opened_channels,
            sample_rate: opened_rate,
            bits: opened_bits,
            valid_bits: opened_valid_bits,
            is_float: opened_float,
            channel_mask: opened_mask,
            device_label,
        })
    }

    /// The label of the open capture endpoint.
    pub fn device_label(&self) -> &str {
        &self.device_label
    }

    /// The sample format the capture endpoint is delivering.
    pub fn sample_format(&self) -> crate::audio_input::SampleFormat {
        crate::audio_input::SampleFormat::from_bits(self.bits, self.valid_bits, self.is_float)
    }

    /// Drain the captured audio in the endpoint's native format as lossless
    /// normalized interleaved `f64` samples in `[-1.0, 1.0)`.
    pub fn read_native_f64(&self) -> Vec<f64> {
        self.drain_native_f64()
    }

    /// Drain the captured audio in the endpoint's native format as interleaved PCM16.
    pub fn read_native_pcm(&self) -> Vec<i16> {
        self.drain_native_i16()
    }

    /// Native captured channel count reported by the WASAPI capture device.
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Windows `WAVEFORMATEXTENSIBLE::dwChannelMask` speaker bitmask (0 when unspecified).
    pub fn channel_mask(&self) -> u32 {
        self.channel_mask
    }

    /// Native device sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn drain_native_f64(&self) -> Vec<f64> {
        let mut native_src: Vec<f64> = Vec::new();
        let ch = usize::from(self.channels.max(1));
        let bytes_per_sample = usize::from((self.bits / 8).max(1));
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
            let raw_len = (num_frames as usize)
                .saturating_mul(ch)
                .saturating_mul(bytes_per_sample);
            if silent || raw_len == 0 {
                decode_wasapi_packet_f64(
                    &[],
                    ch,
                    self.bits,
                    self.valid_bits,
                    self.is_float,
                    num_frames as usize,
                    true,
                    &mut native_src,
                );
            } else {
                // SAFETY: data_ptr points at num_frames * ch * (bits/8) contiguous bytes for this packet.
                let raw = unsafe { std::slice::from_raw_parts(data_ptr as *const u8, raw_len) };
                decode_wasapi_packet_f64(
                    raw,
                    ch,
                    self.bits,
                    self.valid_bits,
                    self.is_float,
                    num_frames as usize,
                    false,
                    &mut native_src,
                );
            }
            let _ = vcall!(self.capture, 4, u32 => num_frames);
        }
        native_src
    }

    fn drain_native_i16(&self) -> Vec<i16> {
        let mut native_src: Vec<i16> = Vec::new();
        let ch = usize::from(self.channels.max(1));
        let bytes_per_sample = usize::from((self.bits / 8).max(1));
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
            let raw_len = (num_frames as usize)
                .saturating_mul(ch)
                .saturating_mul(bytes_per_sample);
            if silent || raw_len == 0 {
                decode_wasapi_packet_multichannel(
                    &[],
                    ch,
                    self.bits,
                    self.is_float,
                    num_frames as usize,
                    true,
                    &mut native_src,
                );
            } else {
                // SAFETY: data_ptr points at num_frames * ch * (bits/8) contiguous bytes for this packet.
                let raw = unsafe { std::slice::from_raw_parts(data_ptr as *const u8, raw_len) };
                decode_wasapi_packet_multichannel(
                    raw,
                    ch,
                    self.bits,
                    self.is_float,
                    num_frames as usize,
                    false,
                    &mut native_src,
                );
            }
            let _ = vcall!(self.capture, 4, u32 => num_frames);
        }
        native_src
    }

    /// Drain available WASAPI capture audio preserving ALL native device channels
    /// resampled to 48 kHz 16-bit interleaved PCM. Returns `(captured_channels, pcm_le_bytes)`.
    pub fn read_multichannel_48k_pcm(
        &self,
        resample_multi_i16: fn(&[i16], usize, u32, u32) -> Vec<i16>,
    ) -> (u16, Vec<u8>) {
        let ch = self.channels.max(1);
        let native_src = self.drain_native_i16();
        if native_src.is_empty() {
            return (ch, Vec::new());
        }
        let resampled = resample_multi_i16(&native_src, usize::from(ch), self.sample_rate, 48_000);
        let mut out = Vec::with_capacity(resampled.len() * 2);
        for s in resampled {
            out.extend_from_slice(&s.to_le_bytes());
        }
        (ch, out)
    }

    /// Drain available WASAPI microphone audio and return stereo 16-bit PCM resampled to 48 kHz.
    pub fn read_stereo_48k_pcm(
        &self,
        resample_stereo_i16: fn(&[i16], u32, u32) -> Vec<i16>,
    ) -> Vec<u8> {
        let native_src = self.drain_native_i16();
        if native_src.is_empty() {
            return Vec::new();
        }
        let stereo_src = fold_multichannel_to_stereo_i16(&native_src, usize::from(self.channels));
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

/// One capture endpoint the host offers for audio input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasapiInputEndpoint {
    /// The endpoint identifier the capture path accepts.
    pub id: String,
    /// The device label shown to the user.
    pub name: String,
    /// The native channel count the endpoint offers.
    pub channels: u16,
    /// The native sample rate the endpoint offers, in Hz.
    pub sample_rate: u32,
    /// The native sample format the endpoint offers.
    pub sample_format: crate::audio_input::SampleFormat,
    /// True for the system default capture endpoint.
    pub is_default: bool,
}

/// `PROPERTYKEY`: a format identifier plus a property id.
#[repr(C)]
struct PropertyKey {
    fmtid: G,
    pid: u32,
}

/// `PKEY_Device_FriendlyName`: the label Windows shows for a device.
const PKEY_DEVICE_FRIENDLY_NAME: PropertyKey = PropertyKey {
    fmtid: g(0xa45c254edf1c4efd802067d146a850e0),
    pid: 14,
};

/// `VT_LPWSTR`: the property variant type that carries a wide string.
const VT_LPWSTR: u16 = 31;

/// `STGM_READ`: open the property store for reading only.
const STGM_READ: u32 = 1;

/// Read a NUL-terminated wide string the platform owns.
fn wide_string(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    // SAFETY: `ptr` is a NUL-terminated wide string owned by the platform; the
    // scan stops at the terminator the platform guarantees.
    while unsafe { *ptr.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `len` wide units follow `ptr` and are all readable.
    let units = unsafe { std::slice::from_raw_parts(ptr, len) };
    String::from_utf16_lossy(units)
}

/// The endpoint identifier of one `IMMDevice`.
fn endpoint_id(device: &Com) -> Option<String> {
    let mut id_ptr: *const u16 = std::ptr::null();
    // IMMDevice::GetId is vtable slot 5 and returns a CoTaskMemAlloc'd wide string.
    if vcall!(device, 5, *mut *const u16 => &mut id_ptr) < 0 || id_ptr.is_null() {
        return None;
    }
    let id = wide_string(id_ptr);
    // SAFETY: `id_ptr` was allocated by GetId through CoTaskMemAlloc and is freed once.
    unsafe { CoTaskMemFree(id_ptr as *mut u16) };
    Some(id)
}

/// The label Windows shows for one `IMMDevice`.
fn endpoint_friendly_name(device: &Com) -> Option<String> {
    let mut store = Com::default();
    // IMMDevice::OpenPropertyStore is vtable slot 4 and takes a storage access mode.
    if vcall!(device, 4, u32 => STGM_READ, *mut P => &mut store.0) < 0 || store.0.is_null() {
        return None;
    }
    let mut variant = crate::media_mf::PropVariant::default();
    // IPropertyStore::GetValue is vtable slot 5.
    if vcall!(
        store,
        5,
        *const PropertyKey => &PKEY_DEVICE_FRIENDLY_NAME,
        *mut crate::media_mf::PropVariant => &mut variant
    ) < 0
    {
        return None;
    }
    let name = if variant.vt == VT_LPWSTR {
        let ptr = variant.value as *const u16;
        if ptr.is_null() {
            None
        } else {
            Some(wide_string(ptr))
        }
    } else {
        None
    };
    if name.is_some() {
        // SAFETY: the variant owns the string it returned; clearing frees it once.
        unsafe { crate::media_mf::PropVariantClear(&mut variant) };
    }
    name
}

/// The native capture format one endpoint offers.
fn endpoint_native_format(device: &Com) -> (u16, u32, crate::audio_input::SampleFormat) {
    let mut client = Com::default();
    // IMMDevice::Activate is vtable slot 3 and asks for an IAudioClient.
    if vcall!(
        device,
        3,
        *const G => &IID_IAUDIO_CLIENT,
        u32 => 23,
        P => nil(),
        *mut P => &mut client.0
    ) < 0
        || client.0.is_null()
    {
        return (2, 48_000, crate::audio_input::SampleFormat::S16Le);
    }
    let mut fmt_ptr: P = nil();
    // IAudioClient::GetMixFormat is vtable slot 8.
    if vcall!(client, 8, *mut P => &mut fmt_ptr) < 0 || fmt_ptr.is_null() {
        return (2, 48_000, crate::audio_input::SampleFormat::S16Le);
    }
    // SAFETY: fmt_ptr points to a CoTaskMemAlloc'd WAVEFORMATEX/WAVEFORMATEXTENSIBLE
    // that is read here and freed immediately after.
    let (channels, sample_rate, bits, valid_bits, is_float, _) =
        unsafe { parse_wasapi_mix_format_full(fmt_ptr) };
    // SAFETY: fmt_ptr was allocated by GetMixFormat through CoTaskMemAlloc.
    unsafe { CoTaskMemFree(fmt_ptr as *mut u16) };
    let fmt = crate::audio_input::SampleFormat::from_bits(bits, valid_bits, is_float);
    (channels, sample_rate, fmt)
}

/// The identifier of the system default capture endpoint.
fn default_capture_endpoint_id(enumerator: &Com) -> Option<String> {
    // IMMDeviceEnumerator::GetDefaultAudioEndpoint is vtable slot 4.
    // EDataFlow::eCapture = 1; try ERole::eConsole = 0, then ERole::eCommunications = 2.
    for role in [0u32, 2u32] {
        let mut device = Com::default();
        if vcall!(enumerator, 4, u32 => 1, u32 => role, *mut P => &mut device.0) >= 0
            && !device.0.is_null()
        {
            if let Some(id) = endpoint_id(&device) {
                return Some(id);
            }
        }
    }
    None
}

/// Enumerate every capture endpoint (microphone, line-in, USB interface) the host offers.
///
/// A host with no capture endpoint returns an empty list, so the caller can
/// report the absence in its own words.
pub fn open_capture_endpoints() -> Vec<WasapiInputEndpoint> {
    let Ok(enumerator) = audio_endpoints() else {
        return Vec::new();
    };
    let default_id = default_capture_endpoint_id(&enumerator);
    let mut collection = Com::default();
    // IMMDeviceEnumerator::EnumAudioEndpoints is vtable slot 3.
    // EDataFlow::eCapture = 1; DEVICE_STATE_ACTIVE = 1.
    if vcall!(enumerator, 3, u32 => 1, u32 => 1, *mut P => &mut collection.0) < 0
        || collection.0.is_null()
    {
        return Vec::new();
    }
    let mut count = 0u32;
    // IMMDeviceCollection::GetCount is vtable slot 3.
    if vcall!(collection, 3, *mut u32 => &mut count) < 0 {
        return Vec::new();
    }
    let mut endpoints = Vec::new();
    for index in 0..count {
        let mut device = Com::default();
        // IMMDeviceCollection::Item is vtable slot 4.
        if vcall!(collection, 4, u32 => index, *mut P => &mut device.0) < 0 || device.0.is_null() {
            continue;
        }
        let Some(id) = endpoint_id(&device) else {
            continue;
        };
        let name = endpoint_friendly_name(&device).unwrap_or_else(|| id.clone());
        let (channels, sample_rate, sample_format) = endpoint_native_format(&device);
        endpoints.push(WasapiInputEndpoint {
            is_default: default_id.as_deref() == Some(id.as_str()),
            id,
            name,
            channels,
            sample_rate,
            sample_format,
        });
    }
    endpoints
}

/// Visible desktop application candidate for per-application WASAPI Process Loopback capture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioProcessInfo {
    pub pid: u32,
    pub title: String,
    pub hwnd: H,
}

/// Enumerate visible desktop windows with their owning Win32 process IDs
/// (deduplicated by PID) for per-application audio capture selection.
pub fn enumerate_audio_processes() -> Vec<AudioProcessInfo> {
    unsafe extern "system" fn cb(w: H, p: isize) -> i32 {
        if IsWindowVisible(w) == 0 {
            return 1;
        }
        let mut buf = [0u16; 256];
        let n = GetWindowTextW(w, buf.as_mut_ptr(), 256);
        if n <= 0 {
            return 1;
        }
        let title = String::from_utf16_lossy(&buf[..n as usize]).trim().to_owned();
        if title.is_empty() {
            return 1;
        }
        let mut pid = 0u32;
        let _ = GetWindowThreadProcessId(w, &mut pid);
        if pid == 0 {
            return 1;
        }
        let out = &mut *(p as *mut Vec<AudioProcessInfo>);
        if !out.iter().any(|existing| existing.pid == pid) {
            out.push(AudioProcessInfo { pid, title, hwnd: w });
        }
        1
    }
    let mut out: Vec<AudioProcessInfo> = Vec::new();
    // SAFETY: `cb` is a valid EnumWindows callback and `&mut out` lives across the call.
    unsafe {
        EnumWindows(cb, &mut out as *mut _ as isize);
    }
    out
}

/// Resolve the Win32 process ID owning a window handle (`HWND`).
pub fn window_process_id(hwnd: H) -> Option<u32> {
    if hwnd <= 0 {
        return None;
    }
    let mut pid = 0u32;
    // SAFETY: `GetWindowThreadProcessId` validates `hwnd` and writes `pid` safely.
    unsafe {
        GetWindowThreadProcessId(hwnd, &mut pid);
    }
    (pid > 0).then_some(pid)
}

#[repr(C)]
struct AudioClientProcessLoopbackParams {
    target_process_id: u32,
    process_loopback_mode: u32,
}

#[repr(C)]
struct AudioClientActivationParams {
    activation_type: u32,
    process_loopback_params: AudioClientProcessLoopbackParams,
}

#[repr(C)]
struct PropVariantBlob {
    vt: u16,
    reserved1: u16,
    reserved2: u16,
    reserved3: u16,
    cb_size: u32,
    _pad: u32,
    p_blob_data: *mut u8,
}

#[repr(C)]
struct ActivateHandlerVtbl {
    query_interface: unsafe extern "system" fn(P, *const G, *mut P) -> i32,
    add_ref: unsafe extern "system" fn(P) -> u32,
    release: unsafe extern "system" fn(P) -> u32,
    activate_completed: unsafe extern "system" fn(P, P) -> i32,
}

#[repr(C)]
struct ActivateHandlerObj {
    vtbl: *const ActivateHandlerVtbl,
    refs: std::sync::atomic::AtomicU32,
    event: P,
    hr: std::sync::atomic::AtomicI32,
    client: std::sync::atomic::AtomicPtr<c_void>,
}

fn guid_eq(a: &G, b: &G) -> bool {
    a.0 == b.0 && a.1 == b.1 && a.2 == b.2 && a.3 == b.3
}

unsafe extern "system" fn ah_qi(this: P, riid: *const G, out: *mut P) -> i32 {
    if out.is_null() {
        return -2147467261; // E_POINTER
    }
    *out = nil();
    if riid.is_null() {
        return -2147467262; // E_NOINTERFACE
    }
    let id = &*riid;
    if guid_eq(id, &IID_IUNKNOWN)
        || guid_eq(id, &IID_IAGILE_OBJECT)
        || guid_eq(id, &IID_IACTIVATE_AUDIO_INTERFACE_COMPLETION_HANDLER)
    {
        ah_add_ref(this);
        *out = this;
        0
    } else {
        -2147467262 // E_NOINTERFACE
    }
}

unsafe extern "system" fn ah_add_ref(this: P) -> u32 {
    let obj = &*(this as *const ActivateHandlerObj);
    obj.refs.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

unsafe extern "system" fn ah_release(this: P) -> u32 {
    let obj = &*(this as *const ActivateHandlerObj);
    let prev = obj.refs.fetch_sub(1, std::sync::atomic::Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        drop(Box::from_raw(this as *mut ActivateHandlerObj));
    }
    prev.saturating_sub(1)
}

unsafe extern "system" fn ah_completed(this: P, op: P) -> i32 {
    let obj = &*(this as *const ActivateHandlerObj);
    if !op.is_null() {
        // IActivateAudioInterfaceAsyncOperation::GetActivateResult is vtable slot 3.
        let mut activate_hr: i32 = -1;
        let mut iface: P = nil();
        let vt = *(op as *const *const P);
        let get_result: unsafe extern "system" fn(P, *mut i32, *mut P) -> i32 =
            std::mem::transmute(*vt.add(3));
        let call_hr = get_result(op, &mut activate_hr, &mut iface);
        if call_hr >= 0 && activate_hr >= 0 && !iface.is_null() {
            let mut client_ptr: P = nil();
            let qi_vt = *(iface as *const *const P);
            let qi: unsafe extern "system" fn(P, *const G, *mut P) -> i32 =
                std::mem::transmute(*qi_vt);
            let rel: unsafe extern "system" fn(P) -> u32 = std::mem::transmute(*qi_vt.add(2));
            let qhr = qi(iface, &IID_IAUDIO_CLIENT, &mut client_ptr);
            rel(iface);
            if qhr >= 0 && !client_ptr.is_null() {
                obj.client
                    .store(client_ptr, std::sync::atomic::Ordering::Release);
                obj.hr.store(0, std::sync::atomic::Ordering::Release);
            } else {
                obj.hr.store(qhr, std::sync::atomic::Ordering::Release);
            }
        } else {
            let err_hr = if call_hr < 0 { call_hr } else { activate_hr };
            obj.hr.store(err_hr, std::sync::atomic::Ordering::Release);
        }
    }
    let _ = SetEvent(obj.event);
    0
}

static ACTIVATE_HANDLER_VTBL: ActivateHandlerVtbl = ActivateHandlerVtbl {
    query_interface: ah_qi,
    add_ref: ah_add_ref,
    release: ah_release,
    activate_completed: ah_completed,
};

/// Native Windows 10/11 WASAPI Process Loopback capture isolating audio from a
/// single target application PID (or excluding it), delivering 48 kHz stereo PCM16.
pub struct WasapiProcessLoopback {
    client: Com,
    capture: Com,
    target_pid: u32,
    include_tree: bool,
}

impl WasapiProcessLoopback {
    /// Open a WASAPI Process Loopback stream targeting `pid`.
    /// When `include_tree` is `true`, captures only `pid` and its child processes
    /// (`PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`); when `false`, captures
    /// all system audio EXCEPT `pid` and its child processes.
    pub fn open_for_pid(pid: u32, include_tree: bool) -> R<Self> {
        if pid == 0 {
            return Err("WASAPI process loopback requires a non-zero target process ID".into());
        }
        // Load `ActivateAudioInterfaceAsync` dynamically from system32\mmdevapi.dll.
        let dll_name: Vec<u16> = "mmdevapi.dll\0".encode_utf16().collect();
        // SAFETY: UTF-16 NUL-terminated system DLL name with LOAD_LIBRARY_SEARCH_SYSTEM32 (0x800).
        let module = unsafe { LoadLibraryExW(dll_name.as_ptr(), nil(), 0x800) };
        if module.is_null() {
            return Err("mmdevapi.dll is unavailable on this Windows host".into());
        }
        // SAFETY: `module` is live and symbol name is NUL-terminated.
        let sym = unsafe { GetProcAddress(module, b"ActivateAudioInterfaceAsync\0".as_ptr()) };
        if sym.is_null() {
            return Err("ActivateAudioInterfaceAsync is unavailable on this Windows build".into());
        }
        type ActivateFn = unsafe extern "system" fn(
            *const u16,
            *const G,
            *mut PropVariantBlob,
            P,
            *mut P,
        ) -> i32;
        // SAFETY: Matches the exact Windows `ActivateAudioInterfaceAsync` ABI.
        let activate_async: ActivateFn = unsafe { std::mem::transmute(sym) };

        // SAFETY: `CreateEventW` allocates an anonymous manual-reset Win32 event.
        let event = unsafe { CreateEventW(nil(), 1, 0, std::ptr::null()) };
        if event.is_null() {
            return Err("Failed creating WASAPI activation synchronization event".into());
        }

        let handler_raw = Box::into_raw(Box::new(ActivateHandlerObj {
            vtbl: &ACTIVATE_HANDLER_VTBL,
            refs: std::sync::atomic::AtomicU32::new(1),
            event,
            hr: std::sync::atomic::AtomicI32::new(-1),
            client: std::sync::atomic::AtomicPtr::new(nil()),
        })) as P;

        let mut params = AudioClientActivationParams {
            activation_type: 1, // AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK
            process_loopback_params: AudioClientProcessLoopbackParams {
                target_process_id: pid,
                process_loopback_mode: if include_tree { 0 } else { 1 },
            },
        };
        let mut prop = PropVariantBlob {
            vt: 65, // VT_BLOB
            reserved1: 0,
            reserved2: 0,
            reserved3: 0,
            cb_size: std::mem::size_of::<AudioClientActivationParams>() as u32,
            _pad: 0,
            p_blob_data: &mut params as *mut _ as *mut u8,
        };
        let device_id: Vec<u16> = "VAD\\Process_Loopback\0".encode_utf16().collect();
        let mut async_op = Com::default();
        // SAFETY: All pointers remain valid until `ActivateAudioInterfaceAsync` returns
        // and the completion event fires; COM AddRef/Release owns `handler_raw`.
        let hr = unsafe {
            activate_async(
                device_id.as_ptr(),
                &IID_IAUDIO_CLIENT,
                &mut prop,
                handler_raw,
                &mut async_op.0,
            )
        };
        if hr < 0 {
            unsafe {
                ah_release(handler_raw);
                let _ = CloseHandle(event);
            }
            return Err(format!(
                "WASAPI process loopback activation failed (HRESULT {hr:#010x})"
            ));
        }
        // SAFETY: Wait up to 3 seconds for COM activation callback.
        let wait_rc = unsafe { WaitForSingleObject(event, 3_000) };
        let (act_hr, raw_client) = unsafe {
            let obj = &*(handler_raw as *const ActivateHandlerObj);
            (
                obj.hr.load(std::sync::atomic::Ordering::Acquire),
                obj.client.swap(nil(), std::sync::atomic::Ordering::AcqRel),
            )
        };
        unsafe {
            ah_release(handler_raw);
            let _ = CloseHandle(event);
        }
        drop(async_op);
        if wait_rc != 0 {
            if !raw_client.is_null() {
                let _ = Com(raw_client);
            }
            return Err("WASAPI process loopback activation timed out".into());
        }
        if act_hr < 0 || raw_client.is_null() {
            return Err(format!(
                "WASAPI process loopback returned HRESULT {act_hr:#010x}"
            ));
        }

        let client = Com(raw_client);
        let wf = WaveFormatEx {
            format_tag: 1, // WAVE_FORMAT_PCM
            channels: 2,
            samples_per_sec: 48_000,
            avg_bytes_per_sec: 48_000 * 4,
            block_align: 4,
            bits_per_sample: 16,
            cb_size: 0,
        };
        let flags = AUDCLNT_STREAMFLAGS_LOOPBACK
            | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
            | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        let init_hr = vcall!(
            client,
            3,
            u32 => AUDCLNT_SHAREMODE_SHARED,
            u32 => flags,
            i64 => 10_000_000,
            i64 => 0,
            P => &wf as *const WaveFormatEx as P,
            P => nil()
        );
        if init_hr < 0 {
            return Err(format!(
                "WASAPI process loopback Initialize failed (HRESULT {init_hr:#010x})"
            ));
        }
        let mut capture = Com::default();
        let cap_hr = vcall!(
            client,
            14,
            *const G => &IID_IAUDIO_CAPTURE_CLIENT,
            *mut P => &mut capture.0
        );
        if cap_hr < 0 || capture.0.is_null() {
            return Err(format!(
                "WASAPI process loopback GetService(IAudioCaptureClient) failed (HRESULT {cap_hr:#010x})"
            ));
        }
        let start_hr = vcall!(client, 10);
        if start_hr < 0 {
            return Err(format!(
                "WASAPI process loopback Start failed (HRESULT {start_hr:#010x})"
            ));
        }
        Ok(Self {
            client,
            capture,
            target_pid: pid,
            include_tree,
        })
    }

    /// Open a WASAPI Process Loopback stream targeting the process owning `hwnd`.
    pub fn open_for_hwnd(hwnd: H, include_tree: bool) -> R<Self> {
        let pid = window_process_id(hwnd)
            .ok_or("Target capture window has no resolvable process ID for audio isolation")?;
        Self::open_for_pid(pid, include_tree)
    }

    pub fn target_pid(&self) -> u32 {
        self.target_pid
    }

    pub fn include_tree(&self) -> bool {
        self.include_tree
    }

    /// Drain available 48 kHz stereo 16-bit PCM bytes isolated to the target application.
    pub fn read_stereo_48k_pcm(&self) -> Vec<u8> {
        let mut out = Vec::new();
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
            let byte_len = num_frames as usize * 4;
            let silent = (flags & 2) != 0 || data_ptr.is_null();
            if silent {
                out.resize(out.len() + byte_len, 0u8);
            } else {
                // SAFETY: `data_ptr` holds `num_frames` stereo 16-bit PCM frames for this packet.
                let slice = unsafe { std::slice::from_raw_parts(data_ptr as *const u8, byte_len) };
                out.extend_from_slice(slice);
            }
            let _ = vcall!(self.capture, 4, u32 => num_frames);
        }
        out
    }
}

impl Drop for WasapiProcessLoopback {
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

/// Media Foundation MP4 sink writer: one video stream and any number of
/// audio tracks, every one of them configured from runtime settings rather
/// than from a constant baked into the writer.
pub struct Mp4SinkWriter {
    attr: Com,
    writer: Com,
    dxgi_manager: Com,
    v_stream: u32,
    a_streams: Vec<u32>,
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
        })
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
    /// Add the video output stream and set the picture type the encoder is
    /// fed, entirely from the runtime settings.
    ///
    /// Nothing here is a constant: the rate, the frame rate, the picture
    /// size, the keyframe interval, the rate control mode and the codec are
    /// all values the runtime settings carry, so a recording at any rate the
    /// machine and the encoder allow is a runtime choice, never a product
    /// ceiling. The picture is held progressive, which is what makes a
    /// constant frame rate recording an editor-safe one, and an H.264 stream
    /// is held at the High profile so an editor takes it without a transcode.
    pub fn configure_video(&mut self, settings: &VideoEncodeSettings) -> R<()> {
        if matches!(
            settings.codec,
            EncodeVideoCodec::ProResProxy
                | EncodeVideoCodec::ProResLt
                | EncodeVideoCodec::ProRes422
                | EncodeVideoCodec::ProRes422Hq
                | EncodeVideoCodec::ProRes4444
                | EncodeVideoCodec::ProRes4444Xq
        ) {
            return Err(format!(
                "{} must be encoded through the QuickTime ProRes container writer, not the Media Foundation MP4 sink",
                settings.codec.label()
            ));
        }
        let v_out = Self::media_type("MFCreateMediaType v_out")?;
        set_guid(&v_out, MAJOR, VID)?;
        set_guid(&v_out, SUB, kind(settings.codec.fourcc()))?;
        set_u32(&v_out, BPS, settings.bitrate_attr())?;
        set_u32(&v_out, INT, 2)?;
        set_pair(&v_out, SIZE, settings.width, settings.height)?;
        set_pair(&v_out, RATE, settings.fps, 1)?;
        set_pair(&v_out, PAR, 1, 1)?;
        // The rate control mode the runtime settings chose. The platform's
        // H.264 encoder carries a constant or a variable mode; CRF, 2-pass VBR,
        // quantizer, and lossless targets map to the variable rate envelope on MF.
        let modes = match settings.rate_control {
            EncodeRateControl::ConstantBitrate => RC_CONSTANT,
            EncodeRateControl::VariableBitrate
            | EncodeRateControl::VariableBitrate2Pass
            | EncodeRateControl::ConstantQuantizer
            | EncodeRateControl::ConstantRateFactor
            | EncodeRateControl::Lossless => RC_VARIABLE,
        };
        set_u32(&v_out, RC_MODES, modes)?;
        // The keyframe interval the runtime settings chose; all-intra forces 1.
        let kf = if settings.codec == EncodeVideoCodec::H264Intra {
            1
        } else {
            settings.keyframe_interval_frames
        };
        if kf > 0 {
            set_u32(&v_out, KEYFRAME, kf)?;
        }
        // An H.264 stream is held at the High profile, the profile an editor
        // takes without a transcode. The other codecs carry their own profile
        // signalling and are left to the encoder.
        if matches!(settings.codec, EncodeVideoCodec::H264 | EncodeVideoCodec::H264Intra) {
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
        ck(vcall!(self.writer, 4, u32 => v_stream, P => v_in.0, P => nil()), "SetInputMediaType v")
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
        ck(vcall!(self.writer, 5), "BeginWriting")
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
    /// Write one picture to the video stream.
    ///
    /// The bytes are the picture in the format the input type was set to, so
    /// a ten bit stream carries one sixteen bit word per sample.
    pub fn write_video(&self, picture: &[u8], ts: i64, dur: i64) -> R<()> {
        let sample = Self::sample_from_bytes(picture, ts, dur, "v")?;
        ck(vcall!(self.writer, 6, u32 => self.v_stream, P => sample.0), "WriteSample v")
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
        if self.writer.0.is_null() {
            return false;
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
        if hr < 0 || api.0.is_null() {
            return false;
        }
        #[repr(C)]
        struct Variant {
            vt: u16,
            w1: u16,
            w2: u16,
            w3: u16,
            val: u64,
            #[cfg(target_pointer_width = "64")]
            pad: u64,
        }
        let val = Variant {
            vt: 19, // VT_UI4
            w1: 0,
            w2: 0,
            w3: 0,
            val: 1,
            #[cfg(target_pointer_width = "64")]
            pad: 0,
        };
        // SAFETY: slot 9 on ICodecAPI is SetValue(const GUID*, VARIANT*).
        let set_hr = vcall!(
            api,
            9,
            *const G => &CODECAPI_AV_ENC_VIDEO_FORCE_KEY_FRAME,
            *const Variant => &val
        );
        set_hr >= 0
    }
    pub fn finalize(&self) -> R<()> {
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
    fn invalid_microphone_ids_are_never_reinterpreted_as_defaults() {
        for id in ["", "unused\0endpoint"] {
            assert!(WasapiMicCapture::open_endpoint(id).is_none());
        }
    }

    #[test]
    fn wasapi_wave_format_and_24bit_decoder_honor_channels_and_precision() {
        let wf = build_wasapi_wave_format(96_000, 12, crate::audio_input::SampleFormat::S24Le);
        let ch = wf.format.channels;
        let rate = wf.format.samples_per_sec;
        let bits = wf.format.bits_per_sample;
        let align = wf.format.block_align;
        assert_eq!(ch, 12);
        assert_eq!(rate, 96_000);
        assert_eq!(bits, 24);
        assert_eq!(align, 36);
        assert_eq!(wf.valid_bits_per_sample, 24);

        // 24-bit packed WASAPI packet preserves +1 / -1 LSBs across >8 channels.
        let mut raw = Vec::new();
        for ch_idx in 0..12 {
            let val: i32 = if ch_idx % 2 == 0 { ch_idx + 1 } else { -(ch_idx + 1) };
            let le = val.to_le_bytes();
            raw.extend_from_slice(&le[..3]);
        }
        let mut decoded = Vec::new();
        decode_wasapi_packet_f64(&raw, 12, 24, 24, false, 1, false, &mut decoded);
        assert_eq!(decoded.len(), 12);
        assert_eq!((decoded[0] * 8_388_608.0).round() as i32, 1);
        assert_eq!((decoded[1] * 8_388_608.0).round() as i32, -2);
        assert_eq!((decoded[11] * 8_388_608.0).round() as i32, -12);
    }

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
    fn wasapi_extensible_7_1_float_and_pcm24_preserve_all_eight_discrete_channels() {
        // Verify WaveFormatExtensible parsing for 7.1 (8-channel) 32-bit IEEE float.
        let ext = WaveFormatExtensible {
            format: WaveFormatEx {
                format_tag: 0xFFFE,
                channels: 8,
                samples_per_sec: 48_000,
                avg_bytes_per_sec: 48_000 * 8 * 4,
                block_align: 32,
                bits_per_sample: 32,
                cb_size: 22,
            },
            valid_bits_per_sample: 32,
            channel_mask: 0x063F, // 7.1 speaker mask
            sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
        };
        let (ch, rate, bits, is_float, mask) =
            unsafe { parse_wasapi_mix_format(&ext as *const WaveFormatExtensible as P) };
        assert_eq!((ch, rate, bits, is_float, mask), (8, 48_000, 32, true, 0x063F));

        // Decode 2 frames of 8-channel 32-bit float with distinct values per channel.
        let mut raw_f32 = Vec::new();
        for _ in 0..2 {
            for c in 0..8 {
                let sample = ((c as f32) + 1.0) * 0.1;
                raw_f32.extend_from_slice(&sample.to_le_bytes());
            }
        }
        let mut decoded = Vec::new();
        decode_wasapi_packet_multichannel(&raw_f32, 8, 32, true, 2, false, &mut decoded);
        assert_eq!(decoded.len(), 16);
        for c in 0..8 {
            let expected = (((c as f32) + 1.0) * 0.1 * 32767.0).round() as i16;
            assert!((decoded[c] - expected).abs() <= 1, "ch {c} mismatch");
            assert_eq!(decoded[c], decoded[8 + c]);
        }

        // Decode 1 frame of 8-channel 24-bit packed integer PCM.
        let mut raw_24 = Vec::new();
        for c in 0..8 {
            let hi = ((c as i16) + 1) * 1024;
            let bytes = hi.to_le_bytes();
            raw_24.extend_from_slice(&[0u8, bytes[0], bytes[1]]);
        }
        let mut decoded24 = Vec::new();
        decode_wasapi_packet_multichannel(&raw_24, 8, 24, false, 1, false, &mut decoded24);
        assert_eq!(decoded24.len(), 8);
        for c in 0..8 {
            assert_eq!(decoded24[c], ((c as i16) + 1) * 1024);
        }
    }
}
