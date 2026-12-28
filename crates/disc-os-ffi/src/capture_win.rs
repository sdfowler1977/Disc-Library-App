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
use crate::media_mf::{PropVariant, PropVariantClear};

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
const IID_IAUDIO_RENDER_CLIENT: G = g(0xf294acfc31464483a7bf_addca7c260e2);
const IID_IUNKNOWN: G = g(0x00000000_0000_0000_c000_000000000046);
const IID_IAGILE_OBJECT: G = g(0x94ea2b94_e9cc_49e0_c0ff_ee64ca8f5b90);
const IID_IACTIVATE_AUDIO_INTERFACE_COMPLETION_HANDLER: G =
    g(0x41d949ab_9862_444a_80f6_c261334da5eb);
const IID_IAUDIO_SESSION_MANAGER2: G = g(0x77aa99a0_1bd6_484f_8bc7_2c654c9a9b6f);
const IID_IAUDIO_SESSION_CONTROL2: G = g(0xbfb7ff88_7239_4fc9_8fa2_07c950be9c6d);
// EDataFlow / ERole / device-state values for endpoint enumeration.
const EDATAFLOW_RENDER: u32 = 0;
const EROLE_CONSOLE: u32 = 0;
const DEVICE_STATE_ACTIVE: u32 = 1;
const STGM_READ: u32 = 0;
const VT_BSTR: u16 = 8;
const VT_LPWSTR: u16 = 31;
const VT_BLOB: u16 = 65;
const AUDIO_SESSION_STATE_ACTIVE: u32 = 1;
const AUDIO_SESSION_STATE_EXPIRED: u32 = 2;
const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
const STILL_ACTIVE: u32 = 259;
const ERROR_ACCESS_DENIED: u32 = 5;
const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
const E_POINTER: i32 = 0x8000_4003u32 as i32;
const E_FAIL: i32 = 0x8000_4005u32 as i32;
const AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK: u32 = 1;
const PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE: u32 = 0;
const PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE: u32 = 1;
const VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK: &str = "VAD\\Process_Loopback";
// Windows Graphics Capture interfaces (WinRT C ABI). IGraphicsCaptureItemInterop and the
// *Statics interfaces are what RoGetActivationFactory hands back for their runtime classes.
const IID_IGRAPHICS_CAPTURE_ITEM_INTEROP: G = g(0x3628e81b3cac4c60b7f423ce0e0c3356);
const IID_IGRAPHICS_CAPTURE_ITEM: G = g(0x79c3f95b31f74ec2a464632ef5d30760);
const IID_ID3D11_CAPTURE_FRAME_POOL: G = g(0x24eb6d221975422e82e7780dbd8ddf24);
const IID_ID3D11_CAPTURE_FRAME_POOL_STATICS: G = g(0x7784056a67aa4d53ae541088d5a8ca21);
const IID_ID3D11_CAPTURE_FRAME_POOL_STATICS2: G = g(0x589b103f6bbc5df5a99102e28b3b66d5);
const IID_IDIRECT3D_DEVICE: G = g(0xa37624ab8d5f46509d3e9eae3d9bc670);
const IID_IDIRECT3D_DXGI_INTERFACE_ACCESS: G = g(0xa9b3d0123df24ee3b8d18695f457d3c1);
const IID_GRAPHICS_CAPTURE_SESSION2: G = g(0x2c39ae407d2e5044804e8b6799d4cf9e);
const IID_GRAPHICS_CAPTURE_SESSION_STATICS: G = g(0x2224a540597449aab2320882536f4cb5);
const IID_ICLOSABLE: G = g(0x30d5a8297fa4402683bbd75bae4ea99e);
const D3D11_CREATE_DEVICE_BGRA_SUPPORT: u32 = 0x20;
const SRCCOPY: u32 = 0x00CC_0020;
const CAPTUREBLT: u32 = 0x4000_0000;
const PW_RENDERFULLCONTENT: u32 = 0x0000_0002;
const DWMWA_EXTENDED_FRAME_BOUNDS: u32 = 9;
const CURSOR_SHOWING: u32 = 0x0000_0001;
const DI_NORMAL: u32 = 0x0003;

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
#[derive(Clone, Copy, Default)]
struct WinPoint {
    x: i32,
    y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CursorInfo {
    cb_size: u32,
    flags: u32,
    h_cursor: H,
    pt_screen_pos: WinPoint,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IconInfo {
    f_icon: i32,
    x_hotspot: u32,
    y_hotspot: u32,
    hbm_mask: H,
    hbm_color: H,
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
#[derive(Clone, Copy)]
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

/// A `PROPERTYKEY`: a format identifier plus a property identifier.
#[repr(C)]
struct PropertyKey {
    fmtid: G,
    pid: u32,
}

// PKEY_Device_FriendlyName: {a45c254e-df1c-4efd-8020-67d146a850e0}, pid 14
const PKEY_DEVICE_FRIENDLY_NAME: PropertyKey = PropertyKey {
    fmtid: g(0xa45c254edf1c4efd802067d146a850e0),
    pid: 14,
};

#[repr(C)]
#[derive(Clone, Copy)]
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
/// Preserves the actual native channel count reported by the OS without artificial clamping.
unsafe fn parse_wasapi_mix_format(fmt_ptr: P) -> (u16, u32, u16, bool, u32) {
    let (channels, sample_rate, bits, _valid_bits, is_float, channel_mask) =
        parse_wasapi_mix_format_full(fmt_ptr);
    (channels, sample_rate, bits, is_float, channel_mask)
}

/// Inspect a WASAPI `WAVEFORMATEX` / `WAVEFORMATEXTENSIBLE` buffer, also
/// returning `valid_bits_per_sample` so 24-bit-in-32-bit streams are detected.
unsafe fn parse_wasapi_mix_format_full(fmt_ptr: P) -> (u16, u32, u16, u16, bool, u32) {
    let w = std::ptr::read_unaligned(fmt_ptr as *const WaveFormatEx);
    let format_tag = w.format_tag;
    let cb_size = w.cb_size;
    let channels = w.channels;
    let samples_per_sec = w.samples_per_sec;
    let bits_per_sample = w.bits_per_sample;
    let (valid_bits, is_float, channel_mask) = if format_tag == 0xFFFE && cb_size >= 22 {
        let ext = std::ptr::read_unaligned(fmt_ptr as *const WaveFormatExtensible);
        let sub = ext.sub_format;
        let is_f = sub.0 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.0
            && sub.1 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.1
            && sub.2 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.2
            && sub.3 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.3;
        let ext_vb = ext.valid_bits_per_sample;
        let vb = if ext_vb > 0 { ext_vb } else { bits_per_sample };
        (vb, is_f, ext.channel_mask)
    } else {
        (bits_per_sample, format_tag == 3, 0u32)
    };
    (
        channels.max(1),
        samples_per_sec.max(1),
        bits_per_sample,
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
/// and 16-bit PCM without folding surround channels to stereo or clamping channels).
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

/// Decode one WASAPI capture packet of `frames` frames across ALL native
/// device channels into normalized `f32` samples in `[-1.0, 1.0]`, preserving
/// full 32-bit float / 32-bit PCM / 24-bit PCM / 16-bit PCM precision and
/// every native channel without folding surround channels to stereo.
pub fn decode_wasapi_packet_f32(
    raw: &[u8],
    channels: usize,
    bits: u16,
    is_float: bool,
    frames: usize,
    silent: bool,
    out: &mut Vec<f32>,
) {
    let ch = channels.max(1);
    let total_samples = frames.saturating_mul(ch);
    if total_samples == 0 {
        return;
    }
    if silent {
        out.resize(out.len() + total_samples, 0.0f32);
        return;
    }
    out.reserve(total_samples);
    if is_float && bits == 32 {
        for chunk in raw.chunks_exact(4).take(total_samples) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            out.push(if v.is_finite() { v } else { 0.0 });
        }
    } else if bits == 16 {
        for chunk in raw.chunks_exact(2).take(total_samples) {
            let s = i16::from_le_bytes([chunk[0], chunk[1]]);
            out.push(s as f32 / 32768.0);
        }
    } else if bits == 24 {
        for chunk in raw.chunks_exact(3).take(total_samples) {
            // Sign-extend signed 24-bit little-endian sample into i32.
            let raw24 = (chunk[0] as u32) | ((chunk[1] as u32) << 8) | ((chunk[2] as u32) << 16);
            let signed = ((raw24 << 8) as i32) >> 8;
            out.push((signed as f32 / 8_388_608.0).clamp(-1.0, 1.0));
        }
    } else if bits == 32 {
        for chunk in raw.chunks_exact(4).take(total_samples) {
            let s32 = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            out.push((s32 as f32 / 2_147_483_648.0).clamp(-1.0, 1.0));
        }
    } else {
        out.resize(out.len() + total_samples, 0.0f32);
    }
}

fn fold_multichannel_to_stereo_i16(samples: &[i16], ch: usize) -> Vec<i16> {
    let ch = ch.max(1);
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
    fn OpenProcess(desired_access: u32, inherit_handle: i32, process_id: u32) -> P;
    fn QueryFullProcessImageNameW(
        h_process: P,
        dw_flags: u32,
        lp_exe_name: *mut u16,
        lpdw_size: *mut u32,
    ) -> i32;
    fn GetExitCodeProcess(h_process: P, lp_exit_code: *mut u32) -> i32;
    fn GetLastError() -> u32;
    fn LoadLibraryExW(name: *const u16, file: P, flags: u32) -> P;
    fn GetProcAddress(module: P, name: *const u8) -> P;
}
use crate::win_kernel::CloseHandle;
#[link(name = "user32")]
extern "system" {
    fn GetSystemMetrics(i: i32) -> i32;
    fn GetDC(w: H) -> H;
    fn GetWindowDC(w: H) -> H;
    fn ReleaseDC(w: H, dc: H) -> i32;
    fn GetWindowRect(w: H, r: *mut Rect) -> i32;
    fn IsWindowVisible(w: H) -> i32;
    fn GetWindowTextW(w: H, buf: *mut u16, max: i32) -> i32;
    fn GetWindowThreadProcessId(w: H, pid: *mut u32) -> u32;
    fn EnumWindows(cb: unsafe extern "system" fn(H, isize) -> i32, lparam: isize) -> i32;
    fn PrintWindow(w: H, dc: H, flags: u32) -> i32;
    fn GetCursorInfo(pci: *mut CursorInfo) -> i32;
    fn GetIconInfo(hicon: H, piconinfo: *mut IconInfo) -> i32;
    fn CopyIcon(hicon: H) -> H;
    fn DestroyIcon(hicon: H) -> i32;
    fn DrawIconEx(
        hdc: H,
        x_left: i32,
        y_top: i32,
        h_icon: H,
        cx_width: i32,
        cy_width: i32,
        istep_if_ani_cur: u32,
        hbr_flicker_free_draw: H,
        di_flags: u32,
    ) -> i32;
}
use crate::win_dwm::DwmGetWindowAttribute;
#[link(name = "gdi32")]
extern "system" {
    fn CreateCompatibleDC(dc: H) -> H;
    fn DeleteDC(dc: H) -> i32;
    fn CreateCompatibleBitmap(dc: H, w: i32, h: i32) -> H;
    fn GdiFlush() -> i32;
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
    fn CreateDirect3D11DeviceFromDXGIDevice(dxgi_device: P, graphics_device: *mut P) -> i32;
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
pub fn display_index_for_hwnd(hwnd: isize) -> Option<usize> {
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
    // D3D11 requires D3D_DRIVER_TYPE_UNKNOWN (0) when an explicit IDXGIAdapter is provided,
    // and D3D_DRIVER_TYPE_HARDWARE (1) when adapter_ptr is null.
    let driver_type = if adapter_ptr.is_null() { 1 } else { 0 };
    // SAFETY: D3D11CreateDevice takes a nullable IDXGIAdapter pointer, scalar driver type
    // and flag arguments (D3D11_CREATE_DEVICE_BGRA_SUPPORT for WGC/Direct2D/MF interop),
    // a null feature-level array, and valid out pointers for the new device and context objects.
    ck(
        unsafe {
            D3D11CreateDevice(
                adapter_ptr,
                driver_type,
                0,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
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
        self.acquire_crop_bgra(timeout_ms, 0, 0, dst_w, dst_h, bgra_out)
    }

    /// Acquire the next desktop frame and copy the `(crop_x, crop_y, dst_w, dst_h)`
    /// sub-rectangle into `bgra_out`, forcing opaque alpha (`0xFF`).
    pub fn acquire_crop_bgra(
        &mut self,
        timeout_ms: u32,
        crop_x: usize,
        crop_y: usize,
        dst_w: usize,
        dst_h: usize,
        bgra_out: &mut [u8],
    ) -> R<bool> {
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

        let avail_w = tw.saturating_sub(crop_x);
        let avail_h = th.saturating_sub(crop_y);
        let copy_w = dst_w.min(avail_w);
        let copy_h = dst_h.min(avail_h);
        let pitch = mapped.row_pitch as usize;
        // SAFETY: Map returned a readable staging surface of at least crop_y + copy_h rows
        // with row_pitch bytes of stride, and bgra_out holds at least copy_h * dst_w * 4 bytes;
        // each row copies copy_w * 4 non-overlapping bytes.
        unsafe {
            for y in 0..copy_h {
                let src_row = mapped.p_data.add((crop_y + y) * pitch + crop_x * 4);
                let dst_row = bgra_out.as_mut_ptr().add(y * dst_w * 4);
                std::ptr::copy_nonoverlapping(src_row, dst_row, copy_w * 4);
            }
        }
        // ID3D11DeviceContext::Unmap (vtable 15)
        vcall_void!(self.ctx, 15, P => self.staging.0, u32 => 0);
        // IDXGIOutputDuplication::ReleaseFrame (vtable 14)
        let _ = vcall!(self.dup, 14);
        for px in bgra_out.chunks_exact_mut(4) {
            px[3] = 0xFF;
        }
        Ok(true)
    }
}

/// A leased WGC frame. The pool buffer stays alive — and GPU-resident — for as long as
/// this handle is held, so a hardware encoder can consume `texture_raw()` directly and
/// the GPU-to-CPU staging readback is bypassed entirely.
pub struct WgcFrameLease {
    /// Closed via `IClosable::Close` on drop so the frame pool recycles buffers immediately.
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

impl Drop for WgcFrameLease {
    fn drop(&mut self) {
        close_iclosable(&self.frame);
    }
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
    /// WinRT `IDirect3DDevice` wrapper kept alive for the lifetime of the frame pool.
    #[allow(dead_code)]
    winrt_dev: Com,
    pool: Com,
    session: Com,
    /// Held only for its lifetime: the capture item keeps the capture region pinned for
    /// the session; nothing reads it directly.
    #[allow(dead_code)]
    item: Com,
    staging: Com,
    width: usize,
    height: usize,
    cursor_capture_enabled: bool,
    cursor_control_supported: bool,
}

/// Wrap an `ID3D11Device` into a WinRT `Windows.Graphics.DirectX.Direct3D11.IDirect3DDevice`.
fn create_winrt_d3d_device(dev: &Com) -> R<Com> {
    let mut dxgi_dev = Com::default();
    ck(
        vcall!(dev, 0, *const G => &IID_IDXGIDEVICE, *mut P => &mut dxgi_dev.0),
        "QI IDXGIDevice(WGC)",
    )?;
    let mut inspectable = Com::default();
    // SAFETY: dxgi_dev.0 is a live IDXGIDevice; inspectable.0 receives an owned IInspectable*.
    ck(
        unsafe { CreateDirect3D11DeviceFromDXGIDevice(dxgi_dev.0, &mut inspectable.0) },
        "CreateDirect3D11DeviceFromDXGIDevice",
    )?;
    let mut winrt_dev = Com::default();
    ck(
        vcall!(inspectable, 0, *const G => &IID_IDIRECT3D_DEVICE, *mut P => &mut winrt_dev.0),
        "QI IDirect3DDevice",
    )?;
    Ok(winrt_dev)
}

/// Apply `IGraphicsCaptureSession2::put_IsCursorCaptureEnabled` and read back
/// `get_IsCursorCaptureEnabled` to confirm the OS honored the requested state.
fn try_apply_wgc_cursor_capture(session: &Com, capture_cursor: bool) -> bool {
    let mut session2 = Com::default();
    if vcall!(
        session,
        0,
        *const G => &IID_GRAPHICS_CAPTURE_SESSION2,
        *mut P => &mut session2.0
    ) < 0 || session2.0.is_null()
    {
        return false;
    }
    if vcall!(session2, 7, u8 => u8::from(capture_cursor)) < 0 {
        return false;
    }
    let mut actual = 0u8;
    if vcall!(session2, 6, *mut u8 => &mut actual) >= 0 {
        (actual != 0) == capture_cursor
    } else {
        true
    }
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
    /// Open a capture session with cursor capture enabled by default: a window when `hwnd > 0`,
    /// otherwise the display selected by the source encoding (0 = primary, negative `-i` = display index `i`).
    pub fn open(hwnd: H) -> R<Self> {
        Self::open_with_cursor(hwnd, true)
    }

    /// Open a capture session with explicit runtime cursor capture on/off.
    pub fn open_with_cursor(hwnd: H, capture_cursor: bool) -> R<Self> {
        let _ = crate::capture_devices::set_dpi_awareness();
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
        let winrt_dev = create_winrt_d3d_device(&dev)?;
        let pool_size = SizeI32 { width: pw as i32, height: ph as i32 };
        let mut pool = Com::default();
        // Prefer IDirect3D11CaptureFramePoolStatics2::CreateFreeThreaded (slot 6) so WGC works
        // on MTA worker threads, CLI, and headless tests without requiring a UI DispatcherQueue.
        let free_threaded_ok = match winrt_factory(WGC_POOL_CLASS, &IID_ID3D11_CAPTURE_FRAME_POOL_STATICS2) {
            Ok(statics2) => {
                vcall!(
                    statics2,
                    6,
                    P => winrt_dev.0,
                    i32 => WGC_PIXEL_FORMAT_BGRA,
                    i32 => WGC_POOL_BUFFERS,
                    SizeI32 => pool_size,
                    *mut P => &mut pool.0
                ) >= 0 && !pool.0.is_null()
            }
            Err(_) => false,
        };
        if !free_threaded_ok {
            let pool_statics = winrt_factory(WGC_POOL_CLASS, &IID_ID3D11_CAPTURE_FRAME_POOL_STATICS)?;
            ck(
                vcall!(
                    pool_statics,
                    6,
                    P => winrt_dev.0,
                    i32 => WGC_PIXEL_FORMAT_BGRA,
                    i32 => WGC_POOL_BUFFERS,
                    SizeI32 => pool_size,
                    *mut P => &mut pool.0
                ),
                "Direct3D11CaptureFramePoolStatics::Create",
            )?;
        }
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
        // Set cursor capture BEFORE StartCapture so frame 0 already honors the runtime option.
        // IGraphicsCaptureSession2 inherits IInspectable (6 slots): get_IsCursorCaptureEnabled=6,
        // put_IsCursorCaptureEnabled=7 on its own QI'd vtable.
        let cursor_control_supported = try_apply_wgc_cursor_capture(&session, capture_cursor);
        // Never start WGC when the caller asked for cursor-off and IGraphicsCaptureSession2
        // cursor control is unavailable: Windows 10 < 2004 WGC always bakes the cursor into
        // frames, so refusing here forces fallback to a cursor-excluding backend instead of
        // reporting cursor-off while capturing the pointer.
        if let Err(err) = crate::capture_devices::validate_wgc_cursor_capability(
            capture_cursor,
            cursor_control_supported,
        ) {
            close_iclosable(&session);
            close_iclosable(&pool);
            return Err(err);
        }
        // GraphicsCaptureSession inherits IInspectable (6 slots), so StartCapture is slot 6.
        ck(vcall!(session, 6), "GraphicsCaptureSession::StartCapture")?;
        Ok(Self {
            dev,
            ctx,
            winrt_dev,
            pool,
            session,
            item,
            staging: Com::default(),
            width: pw,
            height: ph,
            cursor_capture_enabled: capture_cursor,
            cursor_control_supported,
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
    /// Whether cursor capture was requested for this WGC session.
    pub fn capture_cursor(&self) -> bool {
        self.cursor_capture_enabled
    }
    /// Whether the OS accepted `IGraphicsCaptureSession2::put_IsCursorCaptureEnabled`.
    pub fn cursor_control_supported(&self) -> bool {
        self.cursor_control_supported
    }
    /// Dynamically toggle cursor capture on an active WGC session.
    /// Returns an error if `enabled == false` cannot be enforced by the OS so callers
    /// never leave the pointer visible while reporting cursor-off.
    pub fn set_cursor_capture(&mut self, enabled: bool) -> R<bool> {
        if !try_apply_wgc_cursor_capture(&self.session, enabled) {
            crate::capture_devices::validate_wgc_cursor_capability(enabled, false)?;
            return Ok(false);
        }
        self.cursor_capture_enabled = enabled;
        self.cursor_control_supported = true;
        Ok(true)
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
        // get_SystemRelativeTime=7, get_ContentSize=8.
        ck(vcall!(frame, 6, *mut P => &mut surface.0), "Direct3D11CaptureFrame::get_Surface")?;
        let mut access = Com::default();
        // IDirect3DSurface wraps a DXGI/D3D11 texture exposed through IDirect3DDxgiInterfaceAccess
        // (inherits IUnknown: 3 slots, GetInterface is slot 3).
        let mut texture = Com::default();
        let access_hr = vcall!(
            surface,
            0,
            *const G => &IID_IDIRECT3D_DXGI_INTERFACE_ACCESS,
            *mut P => &mut access.0
        );
        if access_hr >= 0 && !access.0.is_null() {
            ck(
                vcall!(access, 3, *const G => &IID_ID3D11_TEXTURE2D, *mut P => &mut texture.0),
                "IDirect3DDxgiInterfaceAccess::GetInterface(ID3D11Texture2D)",
            )?;
        } else {
            ck(
                vcall!(surface, 0, *const G => &IID_ID3D11_TEXTURE2D, *mut P => &mut texture.0),
                "QI ID3D11Texture2D",
            )?;
        }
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

    /// Poll `next_bgra` until a frame arrives or `timeout_ms` elapses.
    pub fn next_bgra_wait(
        &mut self,
        timeout_ms: u32,
        dst_w: usize,
        dst_h: usize,
        bgra_out: &mut [u8],
    ) -> R<bool> {
        self.next_crop_bgra_wait(timeout_ms, 0, 0, dst_w, dst_h, bgra_out)
    }

    /// Poll `next_crop_bgra` until a frame arrives or `timeout_ms` elapses.
    pub fn next_crop_bgra_wait(
        &mut self,
        timeout_ms: u32,
        crop_x: usize,
        crop_y: usize,
        dst_w: usize,
        dst_h: usize,
        bgra_out: &mut [u8],
    ) -> R<bool> {
        let deadline = Instant::now() + std::time::Duration::from_millis(u64::from(timeout_ms));
        loop {
            if self.next_crop_bgra(crop_x, crop_y, dst_w, dst_h, bgra_out)? {
                return Ok(true);
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// CPU-readback mirror of DxgiDuplicator::acquire_bgra: Ok(true) when a new frame was
    /// copied into bgra_out, Ok(false) when no new frame has arrived. Callers that only
    /// need GPU-side pixels should use try_next_frame and skip this readback entirely.
    pub fn next_bgra(&mut self, dst_w: usize, dst_h: usize, bgra_out: &mut [u8]) -> R<bool> {
        self.next_crop_bgra(0, 0, dst_w, dst_h, bgra_out)
    }

    /// CPU-readback of a `(crop_x, crop_y, dst_w, dst_h)` sub-rectangle of the next WGC frame.
    pub fn next_crop_bgra(
        &mut self,
        crop_x: usize,
        crop_y: usize,
        dst_w: usize,
        dst_h: usize,
        bgra_out: &mut [u8],
    ) -> R<bool> {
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

        let avail_w = tw.saturating_sub(crop_x);
        let avail_h = th.saturating_sub(crop_y);
        let copy_w = dst_w.min(avail_w);
        let copy_h = dst_h.min(avail_h);
        let pitch = mapped.row_pitch as usize;
        // SAFETY: Map returned a readable staging surface of at least crop_y + copy_h rows
        // with row_pitch bytes of stride, and bgra_out holds at least copy_h * dst_w * 4 bytes;
        // each row copies copy_w * 4 non-overlapping bytes.
        unsafe {
            for y in 0..copy_h {
                let src_row = mapped.p_data.add((crop_y + y) * pitch + crop_x * 4);
                let dst_row = bgra_out.as_mut_ptr().add(y * dst_w * 4);
                std::ptr::copy_nonoverlapping(src_row, dst_row, copy_w * 4);
            }
        }
        vcall_void!(self.ctx, 15, P => self.staging.0, u32 => 0);
        drop(lease);
        for px in bgra_out.chunks_exact_mut(4) {
            px[3] = 0xFF;
        }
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
    /// Optional best-effort silent render client keeping the shared-mode
    /// WASAPI endpoint mixer clocked when no other application is playing audio
    /// (standard Microsoft WASAPI loopback keepalive pattern).
    silent_render: Option<Com>,
    channels: u16,
    sample_rate: u32,
    bits: u16,
    is_float: bool,
    channel_mask: u32,
}

/// Create an `IMMDeviceEnumerator` COM instance, initializing the current
/// thread's COM apartment automatically if it has not been initialized yet.
fn co_create_mmdevice_enumerator() -> Result<Com, i32> {
    let mut enumerator = Com::default();
    // SAFETY: CoCreateInstance takes a class GUID, scalar aggregation/clsctx arguments,
    // an interface GUID and an out pointer for the new object.
    let mut hr = unsafe {
        CoCreateInstance(
            &CLSID_MMDEVICE_ENUMERATOR as *const G as *const u8,
            0,
            23,
            &IID_IMMDEVICE_ENUMERATOR as *const G as *const u8,
            &mut enumerator.0 as *mut P as *mut H,
        )
    };
    if hr == CO_E_NOTINITIALIZED {
        // SAFETY: null reserved pointer and COINIT_MULTITHREADED (0) initialize this thread's COM apartment.
        unsafe {
            let _ = CoInitializeEx(nil(), 0);
        }
        // SAFETY: retry CoCreateInstance with the same validated COM pointers.
        hr = unsafe {
            CoCreateInstance(
                &CLSID_MMDEVICE_ENUMERATOR as *const G as *const u8,
                0,
                23,
                &IID_IMMDEVICE_ENUMERATOR as *const G as *const u8,
                &mut enumerator.0 as *mut P as *mut H,
            )
        };
    }
    if hr < 0 || enumerator.0.is_null() {
        return Err(hr);
    }
    Ok(enumerator)
}

fn guid_eq(a: &G, b: &G) -> bool {
    a.0 == b.0 && a.1 == b.1 && a.2 == b.2 && a.3 == b.3
}

/// Ensure COM is initialized on the calling thread (`COINIT_MULTITHREADED` if
/// uninitialized; tolerates `S_FALSE` and `RPC_E_CHANGED_MODE`). Uses a
/// thread-local fast path so per-packet polling incurs no OS call overhead.
fn ensure_com_initialized() {
    thread_local! {
        static THREAD_COM_INITIALIZED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    THREAD_COM_INITIALIZED.with(|flag| {
        if !flag.get() {
            // SAFETY: null reserved pointer and COINIT_MULTITHREADED (0) initialize COM on this thread.
            unsafe {
                let _ = CoInitializeEx(nil(), 0);
            }
            flag.set(true);
        }
    });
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
    reserved: [u16; 3],
    cb_size: u32,
    p_blob_data: *mut u8,
}

type ActivateAudioInterfaceAsyncFn = unsafe extern "system" fn(
    *const u16,
    *const G,
    *mut PropVariantBlob,
    P,
    *mut P,
) -> i32;

fn load_activate_audio_interface_async() -> R<ActivateAudioInterfaceAsyncFn> {
    static FN: std::sync::OnceLock<Result<ActivateAudioInterfaceAsyncFn, String>> =
        std::sync::OnceLock::new();
    FN.get_or_init(|| {
        let dll: Vec<u16> = "mmdevapi.dll\0".encode_utf16().collect();
        // SAFETY: dll is a NUL-terminated UTF-16 system DLL name retained for process lifetime.
        let module = unsafe { LoadLibraryExW(dll.as_ptr(), nil(), 0x800) };
        if module.is_null() {
            return Err("cannot load mmdevapi.dll for Windows per-process audio loopback".into());
        }
        // SAFETY: module is a live HMODULE and proc name is NUL-terminated ASCII.
        let sym = unsafe { GetProcAddress(module, b"ActivateAudioInterfaceAsync\0".as_ptr()) };
        if sym.is_null() {
            return Err(
                "ActivateAudioInterfaceAsync is unavailable in mmdevapi.dll (requires Windows 10 20348+ / Windows 11)"
                    .into(),
            );
        }
        // SAFETY: symbol matches the documented Win32 ActivateAudioInterfaceAsync signature.
        Ok(unsafe { std::mem::transmute::<P, ActivateAudioInterfaceAsyncFn>(sym) })
    })
    .clone()
}

struct SendCom(P);

// SAFETY: the contained COM interface pointer is moved across the completion
// callback boundary under a mutex and released exactly once via Com::drop.
unsafe impl Send for SendCom {}

impl Drop for SendCom {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let ptr = std::mem::replace(&mut self.0, nil());
            drop(Com(ptr));
        }
    }
}

#[repr(C)]
struct CompletionHandlerVtbl {
    query_interface: unsafe extern "system" fn(P, *const G, *mut P) -> i32,
    add_ref: unsafe extern "system" fn(P) -> u32,
    release: unsafe extern "system" fn(P) -> u32,
    activate_completed: unsafe extern "system" fn(P, P) -> i32,
}

#[repr(C)]
struct ProcessLoopbackHandler {
    vtbl: *const CompletionHandlerVtbl,
    refs: std::sync::atomic::AtomicU32,
    state: Arc<(std::sync::Mutex<Option<(i32, SendCom)>>, std::sync::Condvar)>,
}

unsafe extern "system" fn handler_query_interface(this: P, riid: *const G, ppv: *mut P) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if riid.is_null() {
        *ppv = nil();
        return E_NOINTERFACE;
    }
    let iid = &*riid;
    if guid_eq(iid, &IID_IUNKNOWN)
        || guid_eq(iid, &IID_IACTIVATE_AUDIO_INTERFACE_COMPLETION_HANDLER)
        || guid_eq(iid, &IID_IAGILE_OBJECT)
    {
        let obj = &*(this as *const ProcessLoopbackHandler);
        obj.refs
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        *ppv = this;
        0
    } else {
        *ppv = nil();
        E_NOINTERFACE
    }
}

unsafe extern "system" fn handler_add_ref(this: P) -> u32 {
    let obj = &*(this as *const ProcessLoopbackHandler);
    obj.refs
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        + 1
}

unsafe extern "system" fn handler_release(this: P) -> u32 {
    let obj = &*(this as *const ProcessLoopbackHandler);
    let prev = obj
        .refs
        .fetch_sub(1, std::sync::atomic::Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        drop(Box::from_raw(this as *mut ProcessLoopbackHandler));
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn handler_activate_completed(this: P, operation: P) -> i32 {
    let obj = &*(this as *const ProcessLoopbackHandler);
    let mut activate_hr: i32 = E_FAIL;
    let mut activated: P = nil();
    if !operation.is_null() {
        // IActivateAudioInterfaceAsyncOperation::GetActivateResult is vtable slot 3.
        let vtbl = *(operation as *const *const P);
        let get_result: unsafe extern "system" fn(P, *mut i32, *mut P) -> i32 =
            std::mem::transmute(*vtbl.add(3));
        let hr = get_result(operation, &mut activate_hr, &mut activated);
        if hr < 0 {
            activate_hr = hr;
            activated = nil();
        } else if activate_hr >= 0 && !activated.is_null() {
            let punk_vtbl = *(activated as *const *const P);
            let qi: unsafe extern "system" fn(P, *const G, *mut P) -> i32 =
                std::mem::transmute(*punk_vtbl.add(0));
            let rel: unsafe extern "system" fn(P) -> u32 =
                std::mem::transmute(*punk_vtbl.add(2));
            let mut client: P = nil();
            let qi_hr = qi(activated, &IID_IAUDIO_CLIENT, &mut client);
            rel(activated);
            if qi_hr >= 0 && !client.is_null() {
                activated = client;
            } else {
                activate_hr = qi_hr;
                activated = nil();
            }
        }
    }
    let (lock, cvar) = &*obj.state;
    if let Ok(mut guard) = lock.lock() {
        *guard = Some((activate_hr, SendCom(activated)));
        cvar.notify_all();
    } else if !activated.is_null() {
        drop(Com(activated));
    }
    0
}

static COMPLETION_HANDLER_VTBL: CompletionHandlerVtbl = CompletionHandlerVtbl {
    query_interface: handler_query_interface,
    add_ref: handler_add_ref,
    release: handler_release,
    activate_completed: handler_activate_completed,
};

/// Check whether `pid` refers to a currently running Windows process.
/// Returns `true` when running or protected (`ERROR_ACCESS_DENIED`),
/// `false` when not running or already exited.
fn windows_process_is_running(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    // SAFETY: OpenProcess/GetExitCodeProcess/CloseHandle take scalar process IDs and valid pointers.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return GetLastError() == ERROR_ACCESS_DENIED;
        }
        let mut exit_code: u32 = 0;
        let ok = GetExitCodeProcess(handle, &mut exit_code) != 0;
        let _ = CloseHandle(handle);
        ok && exit_code == STILL_ACTIVE
    }
}

/// Resolve the executable stem (e.g. `"firefox"`) for a running Windows PID.
fn windows_process_exe_name(pid: u32) -> Option<String> {
    if pid == 0 {
        return None;
    }
    // SAFETY: valid writable UTF-16 buffer and handle closed before returning.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return None;
        }
        let mut buf = vec![0u16; 1024];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len) != 0;
        let _ = CloseHandle(handle);
        if !ok || len == 0 {
            return None;
        }
        let full = String::from_utf16_lossy(&buf[..len as usize]);
        let file_name = std::path::Path::new(&full)
            .file_stem()
            .or_else(|| std::path::Path::new(&full).file_name())?
            .to_string_lossy()
            .into_owned();
        (!file_name.is_empty()).then_some(file_name)
    }
}

/// Standard Windows `dwChannelMask` for common channel counts (`0` when unspecified).
fn default_channel_mask(channels: u16) -> u32 {
    match channels {
        1 => 0x0000_0004, // FC
        2 => 0x0000_0003, // FL | FR
        4 => 0x0000_0033, // FL | FR | BL | BR
        6 => 0x0000_003F, // 5.1: FL | FR | FC | LFE | BL | BR
        8 => 0x0000_063F, // 7.1: FL | FR | FC | LFE | BL | BR | SL | SR
        _ => 0,
    }
}

fn default_render_mix_format() -> Option<(u16, u32, u16, bool, u32)> {
    let enumerator = co_create_mmdevice_enumerator().ok()?;
    let mut device = Com::default();
    if vcall!(enumerator, 4, u32 => EDATAFLOW_RENDER, u32 => EROLE_CONSOLE, *mut P => &mut device.0) < 0
        || device.0.is_null()
    {
        return None;
    }
    let mut client = Com::default();
    if vcall!(device, 3, *const G => &IID_IAUDIO_CLIENT, u32 => 23, P => nil(), *mut P => &mut client.0) < 0
        || client.0.is_null()
    {
        return None;
    }
    let mut fmt_ptr: P = nil();
    if vcall!(client, 8, *mut P => &mut fmt_ptr) < 0 || fmt_ptr.is_null() {
        return None;
    }
    // SAFETY: fmt_ptr points at a CoTaskMemAlloc'd WAVEFORMATEX/WAVEFORMATEXTENSIBLE freed below.
    let parsed = unsafe { parse_wasapi_mix_format(fmt_ptr) };
    // SAFETY: fmt_ptr was allocated by GetMixFormat via CoTaskMemAlloc.
    unsafe { CoTaskMemFree(fmt_ptr as *mut u16) };
    Some(parsed)
}

impl WasapiLoopback {
    pub fn open() -> Option<Self> {
        Self::open_result().ok()
    }

    /// Open a loopback capture on the system default WASAPI render endpoint,
    /// returning a detailed OS error message on failure.
    pub fn open_result() -> R<Self> {
        let enumerator = co_create_mmdevice_enumerator()
            .map_err(|hr| format!("CoCreateInstance(MMDeviceEnumerator): 0x{:08x}", hr as u32))?;
        let mut device = Com::default();
        let hr = vcall!(
            enumerator,
            4,
            u32 => EDATAFLOW_RENDER,
            u32 => EROLE_CONSOLE,
            *mut P => &mut device.0
        );
        if hr < 0 || device.0.is_null() {
            return Err(format!(
                "no default WASAPI render endpoint (0x{:08x})",
                hr as u32
            ));
        }
        Self::from_device_result(&device, "default render endpoint")
    }

    /// Open a loopback capture on the render endpoint with this device id.
    pub fn open_device(id: &str) -> Option<Self> {
        Self::open_device_result(id).ok()
    }

    /// Open a loopback capture on the render endpoint with this device id,
    /// returning a detailed OS error message on failure.
    pub fn open_device_result(id: &str) -> R<Self> {
        let enumerator = co_create_mmdevice_enumerator()
            .map_err(|hr| format!("CoCreateInstance(MMDeviceEnumerator): 0x{:08x}", hr as u32))?;
        // IMMDeviceEnumerator::GetDevice is vtable slot 5 (slot 4 is GetDefaultAudioEndpoint).
        let wide: Vec<u16> = id.encode_utf16().chain(std::iter::once(0)).collect();
        let mut device = Com::default();
        let hr = vcall!(
            enumerator,
            5,
            *const u16 => wide.as_ptr(),
            *mut P => &mut device.0
        );
        if hr < 0 || device.0.is_null() {
            return Err(format!(
                "no WASAPI render endpoint {id} (0x{:08x})",
                hr as u32
            ));
        }
        Self::from_device_result(&device, id)
    }

    /// Open a Windows per-process WASAPI loopback capture for `process_id`
    /// through `ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK)`.
    ///
    /// When `include_tree` is `true`, audio rendered by `process_id` and its
    /// child processes is captured (`PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`).
    /// When `false`, audio from every process EXCEPT `process_id`'s tree is captured.
    pub fn open_process(process_id: u32, include_tree: bool) -> R<Self> {
        Self::open_process_with_format(process_id, include_tree, 0, 0)
    }

    /// Open a Windows per-process WASAPI loopback capture for `process_id`,
    /// preferring `requested_channels` / `requested_sample_rate` when non-zero
    /// (falling back to the default render endpoint's native mix format and
    /// 48 kHz stereo float if the OS rejects the requested layout).
    pub fn open_process_with_format(
        process_id: u32,
        include_tree: bool,
        requested_channels: u16,
        requested_sample_rate: u32,
    ) -> R<Self> {
        let client = activate_process_loopback(process_id, include_tree)?;

        // Process-loopback IAudioClient does not implement GetMixFormat (E_NOTIMPL);
        // initialize with the requested multichannel/rate layout (when specified),
        // then the active render endpoint's native sample rate and channel count as
        // 32-bit IEEE float, falling back to 48 kHz stereo float if needed.
        let (pref_channels, pref_rate, _pref_bits, _pref_float, pref_mask) =
            default_render_mix_format().unwrap_or((2, 48_000, 32, true, 0x3));
        let mut candidates: Vec<(u16, u32, u32)> = Vec::new();
        if requested_channels > 0 || requested_sample_rate > 0 {
            let req_ch = if requested_channels > 0 {
                requested_channels
            } else {
                pref_channels.max(1)
            };
            let req_rate = if requested_sample_rate > 0 {
                requested_sample_rate
            } else {
                pref_rate
            };
            let req_mask = if req_ch == pref_channels && pref_mask != 0 {
                pref_mask
            } else {
                default_channel_mask(req_ch)
            };
            candidates.push((req_ch, req_rate, req_mask));
        }
        let pref_candidate = (pref_channels.max(1), pref_rate, pref_mask);
        if !candidates.contains(&pref_candidate) {
            candidates.push(pref_candidate);
        }
        let stereo_fallback = (2u16, 48_000u32, 0x3u32);
        if !candidates.contains(&stereo_fallback) {
            candidates.push(stereo_fallback);
        }

        let mut initialized = None;
        let mut last_hr = E_FAIL;
        'outer: for (ch, rate, mask) in candidates {
            let Some(block_align) = ch.checked_mul(4) else { continue };
            let Some(avg_bytes) = rate.checked_mul(u32::from(block_align)) else { continue };
            let ext = WaveFormatExtensible {
                format: WaveFormatEx {
                    format_tag: 0xFFFE,
                    channels: ch,
                    samples_per_sec: rate,
                    avg_bytes_per_sec: avg_bytes,
                    block_align,
                    bits_per_sample: 32,
                    cb_size: 22,
                },
                valid_bits_per_sample: 32,
                channel_mask: mask,
                sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
            };
            let plain = WaveFormatEx {
                format_tag: 3,
                channels: ch,
                samples_per_sec: rate,
                avg_bytes_per_sec: avg_bytes,
                block_align,
                bits_per_sample: 32,
                cb_size: 0,
            };
            let format_ptrs: Vec<P> = if ch > 2 {
                vec![&ext as *const WaveFormatExtensible as P]
            } else if mask != 0 {
                vec![
                    &ext as *const WaveFormatExtensible as P,
                    &plain as *const WaveFormatEx as P,
                ]
            } else {
                vec![&plain as *const WaveFormatEx as P]
            };
            for fmt_ptr in format_ptrs {
                for flags in [
                    AUDCLNT_STREAMFLAGS_LOOPBACK,
                    AUDCLNT_STREAMFLAGS_LOOPBACK
                        | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                        | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                ] {
                    let hr = vcall!(
                        client,
                        3,
                        u32 => AUDCLNT_SHAREMODE_SHARED,
                        u32 => flags,
                        i64 => 10_000_000,
                        i64 => 0,
                        P => fmt_ptr,
                        P => nil()
                    );
                    if hr >= 0 {
                        initialized = Some((ch, rate, mask));
                        break 'outer;
                    }
                    last_hr = hr;
                }
            }
        }
        let Some((channels, sample_rate, channel_mask)) = initialized else {
            return Err(format!(
                "WASAPI process loopback Initialize(PID {process_id}) failed: 0x{:08x}",
                last_hr as u32
            ));
        };
        let mut capture = Com::default();
        let cap_hr = vcall!(
            client,
            14,
            *const G => &IID_IAUDIO_CAPTURE_CLIENT,
            *mut P => &mut capture.0
        );
        if cap_hr < 0 || capture.0.is_null() {
            return Err(format!(
                "WASAPI process loopback GetService(IAudioCaptureClient, PID {process_id}) failed: 0x{:08x}",
                cap_hr as u32
            ));
        }
        let start_hr = vcall!(client, 10);
        if start_hr < 0 {
            return Err(format!(
                "WASAPI process loopback Start(PID {process_id}) failed: 0x{:08x}",
                start_hr as u32
            ));
        }
        Ok(Self {
            client,
            capture,
            silent_render: None,
            channels,
            sample_rate,
            bits: 32,
            is_float: true,
            channel_mask,
        })
    }

    /// Build a loopback capture client on an already-resolved render endpoint.
    fn from_device_result(device: &Com, label: &str) -> R<Self> {
        let mut client = Com::default();
        let act_hr = vcall!(
            device,
            3,
            *const G => &IID_IAUDIO_CLIENT,
            u32 => 23,
            P => nil(),
            *mut P => &mut client.0
        );
        if act_hr < 0 || client.0.is_null() {
            return Err(format!(
                "IMMDevice::Activate(IAudioClient) for {label} failed: 0x{:08x}",
                act_hr as u32
            ));
        }
        let mut fmt_ptr: P = nil();
        let fmt_hr = vcall!(client, 8, *mut P => &mut fmt_ptr);
        if fmt_hr < 0 || fmt_ptr.is_null() {
            return Err(format!(
                "IAudioClient::GetMixFormat for {label} failed: 0x{:08x}",
                fmt_hr as u32
            ));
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
            return Err(format!(
                "IAudioClient::Initialize(LOOPBACK) for {label} failed: 0x{:08x}",
                init_hr as u32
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
                "IAudioClient::GetService(IAudioCaptureClient) for {label} failed: 0x{:08x}",
                cap_hr as u32
            ));
        }
        let start_hr = vcall!(client, 10);
        if start_hr < 0 {
            return Err(format!(
                "IAudioClient::Start for {label} failed: 0x{:08x}",
                start_hr as u32
            ));
        }
        // Best-effort silent render keepalive on the same render endpoint so
        // WASAPI's audio engine continues clocking real loopback packets even
        // while the desktop is silent (zero-level digital silence when idle,
        // bit-exact mixed audio whenever any application plays sound).
        let silent_render = Self::start_silent_render_keepalive(device);
        Ok(Self {
            client,
            capture,
            silent_render,
            channels,
            sample_rate,
            bits,
            is_float,
            channel_mask,
        })
    }

    fn start_silent_render_keepalive(device: &Com) -> Option<Com> {
        let mut render_client = Com::default();
        if vcall!(
            device,
            3,
            *const G => &IID_IAUDIO_CLIENT,
            u32 => 23,
            P => nil(),
            *mut P => &mut render_client.0
        ) < 0
            || render_client.0.is_null()
        {
            return None;
        }
        let mut fmt_ptr: P = nil();
        if vcall!(render_client, 8, *mut P => &mut fmt_ptr) < 0 || fmt_ptr.is_null() {
            return None;
        }
        let init_hr = vcall!(
            render_client,
            3,
            u32 => AUDCLNT_SHAREMODE_SHARED,
            u32 => 0,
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
        let mut buffer_frames = 0u32;
        if vcall!(render_client, 4, *mut u32 => &mut buffer_frames) < 0 || buffer_frames == 0 {
            return None;
        }
        let mut render = Com::default();
        if vcall!(
            render_client,
            14,
            *const G => &IID_IAUDIO_RENDER_CLIENT,
            *mut P => &mut render.0
        ) < 0
            || render.0.is_null()
        {
            return None;
        }
        let mut data_ptr: P = nil();
        if vcall!(render, 3, u32 => buffer_frames, *mut P => &mut data_ptr) < 0 {
            return None;
        }
        // AUDCLNT_BUFFERFLAGS_SILENT = 2
        if vcall!(render, 4, u32 => buffer_frames, u32 => 2) < 0 {
            return None;
        }
        if vcall!(render_client, 10) < 0 {
            return None;
        }
        Some(render_client)
    }

    /// Native captured channel count reported by the WASAPI device mix format.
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

    /// Native device bits per sample.
    pub fn bits_per_sample(&self) -> u16 {
        self.bits
    }

    /// Drain available WASAPI loopback audio preserving ALL native device channels,
    /// native sample rate, and full 32-bit float dynamic range without folding to
    /// stereo or resampling to 48 kHz.
    pub fn read_native_f32(&self) -> Vec<f32> {
        self.try_read_native_f32().unwrap_or_default()
    }

    /// Unlike a polling read with no pending packet, a device failure ends capture.
    pub fn try_read_native_f32(&self) -> R<Vec<f32>> {
        ensure_com_initialized();
        if !matches!((self.is_float, self.bits), (true, 32) | (false, 16 | 24 | 32)) {
            return Err(format!("Unsupported loopback sample format ({} bits)", self.bits));
        }
        let mut native_src: Vec<f32> = Vec::new();
        let ch = usize::from(self.channels.max(1));
        let bytes_per_sample = usize::from((self.bits / 8).max(1));
        loop {
            let mut pkt_len = 0u32;
            ck(vcall!(self.capture, 5, *mut u32 => &mut pkt_len), "Loopback packet query")?;
            if pkt_len == 0 {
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
            ck(hr, "Loopback buffer read")?;
            if num_frames == 0 {
                break;
            }
            let silent = flags & 2 != 0;
            if !silent && data_ptr.is_null() {
                let _ = vcall!(self.capture, 4, u32 => num_frames);
                return Err("Missing loopback packet data".into());
            }
            let raw_len = (num_frames as usize)
                .saturating_mul(ch)
                .saturating_mul(bytes_per_sample);
            if silent || raw_len == 0 {
                decode_wasapi_packet_f32(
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
                decode_wasapi_packet_f32(
                    raw,
                    ch,
                    self.bits,
                    self.is_float,
                    num_frames as usize,
                    false,
                    &mut native_src,
                );
            }
            ck(vcall!(self.capture, 4, u32 => num_frames), "Loopback buffer release")?;
        }
        Ok(native_src)
    }

    fn drain_native_i16(&self) -> Vec<i16> {
        ensure_com_initialized();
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

    /// Drain available WASAPI loopback audio preserving ALL native device channels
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
        if let Some(ref render) = self.silent_render {
            let _ = vcall!(render, 11);
        }
    }
}

/// One active WASAPI render (output) endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasapiRenderDevice {
    /// The device id string usable with [`WasapiLoopback::open_device`].
    pub id: String,
    /// A display name for the endpoint.
    pub name: String,
    /// Whether this is the system default render endpoint.
    pub is_default: bool,
    /// Native endpoint mix sample rate in Hz.
    pub sample_rate: u32,
    /// Native endpoint mix channel count.
    pub channels: u16,
    /// Native endpoint mix bit depth per sample.
    pub bits_per_sample: u16,
    /// Windows `WAVEFORMATEXTENSIBLE::dwChannelMask` speaker bitmask (0 when unspecified).
    pub channel_mask: u32,
}

/// Read a null-terminated UTF-16 string without taking ownership of the buffer.
fn wide_view(ptr: *mut u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: ptr points at a null-terminated UTF-16 string.
    unsafe {
        let mut len = 0usize;
        while *ptr.add(len) != 0 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len))
    }
}

/// Read the device id of a resolved endpoint.
fn com_device_id(device: &Com) -> String {
    let mut ptr: P = nil();
    // IMMDevice::GetId is vtable slot 5.
    if vcall!(device, 5, *mut P => &mut ptr) < 0 || ptr.is_null() {
        return String::new();
    }
    let id = wide_view(ptr as *mut u16);
    // SAFETY: GetId allocated the buffer with CoTaskMemAlloc; free it exactly once.
    unsafe { CoTaskMemFree(ptr as *mut u16) };
    id
}

/// Read the friendly name of a resolved endpoint. The returned string borrows the
/// variant payload, which the caller clears.
fn com_device_name(device: &Com, variant: &mut PropVariant) -> String {
    let mut store = Com::default();
    // IMMDevice::OpenPropertyStore is vtable slot 4; STGM_READ = 0.
    if vcall!(device, 4, u32 => STGM_READ, *mut P => &mut store.0) < 0 || store.0.is_null() {
        return String::new();
    }
    // IPropertyStore::GetValue is vtable slot 5 (GetCount is 3, GetAt is 4).
    if vcall!(store, 5, *const PropertyKey => &PKEY_DEVICE_FRIENDLY_NAME, *mut PropVariant => variant) < 0 {
        return String::new();
    }
    if variant.vt == VT_LPWSTR || variant.vt == VT_BSTR {
        wide_view(variant.value as *mut u16)
    } else {
        String::new()
    }
}

/// Read the active mix format `(channels, sample_rate, bits_per_sample, channel_mask)`
/// from a resolved WASAPI endpoint via `IAudioClient::GetMixFormat`.
fn com_device_mix_format(device: &Com) -> Option<(u16, u32, u16, u32)> {
    let mut client = Com::default();
    if vcall!(device, 3, *const G => &IID_IAUDIO_CLIENT, u32 => 23, P => nil(), *mut P => &mut client.0) < 0
        || client.0.is_null()
    {
        return None;
    }
    let mut fmt_ptr: P = nil();
    if vcall!(client, 8, *mut P => &mut fmt_ptr) < 0 || fmt_ptr.is_null() {
        return None;
    }
    // SAFETY: fmt_ptr points at a CoTaskMemAlloc'd WAVEFORMATEX/WAVEFORMATEXTENSIBLE
    // valid until CoTaskMemFree immediately below.
    let (channels, sample_rate, bits, _is_float, channel_mask) =
        unsafe { parse_wasapi_mix_format(fmt_ptr) };
    // SAFETY: fmt_ptr was allocated by GetMixFormat via CoTaskMemAlloc.
    unsafe { CoTaskMemFree(fmt_ptr as *mut u16) };
    Some((channels, sample_rate, bits, channel_mask))
}

/// List the active WASAPI render endpoints, flagging the system default and
/// reporting each endpoint's native mix format metadata.
pub fn wasapi_render_devices() -> R<Vec<WasapiRenderDevice>> {
    let enumerator = co_create_mmdevice_enumerator()
        .map_err(|hr| format!("CoCreateInstance(MMDeviceEnumerator): 0x{:08x}", hr as u32))?;
    let default_id = {
        let mut device = Com::default();
        if vcall!(enumerator, 4, u32 => EDATAFLOW_RENDER, u32 => EROLE_CONSOLE, *mut P => &mut device.0) < 0
            || device.0.is_null()
        {
            String::new()
        } else {
            com_device_id(&device)
        }
    };
    // IMMDeviceEnumerator::EnumAudioEndpoints is vtable slot 3.
    let mut collection = Com::default();
    ck(
        vcall!(enumerator, 3, u32 => EDATAFLOW_RENDER, u32 => DEVICE_STATE_ACTIVE, *mut P => &mut collection.0),
        "EnumAudioEndpoints",
    )?;
    if collection.0.is_null() {
        return Ok(Vec::new());
    }
    // IMMDeviceCollection::GetCount is vtable slot 3.
    let mut count: u32 = 0;
    ck(vcall!(collection, 3, *mut u32 => &mut count), "GetCount")?;
    let mut devices = Vec::with_capacity(count as usize);
    for index in 0..count {
        // IMMDeviceCollection::Item is vtable slot 4.
        let mut device = Com::default();
        if vcall!(collection, 4, u32 => index, *mut P => &mut device.0) < 0 || device.0.is_null() {
            continue;
        }
        let id = com_device_id(&device);
        if id.is_empty() {
            continue;
        }
        let mut variant = PropVariant::default();
        let friendly = com_device_name(&device, &mut variant);
        // SAFETY: the variant owns any payload GetValue allocated.
        unsafe { PropVariantClear(&mut variant) };
        let name = if friendly.is_empty() { id.clone() } else { friendly };
        let (channels, sample_rate, bits_per_sample, channel_mask) =
            com_device_mix_format(&device).unwrap_or((0, 0, 0, 0));
        devices.push(WasapiRenderDevice {
            is_default: !default_id.is_empty() && id == default_id,
            id,
            name,
            sample_rate,
            channels,
            bits_per_sample,
            channel_mask,
        });
    }
    devices.sort_by(|a, b| (b.is_default, &a.name, &a.id).cmp(&(a.is_default, &b.name, &b.id)));
    Ok(devices)
}

/// One Windows application audio session discovered via `IAudioSessionManager2`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasapiApplicationSession {
    /// Owning Windows process id usable with [`WasapiLoopback::open_process`].
    pub process_id: u32,
    /// Human-readable session label.
    pub name: String,
    /// Owning executable / application name.
    pub application: String,
    /// Render endpoint id where this session was observed.
    pub device_id: String,
    /// Endpoint native mix sample rate in Hz.
    pub sample_rate: u32,
    /// Endpoint native mix channel count.
    pub channels: u16,
    /// Endpoint native mix bit depth per sample.
    pub bits_per_sample: u16,
    /// Endpoint speaker layout bitmask.
    pub channel_mask: u32,
    /// Whether the audio session is currently active (`AudioSessionStateActive`).
    pub active: bool,
}

/// Enumerate active and idle (non-expired) per-application audio sessions across
/// active Windows WASAPI render endpoints via `IAudioSessionManager2`.
pub fn wasapi_application_sessions() -> R<Vec<WasapiApplicationSession>> {
    let enumerator = co_create_mmdevice_enumerator()
        .map_err(|hr| format!("CoCreateInstance(MMDeviceEnumerator): 0x{:08x}", hr as u32))?;
    let mut collection = Com::default();
    ck(
        vcall!(
            enumerator,
            3,
            u32 => EDATAFLOW_RENDER,
            u32 => DEVICE_STATE_ACTIVE,
            *mut P => &mut collection.0
        ),
        "EnumAudioEndpoints",
    )?;
    if collection.0.is_null() {
        return Ok(Vec::new());
    }
    let mut count: u32 = 0;
    ck(vcall!(collection, 3, *mut u32 => &mut count), "GetCount")?;

    let mut by_pid: std::collections::BTreeMap<u32, WasapiApplicationSession> =
        std::collections::BTreeMap::new();

    for index in 0..count {
        let mut device = Com::default();
        if vcall!(collection, 4, u32 => index, *mut P => &mut device.0) < 0 || device.0.is_null() {
            continue;
        }
        let device_id = com_device_id(&device);
        let (channels, sample_rate, bits_per_sample, channel_mask) =
            com_device_mix_format(&device).unwrap_or((0, 0, 0, 0));

        let mut mgr = Com::default();
        if vcall!(
            device,
            3,
            *const G => &IID_IAUDIO_SESSION_MANAGER2,
            u32 => 23,
            P => nil(),
            *mut P => &mut mgr.0
        ) < 0
            || mgr.0.is_null()
        {
            continue;
        }
        let mut session_enum = Com::default();
        // IAudioSessionManager2::GetSessionEnumerator is vtable slot 5.
        if vcall!(mgr, 5, *mut P => &mut session_enum.0) < 0 || session_enum.0.is_null() {
            continue;
        }
        let mut session_count: i32 = 0;
        if vcall!(session_enum, 3, *mut i32 => &mut session_count) < 0 || session_count <= 0 {
            continue;
        }
        for s_idx in 0..session_count {
            let mut ctrl = Com::default();
            if vcall!(session_enum, 4, i32 => s_idx, *mut P => &mut ctrl.0) < 0 || ctrl.0.is_null() {
                continue;
            }
            let mut ctrl2 = Com::default();
            if vcall!(ctrl, 0, *const G => &IID_IAUDIO_SESSION_CONTROL2, *mut P => &mut ctrl2.0) < 0
                || ctrl2.0.is_null()
            {
                continue;
            }
            let mut state: u32 = 0;
            if vcall!(ctrl2, 3, *mut u32 => &mut state) < 0 || state == AUDIO_SESSION_STATE_EXPIRED {
                continue;
            }
            // IsSystemSoundsSession is vtable slot 15; S_OK (0) means system sounds, not an app.
            if vcall!(ctrl2, 15) == 0 {
                continue;
            }
            let mut pid: u32 = 0;
            // GetProcessId is vtable slot 14.
            if vcall!(ctrl2, 14, *mut u32 => &mut pid) < 0 || pid == 0 {
                continue;
            }
            let mut display_ptr: P = nil();
            let display_name = if vcall!(ctrl2, 4, *mut P => &mut display_ptr) >= 0
                && !display_ptr.is_null()
            {
                let text = wide_view(display_ptr as *mut u16);
                // SAFETY: GetDisplayName allocates via CoTaskMemAlloc.
                unsafe { CoTaskMemFree(display_ptr as *mut u16) };
                let trimmed = text.trim();
                if trimmed.is_empty() || trimmed.starts_with('@') {
                    String::new()
                } else {
                    trimmed.to_string()
                }
            } else {
                String::new()
            };
            let exe = windows_process_exe_name(pid).unwrap_or_default();
            let application = if !exe.is_empty() {
                exe.clone()
            } else if !display_name.is_empty() {
                display_name.clone()
            } else {
                format!("pid-{pid}")
            };
            let name = if !display_name.is_empty() && !display_name.eq_ignore_ascii_case(&application)
            {
                format!("{display_name} ({application}, PID {pid})")
            } else {
                format!("{application} (PID {pid})")
            };
            let active = state == AUDIO_SESSION_STATE_ACTIVE;
            let candidate = WasapiApplicationSession {
                process_id: pid,
                name,
                application,
                device_id: device_id.clone(),
                sample_rate,
                channels,
                bits_per_sample,
                channel_mask,
                active,
            };
            match by_pid.get(&pid) {
                Some(existing) if existing.active && !candidate.active => {}
                _ => {
                    by_pid.insert(pid, candidate);
                }
            }
        }
    }

    let mut sessions: Vec<WasapiApplicationSession> = by_pid.into_values().collect();
    sessions.sort_by(|a, b| {
        (b.active, &a.application, a.process_id).cmp(&(a.active, &b.application, b.process_id))
    });
    Ok(sessions)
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

    /// Native device bits per sample.
    pub fn bits_per_sample(&self) -> u16 {
        self.bits
    }

    /// Drain available WASAPI capture audio preserving ALL native device channels,
    /// native sample rate, and full 32-bit float dynamic range without folding to
    /// stereo or resampling to 48 kHz.
    pub fn read_native_f32(&self) -> Vec<f32> {
        ensure_com_initialized();
        let mut native_src: Vec<f32> = Vec::new();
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
                decode_wasapi_packet_f32(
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
                decode_wasapi_packet_f32(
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

    fn drain_native_f64(&self) -> Vec<f64> {
        ensure_com_initialized();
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
        ensure_com_initialized();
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

/// The native capture format one endpoint offers, or zeroed channels/rate when
/// the endpoint's mix format could not be queried.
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
        return (0, 0, crate::audio_input::SampleFormat::S16Le);
    }
    let mut fmt_ptr: P = nil();
    // IAudioClient::GetMixFormat is vtable slot 8.
    if vcall!(client, 8, *mut P => &mut fmt_ptr) < 0 || fmt_ptr.is_null() {
        return (0, 0, crate::audio_input::SampleFormat::S16Le);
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

fn activate_process_loopback(process_id: u32, include_tree: bool) -> R<Com> {
    if process_id == 0 {
        return Err("Windows per-process audio loopback requires a non-zero process id".into());
    }
    if !windows_process_is_running(process_id) {
        return Err(format!(
            "Windows application audio process {process_id} is not running"
        ));
    }
    ensure_com_initialized();
    let activate_async = load_activate_audio_interface_async()?;

    let mut params = AudioClientActivationParams {
        activation_type: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
        process_loopback_params: AudioClientProcessLoopbackParams {
            target_process_id: process_id,
            process_loopback_mode: if include_tree {
                PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE
            } else {
                PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE
            },
        },
    };
    let mut prop = PropVariantBlob {
        vt: VT_BLOB,
        reserved: [0; 3],
        cb_size: std::mem::size_of::<AudioClientActivationParams>() as u32,
        p_blob_data: (&mut params as *mut AudioClientActivationParams).cast::<u8>(),
    };

    let state = Arc::new((
        std::sync::Mutex::new(None::<(i32, SendCom)>),
        std::sync::Condvar::new(),
    ));
    let handler_raw = Box::into_raw(Box::new(ProcessLoopbackHandler {
        vtbl: &COMPLETION_HANDLER_VTBL,
        refs: std::sync::atomic::AtomicU32::new(1),
        state: state.clone(),
    })) as P;
    let _handler_guard = Com(handler_raw);

    let virtual_path: Vec<u16> = VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let mut async_op = Com::default();
    // SAFETY: all pointers remain valid through ActivateAudioInterfaceAsync;
    // handler_raw carries an active COM reference and implements IAgileObject.
    let hr = unsafe {
        activate_async(
            virtual_path.as_ptr(),
            &IID_IAUDIO_CLIENT,
            &mut prop,
            handler_raw,
            &mut async_op.0,
        )
    };
    if hr < 0 {
        return Err(format!(
            "ActivateAudioInterfaceAsync(process {process_id}) failed: 0x{:08x}",
            hr as u32
        ));
    }

    let (lock, cvar) = &*state;
    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    while guard.is_none() {
        let now = Instant::now();
        if now >= deadline {
            return Err(format!(
                "ActivateAudioInterfaceAsync(process {process_id}) timed out waiting for WASAPI"
            ));
        }
        let (g, _) = cvar
            .wait_timeout(guard, deadline - now)
            .unwrap_or_else(|e| e.into_inner());
        guard = g;
    }
    let (activate_hr, mut send_client) = guard.take().unwrap();
    drop(guard);
    drop(async_op);

    if activate_hr < 0 || send_client.0.is_null() {
        return Err(format!(
            "WASAPI process loopback activation for PID {process_id} failed: 0x{:08x}",
            activate_hr as u32
        ));
    }
    Ok(Com(std::mem::replace(&mut send_client.0, nil())))
}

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
        let client = activate_process_loopback(pid, include_tree)?;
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

/// Query a window's visible screen bounds using DWM extended frame bounds when
/// available, falling back to `GetWindowRect`.
pub fn window_bounds(hwnd: H) -> Option<crate::capture_devices::CaptureRect> {
    if hwnd <= 0 {
        return None;
    }
    let _ = crate::capture_devices::set_dpi_awareness();
    let mut r = Rect::default();
    // SAFETY: r is a valid writable Rect matching DWMWA_EXTENDED_FRAME_BOUNDS size.
    let dwm_hr = unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            &mut r as *mut Rect as P,
            std::mem::size_of::<Rect>() as u32,
        )
    };
    if dwm_hr < 0 || r.r <= r.l || r.b <= r.t {
        // SAFETY: r is a valid writable Rect.
        if unsafe { GetWindowRect(hwnd, &mut r) } == 0 || r.r <= r.l || r.b <= r.t {
            return None;
        }
    }
    Some(crate::capture_devices::CaptureRect::new(
        r.l,
        r.t,
        (r.r - r.l) as u32,
        (r.b - r.t) as u32,
    ))
}

/// Draw the live Win32 cursor onto `mem_dc` relative to virtual-screen `(origin_x, origin_y)`.
/// Returns `true` when the cursor was visible and drawn.
pub(crate) unsafe fn draw_cursor_on_dc(mem_dc: H, origin_x: i32, origin_y: i32) -> bool {
    let mut ci = CursorInfo {
        cb_size: std::mem::size_of::<CursorInfo>() as u32,
        ..CursorInfo::default()
    };
    if GetCursorInfo(&mut ci) == 0 || (ci.flags & CURSOR_SHOWING) == 0 || ci.h_cursor == 0 {
        return false;
    }
    let icon = CopyIcon(ci.h_cursor);
    let draw_handle = if icon != 0 { icon } else { ci.h_cursor };
    let mut ii = IconInfo::default();
    let (hot_x, hot_y) = if GetIconInfo(draw_handle, &mut ii) != 0 {
        if ii.hbm_mask != 0 {
            DeleteObject(ii.hbm_mask);
        }
        if ii.hbm_color != 0 {
            DeleteObject(ii.hbm_color);
        }
        (ii.x_hotspot as i32, ii.y_hotspot as i32)
    } else {
        (0, 0)
    };
    let dx = ci.pt_screen_pos.x - origin_x - hot_x;
    let dy = ci.pt_screen_pos.y - origin_y - hot_y;
    let drawn = DrawIconEx(mem_dc, dx, dy, draw_handle, 0, 0, 0, 0, DI_NORMAL) != 0;
    if icon != 0 {
        DestroyIcon(icon);
    }
    drawn
}

/// Composite the live Win32 mouse cursor onto a top-down BGRA buffer whose top-left
/// sits at virtual-screen `(origin_x, origin_y)`.
pub fn composite_cursor_on_bgra(
    bgra: &mut [u8],
    width: usize,
    height: usize,
    origin_x: i32,
    origin_y: i32,
) -> bool {
    if width == 0 || height == 0 || bgra.len() < width * height * 4 {
        return false;
    }
    // SAFETY: GetCursorInfo/GetIconInfo/CreateDIBSection/DrawIconEx operate on
    // checked GDI handles and bounded slice regions, releasing every handle on exit.
    unsafe {
        let mut ci = CursorInfo {
            cb_size: std::mem::size_of::<CursorInfo>() as u32,
            ..CursorInfo::default()
        };
        if GetCursorInfo(&mut ci) == 0 || (ci.flags & CURSOR_SHOWING) == 0 || ci.h_cursor == 0 {
            return false;
        }
        let icon = CopyIcon(ci.h_cursor);
        let draw_handle = if icon != 0 { icon } else { ci.h_cursor };
        let mut ii = IconInfo::default();
        let (hot_x, hot_y) = if GetIconInfo(draw_handle, &mut ii) != 0 {
            if ii.hbm_mask != 0 {
                DeleteObject(ii.hbm_mask);
            }
            if ii.hbm_color != 0 {
                DeleteObject(ii.hbm_color);
            }
            (ii.x_hotspot as i32, ii.y_hotspot as i32)
        } else {
            (0, 0)
        };
        let cx = ci.pt_screen_pos.x - origin_x - hot_x;
        let cy = ci.pt_screen_pos.y - origin_y - hot_y;
        // Skip GDI allocation when the cursor lies well outside the frame.
        let pad = 128i32;
        if cx >= width as i32 || cy >= height as i32 || cx + pad <= 0 || cy + pad <= 0 {
            if icon != 0 {
                DestroyIcon(icon);
            }
            return false;
        }
        let px0 = cx.max(0) as usize;
        let py0 = cy.max(0) as usize;
        let px1 = (cx + pad).min(width as i32).max(px0 as i32) as usize;
        let py1 = (cy + pad).min(height as i32).max(py0 as i32) as usize;
        let pw = px1 - px0;
        let ph = py1 - py0;
        if pw == 0 || ph == 0 {
            if icon != 0 {
                DestroyIcon(icon);
            }
            return false;
        }
        let screen_dc = GetDC(0);
        if screen_dc == 0 {
            if icon != 0 {
                DestroyIcon(icon);
            }
            return false;
        }
        let mem_dc = CreateCompatibleDC(screen_dc);
        let mut bits: *mut u32 = std::ptr::null_mut();
        let dib = crate::platform_win::create_top_down_dib_32(
            screen_dc,
            pw as i32,
            ph as i32,
            &mut bits,
        );
        if mem_dc == 0 || dib == 0 || bits.is_null() {
            if dib != 0 {
                DeleteObject(dib);
            }
            if mem_dc != 0 {
                DeleteDC(mem_dc);
            }
            ReleaseDC(0, screen_dc);
            if icon != 0 {
                DestroyIcon(icon);
            }
            return false;
        }
        let old = SelectObject(mem_dc, dib);
        let dib_slice = std::slice::from_raw_parts_mut(bits as *mut u8, pw * ph * 4);
        for row in 0..ph {
            let src_off = ((py0 + row) * width + px0) * 4;
            let dst_off = row * pw * 4;
            dib_slice[dst_off..dst_off + pw * 4].copy_from_slice(&bgra[src_off..src_off + pw * 4]);
        }
        let drawn = DrawIconEx(
            mem_dc,
            cx - px0 as i32,
            cy - py0 as i32,
            draw_handle,
            0,
            0,
            0,
            0,
            DI_NORMAL,
        ) != 0;
        let _ = GdiFlush();
        if drawn {
            for row in 0..ph {
                let src_off = row * pw * 4;
                let dst_off = ((py0 + row) * width + px0) * 4;
                let dst_row = &mut bgra[dst_off..dst_off + pw * 4];
                dst_row.copy_from_slice(&dib_slice[src_off..src_off + pw * 4]);
                for px in dst_row.chunks_exact_mut(4) {
                    px[3] = 0xFF;
                }
            }
        }
        SelectObject(mem_dc, old);
        DeleteObject(dib);
        DeleteDC(mem_dc);
        ReleaseDC(0, screen_dc);
        if icon != 0 {
            DestroyIcon(icon);
        }
        drawn
    }
}

fn capture_gdi_window_or_display(
    hwnd: H,
    w: i32,
    h: i32,
    out_bgra: &mut [u8],
    use_print_window: bool,
    capture_cursor: bool,
) -> R<()> {
    if use_print_window && hwnd <= 0 {
        return Err(
            "PrintWindow requires a window handle (HWND > 0) and cannot capture a display handle"
                .into(),
        );
    }
    let _ = crate::capture_devices::set_dpi_awareness();
    let (dc_target, sx, sy, origin_x, origin_y, use_window_dc) = match display_index_for_hwnd(hwnd) {
        Some(idx) => {
            let (l, t) = display_at(idx).map(|d| (d.left, d.top)).unwrap_or((0, 0));
            (0, l, t, l, t, false)
        }
        None => {
            let mut wr = Rect::default();
            // SAFETY: wr is a valid writable Rect.
            let _ = unsafe { GetWindowRect(hwnd, &mut wr) };
            (hwnd, 0, 0, wr.l, wr.t, true)
        }
    };
    // SAFETY: GetDC/GetWindowDC/CreateCompatibleDC/CreateCompatibleBitmap/SelectObject/
    // PrintWindow/BitBlt/DrawIconEx/GetDIBits operate on checked handles and owned out_bgra.
    unsafe {
        let src_dc = if use_window_dc {
            let wdc = GetWindowDC(dc_target);
            if wdc != 0 { wdc } else { GetDC(dc_target) }
        } else {
            GetDC(dc_target)
        };
        if src_dc == 0 {
            return Err("GetDC failed".into());
        }
        let mem_dc = CreateCompatibleDC(src_dc);
        let bmp = CreateCompatibleBitmap(src_dc, w, h);
        if mem_dc == 0 || bmp == 0 {
            if bmp != 0 {
                DeleteObject(bmp);
            }
            if mem_dc != 0 {
                DeleteDC(mem_dc);
            }
            ReleaseDC(dc_target, src_dc);
            return Err("GDI bitmap creation failed".into());
        }
        let old = SelectObject(mem_dc, bmp);
        let ok = if use_print_window {
            // Never silently fall back to BitBlt inside PrintWindow: if PrintWindow
            // fails, return Err so the dispatcher runs a fallback backend and records
            // the truthful method_used and fallback_reason.
            PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT) != 0
                || PrintWindow(hwnd, mem_dc, 0) != 0
        } else if hwnd > 0 {
            BitBlt(mem_dc, 0, 0, w, h, src_dc, 0, 0, SRCCOPY | CAPTUREBLT) != 0
                || BitBlt(mem_dc, 0, 0, w, h, src_dc, 0, 0, SRCCOPY) != 0
        } else {
            BitBlt(mem_dc, 0, 0, w, h, src_dc, sx, sy, SRCCOPY | CAPTUREBLT) != 0
                || BitBlt(mem_dc, 0, 0, w, h, src_dc, sx, sy, SRCCOPY) != 0
        };
        if ok && capture_cursor {
            let _ = draw_cursor_on_dc(mem_dc, origin_x, origin_y);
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
        if ok {
            GetDIBits(
                mem_dc,
                bmp,
                0,
                h as u32,
                out_bgra.as_mut_ptr() as P,
                &mut bmi,
                0,
            );
        }
        SelectObject(mem_dc, old);
        DeleteObject(bmp);
        DeleteDC(mem_dc);
        ReleaseDC(dc_target, src_dc);
        if !ok {
            return Err(if use_print_window {
                "PrintWindow failed for target window".into()
            } else {
                "GDI capture failed".into()
            });
        }
    }
    for px in out_bgra.chunks_exact_mut(4) {
        px[3] = 0xFF;
    }
    Ok(())
}

fn find_display_for_rect(rect: crate::capture_devices::CaptureRect) -> Option<(usize, DisplayInfo)> {
    let displays = enumerate_displays().ok()?;
    let mut best: Option<(u64, usize, DisplayInfo)> = None;
    for (idx, d) in displays.into_iter().enumerate() {
        let dr = crate::capture_devices::CaptureRect::new(
            d.left,
            d.top,
            d.width().max(0) as u32,
            d.height().max(0) as u32,
        );
        let overlap = dr.intersection(&rect).map(|r| r.area()).unwrap_or(0);
        if overlap > 0 && best.as_ref().map(|(a, _, _)| overlap > *a).unwrap_or(true) {
            best = Some((overlap, idx, d));
        }
    }
    best.map(|(_, idx, d)| (idx, d))
}

fn capture_dxgi_dwm_into(
    hwnd: H,
    w: usize,
    h: usize,
    out_bgra: &mut [u8],
    capture_cursor: bool,
) -> R<()> {
    let (disp_idx, origin_x, origin_y, crop_x, crop_y) = match display_index_for_hwnd(hwnd) {
        Some(idx) => {
            let d = display_at(idx).ok_or_else(|| format!("display index {idx} out of range"))?;
            (idx, d.left, d.top, 0usize, 0usize)
        }
        None => {
            let rect = window_bounds(hwnd)
                .ok_or_else(|| format!("window {hwnd} has no DWM/Win32 bounds"))?;
            let (idx, d) = find_display_for_rect(rect)
                .ok_or_else(|| format!("window {hwnd} does not intersect any DXGI display"))?;
            let cx = (rect.x - d.left).max(0) as usize;
            let cy = (rect.y - d.top).max(0) as usize;
            (idx, rect.x, rect.y, cx, cy)
        }
    };
    let mut dup = DxgiDuplicator::open_at(disp_idx)?;
    let mut got = false;
    for _ in 0..8 {
        if dup.acquire_crop_bgra(60, crop_x, crop_y, w, h, out_bgra)? {
            got = true;
            break;
        }
    }
    if !got {
        return Err("DXGI Desktop Duplication timed out waiting for desktop frame".into());
    }
    if capture_cursor {
        let _ = composite_cursor_on_bgra(out_bgra, w, h, origin_x, origin_y);
    }
    Ok(())
}

fn capture_wgc_into(
    hwnd: H,
    w: usize,
    h: usize,
    out_bgra: &mut [u8],
    capture_cursor: bool,
) -> R<()> {
    let mut session = WgcSession::open_with_cursor(hwnd, capture_cursor)?;
    if !session.next_bgra_wait(800, w, h, out_bgra)? {
        return Err("Windows Graphics Capture timed out waiting for first frame".into());
    }
    if capture_cursor && !session.cursor_control_supported() {
        let (ox, oy) = match display_index_for_hwnd(hwnd) {
            Some(idx) => display_at(idx).map(|d| (d.left, d.top)).unwrap_or((0, 0)),
            None => window_bounds(hwnd).map(|r| (r.x, r.y)).unwrap_or((0, 0)),
        };
        let _ = composite_cursor_on_bgra(out_bgra, w, h, ox, oy);
    }
    Ok(())
}

/// Grab `w` x `h` BGRA pixels for a window (`hwnd > 0`) or display (`hwnd <= 0`)
/// using the selected `WindowCaptureMethod` and `capture_cursor` setting, with
/// automatic default selection and truthful fallback reporting.
pub fn capture_window_bgra_with_options(
    hwnd: H,
    w: i32,
    h: i32,
    out_bgra: &mut [u8],
    options: crate::capture_devices::WindowCaptureOptions,
) -> R<(crate::capture_devices::WindowCaptureMethod, Option<String>)> {
    use crate::capture_devices::WindowCaptureMethod as M;
    if w < 2 || h < 2 {
        return Err(format!("Capture dimensions {w}x{h} are too small"));
    }
    let uw = w as usize;
    let uh = h as usize;
    if out_bgra.len() < uw * uh * 4 {
        return Err("Output BGRA buffer too small".into());
    }
    let is_window = hwnd > 0;
    let default_chain: &[M] = if is_window {
        &[M::Wgc, M::DxgiDwm, M::PrintWindow, M::BitBlt]
    } else {
        &[M::Wgc, M::DxgiDwm, M::BitBlt]
    };

    let ((), method_used, fallback_reason) =
        crate::capture_devices::dispatch_capture_with_fallbacks(
            options.method,
            is_window,
            default_chain,
            |m| match m {
                M::Wgc => capture_wgc_into(hwnd, uw, uh, out_bgra, options.capture_cursor),
                M::DxgiDwm => capture_dxgi_dwm_into(hwnd, uw, uh, out_bgra, options.capture_cursor),
                M::PrintWindow => {
                    capture_gdi_window_or_display(hwnd, w, h, out_bgra, true, options.capture_cursor)
                }
                M::BitBlt => {
                    capture_gdi_window_or_display(hwnd, w, h, out_bgra, false, options.capture_cursor)
                }
                M::Auto | M::X11XImage | M::X11Composite | M::WaylandPipeWire => {
                    Err(format!("Method '{}' is not a native Windows capture backend", m.as_str()))
                }
            },
        )?;
    Ok((method_used, fallback_reason))
}

/// Grab one virtual-screen region using the requested `WindowCaptureMethod` and
/// `capture_cursor` option on Windows.
pub fn capture_region_bgra_with_options(
    rect: crate::capture_devices::CaptureRect,
    options: crate::capture_devices::WindowCaptureOptions,
) -> R<crate::capture_devices::WindowCaptureFrame> {
    use crate::capture_devices::{WindowCaptureFrame, WindowCaptureMethod as M};
    let w = (rect.width as usize) & !1;
    let h = (rect.height as usize) & !1;
    if w < 2 || h < 2 {
        return Err(format!("Capture region {}x{} is too small", rect.width, rect.height));
    }

    let try_wgc_region = || -> R<(usize, usize, Vec<u8>)> {
        let (idx, d) = find_display_for_rect(rect)
            .ok_or_else(|| "Region does not intersect any DXGI display".to_string())?;
        let d_rect = crate::capture_devices::CaptureRect::new(
            d.left,
            d.top,
            d.width().max(0) as u32,
            d.height().max(0) as u32,
        );
        // WGC captures a single monitor; multi-monitor spans must fall back to virtual-screen BitBlt.
        let covers_all = rect.x >= d_rect.x
            && rect.y >= d_rect.y
            && i64::from(rect.x) + i64::from(w as u32) <= i64::from(d_rect.x) + i64::from(d_rect.width)
            && i64::from(rect.y) + i64::from(h as u32) <= i64::from(d_rect.y) + i64::from(d_rect.height);
        if !covers_all {
            return Err("Region spans multiple monitors; WGC captures one monitor at a time".into());
        }
        let hwnd = if idx == 0 { 0 } else { -(idx as H) };
        let mut session = WgcSession::open_with_cursor(hwnd, options.capture_cursor)?;
        let mut bgra = vec![0u8; w * h * 4];
        let crop_x = (rect.x - d.left).max(0) as usize;
        let crop_y = (rect.y - d.top).max(0) as usize;
        if !session.next_crop_bgra_wait(800, crop_x, crop_y, w, h, &mut bgra)? {
            return Err("WGC region capture timed out waiting for frame".into());
        }
        if options.capture_cursor && !session.cursor_control_supported() {
            let _ = composite_cursor_on_bgra(&mut bgra, w, h, rect.x, rect.y);
        }
        Ok((w, h, bgra))
    };

    let try_dxgi_region = || -> R<(usize, usize, Vec<u8>)> {
        let (idx, d) = find_display_for_rect(rect)
            .ok_or_else(|| "Region does not intersect any DXGI display".to_string())?;
        let d_rect = crate::capture_devices::CaptureRect::new(
            d.left,
            d.top,
            d.width().max(0) as u32,
            d.height().max(0) as u32,
        );
        let covers_all = rect.x >= d_rect.x
            && rect.y >= d_rect.y
            && i64::from(rect.x) + i64::from(w as u32) <= i64::from(d_rect.x) + i64::from(d_rect.width)
            && i64::from(rect.y) + i64::from(h as u32) <= i64::from(d_rect.y) + i64::from(d_rect.height);
        if !covers_all {
            return Err("Region spans multiple monitors; DXGI captures one output at a time".into());
        }
        let mut dup = DxgiDuplicator::open_at(idx)?;
        let mut bgra = vec![0u8; w * h * 4];
        let crop_x = (rect.x - d.left).max(0) as usize;
        let crop_y = (rect.y - d.top).max(0) as usize;
        let mut got = false;
        for _ in 0..8 {
            if dup.acquire_crop_bgra(60, crop_x, crop_y, w, h, &mut bgra)? {
                got = true;
                break;
            }
        }
        if !got {
            return Err("DXGI Desktop Duplication timed out".into());
        }
        if options.capture_cursor {
            let _ = composite_cursor_on_bgra(&mut bgra, w, h, rect.x, rect.y);
        }
        Ok((w, h, bgra))
    };

    let try_bitblt_region = || -> R<(usize, usize, Vec<u8>)> {
        let (gw, gh, mut bgra) = crate::capture_devices::capture_region_bgra(rect)?;
        if options.capture_cursor {
            let _ = composite_cursor_on_bgra(&mut bgra, gw, gh, rect.x, rect.y);
        }
        Ok((gw, gh, bgra))
    };

    let ((width, height, bgra), method_used, fallback_reason) =
        crate::capture_devices::dispatch_capture_with_fallbacks(
            options.method,
            false,
            &[M::Wgc, M::DxgiDwm, M::BitBlt],
            |m| match m {
                M::Wgc => try_wgc_region(),
                M::DxgiDwm => try_dxgi_region(),
                M::BitBlt => try_bitblt_region(),
                M::PrintWindow => Err(
                    "PrintWindow requires a window handle and cannot capture a display region"
                        .into(),
                ),
                other => Err(format!(
                    "Method '{}' is not a native Windows capture backend",
                    other.as_str()
                )),
            },
        )?;
    Ok(WindowCaptureFrame {
        width,
        height,
        bgra,
        method_used,
        fallback_reason,
    })
}

/// Grab `w` x `h` BGRA pixels for a source using automatic method selection and
/// cursor capture enabled (legacy compatibility wrapper).
pub fn capture_window_bgra(hwnd: H, w: i32, h: i32, out_bgra: &mut [u8]) -> R<()> {
    capture_window_bgra_with_options(
        hwnd,
        w,
        h,
        out_bgra,
        crate::capture_devices::WindowCaptureOptions::default(),
    )
    .map(|_| ())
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
    /// Open WGC on `hwnd` (0 = primary, `-i` = display `i`, `>0` = window) with cursor capture
    /// enabled by default, bind `sink_writer` to the WGC D3D11 device via `IMFDXGIDeviceManager`,
    /// and prepare the GPU `ID3D11VideoProcessor` for `(dst_w, dst_h)`.
    pub fn open_for_sink_writer(
        hwnd: H,
        sink_writer: &mut Mp4SinkWriter,
        dst_w: u32,
        dst_h: u32,
        fps: u32,
        pixel_format: crate::media_mf::PixelFormat,
    ) -> R<Self> {
        Self::open_for_sink_writer_with_cursor(hwnd, sink_writer, dst_w, dst_h, fps, pixel_format, true)
    }

    /// Open WGC on `hwnd` with explicit runtime cursor capture on/off, bind `sink_writer` to
    /// the WGC D3D11 device via `IMFDXGIDeviceManager`, and prepare the GPU `ID3D11VideoProcessor`.
    pub fn open_for_sink_writer_with_cursor(
        hwnd: H,
        sink_writer: &mut Mp4SinkWriter,
        dst_w: u32,
        dst_h: u32,
        fps: u32,
        pixel_format: crate::media_mf::PixelFormat,
        capture_cursor: bool,
    ) -> R<Self> {
        let wgc = WgcSession::open_with_cursor(hwnd, capture_cursor)?;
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

    /// Dynamically toggle cursor capture on this zero-copy WGC pipeline.
    pub fn set_cursor_capture(&mut self, enabled: bool) -> R<bool> {
        self.wgc.set_cursor_capture(enabled)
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

        // Verify native f32 decoding preserves 8ch float and 24-bit precision without stereo folding.
        let mut f32_out = Vec::new();
        decode_wasapi_packet_f32(&raw_f32, 8, 32, true, 2, false, &mut f32_out);
        assert_eq!(f32_out.len(), 16);
        for c in 0..8 {
            let expected = ((c as f32) + 1.0) * 0.1;
            assert!((f32_out[c] - expected).abs() < 1e-6, "f32 ch {c} mismatch");
        }
        let mut f32_24 = Vec::new();
        decode_wasapi_packet_f32(&raw_24, 8, 24, false, 1, false, &mut f32_24);
        assert_eq!(f32_24.len(), 8);
        for c in 0..8 {
            let expected = (((c as i32) + 1) * 1024 * 256) as f32 / 8_388_608.0;
            assert!((f32_24[c] - expected).abs() < 1e-5, "24-bit f32 ch {c} mismatch");
        }
    }

    #[test]
    fn parse_wasapi_mix_format_preserves_native_channel_counts_above_eight() {
        for (ch, rate, bits, is_float, mask) in [
            (12u16, 96_000u32, 32u16, true, 0x0003_563Fu32),
            (16u16, 192_000u32, 32u16, true, 0u32),
            (32u16, 48_000u32, 24u16, false, 0u32),
        ] {
            let ext = WaveFormatExtensible {
                format: WaveFormatEx {
                    format_tag: 0xFFFE,
                    channels: ch,
                    samples_per_sec: rate,
                    avg_bytes_per_sec: rate * u32::from(ch) * u32::from(bits / 8),
                    block_align: ch * (bits / 8),
                    bits_per_sample: bits,
                    cb_size: 22,
                },
                valid_bits_per_sample: bits,
                channel_mask: mask,
                sub_format: if is_float {
                    KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
                } else {
                    PCM
                },
            };
            let parsed = unsafe { parse_wasapi_mix_format(&ext as *const WaveFormatExtensible as P) };
            assert_eq!(parsed, (ch, rate, bits, is_float, mask));
        }

        // Verify 12-channel 32-bit float decode preserves all 12 channels without clamping to 8.
        let mut raw_12ch = Vec::new();
        for c in 0..12 {
            let v = ((c as f32) + 1.0) / 20.0;
            raw_12ch.extend_from_slice(&v.to_le_bytes());
        }
        let mut f32_out = Vec::new();
        decode_wasapi_packet_f32(&raw_12ch, 12, 32, true, 1, false, &mut f32_out);
        assert_eq!(f32_out.len(), 12);
        for c in 0..12 {
            let expected = ((c as f32) + 1.0) / 20.0;
            assert!((f32_out[c] - expected).abs() < 1e-6, "ch {c} mismatch");
        }
        let mut i16_out = Vec::new();
        decode_wasapi_packet_multichannel(&raw_12ch, 12, 32, true, 1, false, &mut i16_out);
        assert_eq!(i16_out.len(), 12);
        assert!(i16_out[11] > i16_out[0], "channel 12 must not be dropped");
    }

    #[test]
    fn windows_per_process_loopback_opens_real_process_and_rejects_invalid_pids() {
        assert!(
            WasapiLoopback::open_process(0, true).is_err(),
            "PID 0 must be rejected"
        );
        let dead_err = WasapiLoopback::open_process(u32::MAX - 3, true)
            .err()
            .expect("nonexistent PID must return an error");
        assert!(
            dead_err.contains("not running"),
            "unexpected dead PID error: {dead_err}"
        );

        let sessions = wasapi_application_sessions()
            .expect("IAudioSessionManager2 enumeration should succeed on Windows");
        for s in &sessions {
            assert!(s.process_id > 0);
            assert!(!s.application.is_empty());
        }

        let pid = std::process::id();
        let loopback = WasapiLoopback::open_process(pid, true)
            .expect("ActivateAudioInterfaceAsync per-process loopback should open for current PID");
        assert!(loopback.sample_rate() >= 8_000);
        assert!(loopback.channels() >= 1);
        assert_eq!(loopback.bits_per_sample(), 32);
        let _samples = loopback.read_native_f32();
    }

    #[test]
    fn wave_format_structs_match_packed_win32_abi_layout() {
        assert_eq!(
            std::mem::size_of::<WaveFormatEx>(),
            18,
            "WAVEFORMATEX must be 18 bytes (pshpack1.h)"
        );
        assert_eq!(
            std::mem::size_of::<WaveFormatExtensible>(),
            40,
            "WAVEFORMATEXTENSIBLE must be 40 bytes (18 + 22)"
        );
        // Build a raw 40-byte Win32 WAVEFORMATEXTENSIBLE matching Windows GetMixFormat:
        // 8ch, 96 kHz, 32-bit IEEE float, channel_mask 0x063F.
        let mut raw = [0u8; 40];
        raw[0..2].copy_from_slice(&0xFFFEu16.to_le_bytes()); // wFormatTag
        raw[2..4].copy_from_slice(&8u16.to_le_bytes()); // nChannels
        raw[4..8].copy_from_slice(&96_000u32.to_le_bytes()); // nSamplesPerSec
        raw[8..12].copy_from_slice(&(96_000u32 * 32).to_le_bytes()); // nAvgBytesPerSec
        raw[12..14].copy_from_slice(&32u16.to_le_bytes()); // nBlockAlign
        raw[14..16].copy_from_slice(&32u16.to_le_bytes()); // wBitsPerSample
        raw[16..18].copy_from_slice(&22u16.to_le_bytes()); // cbSize
        raw[18..20].copy_from_slice(&32u16.to_le_bytes()); // wValidBitsPerSample (offset 18!)
        raw[20..24].copy_from_slice(&0x063Fu32.to_le_bytes()); // dwChannelMask (offset 20!)
        // SubFormat = KSDATAFORMAT_SUBTYPE_IEEE_FLOAT at offset 24..40
        raw[24..28].copy_from_slice(&0x0000_0003u32.to_le_bytes());
        raw[28..30].copy_from_slice(&0x0000u16.to_le_bytes());
        raw[30..32].copy_from_slice(&0x0010u16.to_le_bytes());
        raw[32..40].copy_from_slice(&[0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]);

        let parsed = unsafe { parse_wasapi_mix_format(raw.as_ptr() as P) };
        assert_eq!(parsed, (8, 96_000, 32, true, 0x063F));
    }

    fn goertzel_power(samples: &[f32], channels: usize, channel: usize, rate: u32, freq_hz: f32) -> f64 {
        let n = samples.len() / channels;
        if n == 0 {
            return 0.0;
        }
        let omega = 2.0 * std::f64::consts::PI * (freq_hz as f64) / (rate as f64);
        let coeff = 2.0 * omega.cos();
        let mut s_prev = 0.0f64;
        let mut s_prev2 = 0.0f64;
        for frame in 0..n {
            let x = samples[frame * channels + channel] as f64;
            let s = x + coeff * s_prev - s_prev2;
            s_prev2 = s_prev;
            s_prev = s;
        }
        let power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2;
        power / ((n as f64) * (n as f64))
    }

    /// Spawn a short real WASAPI shared-mode render stream in this process playing
    /// distinct sine frequencies on each channel (low amplitude 0.15) until `stop` is set.
    fn spawn_wasapi_test_tone(
        channels: u16,
        rate: u32,
        freqs: Vec<f32>,
        amplitude: f32,
        stop: Arc<AtomicBool>,
    ) -> std::thread::JoinHandle<R<(u16, u32)>> {
        std::thread::spawn(move || {
            ensure_com_initialized();
            let enumerator = co_create_mmdevice_enumerator()
                .map_err(|hr| format!("CoCreateInstance(MMDeviceEnumerator): 0x{:08x}", hr as u32))?;
            let mut device = Com::default();
            let hr = vcall!(
                enumerator,
                4,
                u32 => EDATAFLOW_RENDER,
                u32 => EROLE_CONSOLE,
                *mut P => &mut device.0
            );
            if hr < 0 || device.0.is_null() {
                return Err(format!("GetDefaultAudioEndpoint failed: 0x{:08x}", hr as u32));
            }
            let mut client = Com::default();
            let hr = vcall!(
                device,
                3,
                *const G => &IID_IAUDIO_CLIENT,
                u32 => 23,
                P => nil(),
                *mut P => &mut client.0
            );
            if hr < 0 || client.0.is_null() {
                return Err(format!("Activate(IAudioClient) failed: 0x{:08x}", hr as u32));
            }

            let block_align = channels.saturating_mul(4);
            let avg_bytes = rate.saturating_mul(u32::from(block_align));
            let mask = default_channel_mask(channels);
            let ext = WaveFormatExtensible {
                format: WaveFormatEx {
                    format_tag: 0xFFFE,
                    channels,
                    samples_per_sec: rate,
                    avg_bytes_per_sec: avg_bytes,
                    block_align,
                    bits_per_sample: 32,
                    cb_size: 22,
                },
                valid_bits_per_sample: 32,
                channel_mask: mask,
                sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
            };
            let hr = vcall!(
                client,
                3,
                u32 => AUDCLNT_SHAREMODE_SHARED,
                u32 => AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                i64 => 2_000_000,
                i64 => 0,
                P => &ext as *const WaveFormatExtensible as P,
                P => nil()
            );
            if hr < 0 {
                return Err(format!(
                    "WASAPI render Initialize({channels}ch @ {rate}Hz) failed: 0x{:08x}",
                    hr as u32
                ));
            }

            let mut buf_frames = 0u32;
            let hr = vcall!(client, 4, *mut u32 => &mut buf_frames);
            if hr < 0 || buf_frames == 0 {
                return Err(format!("GetBufferSize failed: 0x{:08x}", hr as u32));
            }
            let mut render = Com::default();
            let hr = vcall!(
                client,
                14,
                *const G => &IID_IAUDIO_RENDER_CLIENT,
                *mut P => &mut render.0
            );
            if hr < 0 || render.0.is_null() {
                return Err(format!("GetService(IAudioRenderClient) failed: 0x{:08x}", hr as u32));
            }
            let hr = vcall!(client, 10);
            if hr < 0 {
                return Err(format!("IAudioClient::Start(render) failed: 0x{:08x}", hr as u32));
            }

            let ch = usize::from(channels);
            let mut phase_frame = 0u64;
            while !stop.load(std::sync::atomic::Ordering::Acquire) {
                let mut padding = 0u32;
                if vcall!(client, 6, *mut u32 => &mut padding) < 0 {
                    break;
                }
                let avail = buf_frames.saturating_sub(padding);
                if avail == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    continue;
                }
                let mut data_ptr: P = nil();
                if vcall!(render, 3, u32 => avail, *mut P => &mut data_ptr) < 0 || data_ptr.is_null() {
                    break;
                }
                let slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        data_ptr as *mut f32,
                        (avail as usize) * ch,
                    )
                };
                for f in 0..(avail as usize) {
                    let t = (phase_frame + f as u64) as f32 / (rate as f32);
                    for c in 0..ch {
                        let freq = freqs[c % freqs.len()];
                        slice[f * ch + c] =
                            (2.0 * std::f32::consts::PI * freq * t).sin() * amplitude;
                    }
                }
                phase_frame += avail as u64;
                let _ = vcall!(render, 4, u32 => avail, u32 => 0);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let _ = vcall!(client, 11);
            Ok((channels, rate))
        })
    }

    #[test]
    fn windows_live_per_process_and_desktop_loopback_capture_real_multichannel_audio() {
        let pid = std::process::id();

        // 1. Live stereo capture (desktop monitor + per-process INCLUDE + per-process EXCLUDE)
        //    with distinct channel frequencies (Ch0 = 440 Hz, Ch1 = 880 Hz).
        let stop = Arc::new(AtomicBool::new(false));
        let player = spawn_wasapi_test_tone(2, 48_000, vec![440.0, 880.0], 0.15, stop.clone());

        let monitor = WasapiLoopback::open_result()
            .expect("default Windows desktop monitor loopback should open");
        let proc_inc = WasapiLoopback::open_process(pid, true)
            .expect("Windows per-process INCLUDE loopback should open");
        let proc_exc = WasapiLoopback::open_process(pid, false)
            .expect("Windows per-process EXCLUDE loopback should open");

        let mut mon_samples = Vec::new();
        let mut inc_samples = Vec::new();
        let mut exc_samples = Vec::new();
        let start = Instant::now();
        while start.elapsed() < std::time::Duration::from_millis(350) {
            mon_samples.extend_from_slice(&monitor.read_native_f32());
            inc_samples.extend_from_slice(&proc_inc.read_native_f32());
            exc_samples.extend_from_slice(&proc_exc.read_native_f32());
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        stop.store(true, std::sync::atomic::Ordering::Release);
        player.join().unwrap().expect("WASAPI stereo tone render should succeed");

        let mon_ch = usize::from(monitor.channels());
        let inc_ch = usize::from(proc_inc.channels());
        assert!(mon_samples.len() >= mon_ch * 2_000, "desktop loopback captured too few samples: {}", mon_samples.len());
        assert!(inc_samples.len() >= inc_ch * 2_000, "process INCLUDE loopback captured too few samples: {}", inc_samples.len());

        let inc_peak = inc_samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(inc_peak > 0.02, "per-process INCLUDE loopback captured near-silence: peak={inc_peak}");

        // Verify channel separation and real frequency content in per-process capture:
        // Ch0 carries 440 Hz, Ch1 carries 880 Hz (and NOT off-band 1750 Hz).
        let p_ch0_440 = goertzel_power(&inc_samples, inc_ch, 0, proc_inc.sample_rate(), 440.0);
        let p_ch0_off = goertzel_power(&inc_samples, inc_ch, 0, proc_inc.sample_rate(), 1750.0);
        assert!(
            p_ch0_440 > p_ch0_off * 10.0,
            "per-process ch0 should contain 440 Hz tone (440={p_ch0_440}, 1750={p_ch0_off})"
        );
        if inc_ch >= 2 {
            let p_ch1_880 = goertzel_power(&inc_samples, inc_ch, 1, proc_inc.sample_rate(), 880.0);
            let p_ch1_off = goertzel_power(&inc_samples, inc_ch, 1, proc_inc.sample_rate(), 1750.0);
            assert!(
                p_ch1_880 > p_ch1_off * 10.0,
                "per-process ch1 should contain 880 Hz tone (880={p_ch1_880}, 1750={p_ch1_off})"
            );
            let p_ch0_880 = goertzel_power(&inc_samples, inc_ch, 0, proc_inc.sample_rate(), 880.0);
            assert!(
                p_ch0_440 > p_ch0_880 * 5.0,
                "ch0 must isolate 440 Hz over ch1's 880 Hz (440={p_ch0_440}, 880={p_ch0_880})"
            );
        }

        // Verify real desktop monitor loopback also captured the live tone.
        let mon_ch0_440 = goertzel_power(&mon_samples, mon_ch, 0, monitor.sample_rate(), 440.0);
        let mon_ch0_off = goertzel_power(&mon_samples, mon_ch, 0, monitor.sample_rate(), 1750.0);
        assert!(
            mon_ch0_440 > mon_ch0_off * 5.0,
            "desktop monitor loopback ch0 should contain 440 Hz tone (440={mon_ch0_440}, 1750={mon_ch0_off})"
        );

        // Verify per-process EXCLUDE loopback excluded our own process's 440 Hz tone.
        if !exc_samples.is_empty() {
            let exc_ch = usize::from(proc_exc.channels());
            let exc_440 = goertzel_power(&exc_samples, exc_ch, 0, proc_exc.sample_rate(), 440.0);
            assert!(
                exc_440 < p_ch0_440 * 0.1,
                "per-process EXCLUDE should suppress our own PID's 440 Hz tone (exc={exc_440}, inc={p_ch0_440})"
            );
        }

        // 2. Live 6-channel (5.1) multichannel per-process loopback capture!
        let stop6 = Arc::new(AtomicBool::new(false));
        let player6 = spawn_wasapi_test_tone(
            6,
            48_000,
            vec![330.0, 440.0, 550.0, 660.0, 770.0, 880.0],
            0.12,
            stop6.clone(),
        );
        let proc_6ch = WasapiLoopback::open_process_with_format(pid, true, 6, 48_000)
            .expect("Windows per-process 6-channel loopback should open");
        eprintln!(
            "LIVE 6ch process loopback opened: {} ch @ {} Hz (mask=0x{:x})",
            proc_6ch.channels(),
            proc_6ch.sample_rate(),
            proc_6ch.channel_mask()
        );
        let mut samples_6ch = Vec::new();
        let start6 = Instant::now();
        while start6.elapsed() < std::time::Duration::from_millis(350) {
            samples_6ch.extend_from_slice(&proc_6ch.read_native_f32());
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        stop6.store(true, std::sync::atomic::Ordering::Release);
        player6.join().unwrap().expect("WASAPI 6ch tone render should succeed");
        let ch6 = usize::from(proc_6ch.channels());
        let peak6 = samples_6ch.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        eprintln!(
            "LIVE 6ch captured {} samples ({} frames), peak={peak6:.4}",
            samples_6ch.len(),
            samples_6ch.len() / ch6.max(1)
        );
        assert_eq!(proc_6ch.channels(), 6, "per-process loopback must capture all 6 channels");
        assert!(samples_6ch.len() >= 6 * 2_000);
        assert!(peak6 > 0.01, "6ch per-process loopback captured silence: peak={peak6}");
    }

    #[test]
    fn dwm_get_window_attribute_uses_canonical_void_pointer_signature() {
        let _sig: unsafe extern "system" fn(isize, u32, *mut core::ffi::c_void, u32) -> i32 =
            crate::win_dwm::DwmGetWindowAttribute;
        assert_eq!(window_bounds(0), None);
        assert_eq!(window_bounds(-1), None);
    }
}
