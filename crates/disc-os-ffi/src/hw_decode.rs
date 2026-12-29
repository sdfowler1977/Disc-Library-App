//! Hardware video decode.
//!
//! Four driver interfaces can decode a compressed video stream on the
//! machine's own media engine: the driver library the graphics stack
//! publishes (VA-API), the NVIDIA video codec interface (NVDEC), the
//! graphics interface the driver stack publishes (Vulkan Video Decode) and
//! the Windows graphics interface (D3D11 video acceleration).
//!
//! Every interface is opened at run time through the operating system's own
//! dynamic loader, so a machine that does not have one still runs. What a
//! machine offers is measured, never assumed: a backend that cannot be
//! opened reports why, and the caller falls back to the CPU decoder for the
//! affected stream only.
//!
//! The decoded picture is always eight bit four two zero planar, so the
//! caller never has to know which interface produced it.

use std::ffi::{c_void, CString};

/// A handle an operating system dynamic loader returns.
pub(crate) type P = *mut c_void;

/// The codec a decoder decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DecodeCodec {
    /// The baseline codec.
    H264,
    /// The high efficiency codec.
    Hevc,
    /// The newest codec.
    Av1,
}

impl DecodeCodec {
    /// The codec's own name, used in reports.
    pub fn name(self) -> &'static str {
        match self {
            DecodeCodec::H264 => "h264",
            DecodeCodec::Hevc => "hevc",
            DecodeCodec::Av1 => "av1",
        }
    }

    /// The codec named by `name`, when there is one.
    pub fn from_name(name: &str) -> Option<DecodeCodec> {
        match name.trim().to_ascii_lowercase().as_str() {
            "h264" | "avc" | "h.264" => Some(DecodeCodec::H264),
            "hevc" | "h265" | "h.265" => Some(DecodeCodec::Hevc),
            "av1" => Some(DecodeCodec::Av1),
            _ => None,
        }
    }
}

/// The driver interface a decoder was found through.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DecodeBackendKind {
    /// The driver library the graphics stack publishes (VA-API).
    VaApi,
    /// The NVIDIA video codec interface (NVDEC).
    NvidiaNvdec,
    /// The graphics interface the machine's driver stack publishes (Vulkan
    /// Video Decode).
    VulkanVideoDecode,
    /// The Windows graphics interface (D3D11 video acceleration).
    D3D11VideoAcceleration,
}

impl DecodeBackendKind {
    /// The interface's own name, used in reports.
    pub fn name(self) -> &'static str {
        match self {
            DecodeBackendKind::VaApi => "va-api",
            DecodeBackendKind::NvidiaNvdec => "nvdec",
            DecodeBackendKind::VulkanVideoDecode => "vulkan-video-decode",
            DecodeBackendKind::D3D11VideoAcceleration => "d3d11-video",
        }
    }

    /// The interface named by `name`, when there is one.
    pub fn from_name(name: &str) -> Option<DecodeBackendKind> {
        match name.trim().to_ascii_lowercase().as_str() {
            "va-api" | "vaapi" => Some(DecodeBackendKind::VaApi),
            "nvdec" | "nvidia-nvdec" => Some(DecodeBackendKind::NvidiaNvdec),
            "vulkan-video-decode" | "vulkan" => Some(DecodeBackendKind::VulkanVideoDecode),
            "d3d11-video" | "d3d11va" => Some(DecodeBackendKind::D3D11VideoAcceleration),
            _ => None,
        }
    }
}

/// One decode interface the machine's driver stack offers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeBackendInfo {
    /// The interface this record describes.
    pub kind: DecodeBackendKind,
    /// Whether the interface could be opened on this machine.
    pub available: bool,
    /// The media engine the interface drives, when it could be opened.
    pub engine: String,
    /// The codecs the interface decodes, when it could be opened.
    pub codecs: Vec<DecodeCodec>,
    /// Why the interface is or is not available.
    pub detail: String,
}

/// One decoded picture, eight bit four two zero planar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedFrame {
    /// The picture's width in pixels.
    pub width: u32,
    /// The picture's height in pixels.
    pub height: u32,
    /// The luma plane, `width * height` bytes.
    pub y: Vec<u8>,
    /// The blue difference chroma plane, `width / 2 * height / 2` bytes.
    pub u: Vec<u8>,
    /// The red difference chroma plane, `width / 2 * height / 2` bytes.
    pub v: Vec<u8>,
}

impl DecodedFrame {
    /// The picture's luma plane.
    pub fn luma(&self) -> &[u8] {
        &self.y
    }

    /// The picture's chroma planes interleaved as `u` then `v`.
    pub fn chroma(&self) -> (&[u8], &[u8]) {
        (&self.u, &self.v)
    }
}

/// A decoder that turns a compressed access unit into a picture.
///
/// The lifetime of the decoder owns whatever the driver interface allocated.
/// A decoder that fails mid stream reports the failure and the caller falls
/// back to the CPU decoder for that stream; the failure never reaches
/// unrelated work.
pub trait HardwareDecoder {
    /// The codec this decoder decodes.
    fn codec(&self) -> DecodeCodec;

    /// The interface this decoder was opened through.
    fn backend(&self) -> DecodeBackendKind;

    /// The picture size the decoder was opened for.
    fn dimensions(&self) -> (u32, u32);

    /// Decode one access unit.
    ///
    /// `data` holds the access unit in the framing the codec uses: an annex B
    /// stream for H.264 and HEVC, an open bitstream unit stream for AV1.
    /// `keyframe` says whether the access unit starts a new coded sequence.
    fn decode(&mut self, data: &[u8], keyframe: bool) -> Result<DecodedFrame, String>;
}

#[cfg(unix)]
#[link(name = "dl")]
extern "C" {
    fn dlopen(n: *const std::ffi::c_char, f: i32) -> P;
    fn dlsym(lib: P, n: *const u8) -> P;
}

#[cfg(windows)]
extern "system" {
    fn LoadLibraryA(name: *const std::ffi::c_char) -> P;
    fn GetProcAddress(module: P, name: *const u8) -> P;
}

/// Open a shared library, or nothing when the machine does not have it.
#[cfg(unix)]
pub(crate) fn open_library(name: &str) -> Option<P> {
    let name = CString::new(name).ok()?;
    // SAFETY: the name is a NUL-terminated C string and RTLD_NOW is a valid
    // flag.
    let handle = unsafe { dlopen(name.as_ptr(), 2) };
    if handle.is_null() {
        None
    } else {
        Some(handle)
    }
}

/// Open a shared library, or nothing when the machine does not have it.
#[cfg(windows)]
pub(crate) fn open_library(name: &str) -> Option<P> {
    let name = CString::new(name).ok()?;
    // SAFETY: the name is a NUL-terminated C string.
    let handle = unsafe { LoadLibraryA(name.as_ptr()) };
    if handle.is_null() {
        None
    } else {
        Some(handle)
    }
}

/// Look a name up in an open library.
#[cfg(unix)]
pub(crate) fn lookup_symbol(handle: P, name: &str) -> Option<P> {
    let name = CString::new(name).ok()?;
    // SAFETY: the handle came from dlopen and the name is a NUL-terminated C
    // string.
    let symbol = unsafe { dlsym(handle, name.as_ptr() as *const u8) };
    if symbol.is_null() {
        None
    } else {
        Some(symbol)
    }
}

/// Look a name up in an open library.
#[cfg(windows)]
pub(crate) fn lookup_symbol(handle: P, name: &str) -> Option<P> {
    let name = CString::new(name).ok()?;
    // SAFETY: the handle came from LoadLibraryA and the name is a
    // NUL-terminated C string.
    let symbol = unsafe { GetProcAddress(handle, name.as_ptr() as *const u8) };
    if symbol.is_null() {
        None
    } else {
        Some(symbol)
    }
}

/// The decode interfaces this machine offers, measured.
///
/// Every interface is asked; an interface that is missing, or present but
/// unable to decode, is reported with the reason. The list is never empty:
/// the CPU decoder is always available.
pub fn probe_backends() -> Vec<DecodeBackendInfo> {
    let mut backends = Vec::new();
    backends.push(hw_decode_vaapi::vaapi_backend_info());
    backends.push(hw_decode_nvdec::nvdec_backend_info());
    backends.push(hw_decode_vulkan::vulkan_decode_backend_info());
    backends.push(hw_decode_d3d11::d3d11_backend_info());
    backends
}

/// The decode interfaces that can decode `codec` right now.
pub fn backends_for_codec(codec: DecodeCodec) -> Vec<DecodeBackendInfo> {
    probe_backends()
        .into_iter()
        .filter(|backend| backend.available && backend.codecs.contains(&codec))
        .collect()
}

/// Open a decoder for `codec` through `kind`.
///
/// The interface is opened only when it was measured to offer the codec.
pub fn open_decoder(
    kind: DecodeBackendKind,
    codec: DecodeCodec,
    width: u32,
    height: u32,
) -> Result<Box<dyn HardwareDecoder>, String> {
    match kind {
        DecodeBackendKind::VaApi => {
            hw_decode_vaapi::VaApiDecoder::open(codec, width, height).map(|d| Box::new(d) as Box<dyn HardwareDecoder>)
        }
        DecodeBackendKind::NvidiaNvdec => {
            hw_decode_nvdec::NvdecDecoder::open(codec, width, height).map(|d| Box::new(d) as Box<dyn HardwareDecoder>)
        }
        DecodeBackendKind::VulkanVideoDecode => {
            hw_decode_vulkan::VulkanDecodeDecoder::open(codec, width, height).map(|d| Box::new(d) as Box<dyn HardwareDecoder>)
        }
        DecodeBackendKind::D3D11VideoAcceleration => {
            hw_decode_d3d11::D3d11Decoder::open(codec, width, height).map(|d| Box::new(d) as Box<dyn HardwareDecoder>)
        }
    }
}

/// The decode interface module for the driver library the graphics stack
/// publishes.
#[path = "hw_decode_vaapi.rs"]
pub mod hw_decode_vaapi;

/// The decode interface module for the NVIDIA video codec interface.
#[path = "hw_decode_nvdec.rs"]
pub mod hw_decode_nvdec;

/// The decode interface module for the graphics interface the machine's
/// driver stack publishes.
#[path = "hw_decode_vulkan.rs"]
pub mod hw_decode_vulkan;

/// The decode interface module for the Windows graphics interface.
#[path = "hw_decode_d3d11.rs"]
pub mod hw_decode_d3d11;
