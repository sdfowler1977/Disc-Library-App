//! Multi-format media, mezzanine, legacy/VHS, and high-bit-depth still picture
//! I/O for the preview viewport.
//!
//! Decodes video containers and elementary streams (MP4/MOV/M4V with H.264,
//! HEVC, Apple ProRes 422/4444, DNxHD/DNxHR, MJPEG, v210/2vuy/yuvs/r210/raw,
//! VP8, VP9, AV1; MKV/WebM with H.264, HEVC, VP8, VP9, AV1, ProRes, MJPEG,
//! MPEG-2; MPEG-2 PS/VOB/MPG; MPEG-2 TS/M2TS with MPEG-2/H.264/HEVC; bare
//! MPEG-2 ES; IVF VP8/VP9/AV1; YUV4MPEG2; AVI; FLV; VHS DISCTAPE1; plus native
//! OS Media Foundation fallback) and broad still formats (8/16-bit PNG with
//! HDR `cICP`/`mDCv`/`cLLi`, PAM, PPM/PGM/PBM/PFM HDR, BMP, JPEG baseline &
//! progressive, 8/16-bit TIFF, TGA, QOI, animated GIF, 8/10/16-bit DPX, WebP
//! lossless VP8L & lossy VP8) into end-to-end 16-bit RGBA [`FrameData`].

use crate::hdr_color::{ColourSpace, PictureSettings, SignalRange, TransferFunction};
use crate::media_pipeline::{
    h264::BaselineH264Decoder,
    hevc, mkv, mp4,
    mpeg2::Mpeg2Reader,
    profile::{self, Colour, Profile},
    ps::{EsKind, PsDemuxer},
    source::{self, SourceKind},
    transport,
};
use crate::preview_viewport::{Cadence, Picture, Size};
use disc_os_ffi::simd_kernels::{composite_over_opaque_bg_rgba16, narrow_u16_to_u8};
use serde_json::{json, Value};

const PREVIEW_CHECKERBOARD_CELL: u32 = 8;
const PREVIEW_CHECKERBOARD_DARK16: u16 = 64 * 257;
const PREVIEW_CHECKERBOARD_LIGHT16: u16 = 128 * 257;
const PREVIEW_BACKDROP_XRGB: u32 = 0x03070c;
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Minimum positive streaming I/O chunk size in bytes for 16-bit RGB PPM
/// decoding (one 16-bit RGB pixel = 6 bytes). `0` selects automatic headroom
/// sizing; positive values smaller than this cannot hold a single pixel.
pub const MIN_PREVIEW_DECODE_CHUNK_BYTES: usize = 6;

/// Default streaming I/O chunk size in bytes for 16-bit PPM decoding in
/// Standard and Performance modes (`256 KiB`). Runtime-configurable via
/// `preview_viewport.decode_chunk_bytes` (0 = automatic headroom sizing, or
/// >= 6 bytes); YOLO mode lifts this software chunk cap.
pub const DEFAULT_PREVIEW_DECODE_CHUNK_BYTES: usize = 256 * 1024;

/// Validate a configured `decode_chunk_bytes` value (`0` = automatic headroom,
/// or at least [`MIN_PREVIEW_DECODE_CHUNK_BYTES`] bytes).
pub fn validate_decode_chunk_bytes(bytes: i64) -> Result<usize, String> {
    if bytes < 0 {
        return Err("The decode_chunk_bytes must not be negative".into());
    }
    if bytes > 0 && (bytes as usize) < MIN_PREVIEW_DECODE_CHUNK_BYTES {
        return Err(format!(
            "The decode_chunk_bytes must be 0 (automatic) or at least {MIN_PREVIEW_DECODE_CHUNK_BYTES} bytes"
        ));
    }
    usize::try_from(bytes).map_err(|_| "The decode_chunk_bytes is out of range".into())
}

static PREVIEW_DECODE_CHUNK_BYTES: AtomicUsize =
    AtomicUsize::new(DEFAULT_PREVIEW_DECODE_CHUNK_BYTES);

/// Active process-wide default streaming decode chunk size in bytes
/// (`0` means automatic headroom-bounded sizing).
pub fn preview_decode_chunk_bytes() -> usize {
    PREVIEW_DECODE_CHUNK_BYTES.load(Ordering::Acquire)
}

/// Update the process-wide default streaming decode chunk size in bytes.
pub fn set_preview_decode_chunk_bytes(bytes: usize) {
    PREVIEW_DECODE_CHUNK_BYTES.store(bytes, Ordering::Release);
}

/// Color space, transfer curve, range, and HDR peak metadata preserved across preview stages.
#[derive(Clone, Debug, PartialEq)]
pub struct ColorMetadata {
    /// Colour primaries / gamut name (`bt601`, `bt709`, `bt2020`, `display_p3`, `srgb`).
    pub space: String,
    /// Transfer curve (`bt709`, `srgb`, `pq`, `hlg`, `linear`).
    pub transfer: String,
    /// Primaries identifier (`bt601`, `bt709`, `bt2020`, `display_p3`).
    pub primaries: String,
    /// Matrix coefficients identifier (`bt601`, `bt709`, `bt2020nc`, `rgb`).
    pub matrix: String,
    /// Signal range (`full` or `limited`).
    pub range: String,
    /// True when the picture carries wide-gamut / HDR transfer metadata.
    pub hdr: bool,
    /// Peak content luminance in nits (cd/m^2).
    pub content_peak_nits: f64,
    /// Target display peak luminance in nits (cd/m^2).
    pub display_peak_nits: f64,
    /// Mastering display max luminance (from `mDCv` / SEI when present).
    pub mastering_max_nits: Option<f64>,
    /// MaxCLL in nits when signalled.
    pub max_cll: Option<u16>,
    /// MaxFALL in nits when signalled.
    pub max_fall: Option<u16>,
    /// True when color conversion or HDR tone mapping was applied to this frame.
    pub tone_mapped: bool,
    /// Tone mapper applied (`none`, `bt2390`, `hable`, `reinhard`).
    pub tone_map: String,
    /// Target colour space after display conversion.
    pub target_space: String,
    /// Target transfer curve after display conversion.
    pub target_transfer: String,
}

impl Default for ColorMetadata {
    fn default() -> Self {
        Self {
            space: "srgb".to_owned(),
            transfer: "srgb".to_owned(),
            primaries: "bt709".to_owned(),
            matrix: "rgb".to_owned(),
            range: "full".to_owned(),
            hdr: false,
            content_peak_nits: 100.0,
            display_peak_nits: 100.0,
            mastering_max_nits: None,
            max_cll: None,
            max_fall: None,
            tone_mapped: false,
            tone_map: "none".to_owned(),
            target_space: "srgb".to_owned(),
            target_transfer: "srgb".to_owned(),
        }
    }
}

impl ColorMetadata {
    pub fn from_profile(colour: &Colour) -> Self {
        let transfer = match colour.transfer.as_deref() {
            Some("smpte2084") | Some("pq") => "pq",
            Some("arib-std-b67") | Some("hlg") => "hlg",
            Some("iec61966-2-1") | Some("srgb") => "srgb",
            Some("linear") => "linear",
            Some("bt470m") | Some("bt470bg") | Some("smpte170m") | Some("bt601") => "bt601",
            _ => "bt709",
        };
        let primaries = match colour.primaries.as_deref() {
            Some("bt2020") => "bt2020",
            Some("smpte432") | Some("display_p3") | Some("p3") => "display_p3",
            Some("smpte170m") | Some("bt470bg") | Some("bt470m") | Some("bt601") => "bt601",
            _ => "bt709",
        };
        let matrix = match colour.space.as_deref() {
            Some("bt2020nc") | Some("bt2020c") | Some("bt2020") => "bt2020nc",
            Some("smpte170m") | Some("bt470bg") | Some("bt601") => "bt601",
            Some("gbr") | Some("rgb") => "rgb",
            _ => "bt709",
        };
        let range = match colour.range.as_deref() {
            Some("pc") | Some("full") => "full",
            _ => "limited",
        };
        let hdr = colour.hdr() || matches!(transfer, "pq" | "hlg") || primaries == "bt2020";
        let content_peak_nits = match transfer {
            "pq" => 1000.0,
            "hlg" => 1000.0,
            _ => 100.0,
        };
        Self {
            space: primaries.to_owned(),
            transfer: transfer.to_owned(),
            primaries: primaries.to_owned(),
            matrix: matrix.to_owned(),
            range: range.to_owned(),
            hdr,
            content_peak_nits,
            display_peak_nits: if hdr { content_peak_nits } else { 100.0 },
            mastering_max_nits: None,
            max_cll: None,
            max_fall: None,
            tone_mapped: false,
            tone_map: "none".to_owned(),
            target_space: primaries.to_owned(),
            target_transfer: transfer.to_owned(),
        }
    }

    pub fn to_picture_settings(&self) -> PictureSettings {
        let space = match self.space.as_str() {
            "bt2020" => ColourSpace::WideGamut,
            "bt601" => ColourSpace::StandardDefinition,
            _ => ColourSpace::HighDefinition,
        };
        let transfer = match self.transfer.as_str() {
            "pq" => TransferFunction::PerceptualQuantiser,
            "hlg" => TransferFunction::HybridLogarithmic,
            "bt601" => TransferFunction::StandardDefinition,
            _ => TransferFunction::HighDefinition,
        };
        let white = if matches!(
            transfer,
            TransferFunction::PerceptualQuantiser | TransferFunction::HybridLogarithmic
        ) {
            203.0
        } else {
            100.0
        };
        let peak = self
            .max_cll
            .map(f64::from)
            .or(self.mastering_max_nits)
            .unwrap_or(self.content_peak_nits)
            .max(100.0);
        PictureSettings {
            space,
            transfer,
            content_peak: peak,
            display_peak: self.display_peak_nits.max(100.0),
            white,
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "space": self.space,
            "transfer": self.transfer,
            "primaries": self.primaries,
            "matrix": self.matrix,
            "range": self.range,
            "hdr": self.hdr,
            "content_peak_nits": self.content_peak_nits,
            "display_peak_nits": self.display_peak_nits,
            "mastering_max_nits": self.mastering_max_nits,
            "max_cll": self.max_cll,
            "max_fall": self.max_fall,
            "tone_mapped": self.tone_mapped,
            "tone_map": self.tone_map,
            "target_space": self.target_space,
            "target_transfer": self.target_transfer,
        })
    }
}

/// Container, codec, bit depth, alpha, and SMPTE timing metadata of one previewed picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaMetadata {
    /// `"video"` or `"image"`.
    pub kind: String,
    /// Container or still picture format (`mp4`, `mkv`, `mpeg2_ps`, `mpeg2_ts`, `png`, `pam`, `ppm`, `bmp`, etc.).
    pub container: String,
    /// Decoded video codec or raw pixel encoding (`h264`, `hevc`, `mpeg2video`, `raw_rgba16`, `raw_rgb8`, etc.).
    pub codec: String,
    /// Native sample bit depth (`8`, `10`, `12`, `16`).
    pub bit_depth: u8,
    /// Channel count in the source (`3` or `4`).
    pub channels: u8,
    /// Whether the source carries a real alpha channel.
    pub has_alpha: bool,
    /// Zero-based index of the decoded frame.
    pub frame_index: u64,
    /// Total number of frames in the source (`1` for still images).
    pub frame_count: u64,
    /// Total media duration in milliseconds (`0` for still images).
    pub duration_ms: u64,
    /// Exact rational frame rate `(numerator, denominator)`.
    pub fps: (u32, u32),
    /// Pixel aspect ratio `(numerator, denominator)`.
    pub pixel_aspect: (u32, u32),
    /// Presentation timestamp of this frame in milliseconds.
    pub time_ms: u64,
    /// SMPTE timecode (`HH:MM:SS:FF` or `HH:MM:SS;FF` for drop-frame rates).
    pub timecode: String,
    /// Whether the video stream signals interlaced fields.
    pub interlaced: bool,
}

impl Default for MediaMetadata {
    fn default() -> Self {
        Self {
            kind: "image".to_owned(),
            container: "ppm".to_owned(),
            codec: "raw_rgb8".to_owned(),
            bit_depth: 8,
            channels: 3,
            has_alpha: false,
            frame_index: 0,
            frame_count: 1,
            duration_ms: 0,
            fps: (24, 1),
            pixel_aspect: (1, 1),
            time_ms: 0,
            timecode: "00:00:00:00".to_owned(),
            interlaced: false,
        }
    }
}

impl MediaMetadata {
    pub fn to_json(&self) -> Value {
        json!({
            "kind": self.kind,
            "container": self.container,
            "codec": self.codec,
            "bit_depth": self.bit_depth,
            "channels": self.channels,
            "has_alpha": self.has_alpha,
            "frame_index": self.frame_index,
            "frame_count": self.frame_count,
            "duration_ms": self.duration_ms,
            "fps": [self.fps.0, self.fps.1],
            "pixel_aspect": [self.pixel_aspect.0, self.pixel_aspect.1],
            "time_ms": self.time_ms,
            "timecode": self.timecode,
            "interlaced": self.interlaced,
        })
    }

    pub fn to_picture(&self, width: u32, height: u32) -> Picture {
        Picture {
            size: Size::new(width, height),
            pixel_aspect: self.pixel_aspect,
            duration_ms: self.duration_ms,
            cadence: Cadence::from_parts(self.fps.0, self.fps.1),
        }
    }
}

/// Which frame of a media stream to decode.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameSelector {
    /// Explicit zero-based frame index, when supplied.
    pub frame: Option<u64>,
    /// Explicit timestamp in milliseconds, when supplied.
    pub time_ms: Option<u64>,
    /// Explicit SMPTE timecode (`HH:MM:SS:FF` or `HH:MM:SS;FF`), when supplied.
    pub timecode: Option<String>,
}

/// Measured execution telemetry recorded while decoding or constructing a [`FrameData`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeTelemetry {
    /// Actual distinct CPU worker threads that executed decode or pixel conversion work.
    pub workers: usize,
    /// Peak simultaneously live heap buffer bytes observed during decode or construction.
    pub peak_bytes: usize,
    /// Actual streaming I/O chunk size in bytes when chunked streaming decode was used.
    pub chunk_bytes: Option<usize>,
}

impl Default for DecodeTelemetry {
    fn default() -> Self {
        Self {
            workers: 1,
            peak_bytes: 0,
            chunk_bytes: None,
        }
    }
}

/// One picture held at full 16-bit RGBA precision alongside an 8-bit RGB view
/// and its native format, colour, and timing metadata.
#[derive(Debug)]
pub struct FrameData {
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// 8-bit display RGB samples, row major, three bytes per pixel.
    pub rgb: Vec<u8>,
    /// Authoritative 16-bit RGBA samples, row major, four `u16` per pixel (`0..=65535`).
    pub rgba16: Vec<u16>,
    /// Native sample bit depth (`8`, `10`, `12`, `16`).
    pub bit_depth: u8,
    /// Whether the picture carries meaningful alpha transparency.
    pub has_alpha: bool,
    /// Preserved colour space, transfer curve, and HDR metadata.
    pub color: ColorMetadata,
    /// Preserved container, codec, frame index, duration, and SMPTE timecode metadata.
    pub media: MediaMetadata,
    /// Measured CPU workers and peak memory recorded while decoding or building this frame.
    pub decode: DecodeTelemetry,
    /// RAII reservation held against the process-wide R16 memory ledger for the
    /// lifetime of this frame's retained pixel buffers.
    memory_lease: Option<crate::memory_budget::HostMemoryLease>,
}

impl FrameData {
    /// Clone this frame while atomically reserving its retained pixel buffers
    /// against the process-wide R16 memory ledger BEFORE allocating (uncapped
    /// in YOLO mode while still recording live bytes and recovering on OOM).
    pub fn try_clone(&self) -> Result<Self, String> {
        let bytes = self.retained_bytes();
        let lease = reserve_preview_memory(bytes, self.unreserved_resident_bytes())?;
        let mut rgb = Vec::new();
        rgb.try_reserve_exact(self.rgb.len())
            .map_err(|e| format!("Cannot allocate preview: {e}"))?;
        rgb.extend_from_slice(&self.rgb);
        let mut rgba16 = Vec::new();
        rgba16
            .try_reserve_exact(self.rgba16.len())
            .map_err(|e| format!("Cannot allocate preview: {e}"))?;
        rgba16.extend_from_slice(&self.rgba16);
        Ok(Self {
            width: self.width,
            height: self.height,
            rgb,
            rgba16,
            bit_depth: self.bit_depth,
            has_alpha: self.has_alpha,
            color: self.color.clone(),
            media: self.media.clone(),
            decode: self.decode,
            memory_lease: Some(lease),
        })
    }
    /// Total pixel buffer bytes currently retained by this frame (`rgba16` + `rgb`).
    pub fn retained_bytes(&self) -> usize {
        self.rgba16
            .len()
            .saturating_mul(std::mem::size_of::<u16>())
            .saturating_add(self.rgb.len())
    }

    /// Bytes retained by this frame that are NOT already reserved in the shared
    /// R16 ledger (`0` whenever this frame owns a live RAII memory lease).
    pub fn unreserved_resident_bytes(&self) -> usize {
        if self.memory_lease.is_some() {
            0
        } else {
            self.retained_bytes()
        }
    }

    /// Peak simultaneously live bytes recorded while decoding or building this frame
    /// (always at least [`Self::retained_bytes`]).
    pub fn peak_resident_bytes(&self) -> usize {
        self.decode.peak_bytes.max(self.retained_bytes())
    }

    /// Actual distinct CPU worker count recorded while decoding or building this frame.
    pub fn decode_workers(&self) -> usize {
        self.decode.workers.max(1)
    }

    /// Actual streaming I/O chunk size in bytes used during decode, when applicable.
    pub fn decode_chunk_bytes(&self) -> Option<usize> {
        self.decode.chunk_bytes
    }

    /// Construct a [`FrameData`] from authoritative 16-bit RGBA samples, deriving
    /// the 8-bit display RGB buffer in parallel across CPU workers while enforcing
    /// the active R16 memory budget (uncapped in YOLO).
    pub fn from_rgba16(
        width: u32,
        height: u32,
        rgba16: Vec<u16>,
        bit_depth: u8,
        has_alpha: bool,
        color: ColorMetadata,
        media: MediaMetadata,
    ) -> Result<Self, String> {
        Self::from_rgba16_within_budget(
            width,
            height,
            rgba16,
            bit_depth,
            has_alpha,
            color,
            media,
            0,
        )
    }

    /// Construct a [`FrameData`] from authoritative 16-bit RGBA samples while
    /// reserving the combined retained buffers (`rgba16` + `rgb`) against the
    /// process-wide R16 memory ledger.
    #[allow(clippy::too_many_arguments)]
    pub fn from_rgba16_within_budget(
        width: u32,
        height: u32,
        rgba16: Vec<u16>,
        bit_depth: u8,
        has_alpha: bool,
        color: ColorMetadata,
        media: MediaMetadata,
        resident_bytes: usize,
    ) -> Result<Self, String> {
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or("Picture dimensions overflow")?;
        if rgba16.len() != pixels.checked_mul(4).ok_or("Picture buffer overflow")? {
            return Err("RGBA16 sample count does not match picture dimensions".into());
        }
        let rgba16_bytes = rgba16
            .len()
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or("Picture buffer overflow")?;
        let rgb_len = pixels.checked_mul(3).ok_or("Picture buffer overflow")?;
        let total_frame_bytes = rgba16_bytes
            .checked_add(rgb_len)
            .ok_or("Picture buffer overflow")?;
        let lease = reserve_preview_memory(total_frame_bytes, resident_bytes)?;
        let mut rgb = Vec::new();
        rgb.try_reserve_exact(rgb_len)
            .map_err(|e| format!("Cannot allocate preview: {e}"))?;
        rgb.resize(rgb_len, 0);
        let workers = rgba16_to_rgb8_into(&rgba16, &mut rgb);
        Ok(Self {
            width,
            height,
            rgb,
            rgba16,
            bit_depth,
            has_alpha,
            color,
            media,
            decode: DecodeTelemetry {
                workers,
                peak_bytes: total_frame_bytes,
                chunk_bytes: None,
            },
            memory_lease: Some(lease),
        })
    }

    /// Construct a [`FrameData`] from an already-leased 16-bit RGBA buffer by
    /// atomically expanding its live reservation to cover the 8-bit RGB view.
    #[allow(clippy::too_many_arguments)]
    pub fn from_leased_rgba16(
        width: u32,
        height: u32,
        rgba16: LeasedU16,
        bit_depth: u8,
        has_alpha: bool,
        color: ColorMetadata,
        media: MediaMetadata,
        unreserved_resident: usize,
    ) -> Result<Self, String> {
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or("Picture dimensions overflow")?;
        if rgba16.data.len() != pixels.checked_mul(4).ok_or("Picture buffer overflow")? {
            return Err("RGBA16 sample count does not match picture dimensions".into());
        }
        let rgb_len = pixels.checked_mul(3).ok_or("Picture buffer overflow")?;
        let (rgba16_vec, mut lease) = rgba16.into_parts();
        lease.expand(rgb_len as u64, unreserved_resident as u64)?;
        let mut rgb = Vec::new();
        rgb.try_reserve_exact(rgb_len)
            .map_err(|e| format!("Cannot allocate preview: {e}"))?;
        rgb.resize(rgb_len, 0);
        let workers = rgba16_to_rgb8_into(&rgba16_vec, &mut rgb);
        let retained = rgba16_vec
            .len()
            .saturating_mul(std::mem::size_of::<u16>())
            .saturating_add(rgb.len());
        Ok(Self {
            width,
            height,
            rgb,
            rgba16: rgba16_vec,
            bit_depth,
            has_alpha,
            color,
            media,
            decode: DecodeTelemetry {
                workers,
                peak_bytes: retained,
                chunk_bytes: None,
            },
            memory_lease: Some(lease),
        })
    }

    /// Construct a [`FrameData`] directly from already-validated `rgba16` and `rgb`
    /// buffers produced together without allocating a second RGB copy, reserving
    /// their bytes against the process-wide R16 memory ledger.
    #[allow(clippy::too_many_arguments)]
    pub fn from_rgba16_and_rgb(
        width: u32,
        height: u32,
        rgba16: Vec<u16>,
        rgb: Vec<u8>,
        bit_depth: u8,
        has_alpha: bool,
        color: ColorMetadata,
        media: MediaMetadata,
        decode: DecodeTelemetry,
    ) -> Result<Self, String> {
        let retained = rgba16
            .len()
            .saturating_mul(std::mem::size_of::<u16>())
            .saturating_add(rgb.len());
        let lease = reserve_preview_memory(retained, 0)?;
        Self::from_rgba16_and_rgb_leased(
            width, height, rgba16, rgb, bit_depth, has_alpha, color, media, decode, lease,
        )
    }

    /// Construct a [`FrameData`] directly from already-validated `rgba16` and `rgb`
    /// buffers while transferring ownership of their existing [`HostMemoryLease`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_rgba16_and_rgb_leased(
        width: u32,
        height: u32,
        rgba16: Vec<u16>,
        rgb: Vec<u8>,
        bit_depth: u8,
        has_alpha: bool,
        color: ColorMetadata,
        media: MediaMetadata,
        decode: DecodeTelemetry,
        memory_lease: crate::memory_budget::HostMemoryLease,
    ) -> Result<Self, String> {
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or("Picture dimensions overflow")?;
        if rgba16.len() != pixels.checked_mul(4).ok_or("Picture buffer overflow")? {
            return Err("RGBA16 sample count does not match picture dimensions".into());
        }
        if rgb.len() != pixels.checked_mul(3).ok_or("Picture buffer overflow")? {
            return Err("RGB8 sample count does not match picture dimensions".into());
        }
        let retained = rgba16
            .len()
            .saturating_mul(std::mem::size_of::<u16>())
            .saturating_add(rgb.len());
        Ok(Self {
            width,
            height,
            rgb,
            rgba16,
            bit_depth,
            has_alpha,
            color,
            media,
            decode: DecodeTelemetry {
                workers: decode.workers.max(1),
                peak_bytes: decode.peak_bytes.max(retained),
                chunk_bytes: decode.chunk_bytes,
            },
            memory_lease: Some(memory_lease),
        })
    }

    /// Pack into `0x00RRGGBB` display pixels for [`crate::preview_viewport::PreviewView`],
    /// compositing any source alpha over the viewport backdrop at full 16-bit precision.
    pub fn to_xrgb(&self) -> Vec<u32> {
        self.to_xrgb_composited(false, PREVIEW_BACKDROP_XRGB)
    }

    /// Pack into `0x00RRGGBB` display pixels, compositing any source alpha over either
    /// the 8x8 preview checkerboard (when `checkerboard` is true) or the viewport backdrop.
    pub fn to_xrgb_with_checkerboard(&self, checkerboard: bool) -> Vec<u32> {
        self.to_xrgb_composited(checkerboard, PREVIEW_BACKDROP_XRGB)
    }

    /// Pack into `0x00RRGGBB` display pixels while enforcing the active R16 memory
    /// budget and tying an RAII [`LeasedU32`] reservation to the returned buffer's
    /// full lifetime (uncapped in YOLO).
    pub fn to_xrgb_with_checkerboard_leased(
        &self,
        checkerboard: bool,
        resident_bytes: usize,
    ) -> Result<LeasedU32, String> {
        self.to_xrgb_composited_leased(checkerboard, PREVIEW_BACKDROP_XRGB, resident_bytes)
    }

    /// Pack into `0x00RRGGBB` display pixels with 16-bit Porter-Duff Source-Over
    /// alpha compositing, reserving atomically BEFORE allocation and transferring
    /// the live reservation for the output buffer into the returned [`LeasedU32`].
    pub fn to_xrgb_composited_leased(
        &self,
        checkerboard: bool,
        backdrop: u32,
        resident_bytes: usize,
    ) -> Result<LeasedU32, String> {
        let w = self.width as usize;
        let h = self.height as usize;
        let pixels = w.checked_mul(h).ok_or("Picture dimensions overflow")?;
        let out_bytes = pixels
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or("Picture buffer overflow")?;
        let scratch_bytes = if self.has_alpha {
            w.checked_mul(7)
                .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
                .ok_or("Picture buffer overflow")?
        } else {
            0
        };
        let live = resident_bytes
            .checked_add(self.unreserved_resident_bytes())
            .ok_or("Picture buffer overflow")?;
        let mut xrgb_lease = reserve_preview_memory(
            out_bytes
                .checked_add(scratch_bytes)
                .ok_or("Picture buffer overflow")?,
            live,
        )?;
        let mut out = Vec::new();
        out.try_reserve_exact(pixels)
            .map_err(|e| format!("Cannot allocate preview: {e}"))?;
        if !self.has_alpha {
            for px in self.rgb.chunks_exact(3) {
                out.push(
                    (u32::from(px[0]) << 16) | (u32::from(px[1]) << 8) | u32::from(px[2]),
                );
            }
            return Ok(LeasedU32 {
                data: out,
                lease: xrgb_lease,
            });
        }
        let bg_r = (((backdrop >> 16) & 0xff) as u16) * 257;
        let bg_g = (((backdrop >> 8) & 0xff) as u16) * 257;
        let bg_b = ((backdrop & 0xff) as u16) * 257;
        let mut bg_row = Vec::new();
        bg_row
            .try_reserve_exact(w * 3)
            .map_err(|e| format!("Cannot allocate preview: {e}"))?;
        bg_row.resize(w * 3, 0u16);
        let mut dst_row = Vec::new();
        dst_row
            .try_reserve_exact(w * 4)
            .map_err(|e| format!("Cannot allocate preview: {e}"))?;
        dst_row.resize(w * 4, 0u16);
        for y in 0..h {
            if checkerboard {
                let cy = (y as u32) / PREVIEW_CHECKERBOARD_CELL;
                for x in 0..w {
                    let parity = ((x as u32) / PREVIEW_CHECKERBOARD_CELL + cy) & 1;
                    let c = if parity == 0 {
                        PREVIEW_CHECKERBOARD_DARK16
                    } else {
                        PREVIEW_CHECKERBOARD_LIGHT16
                    };
                    let b = x * 3;
                    bg_row[b] = c;
                    bg_row[b + 1] = c;
                    bg_row[b + 2] = c;
                }
            } else {
                for x in 0..w {
                    let b = x * 3;
                    bg_row[b] = bg_r;
                    bg_row[b + 1] = bg_g;
                    bg_row[b + 2] = bg_b;
                }
            }
            let src_row = &self.rgba16[y * w * 4..(y + 1) * w * 4];
            composite_over_opaque_bg_rgba16(src_row, &bg_row, &mut dst_row, true);
            for px in dst_row.chunks_exact(4) {
                let r = u32::from(narrow_u16_to_u8(px[0]));
                let g = u32::from(narrow_u16_to_u8(px[1]));
                let b = u32::from(narrow_u16_to_u8(px[2]));
                out.push((r << 16) | (g << 8) | b);
            }
        }
        drop(bg_row);
        drop(dst_row);
        xrgb_lease.shrink(out_bytes as u64);
        Ok(LeasedU32 {
            data: out,
            lease: xrgb_lease,
        })
    }

    /// Pack into `0x00RRGGBB` display pixels while enforcing the active R16 memory
    /// budget across `resident_bytes`, this frame's retained buffers, and the output
    /// XRGB allocation (uncapped in YOLO).
    pub fn to_xrgb_with_checkerboard_within_budget(
        &self,
        checkerboard: bool,
        resident_bytes: usize,
    ) -> Result<Vec<u32>, String> {
        self.to_xrgb_with_checkerboard_leased(checkerboard, resident_bytes)
            .map(|buf| buf.into_parts().0)
    }

    /// Pack into `0x00RRGGBB` display pixels with 16-bit Porter-Duff Source-Over
    /// alpha compositing while checking the active R16 memory budget before allocating.
    pub fn to_xrgb_composited_within_budget(
        &self,
        checkerboard: bool,
        backdrop: u32,
        resident_bytes: usize,
    ) -> Result<Vec<u32>, String> {
        self.to_xrgb_composited_leased(checkerboard, backdrop, resident_bytes)
            .map(|buf| buf.into_parts().0)
    }

    /// Pack into `0x00RRGGBB` display pixels with 16-bit Porter-Duff Source-Over
    /// alpha compositing over either the 8x8 checkerboard or an opaque `0x00RRGGBB` backdrop.
    pub fn to_xrgb_composited(&self, checkerboard: bool, backdrop: u32) -> Vec<u32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let mut out = Vec::with_capacity(w * h);
        if !self.has_alpha {
            for px in self.rgb.chunks_exact(3) {
                out.push(
                    (u32::from(px[0]) << 16) | (u32::from(px[1]) << 8) | u32::from(px[2]),
                );
            }
            return out;
        }
        let bg_r = (((backdrop >> 16) & 0xff) as u16) * 257;
        let bg_g = (((backdrop >> 8) & 0xff) as u16) * 257;
        let bg_b = ((backdrop & 0xff) as u16) * 257;
        let mut bg_row = vec![0u16; w * 3];
        let mut dst_row = vec![0u16; w * 4];
        for y in 0..h {
            if checkerboard {
                let cy = (y as u32) / PREVIEW_CHECKERBOARD_CELL;
                for x in 0..w {
                    let parity = ((x as u32) / PREVIEW_CHECKERBOARD_CELL + cy) & 1;
                    let c = if parity == 0 {
                        PREVIEW_CHECKERBOARD_DARK16
                    } else {
                        PREVIEW_CHECKERBOARD_LIGHT16
                    };
                    let b = x * 3;
                    bg_row[b] = c;
                    bg_row[b + 1] = c;
                    bg_row[b + 2] = c;
                }
            } else {
                for x in 0..w {
                    let b = x * 3;
                    bg_row[b] = bg_r;
                    bg_row[b + 1] = bg_g;
                    bg_row[b + 2] = bg_b;
                }
            }
            let src_row = &self.rgba16[y * w * 4..(y + 1) * w * 4];
            composite_over_opaque_bg_rgba16(src_row, &bg_row, &mut dst_row, true);
            for px in dst_row.chunks_exact(4) {
                let r = u32::from(narrow_u16_to_u8(px[0]));
                let g = u32::from(narrow_u16_to_u8(px[1]));
                let b = u32::from(narrow_u16_to_u8(px[2]));
                out.push((r << 16) | (g << 8) | b);
            }
        }
        out
    }

    /// Narrow 16-bit RGBA samples to 8-bit RGBA with exact rounding.
    pub fn to_rgba8(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.rgba16.len());
        for &s in &self.rgba16 {
            out.push(narrow_u16_to_u8(s));
        }
        out
    }

    /// Lift into a 16-bit planar [`crate::color_scopes::Frame`] without narrowing,
    /// holding an RAII R16 reservation for the planar buffers until the returned
    /// lease is dropped.
    pub fn to_scopes_frame_leased(
        &self,
    ) -> Result<(crate::color_scopes::Frame, crate::memory_budget::HostMemoryLease), String> {
        let count = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or("Picture dimensions overflow")?;
        let planes = if self.has_alpha { 4usize } else { 3usize };
        let scope_bytes = count
            .checked_mul(planes)
            .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
            .ok_or("Scopes buffer overflow")?;
        let scope_lease = reserve_preview_memory(scope_bytes, self.unreserved_resident_bytes())?;
        let mut red = Vec::new();
        let mut green = Vec::new();
        let mut blue = Vec::new();
        red.try_reserve_exact(count)
            .map_err(|e| format!("Cannot allocate preview scopes: {e}"))?;
        green
            .try_reserve_exact(count)
            .map_err(|e| format!("Cannot allocate preview scopes: {e}"))?;
        blue.try_reserve_exact(count)
            .map_err(|e| format!("Cannot allocate preview scopes: {e}"))?;
        for px in self.rgba16.chunks_exact(4) {
            red.push(px[0]);
            green.push(px[1]);
            blue.push(px[2]);
        }
        let alpha = if self.has_alpha {
            let mut a = Vec::new();
            a.try_reserve_exact(count)
                .map_err(|e| format!("Cannot allocate preview scopes: {e}"))?;
            for px in self.rgba16.chunks_exact(4) {
                a.push(px[3]);
            }
            Some(a)
        } else {
            None
        };
        let primaries = match self.color.primaries.as_str() {
            "bt2020" => Some(9),
            "display_p3" => Some(12),
            "bt601" => Some(6),
            "bt709" | "srgb" => Some(1),
            _ => None,
        };
        let transfer = match self.color.transfer.as_str() {
            "pq" => Some(16),
            "hlg" => Some(18),
            "srgb" => Some(13),
            "linear" => Some(8),
            "bt601" => Some(6),
            "bt709" => Some(1),
            _ => None,
        };
        let matrix = match self.color.matrix.as_str() {
            "bt2020nc" => Some(9),
            "bt601" => Some(6),
            "rgb" => Some(0),
            "bt709" => Some(1),
            _ => None,
        };
        Ok((
            crate::color_scopes::Frame {
                width: self.width as usize,
                height: self.height as usize,
                red,
                green,
                blue,
                depth: self.bit_depth.max(8),
                alpha,
                primaries,
                transfer,
                matrix,
            },
            scope_lease,
        ))
    }

    /// Lift into a 16-bit planar [`crate::color_scopes::Frame`] without narrowing,
    /// enforcing the active R16 memory budget across this frame and the planar copy.
    pub fn to_scopes_frame(&self) -> Result<crate::color_scopes::Frame, String> {
        self.to_scopes_frame_leased().map(|(frame, _lease)| frame)
    }
}

/// Split one mutable slice of `pixels * stride` elements across the shared bounded
/// multicore CPU pool, returning the measured count of distinct worker threads.
fn parallel_chunks_1<E: Send>(
    out: &mut [E],
    stride: usize,
    work: impl Fn(usize, &mut [E]) + Sync,
) -> usize {
    if stride == 0 || out.is_empty() {
        return 1;
    }
    let pixels = out.len() / stride;
    if pixels == 0 {
        return 1;
    }
    let pool_threads = crate::media_pipeline::compute::pool_workers();
    let tasks = pool_threads.min(pixels).max(1);
    if tasks <= 1 {
        work(0, out);
        return 1;
    }
    let chunk_px = pixels.div_ceil(tasks);
    let bands: Vec<_> = out
        .chunks_mut(chunk_px * stride)
        .map(std::sync::Mutex::new)
        .collect();
    let actual_tasks = bands.len();
    let threads =
        std::sync::Mutex::new(Vec::<std::thread::ThreadId>::with_capacity(actual_tasks));
    crate::media_pipeline::compute::parallel_for(actual_tasks, |i| {
        let tid = std::thread::current().id();
        {
            let mut seen = threads.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.contains(&tid) {
                seen.push(tid);
            }
        }
        let mut band = bands[i].lock().unwrap_or_else(|e| e.into_inner());
        work(i * chunk_px, *band);
    });
    threads
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
        .len()
        .max(1)
}

/// Split two aligned mutable slices of `pixels * stride_a` and `pixels * stride_b`
/// elements across the shared bounded multicore CPU pool, returning the measured
/// count of distinct worker threads.
fn parallel_chunks_2<A: Send, B: Send>(
    out_a: &mut [A],
    stride_a: usize,
    out_b: &mut [B],
    stride_b: usize,
    work: impl Fn(usize, &mut [A], &mut [B]) + Sync,
) -> usize {
    if stride_a == 0 || stride_b == 0 || out_a.is_empty() || out_b.is_empty() {
        return 1;
    }
    let pixels = (out_a.len() / stride_a).min(out_b.len() / stride_b);
    if pixels == 0 {
        return 1;
    }
    let pool_threads = crate::media_pipeline::compute::pool_workers();
    let tasks = pool_threads.min(pixels).max(1);
    if tasks <= 1 {
        work(0, out_a, out_b);
        return 1;
    }
    let chunk_px = pixels.div_ceil(tasks);
    let bands: Vec<_> = out_a
        .chunks_mut(chunk_px * stride_a)
        .zip(out_b.chunks_mut(chunk_px * stride_b))
        .map(std::sync::Mutex::new)
        .collect();
    let actual_tasks = bands.len();
    let threads =
        std::sync::Mutex::new(Vec::<std::thread::ThreadId>::with_capacity(actual_tasks));
    crate::media_pipeline::compute::parallel_for(actual_tasks, |i| {
        let tid = std::thread::current().id();
        {
            let mut seen = threads.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.contains(&tid) {
                seen.push(tid);
            }
        }
        let mut pair = bands[i].lock().unwrap_or_else(|e| e.into_inner());
        let (a, b) = &mut *pair;
        work(i * chunk_px, a, b);
    });
    threads
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
        .len()
        .max(1)
}

/// Narrow 16-bit RGBA samples into an existing 8-bit RGB buffer in parallel across
/// the bounded multicore CPU pool, returning the actual distinct worker count.
pub fn rgba16_to_rgb8_into(rgba16: &[u16], rgb: &mut [u8]) -> usize {
    let pixels = (rgba16.len() / 4).min(rgb.len() / 3);
    if pixels == 0 {
        return 1;
    }
    parallel_chunks_1(&mut rgb[..pixels * 3], 3, |start_px, dst_band| {
        let count = dst_band.len() / 3;
        let src_band = &rgba16[start_px * 4..(start_px + count) * 4];
        for (src, dst) in src_band.chunks_exact(4).zip(dst_band.chunks_exact_mut(3)) {
            dst[0] = narrow_u16_to_u8(src[0]);
            dst[1] = narrow_u16_to_u8(src[1]);
            dst[2] = narrow_u16_to_u8(src[2]);
        }
    })
}

/// Narrow 16-bit RGBA samples into a newly allocated 8-bit RGB buffer while
/// enforcing the active R16 memory budget (including `resident_bytes`). Returns
/// `(rgb, actual_workers)`.
pub fn rgba16_to_rgb8_within_budget(
    rgba16: &[u16],
    resident_bytes: usize,
) -> Result<(Vec<u8>, usize), String> {
    let pixels = rgba16.len() / 4;
    let rgb_len = pixels.checked_mul(3).ok_or("Picture buffer overflow")?;
    let mut rgb = checked_byte_buffer(rgb_len, resident_bytes)?;
    let workers = rgba16_to_rgb8_into(rgba16, &mut rgb);
    Ok((rgb, workers))
}

/// Narrow 16-bit RGBA samples into an 8-bit RGB buffer across the multicore CPU pool.
pub fn rgba16_to_rgb8(rgba16: &[u16]) -> Vec<u8> {
    let pixels = rgba16.len() / 4;
    let mut rgb = vec![0u8; pixels * 3];
    let _ = rgba16_to_rgb8_into(rgba16, &mut rgb);
    rgb
}

/// Format a frame index and exact rational fps as SMPTE timecode (`HH:MM:SS:FF`,
/// or `HH:MM:SS;FF` for drop-frame 29.97 / 59.94 fps).
pub fn format_smpte_timecode(frame_index: u64, fps: (u32, u32)) -> String {
    let cadence = Cadence::from_parts(fps.0, fps.1);
    let drop_frame = (fps.0 == 30_000 && fps.1 == 1_001) || (fps.0 == 60_000 && fps.1 == 1_001);
    let nominal = cadence.hertz().round().max(1.0) as u64;
    let total_frames = if drop_frame {
        let drop_frames = if nominal == 60 { 4u64 } else { 2u64 };
        let frames_per_min = nominal * 60 - drop_frames;
        let frames_per_10min = frames_per_min * 10 + drop_frames;
        let d = frame_index / frames_per_10min;
        let m = frame_index % frames_per_10min;
        let extra = if m >= drop_frames {
            drop_frames * ((m - drop_frames) / frames_per_min)
        } else {
            0
        };
        frame_index + drop_frames * 9 * d + extra
    } else {
        frame_index
    };
    let ff = total_frames % nominal;
    let total_secs = total_frames / nominal;
    let ss = total_secs % 60;
    let total_mins = total_secs / 60;
    let mm = total_mins % 60;
    let hh = (total_mins / 60) % 24;
    let sep = if drop_frame { ';' } else { ':' };
    format!("{hh:02}:{mm:02}:{ss:02}{sep}{ff:02}")
}

/// Validate SMPTE timecode syntax (`HH:MM:SS:FF` or `HH:MM:SS;FF`) before source
/// frame rate metadata is loaded, without assuming a hard-coded 24 fps ceiling.
pub fn validate_smpte_timecode_syntax(text: &str) -> Result<(u64, u64, u64, u64, bool), String> {
    let trimmed = text.trim();
    let (head, ff_str, drop) = if let Some((h, f)) = trimmed.rsplit_once(';') {
        if h.contains(';') {
            return Err(format!(
                "Invalid timecode {text:?}: expected HH:MM:SS:FF or HH:MM:SS;FF"
            ));
        }
        (h, f, true)
    } else if let Some((h, f)) = trimmed.rsplit_once(':') {
        (h, f, false)
    } else {
        return Err(format!(
            "Invalid timecode {text:?}: expected HH:MM:SS:FF or HH:MM:SS;FF"
        ));
    };
    let hms: Vec<&str> = head.split(':').collect();
    if hms.len() != 3 {
        return Err(format!(
            "Invalid timecode {text:?}: expected HH:MM:SS:FF or HH:MM:SS;FF"
        ));
    }
    let parse_component = |raw: &str, label: &str| -> Result<u64, String> {
        if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("Invalid {label} in timecode {text:?}"));
        }
        raw.parse::<u64>()
            .map_err(|_| format!("Invalid {label} in timecode {text:?}"))
    };
    let hh = parse_component(hms[0], "hours")?;
    let mm = parse_component(hms[1], "minutes")?;
    let ss = parse_component(hms[2], "seconds")?;
    let ff = parse_component(ff_str, "frames")?;
    if mm >= 60 || ss >= 60 {
        return Err(format!(
            "Timecode {text:?} has out-of-range minutes or seconds"
        ));
    }
    Ok((hh, mm, ss, ff, drop))
}

/// Parse a SMPTE timecode (`HH:MM:SS:FF` or `HH:MM:SS;FF`) into a zero-based frame index
/// against the exact source cadence `fps`.
pub fn parse_smpte_timecode(text: &str, fps: (u32, u32)) -> Result<u64, String> {
    let (hh, mm, ss, ff, drop) = validate_smpte_timecode_syntax(text)?;
    let cadence = Cadence::from_parts(fps.0, fps.1);
    let nominal = cadence.hertz().round().max(1.0) as u64;
    if ff >= nominal {
        return Err(format!(
            "Timecode {text:?} is out of range for {nominal} fps"
        ));
    }
    if drop && nominal != 30 && nominal != 60 {
        return Err(format!(
            "Drop-frame timecode {text:?} is only valid for 29.97 or 59.94 fps sources (got {nominal} fps)"
        ));
    }
    let total_mins = hh * 60 + mm;
    let mut frames = (total_mins * 60 + ss) * nominal + ff;
    if drop && (nominal == 30 || nominal == 60) {
        let drop_count = if nominal == 60 { 4u64 } else { 2u64 };
        if mm % 10 != 0 && ss == 0 && ff < drop_count {
            return Err(format!(
                "Drop-frame timecode {text:?} names a dropped frame at {nominal} fps"
            ));
        }
        let skipped = drop_count * (total_mins - total_mins / 10);
        frames = frames.saturating_sub(skipped);
    }
    Ok(frames)
}

/// Return the active R16 headroom remaining after subtracting `resident_bytes`,
/// or `None` when R16 YOLO mode lifts software memory budget ceilings.
pub fn active_preview_headroom(resident_bytes: usize) -> Result<Option<u64>, String> {
    let budget = crate::memory_budget::shared_status();
    if budget.mode.is_yolo() {
        return Ok(None);
    }
    let res = resident_bytes as u64;
    if res > budget.headroom_system {
        return Err(format!(
            "Preview needs {resident_bytes} bytes, exceeding the available memory budget ({} bytes in {} mode)",
            budget.headroom_system,
            budget.mode.label()
        ));
    }
    Ok(Some(budget.headroom_system - res))
}

/// Atomically verify and reserve `bytes` in the process-wide shared R16 memory
/// ledger, accounting for `unreserved_resident` caller-held bytes plus every
/// concurrent live reservation. The reservation is released automatically when
/// the returned [`crate::memory_budget::HostMemoryLease`] is dropped.
pub fn reserve_preview_memory(
    bytes: usize,
    unreserved_resident: usize,
) -> Result<crate::memory_budget::HostMemoryLease, String> {
    crate::memory_budget::reserve_host_memory(bytes as u64, unreserved_resident as u64)
}

/// Owned byte buffer paired with its live RAII R16 memory reservation.
#[derive(Debug)]
pub struct LeasedBytes {
    pub data: Vec<u8>,
    lease: crate::memory_budget::HostMemoryLease,
}

impl LeasedBytes {
    pub fn into_parts(self) -> (Vec<u8>, crate::memory_budget::HostMemoryLease) {
        (self.data, self.lease)
    }
}

impl Deref for LeasedBytes {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl DerefMut for LeasedBytes {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

/// Owned `u16` buffer paired with its live RAII R16 memory reservation.
#[derive(Debug)]
pub struct LeasedU16 {
    pub data: Vec<u16>,
    lease: crate::memory_budget::HostMemoryLease,
}

impl LeasedU16 {
    pub fn into_parts(self) -> (Vec<u16>, crate::memory_budget::HostMemoryLease) {
        (self.data, self.lease)
    }
}

impl Deref for LeasedU16 {
    type Target = [u16];
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl DerefMut for LeasedU16 {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

/// Owned `u32` display pixel buffer paired with its live RAII R16 memory reservation.
#[derive(Debug)]
pub struct LeasedU32 {
    pub data: Vec<u32>,
    lease: crate::memory_budget::HostMemoryLease,
}

impl LeasedU32 {
    pub fn into_parts(self) -> (Vec<u32>, crate::memory_budget::HostMemoryLease) {
        (self.data, self.lease)
    }

    pub fn from_parts(data: Vec<u32>, lease: crate::memory_budget::HostMemoryLease) -> Self {
        Self { data, lease }
    }

    pub fn retained_bytes(&self) -> usize {
        self.data.len().saturating_mul(std::mem::size_of::<u32>())
    }

    pub fn leased_bytes(&self) -> usize {
        self.lease.bytes() as usize
    }

    /// Clone this XRGB buffer while atomically reserving its bytes against the
    /// active R16 memory budget BEFORE allocating (uncapped in YOLO).
    pub fn try_clone(&self, unreserved_resident: usize) -> Result<Self, String> {
        let bytes = self.retained_bytes();
        let lease = reserve_preview_memory(bytes, unreserved_resident)?;
        let mut data = Vec::new();
        data.try_reserve_exact(self.data.len())
            .map_err(|e| format!("Cannot allocate preview: {e}"))?;
        data.extend_from_slice(&self.data);
        Ok(Self { data, lease })
    }
}

impl Deref for LeasedU32 {
    type Target = [u32];
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl DerefMut for LeasedU32 {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

/// Reserve `len * 4` bytes in the shared R16 ledger and allocate a `Vec<u32>`
/// with exact capacity `len` backed by an RAII lease.
pub fn reserve_u32_capacity(
    len: usize,
    unreserved_resident: usize,
) -> Result<LeasedU32, String> {
    let byte_len = len
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or("Picture size overflow")?;
    let lease = reserve_preview_memory(byte_len, unreserved_resident)?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| format!("Cannot allocate preview: {e}"))?;
    Ok(LeasedU32 { data, lease })
}

/// Reserve `len * 4` bytes in the shared R16 ledger and allocate a zeroed
/// `u32` buffer backed by an RAII lease.
pub fn reserve_u32_buffer(
    len: usize,
    unreserved_resident: usize,
) -> Result<LeasedU32, String> {
    let mut buf = reserve_u32_capacity(len, unreserved_resident)?;
    buf.data.resize(len, 0);
    Ok(buf)
}

/// Reserve `len` bytes in the shared R16 ledger and allocate a zeroed byte buffer
/// backed by an RAII lease.
pub fn reserve_byte_buffer(
    len: usize,
    unreserved_resident: usize,
) -> Result<LeasedBytes, String> {
    let lease = reserve_preview_memory(len, unreserved_resident)?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| format!("Cannot allocate preview: {e}"))?;
    data.resize(len, 0);
    Ok(LeasedBytes { data, lease })
}

/// Reserve `samples * 2` bytes in the shared R16 ledger and allocate a zeroed
/// `u16` buffer backed by an RAII lease.
pub fn reserve_u16_buffer(
    samples: usize,
    unreserved_resident: usize,
) -> Result<LeasedU16, String> {
    let byte_len = samples
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or("Picture size overflow")?;
    let lease = reserve_preview_memory(byte_len, unreserved_resident)?;
    let mut data = Vec::new();
    data.try_reserve_exact(samples)
        .map_err(|e| format!("Cannot allocate preview: {e}"))?;
    data.resize(samples, 0);
    Ok(LeasedU16 { data, lease })
}

/// Read an entire file into a [`LeasedBytes`] buffer backed by an RAII R16
/// reservation so concurrent previews cannot exceed the configured ceiling.
pub fn reserve_file_within_budget(
    path: &Path,
    unreserved_resident: usize,
) -> Result<LeasedBytes, String> {
    let io_error = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut file = std::fs::File::open(path).map_err(io_error)?;
    let meta = file.metadata().map_err(io_error)?;
    let len = usize::try_from(meta.len())
        .map_err(|_| format!("{}: file is too large for memory", path.display()))?;
    let mut bytes = reserve_byte_buffer(len, unreserved_resident)?;
    file.read_exact(&mut bytes).map_err(io_error)?;
    Ok(bytes)
}

/// Check that `bytes` plus `resident` fits inside the active R16 headroom without allocating.
pub fn check_preview_allocation(bytes: usize, resident: usize) -> Result<(), String> {
    let needed = (bytes as u64)
        .checked_add(resident as u64)
        .ok_or("Picture size overflow")?;
    let budget = crate::memory_budget::shared_status();
    if !budget.mode.is_yolo() && needed > budget.headroom_system {
        return Err(format!(
            "Preview needs {needed} bytes, exceeding the available memory budget ({} bytes in {} mode)",
            budget.headroom_system,
            budget.mode.label()
        ));
    }
    Ok(())
}

fn read_mp4_sample_budgeted(
    file: &mut std::fs::File,
    track: &mp4::Mp4Track,
    sample_idx: usize,
    resident_bytes: usize,
) -> Result<Vec<u8>, String> {
    let sample_len = track
        .sizes
        .get(sample_idx)
        .copied()
        .ok_or("MP4 sample index out of range")? as usize;
    check_preview_allocation(sample_len, resident_bytes)?;
    mp4::read_sample(file, track, sample_idx)
}

/// Check R16 memory budget before allocating a byte buffer.
pub fn checked_byte_buffer(len: usize, resident: usize) -> Result<Vec<u8>, String> {
    let needed = len.checked_add(resident).ok_or("Picture size overflow")?;
    let budget = crate::memory_budget::shared_status();
    if !budget.mode.is_yolo() && needed as u64 > budget.headroom_system {
        return Err(format!(
            "Preview needs {needed} bytes, exceeding the available memory budget"
        ));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|e| format!("Cannot allocate preview: {e}"))?;
    bytes.resize(len, 0);
    Ok(bytes)
}

/// Read an entire file into memory ONLY after verifying its size against the active
/// R16 resident memory ceiling (Standard = 50% usable RAM, Performance, YOLO).
pub fn read_file_within_budget(path: &Path, resident_bytes: usize) -> Result<Vec<u8>, String> {
    let io_error = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut file = std::fs::File::open(path).map_err(io_error)?;
    let meta = file.metadata().map_err(io_error)?;
    let len = usize::try_from(meta.len())
        .map_err(|_| format!("{}: file is too large for memory", path.display()))?;
    let mut bytes = checked_byte_buffer(len, resident_bytes)?;
    file.read_exact(&mut bytes).map_err(io_error)?;
    Ok(bytes)
}

/// Check R16 memory budget before allocating a `u16` RGBA buffer.
pub fn checked_u16_buffer(samples: usize, resident_bytes: usize) -> Result<Vec<u16>, String> {
    let byte_len = samples
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or("Picture size overflow")?;
    let needed = byte_len
        .checked_add(resident_bytes)
        .ok_or("Picture size overflow")?;
    let budget = crate::memory_budget::shared_status();
    if !budget.mode.is_yolo() && needed as u64 > budget.headroom_system {
        return Err(format!(
            "Preview needs {needed} bytes, exceeding the available memory budget"
        ));
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(samples)
        .map_err(|e| format!("Cannot allocate preview: {e}"))?;
    buf.resize(samples, 0);
    Ok(buf)
}

/// Read per-frame presentation timestamps in milliseconds in display order when
/// the media container carries a frame timestamp index (such as MP4/MOV
/// `stts`/`ctts` or Matroska/WebM block timestamps), without decoding video
/// pixels. Returns `Ok(None)` for containers or stills without a separate
/// timestamp index.
///
/// Every index allocation is accounted for against the process-wide R16
/// resident-memory ledger before it is made: the caller-held `resident_bytes`
/// are checked against the measured headroom first, container parse tables
/// (`mp4_reader` `moov`/`stts`/`stsz`/`ctts` or `mkv_reader` headers and
/// packet indices) are reserved while they parse, and the display-order and
/// millisecond indices are reserved via [`crate::memory_budget::AccountedVec`]
/// before they are allocated. Temporary parse and display-order leases release
/// before return, while the returned [`crate::memory_budget::AccountedVec`]
/// keeps its `preview_media_io:timestamp_index` [`crate::memory_budget::BudgetLease`]
/// pinned in the shared ledger for the entire resident lifetime of the
/// timestamp vector, releasing automatically on drop (and on every error or
/// cancellation path). Standard mode holds the index within half of the
/// measured memory, Performance mode within the configured budget, and YOLO
/// mode lifts the ceiling without an artificial cap.
pub fn read_source_frame_timestamps_ms(
    path: &Path,
    resident_bytes: usize,
) -> Result<Option<crate::memory_budget::AccountedVec<u64>>, String> {
    let kind = match source::detect(path) {
        Ok(kind) => kind,
        Err(_) => return Ok(None),
    };
    match kind {
        SourceKind::Mp4 => {
            // The bytes the caller already holds without a lease must fit the
            // active budget before any timestamp-index memory is reserved;
            // YOLO mode lifts the ceiling and returns `None`.
            let _headroom = active_preview_headroom(resident_bytes)?;
            let yolo = crate::memory_budget::effective_config().mode.is_yolo();
            let caller_resident = crate::memory_budget::BudgetLease::reserve(
                "preview_media_io:timestamp_caller_resident",
                resident_bytes as u64,
                yolo,
            )?;
            // The `moov` buffer and every per-sample table that feeds the
            // timestamp index are reserved in the shared ledger while they
            // parse; the leases release when the parse drops on success, on
            // error, or on cancellation alike.
            let budgeted = mp4::read_tracks_budgeted(path, yolo)?;
            let Some(video) = budgeted.tracks().iter().find(|t| t.is_video()) else {
                return Ok(None);
            };
            if video.sizes.is_empty() || video.timescale == 0 {
                return Ok(None);
            }
            let sample_delta = video.sample_delta.max(1);
            let frame_count = video.sizes.len();
            let timescale = video.timescale;
            // Reserve the display-order index before allocating it; the
            // ledger reservation grows with every entry and releases on drop.
            let mut order = crate::memory_budget::AccountedVec::try_with_exact_capacity(
                frame_count,
                "preview_media_io:timestamp_order",
                "MP4 presentation timestamp display-order index",
                yolo,
            )?;
            let mut dts = 0i128;
            for i in 0..frame_count {
                let cto = i128::from(video.composition_offsets.get(i).copied().unwrap_or(0));
                order.push((dts + cto, i))?;
                let dur = video
                    .sample_durations
                    .get(i)
                    .copied()
                    .unwrap_or(sample_delta)
                    .max(1);
                dts += i128::from(dur);
            }
            order.sort_unstable_by_key(|&(pts, idx)| (pts, idx));
            let min_pts = order.first().map(|&(p, _)| p).unwrap_or(0);
            // Reserve the millisecond timestamp index before allocating it;
            // its `BudgetLease` stays alive inside the returned `AccountedVec`
            // for as long as the caller holds the vector resident.
            let mut timestamps = crate::memory_budget::AccountedVec::try_with_exact_capacity(
                frame_count,
                "preview_media_io:timestamp_index",
                "MP4 presentation timestamp index",
                yolo,
            )?;
            for &(pts, _) in order.iter() {
                let rel = (pts - min_pts).max(0) as u128;
                let ms = rel
                    .checked_mul(1000)
                    .map(|v| v / u128::from(timescale))
                    .and_then(|v| u64::try_from(v).ok())
                    .ok_or("MP4 presentation timestamp overflows 64-bit milliseconds")?;
                timestamps.push(ms)?;
            }
            // Release temporary display-order, parse, and caller-resident
            // reservations; `timestamps` keeps its own `BudgetLease` alive
            // until the caller drops it.
            drop(order);
            drop(budgeted);
            drop(caller_resident);
            Ok(Some(timestamps))
        }
        SourceKind::Matroska => {
            let _headroom = active_preview_headroom(resident_bytes)?;
            let yolo = crate::memory_budget::effective_config().mode.is_yolo();
            let caller_resident = crate::memory_budget::BudgetLease::reserve(
                "preview_media_io:timestamp_caller_resident",
                resident_bytes as u64,
                yolo,
            )?;
            let Some(budgeted) = mkv::index_mkv_video_streaming_budgeted(path, yolo)? else {
                return Ok(None);
            };
            let packets = &budgeted.track().packets;
            if packets.is_empty() {
                return Ok(None);
            }
            let frame_count = packets.len();
            let has_reordered_pts = packets
                .windows(2)
                .any(|w| w[1].timestamp_ms < w[0].timestamp_ms);
            let mut order = crate::memory_budget::AccountedVec::try_with_exact_capacity(
                frame_count,
                "preview_media_io:timestamp_order",
                "Matroska presentation timestamp display-order index",
                yolo,
            )?;
            for (idx, p) in packets.iter().enumerate() {
                order.push((p.timestamp_ms, idx))?;
            }
            if has_reordered_pts {
                order.sort_unstable_by_key(|&(pts, idx)| (pts, idx));
            }
            let mut timestamps = crate::memory_budget::AccountedVec::try_with_exact_capacity(
                frame_count,
                "preview_media_io:timestamp_index",
                "Matroska presentation timestamp index",
                yolo,
            )?;
            for &(pts, _) in order.iter() {
                timestamps.push(pts)?;
            }
            // Release temporary display-order, parse, and caller-resident
            // reservations; `timestamps` keeps its own `BudgetLease` alive
            // until the caller drops it.
            drop(order);
            drop(budgeted);
            drop(caller_resident);
            Ok(Some(timestamps))
        }
        _ => Ok(None),
    }
}

/// Read any supported still image (PNG, PAM, PPM/PGM/PBM/PFM, BMP, JPEG, TIFF,
/// TGA, QOI, GIF, DPX, WebP) or media video/mezzanine/legacy source (MP4/MOV/M4V,
/// MKV/WebM, MPEG-2 PS/VOB/MPG, MPEG-2 TS/M2TS, MPEG-2 ES, IVF, Y4M, AVI, FLV,
/// DISCTAPE1 VHS, ASF/WMV) into full 16-bit RGBA [`FrameData`].
pub fn read_source_frame(
    path: &Path,
    selector: &FrameSelector,
    resident_bytes: usize,
) -> Result<FrameData, String> {
    read_source_frame_with_chunk(path, selector, resident_bytes, None)
}

/// Read any supported preview source frame with an optional per-request
/// streaming decode I/O chunk size override in bytes (`0` = automatic headroom
/// sizing; YOLO mode lifts software chunk caps).
pub fn read_source_frame_with_chunk(
    path: &Path,
    selector: &FrameSelector,
    resident_bytes: usize,
    decode_chunk_bytes: Option<usize>,
) -> Result<FrameData, String> {
    if let Some(chunk) = decode_chunk_bytes {
        if chunk > 0 && chunk < MIN_PREVIEW_DECODE_CHUNK_BYTES {
            return Err(format!(
                "The decode_chunk_bytes must be 0 (automatic) or at least {MIN_PREVIEW_DECODE_CHUNK_BYTES} bytes, got {chunk}"
            ));
        }
    }
    let io_error = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut file = std::fs::File::open(path).map_err(io_error)?;
    let metadata = file.metadata().map_err(io_error)?;
    if !metadata.is_file() {
        return Err(format!("Expected a media or picture file at {}", path.display()));
    }
    let mut magic = [0u8; 16];
    let head_len = file.read(&mut magic).map_err(io_error)?;
    drop(file);

    // Still image magic signatures (zero extension trust, content-first).
    if head_len >= 8 && magic[..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        return read_png(path, resident_bytes);
    }
    if head_len >= 2 && &magic[..2] == b"P7" {
        return read_pam(path, resident_bytes);
    }
    if head_len >= 2 && &magic[..2] == b"P6" {
        return read_ppm(path, resident_bytes, decode_chunk_bytes);
    }
    if head_len >= 2
        && matches!(
            &magic[..2],
            b"P1" | b"P2" | b"P3" | b"P4" | b"P5" | b"PF" | b"Pf"
        )
    {
        let bytes = reserve_file_within_budget(path, resident_bytes)?;
        let file_len = bytes.len();
        let mut frame = crate::preview_stills::decode_pnm_or_pfm_bytes(&bytes, resident_bytes)?;
        drop(bytes);
        frame.decode.peak_bytes = frame
            .decode
            .peak_bytes
            .max(frame.retained_bytes().saturating_add(file_len));
        return Ok(frame);
    }
    if head_len >= 2 && &magic[..2] == b"BM" {
        return read_bmp(path, resident_bytes);
    }
    if head_len >= 3 && magic[0] == 0xFF && magic[1] == 0xD8 && magic[2] == 0xFF {
        let bytes = reserve_file_within_budget(path, resident_bytes)?;
        let file_len = bytes.len();
        let mut frame = crate::preview_stills::decode_jpeg_bytes(&bytes, resident_bytes)?;
        drop(bytes);
        frame.decode.peak_bytes = frame
            .decode
            .peak_bytes
            .max(frame.retained_bytes().saturating_add(file_len));
        return Ok(frame);
    }
    if head_len >= 4
        && ((&magic[0..2] == b"II"
            && matches!(u16::from_le_bytes([magic[2], magic[3]]), 42 | 43))
            || (&magic[0..2] == b"MM"
                && matches!(u16::from_be_bytes([magic[2], magic[3]]), 42 | 43)))
    {
        let bytes = reserve_file_within_budget(path, resident_bytes)?;
        let file_len = bytes.len();
        let mut frame = crate::preview_stills::decode_tiff_bytes(&bytes, resident_bytes)?;
        drop(bytes);
        frame.decode.peak_bytes = frame
            .decode
            .peak_bytes
            .max(frame.retained_bytes().saturating_add(file_len));
        return Ok(frame);
    }
    if head_len >= 4 && &magic[0..4] == b"qoif" {
        let bytes = reserve_file_within_budget(path, resident_bytes)?;
        let file_len = bytes.len();
        let mut frame = crate::preview_stills::decode_qoi_bytes(&bytes, resident_bytes)?;
        drop(bytes);
        frame.decode.peak_bytes = frame
            .decode
            .peak_bytes
            .max(frame.retained_bytes().saturating_add(file_len));
        return Ok(frame);
    }
    if head_len >= 6 && (&magic[0..6] == b"GIF87a" || &magic[0..6] == b"GIF89a") {
        let bytes = reserve_file_within_budget(path, resident_bytes)?;
        let file_len = bytes.len();
        let mut frame = crate::preview_stills::decode_gif_bytes(&bytes, selector, resident_bytes)?;
        drop(bytes);
        frame.decode.peak_bytes = frame
            .decode
            .peak_bytes
            .max(frame.retained_bytes().saturating_add(file_len));
        return Ok(frame);
    }
    if head_len >= 4 && (&magic[0..4] == b"SDPX" || &magic[0..4] == b"XPDS") {
        let bytes = reserve_file_within_budget(path, resident_bytes)?;
        let file_len = bytes.len();
        let mut frame = crate::preview_stills::decode_dpx_bytes(&bytes, resident_bytes)?;
        drop(bytes);
        frame.decode.peak_bytes = frame
            .decode
            .peak_bytes
            .max(frame.retained_bytes().saturating_add(file_len));
        return Ok(frame);
    }
    if head_len >= 12 && &magic[0..4] == b"RIFF" && &magic[8..12] == b"WEBP" {
        let bytes = reserve_file_within_budget(path, resident_bytes)?;
        let file_len = bytes.len();
        let mut frame = crate::preview_stills::decode_webp_bytes(&bytes, resident_bytes)?;
        drop(bytes);
        frame.decode.peak_bytes = frame
            .decode
            .peak_bytes
            .max(frame.retained_bytes().saturating_add(file_len));
        return Ok(frame);
    }
    if head_len >= 4
        && magic[0] == crate::pcx::MANUFACTURER
        && matches!(magic[1], 0 | 2 | 3 | 4 | 5)
        && magic[2] <= 1
        && matches!(magic[3], 1 | 2 | 4 | 8)
    {
        let bytes = reserve_file_within_budget(path, resident_bytes)?;
        let file_len = bytes.len();
        let mut frame = crate::preview_stills::decode_pcx_bytes(&bytes, resident_bytes)?;
        drop(bytes);
        frame.decode.peak_bytes = frame
            .decode
            .peak_bytes
            .max(frame.retained_bytes().saturating_add(file_len));
        return Ok(frame);
    }

    if (head_len >= 10 && &magic[..10] == b"#?RADIANCE")
        || (head_len >= 6 && &magic[..6] == b"#?RGBE")
    {
        return read_hdr(path, resident_bytes);
    }

    // Specialized video / broadcast / VHS container magic signatures.
    if head_len >= 9 && &magic[0..9] == b"DISCTAPE1" {
        return crate::preview_av_codecs::read_disctape_frame(path, selector, resident_bytes);
    }
    if head_len >= 9 && &magic[0..9] == b"YUV4MPEG2" {
        return crate::preview_av_codecs::read_y4m_frame(path, selector, resident_bytes);
    }
    if head_len >= 4 && &magic[0..4] == b"DKIF" {
        return crate::preview_av_codecs::read_ivf_frame(path, selector, resident_bytes);
    }
    if head_len >= 12 && &magic[0..4] == b"RIFF" && &magic[8..12] == b"AVI " {
        return crate::preview_av_codecs::read_avi_frame(path, selector, resident_bytes);
    }
    if head_len >= 3 && &magic[0..3] == b"FLV" {
        return crate::preview_av_codecs::read_flv_frame(path, selector, resident_bytes);
    }
    // Standalone ProRes (`icpf`) or VC-3/DNxHR elementary frame.
    if head_len >= 8 && &magic[4..8] == b"icpf" {
        let bytes = reserve_file_within_budget(path, resident_bytes)?;
        let file_len = bytes.len();
        let dec = crate::mezzanine_codecs::decode_prores_frame_within_budget(&bytes, resident_bytes)?;
        let peak_with_file = dec.rgba16.len().saturating_mul(2).saturating_add(file_len);
        drop(bytes);
        let mut frame = mezzanine_to_frame(dec, "prores", 0, 1, (24, 1), 0, 0, resident_bytes)?;
        frame.decode.peak_bytes = frame.decode.peak_bytes.max(peak_with_file);
        return Ok(frame);
    }
    if crate::media_pipeline::vc3_mezzanine::has_vc3_prefix(&magic[..head_len]) {
        let mut file = std::fs::File::open(path).map_err(io_error)?;
        let index = crate::media_pipeline::vc3_mezzanine::Vc3StreamIndex::read(
            &mut file, false, 0, None,
        )?;
        // An elementary stream has no clock. Use the viewport's standalone
        // playback cadence solely for time seeking and timeline labels.
        let fps = (24, 1);
        let frame = resolve_frame_index(selector, fps, index.len(), None)?;
        let cadence = Cadence::from_parts(fps.0, fps.1);
        let size = index.sample_size(frame);
        check_preview_allocation(size, resident_bytes)?;
        let _sample = crate::memory_budget::BudgetLease::reserve("VC-3 preview packet", size as u64, false)?;
        let bytes = index.sample(&mut file, frame)?;
        let dec = crate::mezzanine_codecs::decode_dnx_frame_within_budget(
            &bytes, resident_bytes.saturating_add(size),
        )?;
        let count = index.len() as u64;
        return mezzanine_to_frame(dec, "vc3", frame as u64, count, fps,
            cadence.time_at(frame as u64), cadence.time_at(count), resident_bytes);
    }
    if head_len >= 5 && magic[0..5] == [0x00, 0x00, 0x02, 0x80, 0x01] {
        let bytes = reserve_file_within_budget(path, resident_bytes)?;
        let file_len = bytes.len();
        let dec = crate::mezzanine_codecs::decode_dnx_frame_within_budget(&bytes, resident_bytes)?;
        let peak_with_file = dec.rgba16.len().saturating_mul(2).saturating_add(file_len);
        drop(bytes);
        let mut frame = mezzanine_to_frame(dec, "dnx", 0, 1, (24, 1), 0, 0, resident_bytes)?;
        frame.decode.peak_bytes = frame.decode.peak_bytes.max(peak_with_file);
        return Ok(frame);
    }

    if let Ok(kind) = source::detect(path) {
        return read_media_frame(path, kind, selector, resident_bytes);
    }
    // Fall back to MP4 probe for .mov/.m4v variants where header layout varies.
    if mp4::read_tracks(path).is_ok() {
        return read_media_frame(path, SourceKind::Mp4, selector, resident_bytes);
    }
    // TGA has no fixed leading magic signature; probe by extension or footer/header structure.
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("tga"))
    {
        let bytes = reserve_file_within_budget(path, resident_bytes)?;
        let file_len = bytes.len();
        let mut frame = crate::preview_stills::decode_tga_bytes(&bytes, resident_bytes)?;
        drop(bytes);
        frame.decode.peak_bytes = frame
            .decode
            .peak_bytes
            .max(frame.retained_bytes().saturating_add(file_len));
        return Ok(frame);
    }
    // Last-resort OS media reader fallback for other OS-supported video formats (WMV/ASF/etc.).
    if let Ok(frame) = crate::preview_av_codecs::decode_via_os_media_reader(
        path,
        selector,
        None,
        "media",
        "os_media",
        resident_bytes,
    ) {
        return Ok(frame);
    }
    Err(format!(
        "{}: unsupported preview source format (expected MP4, MOV, MKV, WebM, AVI, FLV, IVF, Y4M, DISCTAPE1, MPEG-2, TS, PNG, JPEG, TIFF, WebP, GIF, TGA, QOI, DPX, PAM, PNM/PFM, or BMP)",
        path.display()
    ))
}

#[allow(clippy::too_many_arguments)]
fn mezzanine_to_frame(
    dec: crate::mezzanine_codecs::DecodedMezzanineFrame,
    container: &str,
    frame_index: u64,
    frame_count: u64,
    fps: (u32, u32),
    time_ms: u64,
    duration_ms: u64,
    resident_bytes: usize,
) -> Result<FrameData, String> {
    mezzanine_to_frame_with_source_color(
        dec,
        container,
        frame_index,
        frame_count,
        fps,
        time_ms,
        duration_ms,
        resident_bytes,
        None,
        (1, 1),
    )
}

fn preview_color_to_cicp(color: &ColorMetadata) -> crate::time_remap::ColorMetadata {
    let primaries = match color.primaries.as_str() {
        "bt2020" => 9,
        "display_p3" => 12,
        "bt601" => 6,
        _ => 1,
    };
    let transfer_characteristics = match color.transfer.as_str() {
        "pq" => 16,
        "hlg" => 18,
        "linear" => 8,
        "srgb" => 13,
        "bt601" => 6,
        _ => 1,
    };
    let matrix_coefficients = match color.matrix.as_str() {
        "bt2020nc" => 9,
        "bt2020c" => 10,
        "bt601" => 6,
        "rgb" => 0,
        _ => 1,
    };
    crate::time_remap::ColorMetadata {
        primaries,
        transfer_characteristics,
        matrix_coefficients,
        full_range: color.range == "full",
    }
}

#[allow(clippy::too_many_arguments)]
fn mezzanine_to_frame_with_source_color(
    dec: crate::mezzanine_codecs::DecodedMezzanineFrame,
    container: &str,
    frame_index: u64,
    frame_count: u64,
    fps: (u32, u32),
    time_ms: u64,
    duration_ms: u64,
    resident_bytes: usize,
    source_color: Option<&ColorMetadata>,
    par: (u32, u32),
) -> Result<FrameData, String> {
    let primaries = match dec.primaries {
        9 => "bt2020",
        12 => "display_p3",
        5 | 6 => "bt601",
        _ => "bt709",
    };
    let transfer = match dec.transfer {
        16 => "pq",
        18 => "hlg",
        8 => "linear",
        13 => "srgb",
        6 => "bt601",
        _ => "bt709",
    };
    let matrix = match dec.matrix {
        9 => "bt2020nc",
        10 => "bt2020c",
        5 | 6 => "bt601",
        0 => "rgb",
        _ => "bt709",
    };
    let hdr = matches!(transfer, "pq" | "hlg") || primaries == "bt2020" || dec.bit_depth >= 10;
    let color = ColorMetadata {
        space: primaries.to_owned(),
        transfer: transfer.to_owned(),
        primaries: primaries.to_owned(),
        matrix: matrix.to_owned(),
        range: if dec.full_range { "full" } else { "limited" }.to_owned(),
        hdr: source_color.map_or(hdr, |c| c.hdr || hdr),
        content_peak_nits: source_color
            .map(|c| c.content_peak_nits)
            .unwrap_or(if hdr { 1000.0 } else { 100.0 }),
        display_peak_nits: source_color
            .map(|c| c.display_peak_nits)
            .unwrap_or(if hdr { 1000.0 } else { 100.0 }),
        mastering_max_nits: source_color.and_then(|c| c.mastering_max_nits),
        max_cll: source_color.and_then(|c| c.max_cll),
        max_fall: source_color.and_then(|c| c.max_fall),
        target_space: primaries.to_owned(),
        target_transfer: transfer.to_owned(),
        ..Default::default()
    };
    let media = MediaMetadata {
        kind: if frame_count > 1 || container != "prores" && container != "dnx" {
            "video"
        } else {
            "image"
        }
        .to_owned(),
        container: container.to_owned(),
        codec: dec.codec,
        bit_depth: dec.bit_depth,
        channels: if dec.has_alpha { 4 } else { 3 },
        has_alpha: dec.has_alpha,
        frame_index,
        frame_count,
        duration_ms,
        fps,
        pixel_aspect: par,
        time_ms,
        timecode: format_smpte_timecode(frame_index, fps),
        interlaced: dec.interlaced,
    };
    FrameData::from_rgba16_within_budget(
        dec.width,
        dec.height,
        dec.rgba16,
        dec.bit_depth,
        dec.has_alpha,
        color,
        media,
        resident_bytes,
    )
}

/// Decode up to `max_frames` timeline frames of a video source for interactive
/// native viewport scrubbing and frame stepping.
pub fn decode_preview_timeline(
    path: &Path,
    max_frames: usize,
) -> Result<(Picture, ColorMetadata, Vec<(i64, Vec<u32>)>), String> {
    decode_preview_timeline_with_checkerboard(path, max_frames, false)
}

/// Decode up to `max_frames` timeline frames of a video source, compositing any
/// alpha channel over the configured preview checkerboard or backdrop.
pub fn decode_preview_timeline_with_checkerboard(
    path: &Path,
    max_frames: usize,
    checkerboard: bool,
) -> Result<(Picture, ColorMetadata, Vec<(i64, Vec<u32>)>), String> {
    let kind = source::detect(path).or_else(|e| {
        if mp4::read_tracks(path).is_ok() {
            Ok(SourceKind::Mp4)
        } else {
            Err(e)
        }
    })?;
    let prof = profile::profile(path).ok();
    let color = prof
        .as_ref()
        .map(|p| ColorMetadata::from_profile(&p.colour))
        .unwrap_or_default();
    let cap = max_frames.max(1);
    let mut entries = Vec::new();
    let first = read_media_frame(path, kind, &FrameSelector::default(), 0)?;
    let picture = first.media.to_picture(first.width, first.height);
    let total = first.media.frame_count.min(cap as u64) as usize;
    entries.push((
        first.media.time_ms as i64,
        first.to_xrgb_with_checkerboard(checkerboard),
    ));
    for idx in 1..total {
        let sel = FrameSelector {
            frame: Some(idx as u64),
            ..Default::default()
        };
        if let Ok(f) = read_media_frame(path, kind, &sel, 0) {
            entries.push((
                f.media.time_ms as i64,
                f.to_xrgb_with_checkerboard(checkerboard),
            ));
        } else {
            break;
        }
    }
    Ok((picture, color, entries))
}

// ---------------------------------------------------------------------------
// Media pipeline video decoding (MP4/MOV, MKV/WebM, MPEG-2 PS/TS/ES)
// ---------------------------------------------------------------------------

fn resolve_frame_index(
    selector: &FrameSelector,
    fps: (u32, u32),
    frame_count: usize,
    timestamps_ms: Option<&[u64]>,
) -> Result<usize, String> {
    if frame_count == 0 {
        return Err("The media source contains no decodable video frames".into());
    }
    let cadence = Cadence::from_parts(fps.0, fps.1);
    let requested = if let Some(idx) = selector.frame {
        idx
    } else if let Some(tc) = &selector.timecode {
        parse_smpte_timecode(tc, fps)?
    } else if let Some(ms) = selector.time_ms {
        if let Some(times) = timestamps_ms {
            let mut best = 0usize;
            for (i, &t) in times.iter().enumerate() {
                if t <= ms {
                    best = i;
                } else {
                    break;
                }
            }
            best as u64
        } else {
            cadence.frame_at(ms)
        }
    } else {
        0
    };
    if requested as usize >= frame_count {
        return Err(format!(
            "Requested frame {requested} is outside the source range (0..{})",
            frame_count - 1
        ));
    }
    Ok(requested as usize)
}

/// Public crate helper exposing exact YUV420p -> RGBA16 matrix/range conversion.
pub(crate) fn yuv420p_to_rgba16_leased(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    width: usize,
    height: usize,
    color: &ColorMetadata,
    resident_bytes: usize,
) -> Result<LeasedU16, String> {
    let samples = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(4))
        .ok_or("Video frame dimensions overflow")?;
    let mut out = reserve_u16_buffer(samples, resident_bytes)?;
    fill_yuv420p_to_rgba16(y_plane, u_plane, v_plane, width, height, color, &mut out);
    Ok(out)
}

pub(crate) fn yuv420p_to_rgba16_public(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    width: usize,
    height: usize,
    color: &ColorMetadata,
    resident_bytes: usize,
) -> Result<Vec<u16>, String> {
    yuv420p_to_rgba16(y_plane, u_plane, v_plane, width, height, color, resident_bytes)
}

/// Convert YUV420p planes to full 16-bit RGBA using the exact source color matrix
/// (BT.601, BT.709, or BT.2020) and signal range (limited studio TV or full PC).
fn yuv420p_to_rgba16(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    width: usize,
    height: usize,
    color: &ColorMetadata,
    resident_bytes: usize,
) -> Result<Vec<u16>, String> {
    let samples = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(4))
        .ok_or("Video frame dimensions overflow")?;
    let mut out = checked_u16_buffer(samples, resident_bytes)?;
    fill_yuv420p_to_rgba16(y_plane, u_plane, v_plane, width, height, color, &mut out);
    Ok(out)
}

fn fill_yuv420p_to_rgba16(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    width: usize,
    height: usize,
    color: &ColorMetadata,
    out: &mut [u16],
) {
    let (kr, kb) = match color.matrix.as_str() {
        "bt2020nc" | "bt2020" => (0.2627, 0.0593),
        "bt601" => (0.2990, 0.1140),
        _ => (0.2126, 0.0722),
    };
    let kg = 1.0 - kr - kb;
    let range = if color.range == "full" {
        SignalRange::Full
    } else {
        SignalRange::Studio
    };
    let y_black = range.luma_black();
    let y_span = if range == SignalRange::Full {
        1.0
    } else {
        219.0 / 255.0
    };
    let c_span = if range == SignalRange::Full {
        1.0
    } else {
        224.0 / 255.0
    };
    let uv_w = width.div_ceil(2);
    let r_v = 2.0 * (1.0 - kr);
    let b_u = 2.0 * (1.0 - kb);
    let g_u = -2.0 * kb * (1.0 - kb) / kg;
    let g_v = -2.0 * kr * (1.0 - kr) / kg;

    for row in 0..height {
        let y_row = &y_plane[row * width..(row + 1) * width];
        let u_row = &u_plane[(row / 2) * uv_w..(row / 2 + 1) * uv_w];
        let v_row = &v_plane[(row / 2) * uv_w..(row / 2 + 1) * uv_w];
        let dst_row = &mut out[row * width * 4..(row + 1) * width * 4];
        for col in 0..width {
            let yn = ((f64::from(y_row[col]) / 255.0) - y_black) / y_span;
            let un = ((f64::from(u_row[col / 2]) / 255.0) - (128.0 / 255.0)) / c_span;
            let vn = ((f64::from(v_row[col / 2]) / 255.0) - (128.0 / 255.0)) / c_span;
            let r = (yn + r_v * vn).clamp(0.0, 1.0);
            let g = (yn + g_u * un + g_v * vn).clamp(0.0, 1.0);
            let b = (yn + b_u * un).clamp(0.0, 1.0);
            let base = col * 4;
            dst_row[base] = (r * 65_535.0).round() as u16;
            dst_row[base + 1] = (g * 65_535.0).round() as u16;
            dst_row[base + 2] = (b * 65_535.0).round() as u16;
            dst_row[base + 3] = 65_535;
        }
    }
}

fn rgb24_to_rgba16(rgb: &[u8], resident_bytes: usize) -> Result<Vec<u16>, String> {
    let pixels = rgb.len() / 3;
    let mut out = checked_u16_buffer(pixels * 4, resident_bytes)?;
    for (i, px) in rgb.chunks_exact(3).enumerate() {
        let base = i * 4;
        out[base] = u16::from(px[0]) * 257;
        out[base + 1] = u16::from(px[1]) * 257;
        out[base + 2] = u16::from(px[2]) * 257;
        out[base + 3] = 65_535;
    }
    Ok(out)
}

fn bit_depth_from_profile(prof: Option<&Profile>) -> u8 {
    match prof.map(|p| p.format.as_str()) {
        Some(f) if f.contains("16") => 16,
        Some(f) if f.contains("12") => 12,
        Some(f) if f.contains("10") => 10,
        _ => 8,
    }
}

fn read_media_frame(
    path: &Path,
    kind: SourceKind,
    selector: &FrameSelector,
    resident_bytes: usize,
) -> Result<FrameData, String> {
    let prof = profile::profile(path).ok();
    let container_color_explicit = prof.as_ref().is_some_and(|p| {
        p.colour.primaries.is_some()
            || p.colour.transfer.is_some()
            || p.colour.space.is_some()
            || p.colour.range.is_some()
    });
    let color = prof
        .as_ref()
        .map(|p| ColorMetadata::from_profile(&p.colour))
        .unwrap_or_else(|| ColorMetadata {
            space: "bt709".to_owned(),
            transfer: "bt709".to_owned(),
            primaries: "bt709".to_owned(),
            matrix: "bt709".to_owned(),
            range: "limited".to_owned(),
            ..Default::default()
        });
    let bit_depth = bit_depth_from_profile(prof.as_ref());
    let par = prof.as_ref().and_then(|p| p.pixel_aspect).unwrap_or((1, 1));
    let interlaced = prof.as_ref().is_some_and(|p| p.interlaced);

    match kind {
        SourceKind::Mp4 => read_mp4_frame(
            path,
            selector,
            resident_bytes,
            color,
            container_color_explicit,
            bit_depth,
            par,
            interlaced,
        ),
        SourceKind::Matroska => read_mkv_frame(
            path,
            selector,
            resident_bytes,
            color,
            container_color_explicit,
            bit_depth,
            par,
            interlaced,
        ),
        SourceKind::ProgramStream => {
            read_mpeg2_frame(path, true, selector, resident_bytes, color, bit_depth, par, interlaced)
        }
        SourceKind::Mpeg2Elementary => {
            read_mpeg2_frame(path, false, selector, resident_bytes, color, bit_depth, par, interlaced)
        }
        SourceKind::TransportStream => {
            read_transport_frame(path, selector, resident_bytes, color, bit_depth, par, interlaced)
        }
        SourceKind::Avi => crate::preview_av_codecs::read_avi_frame(path, selector, resident_bytes),
        SourceKind::Asf => crate::preview_av_codecs::decode_via_os_media_reader(
            path,
            selector,
            Some(color),
            "asf",
            "wmv_asf",
            resident_bytes,
        ),
        SourceKind::Legacy(crate::media_pipeline::legacy::Legacy::Flv) => {
            crate::preview_av_codecs::read_flv_frame(path, selector, resident_bytes)
        }
        SourceKind::Legacy(legacy) => crate::preview_av_codecs::decode_via_os_media_reader(
            path,
            selector,
            Some(color),
            "legacy",
            &format!("{legacy:?}").to_ascii_lowercase(),
            resident_bytes,
        ),
        other => Err(format!(
            "{}: detected {:?} container has no in-process video frame decoder for preview",
            path.display(),
            other
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn read_mp4_frame(
    path: &Path,
    selector: &FrameSelector,
    resident_bytes: usize,
    color: ColorMetadata,
    container_color_explicit: bool,
    mut bit_depth: u8,
    par: (u32, u32),
    interlaced: bool,
) -> Result<FrameData, String> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| format!("{}: MP4 contains no video track", path.display()))?;
    if video.sizes.is_empty() || video.timescale == 0 {
        return Err(format!("{}: MP4 video track has no timed frames", path.display()));
    }
    let sample_delta = video.sample_delta.max(1);
    let fps = (video.timescale, sample_delta);
    let frame_count = video.sizes.len();

    // Build composition-order timeline timestamps so frame selection matches display order.
    let mut order: Vec<(i128, usize)> = Vec::with_capacity(frame_count);
    let mut dts = 0i128;
    for i in 0..frame_count {
        let cto = i128::from(video.composition_offsets.get(i).copied().unwrap_or(0));
        order.push((dts + cto, i));
        let dur = video.sample_durations.get(i).copied().unwrap_or(sample_delta).max(1);
        dts += i128::from(dur);
    }
    order.sort_by_key(|&(pts, idx)| (pts, idx));
    let min_pts = order.first().map(|&(p, _)| p).unwrap_or(0);
    let timestamps_ms: Vec<u64> = order
        .iter()
        .map(|&(pts, _)| {
            let rel = (pts - min_pts).max(0) as u128;
            (rel * 1000 / u128::from(video.timescale)) as u64
        })
        .collect();
    let duration_ms = ((u128::from(video.duration_ticks.max(sample_delta as u64)) * 1000)
        / u128::from(video.timescale)) as u64;

    let display_idx = resolve_frame_index(selector, fps, frame_count, Some(&timestamps_ms))?;
    let target_decode_idx = order[display_idx].1;
    let time_ms = timestamps_ms[display_idx];
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;

    let mut bit_depth = match video.codec.as_str() {
        "P016" | "Y216" | "Y416" => 16,
        _ => bit_depth,
    };
    let (width, height, rgba16, codec_label) = match video.codec.as_str() {
        "P016" | "Y216" | "Y416" => {
            use crate::time_remap::{unpack_yuv16, ChromaSubsampling, ColorMetadata as Signal};
            let chroma = match video.codec.as_str() {
                "P016" => ChromaSubsampling::Yuv420,
                "Y216" => ChromaSubsampling::Yuv422,
                _ => ChromaSubsampling::Yuv444,
            };
            let signal = video
                .color_nclx
                .map(
                    |(primaries, transfer_characteristics, matrix_coefficients, full_range)| {
                        Signal {
                            primaries,
                            transfer_characteristics,
                            matrix_coefficients,
                            full_range,
                        }
                    },
                )
                .unwrap_or_default();
            let (w, h) = (video.width as usize, video.height as usize);
            let sample =
                read_mp4_sample_budgeted(&mut file, video, target_decode_idx, resident_bytes)?;
            let bytes = w
                .checked_mul(h)
                .and_then(|n| n.checked_mul(20))
                .ok_or("Planar preview size overflow")?;
            let _lease =
                reserve_preview_memory(bytes, resident_bytes.saturating_add(sample.len()))?;
            let yuv = unpack_yuv16(&sample, w, h, chroma, signal)?;
            drop(sample);
            let picture = yuv.to_picture16();
            drop(yuv);
            let rgba16 = picture
                .pixels()
                .iter()
                .flat_map(|p| [p.r, p.g, p.b, u16::MAX])
                .collect();
            (video.width, video.height, rgba16, video.codec.clone())
        }
        "avc1" | "avc3" => {
            let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)?;
            // Start from the closest sync sample at or before target_decode_idx.
            let start_idx = video
                .sync_samples
                .iter()
                .filter_map(|&s| s.checked_sub(1).map(|z| z as usize))
                .filter(|&s| s <= target_decode_idx)
                .max()
                .unwrap_or(0);
            let mut decoded = None;
            for idx in start_idx..=target_decode_idx {
                let sample = read_mp4_sample_budgeted(&mut file, video, idx, resident_bytes)?;
                let pic = decoder.decode_avcc_sample(&sample)?;
                if idx == target_decode_idx {
                    decoded = Some(pic);
                }
            }
            let pic = decoded.ok_or("H.264 decoder produced no frame")?;
            let rgba16 = yuv420p_to_rgba16(
                &pic.y,
                &pic.u,
                &pic.v,
                pic.width,
                pic.height,
                &color,
                resident_bytes,
            )?;
            (pic.width as u32, pic.height as u32, rgba16, "h264".to_owned())
        }
        "hvc1" | "hev1" => {
            let mut samples = Vec::with_capacity(target_decode_idx + 1);
            let mut gop_bytes = resident_bytes;
            for idx in 0..=target_decode_idx {
                let s = read_mp4_sample_budgeted(&mut file, video, idx, gop_bytes)?;
                gop_bytes = gop_bytes.saturating_add(s.len());
                samples.push(s);
            }
            let (w, h, pictures) = hevc::decode_hvcc_samples(&video.avcc_record, &samples)?;
            let rgb = pictures
                .get(target_decode_idx)
                .ok_or("HEVC decoder produced no frame")?;
            let rgba16 = rgb24_to_rgba16(rgb, gop_bytes)?;
            (w as u32, h as u32, rgba16, "hevc".to_owned())
        }
        "apco" | "apcs" | "apcn" | "apch" | "ap4h" | "ap4x" => {
            let sample = read_mp4_sample_budgeted(&mut file, video, target_decode_idx, resident_bytes)?;
            let dec = crate::mezzanine_codecs::decode_prores_frame_within_budget(
                &sample,
                resident_bytes.saturating_add(sample.len()),
            )?;
            drop(sample);
            return mezzanine_to_frame(
                dec,
                "mov",
                display_idx as u64,
                frame_count as u64,
                fps,
                time_ms,
                duration_ms,
                resident_bytes,
            );
        }
        "AVdn" | "AVdh" => {
            let sample = read_mp4_sample_budgeted(&mut file, video, target_decode_idx, resident_bytes)?;
            let container_cicp = video
                .color_nclx
                .map(|(p, t, m, f)| crate::time_remap::ColorMetadata {
                    primaries: p,
                    transfer_characteristics: t,
                    matrix_coefficients: m,
                    full_range: f,
                })
                .or_else(|| {
                    video.color_description.map(|(p, t, m, f)| {
                        crate::time_remap::ColorMetadata {
                            primaries: p,
                            transfer_characteristics: t,
                            matrix_coefficients: m,
                            full_range: f.unwrap_or(false),
                        }
                    })
                })
                .or_else(|| container_color_explicit.then(|| preview_color_to_cicp(&color)));
            let dec = crate::mezzanine_codecs::decode_dnx_frame_within_budget_with_color(
                &sample,
                resident_bytes.saturating_add(sample.len()),
                container_cicp,
            )?;
            drop(sample);
            return mezzanine_to_frame_with_source_color(
                dec,
                "mov",
                display_idx as u64,
                frame_count as u64,
                fps,
                time_ms,
                duration_ms,
                resident_bytes,
                (container_cicp.is_some() || container_color_explicit).then_some(&color),
                par,
            );
        }
        "FFV1" => {
            let sample = read_mp4_sample_budgeted(&mut file, video, target_decode_idx, resident_bytes)?;
            let w = video.width as usize;
            let h = video.height as usize;
            let yuv_bytes = w
                .checked_mul(h)
                .and_then(|p| p.checked_mul(3))
                .map(|b| b / 2)
                .ok_or("FFV1 dimensions overflow")?;
            let rgba_bytes = w
                .checked_mul(h)
                .and_then(|p| p.checked_mul(8))
                .ok_or("FFV1 dimensions overflow")?;
            let work_bytes = yuv_bytes
                .checked_add(rgba_bytes)
                .ok_or("FFV1 dimensions overflow")?;
            check_preview_allocation(work_bytes, resident_bytes.saturating_add(sample.len()))?;
            let (y, u, v) = crate::media_pipeline::ffv1::decode_ffv1_frame(
                &video.avcc_record,
                &sample,
                w,
                h,
            )?;
            let rgba16 = yuv420p_to_rgba16(
                &y,
                &u,
                &v,
                w,
                h,
                &color,
                resident_bytes.saturating_add(sample.len()),
            )?;
            (w as u32, h as u32, rgba16, "ffv1".to_owned())
        }
        "jpeg" | "mjpa" | "mjpg" | "AVDJ" => {
            let sample = read_mp4_sample_budgeted(&mut file, video, target_decode_idx, resident_bytes)?;
            let mut f = crate::preview_stills::decode_jpeg_bytes(
                &sample,
                resident_bytes.saturating_add(sample.len()),
            )?;
            f.media.kind = "video".to_owned();
            f.media.container = "mov".to_owned();
            f.media.codec = "mjpeg".to_owned();
            f.media.frame_index = display_idx as u64;
            f.media.frame_count = frame_count as u64;
            f.media.duration_ms = duration_ms;
            f.media.fps = fps;
            f.media.pixel_aspect = par;
            f.media.time_ms = time_ms;
            f.media.timecode = format_smpte_timecode(display_idx as u64, fps);
            return Ok(f);
        }
        "v210" => {
            let sample = read_mp4_sample_budgeted(&mut file, video, target_decode_idx, resident_bytes)?;
            let dec = crate::mezzanine_codecs::decode_v210_within_budget(
                &sample,
                video.width as usize,
                video.height as usize,
                1,
                resident_bytes.saturating_add(sample.len()),
            )?;
            drop(sample);
            return mezzanine_to_frame(
                dec,
                "mov",
                display_idx as u64,
                frame_count as u64,
                fps,
                time_ms,
                duration_ms,
                resident_bytes,
            );
        }
        "2vuy" | "yuvs" => {
            let sample = read_mp4_sample_budgeted(&mut file, video, target_decode_idx, resident_bytes)?;
            let dec = crate::mezzanine_codecs::decode_packed_422_8bit_within_budget(
                &sample,
                video.width as usize,
                video.height as usize,
                video.codec == "2vuy",
                1,
                resident_bytes.saturating_add(sample.len()),
            )?;
            drop(sample);
            return mezzanine_to_frame(
                dec,
                "mov",
                display_idx as u64,
                frame_count as u64,
                fps,
                time_ms,
                duration_ms,
                resident_bytes,
            );
        }
        "r210" | "b64a" | "raw " => {
            let sample = read_mp4_sample_budgeted(&mut file, video, target_decode_idx, resident_bytes)?;
            let dec = crate::mezzanine_codecs::decode_uncompressed_rgb_within_budget(
                &sample,
                video.width as usize,
                video.height as usize,
                &video.codec,
                resident_bytes.saturating_add(sample.len()),
            )?;
            drop(sample);
            return mezzanine_to_frame(
                dec,
                "mov",
                display_idx as u64,
                frame_count as u64,
                fps,
                time_ms,
                duration_ms,
                resident_bytes,
            );
        }
        "vp08" => {
            let sample = read_mp4_sample_budgeted(&mut file, video, target_decode_idx, resident_bytes)?;
            let (w, h, y, u, v) = crate::preview_av_codecs::decode_vp8_keyframe(&sample)?;
            let rgba16 = yuv420p_to_rgba16(
                &y,
                &u,
                &v,
                w,
                h,
                &color,
                resident_bytes.saturating_add(sample.len()),
            )?;
            (w as u32, h as u32, rgba16, "vp8".to_owned())
        }
        "vp09" => {
            let start_idx = video
                .sync_samples
                .iter()
                .filter_map(|&s| s.checked_sub(1).map(|z| z as usize))
                .filter(|&s| s <= target_decode_idx)
                .max()
                .unwrap_or(0);
            let mut gop = Vec::with_capacity(target_decode_idx - start_idx + 1);
            let mut gop_bytes = resident_bytes;
            for idx in start_idx..=target_decode_idx {
                let s = read_mp4_sample_budgeted(&mut file, video, idx, gop_bytes)?;
                gop_bytes = gop_bytes.saturating_add(s.len());
                gop.push(s);
            }
            let vp9_res = crate::preview_av_codecs::decode_vp9_sequence_pure_rust(&gop, gop_bytes);
            drop(gop);
            match vp9_res {
                Ok((w, h, bd, c_out, rgba16)) => {
                    let media = MediaMetadata {
                        kind: "video".to_owned(),
                        container: "mp4".to_owned(),
                        codec: "vp9".to_owned(),
                        bit_depth: bd,
                        channels: 3,
                        has_alpha: false,
                        frame_index: display_idx as u64,
                        frame_count: frame_count as u64,
                        duration_ms,
                        fps,
                        pixel_aspect: par,
                        time_ms,
                        timecode: format_smpte_timecode(display_idx as u64, fps),
                        interlaced,
                    };
                    return FrameData::from_rgba16_within_budget(
                        w as u32,
                        h as u32,
                        rgba16,
                        bd,
                        false,
                        c_out,
                        media,
                        resident_bytes,
                    );
                }
                Err(e) if e.contains("memory budget") => return Err(e),
                Err(_) => {
                    return crate::preview_av_codecs::decode_via_os_media_reader(
                        path,
                        selector,
                        Some(color),
                        "mp4",
                        "vp9",
                        resident_bytes,
                    );
                }
            }
        }
        "av01" => {
            let start_idx = video
                .sync_samples
                .iter()
                .filter_map(|&s| s.checked_sub(1).map(|z| z as usize))
                .filter(|&s| s <= target_decode_idx)
                .max()
                .unwrap_or(0);
            let mut gop = Vec::with_capacity(target_decode_idx - start_idx + 1);
            let mut gop_bytes = resident_bytes;
            for idx in start_idx..=target_decode_idx {
                let s = read_mp4_sample_budgeted(&mut file, video, idx, gop_bytes)?;
                gop_bytes = gop_bytes.saturating_add(s.len());
                gop.push(s);
            }
            let av1_res = crate::preview_av_codecs::decode_av1_sequence_pure_rust(
                &gop,
                &video.avcc_record,
                gop_bytes,
            );
            drop(gop);
            match av1_res {
                Ok((w, h, bd, c_out, rgba16)) => {
                    let media = MediaMetadata {
                        kind: "video".to_owned(),
                        container: "mp4".to_owned(),
                        codec: "av1".to_owned(),
                        bit_depth: bd,
                        channels: 3,
                        has_alpha: false,
                        frame_index: display_idx as u64,
                        frame_count: frame_count as u64,
                        duration_ms,
                        fps,
                        pixel_aspect: par,
                        time_ms,
                        timecode: format_smpte_timecode(display_idx as u64, fps),
                        interlaced,
                    };
                    return FrameData::from_rgba16_within_budget(
                        w as u32,
                        h as u32,
                        rgba16,
                        bd,
                        false,
                        c_out,
                        media,
                        resident_bytes,
                    );
                }
                Err(e) if e.contains("memory budget") => return Err(e),
                Err(_) => {
                    return crate::preview_av_codecs::decode_via_os_media_reader(
                        path,
                        selector,
                        Some(color),
                        "mp4",
                        "av1",
                        resident_bytes,
                    );
                }
            }
        }
        other => {
            let Some(chroma) = crate::planar_video::yuv16_chroma_for_fourcc(other.as_bytes()) else {
                return crate::preview_av_codecs::decode_via_os_media_reader(
                    path, selector, Some(color), "mp4", other, resident_bytes,
                );
            };
            // Use the same planar sample layout and transfer metadata as
            // the precision reader. Narrow only at the display boundary.
            let sample = read_mp4_sample_budgeted(&mut file, video, target_decode_idx, resident_bytes)?;
            let (w, h) = (video.width as usize, video.height as usize);
            let pixels = w.checked_mul(h).ok_or("Planar picture size overflow")?;
            let _workspace = reserve_preview_memory(
                pixels.checked_mul(20).ok_or("Planar picture size overflow")?,
                resident_bytes.saturating_add(sample.len()),
            )?;
            let metadata = video.color_nclx
                .map(|(primaries, transfer_characteristics, matrix_coefficients, full_range)| {
                    crate::time_remap::ColorMetadata {
                        primaries, transfer_characteristics, matrix_coefficients, full_range,
                    }
                })
                .unwrap_or_else(crate::time_remap::ColorMetadata::bt709);
            let frame = crate::planar_video::unpack_yuv16(&sample, w, h, chroma, metadata)?;
            let picture = frame.to_picture16();
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(pixels * 4).map_err(|e| e.to_string())?;
            for p in picture.pixels() {
                rgba.extend_from_slice(&[p.r, p.g, p.b, u16::MAX]);
            }
            bit_depth = 16;
            (video.width, video.height, rgba, other.to_owned())
        }
    };

    let media = MediaMetadata {
        kind: "video".to_owned(),
        container: "mp4".to_owned(),
        codec: codec_label,
        bit_depth,
        channels: 3,
        has_alpha: false,
        frame_index: display_idx as u64,
        frame_count: frame_count as u64,
        duration_ms,
        fps,
        pixel_aspect: par,
        time_ms,
        timecode: format_smpte_timecode(display_idx as u64, fps),
        interlaced,
    };
    FrameData::from_rgba16_within_budget(
        width,
        height,
        rgba16,
        bit_depth,
        false,
        color,
        media,
        resident_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
fn read_mkv_frame(
    path: &Path,
    selector: &FrameSelector,
    resident_bytes: usize,
    color: ColorMetadata,
    container_color_explicit: bool,
    bit_depth: u8,
    par: (u32, u32),
    interlaced: bool,
) -> Result<FrameData, String> {
    // Stream-index the Matroska/WebM container via seek-based EBML reads without ever
    // loading the entire container file into RAM, enforcing the active R16 headroom.
    let headroom = active_preview_headroom(resident_bytes)?;
    let track = mkv::index_mkv_video_streaming(path, headroom)?
        .ok_or_else(|| format!("{}: Matroska file contains no decodable video track", path.display()))?;
    if track.packets.is_empty() {
        return Err(format!("{}: Matroska video track has no packets", path.display()));
    }
    let fps = if track.fps.0 > 0 && track.fps.1 > 0 {
        track.fps
    } else {
        (24, 1)
    };
    // Matroska packets are stored in decode order while block timestamps carry
    // presentation timestamps (PTS). Build presentation order so B-frames are
    // selected and emitted in display order rather than decode order.
    let has_reordered_pts = track
        .packets
        .windows(2)
        .any(|w| w[1].timestamp_ms < w[0].timestamp_ms);
    let mut order: Vec<(u64, usize)> = track
        .packets
        .iter()
        .enumerate()
        .map(|(idx, p)| (p.timestamp_ms, idx))
        .collect();
    if has_reordered_pts {
        order.sort_by_key(|&(pts, idx)| (pts, idx));
    }
    let timestamps_ms: Vec<u64> = order.iter().map(|&(pts, _)| pts).collect();
    let duration_ms = track
        .packets
        .iter()
        .map(|p| p.timestamp_ms.saturating_add(p.duration_ms.max(1)))
        .max()
        .unwrap_or(0);
    let display_idx =
        resolve_frame_index(selector, fps, track.packets.len(), Some(&timestamps_ms))?;
    let mut target_decode_idx = order[display_idx].1;
    let time_ms = timestamps_ms[display_idx];
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;

    let read_pkt = |f: &mut std::fs::File, idx: usize, res: usize| -> Result<Vec<u8>, String> {
        let lim = active_preview_headroom(res)?;
        mkv::read_mkv_video_packet_budgeted(f, &track, idx, lim)
    };

    let (width, height, rgba16, codec_label) = match track.codec_id.as_str() {
        "V_MPEG4/ISO/AVC" => {
            // When container timestamps are monotonic (e.g. DTS-order or flat) or
            // tied across B-frames, reorder the target GOP by H.264 slice POC so
            // presentation order is guaranteed even without non-monotonic MKV PTS.
            let gop_anchor = target_decode_idx;
            let gop_start = track.packets[..=gop_anchor]
                .iter()
                .rposition(|p| p.keyframe)
                .unwrap_or(0);
            let gop_end = track.packets[gop_anchor + 1..]
                .iter()
                .position(|p| p.keyframe)
                .map(|rel| gop_anchor + 1 + rel)
                .unwrap_or(track.packets.len());
            let mut tie_start = display_idx;
            while tie_start > 0 && order[tie_start - 1].0 == time_ms {
                tie_start -= 1;
            }
            let mut tie_end = display_idx + 1;
            while tie_end < order.len() && order[tie_end].0 == time_ms {
                tie_end += 1;
            }
            let has_tied_pts = tie_end - tie_start > 1;
            if !has_reordered_pts || has_tied_pts {
                let mut poc_probe = BaselineH264Decoder::from_avcc(&track.codec_private)?;
                let mut idr_epoch = 0u64;
                let mut gop_poc: Vec<(u64, i32, usize)> = Vec::with_capacity(gop_end - gop_start);
                for idx in gop_start..gop_end {
                    let pkt = read_pkt(&mut file, idx, resident_bytes)?;
                    let (poc, is_idr) = poc_probe.probe_avcc_sample_poc(&pkt)?;
                    if is_idr && idx > gop_start {
                        idr_epoch += 1;
                    }
                    gop_poc.push((idr_epoch, poc, idx));
                }
                if !has_reordered_pts {
                    gop_poc.sort_by_key(|&(epoch, poc, idx)| (epoch, poc, idx));
                    let local_display = display_idx.saturating_sub(gop_start);
                    if let Some(&(_, _, decode_idx)) = gop_poc.get(local_display) {
                        target_decode_idx = decode_idx;
                    }
                } else {
                    let mut tied: Vec<(u64, i32, usize)> = order[tie_start..tie_end]
                        .iter()
                        .map(|&(_, decode_idx)| {
                            gop_poc
                                .iter()
                                .find(|&&(_, _, i)| i == decode_idx)
                                .copied()
                                .unwrap_or((u64::MAX, i32::MAX, decode_idx))
                        })
                        .collect();
                    tied.sort_by_key(|&(epoch, poc, idx)| (epoch, poc, idx));
                    if let Some(&(_, _, decode_idx)) = tied.get(display_idx - tie_start) {
                        target_decode_idx = decode_idx;
                    }
                }
            }

            let mut decoder = BaselineH264Decoder::from_avcc(&track.codec_private)?;
            let mut start_idx = track.packets[..=target_decode_idx]
                .iter()
                .rposition(|p| p.keyframe)
                .unwrap_or(0);
            if has_reordered_pts
                && start_idx > 0
                && track.packets[target_decode_idx].timestamp_ms
                    < track.packets[start_idx].timestamp_ms
            {
                // Open-GOP leading B-frame references the previous GOP's reference frame.
                start_idx = track.packets[..start_idx]
                    .iter()
                    .rposition(|p| p.keyframe)
                    .unwrap_or(0);
            }
            let mut decoded = None;
            for idx in start_idx..=target_decode_idx {
                let pkt = read_pkt(&mut file, idx, resident_bytes)?;
                if idx == target_decode_idx {
                    decoded = Some(decoder.decode_avcc_sample(&pkt)?);
                } else {
                    decoder.decode_avcc_sample_checked(&pkt)?;
                }
            }
            let pic = decoded.ok_or("MKV H.264 decoder produced no frame")?;
            let rgba16 = yuv420p_to_rgba16(
                &pic.y,
                &pic.u,
                &pic.v,
                pic.width,
                pic.height,
                &color,
                resident_bytes,
            )?;
            (pic.width as u32, pic.height as u32, rgba16, "h264".to_owned())
        }
        "V_MPEGH/ISO/HEVC" => {
            let start_idx = track.packets[..=target_decode_idx]
                .iter()
                .rposition(|p| p.keyframe)
                .unwrap_or(0);
            let mut samples = Vec::with_capacity(target_decode_idx - start_idx + 1);
            let mut gop_bytes = resident_bytes;
            for idx in start_idx..=target_decode_idx {
                let pkt = read_pkt(&mut file, idx, gop_bytes)?;
                gop_bytes = gop_bytes.saturating_add(pkt.len());
                samples.push(pkt);
            }
            let (w, h, pictures) = hevc::decode_hvcc_samples(&track.codec_private, &samples)?;
            let rgb = pictures
                .last()
                .ok_or("MKV HEVC decoder produced no frame")?;
            let rgba16 = rgb24_to_rgba16(rgb, gop_bytes)?;
            (w as u32, h as u32, rgba16, "hevc".to_owned())
        }
        "V_VP8" => {
            let pkt = read_pkt(&mut file, target_decode_idx, resident_bytes)?;
            let (w, h, y, u, v) = crate::preview_av_codecs::decode_vp8_keyframe(&pkt)?;
            let rgba16 = yuv420p_to_rgba16(
                &y,
                &u,
                &v,
                w,
                h,
                &color,
                resident_bytes.saturating_add(pkt.len()),
            )?;
            (w as u32, h as u32, rgba16, "vp8".to_owned())
        }
        "V_VP9" => {
            let start_idx = track.packets[..=target_decode_idx]
                .iter()
                .rposition(|p| p.keyframe)
                .unwrap_or(0);
            let mut gop = Vec::with_capacity(target_decode_idx - start_idx + 1);
            let mut gop_bytes = resident_bytes;
            for idx in start_idx..=target_decode_idx {
                let pkt = read_pkt(&mut file, idx, gop_bytes)?;
                gop_bytes = gop_bytes.saturating_add(pkt.len());
                gop.push(pkt);
            }
            let vp9_res = crate::preview_av_codecs::decode_vp9_sequence_pure_rust(&gop, gop_bytes);
            drop(gop);
            match vp9_res {
                Ok((w, h, bd, c_out, rgba16)) => {
                    let media = MediaMetadata {
                        kind: "video".to_owned(),
                        container: "mkv".to_owned(),
                        codec: "vp9".to_owned(),
                        bit_depth: bd,
                        channels: 3,
                        has_alpha: false,
                        frame_index: display_idx as u64,
                        frame_count: track.packets.len() as u64,
                        duration_ms,
                        fps,
                        pixel_aspect: par,
                        time_ms,
                        timecode: format_smpte_timecode(display_idx as u64, fps),
                        interlaced,
                    };
                    return FrameData::from_rgba16_within_budget(
                        w as u32,
                        h as u32,
                        rgba16,
                        bd,
                        false,
                        c_out,
                        media,
                        resident_bytes,
                    );
                }
                Err(e) if e.contains("memory budget") => return Err(e),
                Err(_) => {
                    return crate::preview_av_codecs::decode_via_os_media_reader(
                        path,
                        selector,
                        Some(color),
                        "mkv",
                        "vp9",
                        resident_bytes,
                    );
                }
            }
        }
        "V_AV1" => {
            let start_idx = track.packets[..=target_decode_idx]
                .iter()
                .rposition(|p| p.keyframe)
                .unwrap_or(0);
            let mut gop = Vec::with_capacity(target_decode_idx - start_idx + 1);
            let mut gop_bytes = resident_bytes;
            for idx in start_idx..=target_decode_idx {
                let pkt = read_pkt(&mut file, idx, gop_bytes)?;
                gop_bytes = gop_bytes.saturating_add(pkt.len());
                gop.push(pkt);
            }
            let av1_res = crate::preview_av_codecs::decode_av1_sequence_pure_rust(
                &gop,
                &track.codec_private,
                gop_bytes,
            );
            drop(gop);
            match av1_res {
                Ok((w, h, bd, c_out, rgba16)) => {
                    let media = MediaMetadata {
                        kind: "video".to_owned(),
                        container: "mkv".to_owned(),
                        codec: "av1".to_owned(),
                        bit_depth: bd,
                        channels: 3,
                        has_alpha: false,
                        frame_index: display_idx as u64,
                        frame_count: track.packets.len() as u64,
                        duration_ms,
                        fps,
                        pixel_aspect: par,
                        time_ms,
                        timecode: format_smpte_timecode(display_idx as u64, fps),
                        interlaced,
                    };
                    return FrameData::from_rgba16_within_budget(
                        w as u32,
                        h as u32,
                        rgba16,
                        bd,
                        false,
                        c_out,
                        media,
                        resident_bytes,
                    );
                }
                Err(e) if e.contains("memory budget") => return Err(e),
                Err(_) => {
                    return crate::preview_av_codecs::decode_via_os_media_reader(
                        path,
                        selector,
                        Some(color),
                        "mkv",
                        "av1",
                        resident_bytes,
                    );
                }
            }
        }
        "V_PRORES" => {
            let pkt = read_pkt(&mut file, target_decode_idx, resident_bytes)?;
            let dec = crate::mezzanine_codecs::decode_prores_frame_within_budget(
                &pkt,
                resident_bytes.saturating_add(pkt.len()),
            )?;
            drop(pkt);
            return mezzanine_to_frame(
                dec,
                "mkv",
                display_idx as u64,
                track.packets.len() as u64,
                fps,
                time_ms,
                duration_ms,
                resident_bytes,
            );
        }
        "V_QUICKTIME" => {
            let pkt = read_pkt(&mut file, target_decode_idx, resident_bytes)?;
            let res_with_pkt = resident_bytes.saturating_add(pkt.len());
            // Standard Matroska `V_QUICKTIME` CodecPrivate carries a QuickTime
            // ImageDescription (bytes 4..8 = fourcc; or bare 4-byte fourcc).
            let qt_fourcc: Option<[u8; 4]> = if track.codec_private.len() >= 8 {
                track.codec_private[4..8].try_into().ok()
            } else if track.codec_private.len() == 4 {
                track.codec_private[0..4].try_into().ok()
            } else {
                None
            };
            let is_prores_fourcc = matches!(
                qt_fourcc.as_ref(),
                Some(b"apco" | b"apcs" | b"apcn" | b"apch" | b"ap4h" | b"ap4x")
            );
            let is_prores_pkt = pkt.len() >= 8 && &pkt[4..8] == b"icpf";
            if is_prores_fourcc || is_prores_pkt {
                let dec =
                    crate::mezzanine_codecs::decode_prores_frame_within_budget(&pkt, res_with_pkt)?;
                drop(pkt);
                return mezzanine_to_frame(
                    dec,
                    "mkv",
                    display_idx as u64,
                    track.packets.len() as u64,
                    fps,
                    time_ms,
                    duration_ms,
                    resident_bytes,
                );
            }
            if matches!(qt_fourcc.as_ref(), Some(b"AVdn" | b"AVdh"))
                || crate::media_pipeline::vc3_mezzanine::has_vc3_prefix(&pkt)
                || (pkt.len() >= 5 && pkt[0..5] == [0x00, 0x00, 0x02, 0x80, 0x01])
            {
                let container_cicp =
                    container_color_explicit.then(|| preview_color_to_cicp(&color));
                let dec = crate::mezzanine_codecs::decode_dnx_frame_within_budget_with_color(
                    &pkt,
                    res_with_pkt,
                    container_cicp,
                )?;
                drop(pkt);
                return mezzanine_to_frame_with_source_color(
                    dec,
                    "mkv",
                    display_idx as u64,
                    track.packets.len() as u64,
                    fps,
                    time_ms,
                    duration_ms,
                    resident_bytes,
                    container_color_explicit.then_some(&color),
                    par,
                );
            }
            if matches!(qt_fourcc.as_ref(), Some(b"jpeg" | b"mjpa" | b"mjpg" | b"AVDJ")) {
                let mut f = crate::preview_stills::decode_jpeg_bytes(&pkt, res_with_pkt)?;
                f.media.kind = "video".to_owned();
                f.media.container = "mkv".to_owned();
                f.media.codec = "mjpeg".to_owned();
                f.media.frame_index = display_idx as u64;
                f.media.frame_count = track.packets.len() as u64;
                f.media.duration_ms = duration_ms;
                f.media.fps = fps;
                f.media.pixel_aspect = par;
                f.media.time_ms = time_ms;
                f.media.timecode = format_smpte_timecode(display_idx as u64, fps);
                return Ok(f);
            }
            if qt_fourcc.as_ref() == Some(b"v210") {
                let dec = crate::mezzanine_codecs::decode_v210_within_budget(
                    &pkt,
                    track.width as usize,
                    track.height as usize,
                    1,
                    res_with_pkt,
                )?;
                drop(pkt);
                return mezzanine_to_frame(
                    dec,
                    "mkv",
                    display_idx as u64,
                    track.packets.len() as u64,
                    fps,
                    time_ms,
                    duration_ms,
                    resident_bytes,
                );
            }
            if matches!(qt_fourcc.as_ref(), Some(b"2vuy" | b"yuvs")) {
                let dec = crate::mezzanine_codecs::decode_packed_422_8bit_within_budget(
                    &pkt,
                    track.width as usize,
                    track.height as usize,
                    qt_fourcc.as_ref() == Some(b"2vuy"),
                    1,
                    res_with_pkt,
                )?;
                drop(pkt);
                return mezzanine_to_frame(
                    dec,
                    "mkv",
                    display_idx as u64,
                    track.packets.len() as u64,
                    fps,
                    time_ms,
                    duration_ms,
                    resident_bytes,
                );
            }
            if let Some(fourcc) = qt_fourcc.filter(|f| matches!(f, b"r210" | b"b64a" | b"raw ")) {
                let tag = std::str::from_utf8(&fourcc).unwrap_or("raw ");
                let dec = crate::mezzanine_codecs::decode_uncompressed_rgb_within_budget(
                    &pkt,
                    track.width as usize,
                    track.height as usize,
                    tag,
                    res_with_pkt,
                )?;
                drop(pkt);
                return mezzanine_to_frame(
                    dec,
                    "mkv",
                    display_idx as u64,
                    track.packets.len() as u64,
                    fps,
                    time_ms,
                    duration_ms,
                    resident_bytes,
                );
            }
            return crate::preview_av_codecs::decode_via_os_media_reader(
                path,
                selector,
                Some(color),
                "mkv",
                "V_QUICKTIME",
                resident_bytes,
            );
        }
        "V_FFV1" => {
            let pkt = read_pkt(&mut file, target_decode_idx, resident_bytes)?;
            let w = track.width as usize;
            let h = track.height as usize;
            let yuv_bytes = w
                .checked_mul(h)
                .and_then(|p| p.checked_mul(3))
                .map(|b| b / 2)
                .ok_or("FFV1 dimensions overflow")?;
            let rgba_bytes = w
                .checked_mul(h)
                .and_then(|p| p.checked_mul(8))
                .ok_or("FFV1 dimensions overflow")?;
            let work_bytes = yuv_bytes
                .checked_add(rgba_bytes)
                .ok_or("FFV1 dimensions overflow")?;
            check_preview_allocation(work_bytes, resident_bytes.saturating_add(pkt.len()))?;
            let (y, u, v) = crate::media_pipeline::ffv1::decode_ffv1_frame(
                &track.codec_private,
                &pkt,
                w,
                h,
            )?;
            let rgba16 = yuv420p_to_rgba16(
                &y,
                &u,
                &v,
                w,
                h,
                &color,
                resident_bytes.saturating_add(pkt.len()),
            )?;
            (w as u32, h as u32, rgba16, "ffv1".to_owned())
        }
        "V_MJPEG" => {
            let pkt = read_pkt(&mut file, target_decode_idx, resident_bytes)?;
            let mut f = crate::preview_stills::decode_jpeg_bytes(
                &pkt,
                resident_bytes.saturating_add(pkt.len()),
            )?;
            f.media.kind = "video".to_owned();
            f.media.container = "mkv".to_owned();
            f.media.codec = "mjpeg".to_owned();
            f.media.frame_index = display_idx as u64;
            f.media.frame_count = track.packets.len() as u64;
            f.media.duration_ms = duration_ms;
            f.media.fps = fps;
            f.media.pixel_aspect = par;
            f.media.time_ms = time_ms;
            f.media.timecode = format_smpte_timecode(display_idx as u64, fps);
            return Ok(f);
        }
        "V_MPEG2" => {
            let start_idx = track.packets[..=target_decode_idx]
                .iter()
                .rposition(|p| p.keyframe)
                .unwrap_or(0);
            let mut pkts = Vec::with_capacity(target_decode_idx - start_idx + 1);
            let mut gop_bytes = resident_bytes;
            for idx in start_idx..=target_decode_idx {
                let pkt = read_pkt(&mut file, idx, gop_bytes)?;
                gop_bytes = gop_bytes.saturating_add(pkt.len());
                pkts.push(pkt);
            }
            let local_sel = FrameSelector {
                frame: Some((target_decode_idx - start_idx) as u64),
                ..Default::default()
            };
            let mut f = crate::preview_av_codecs::decode_mpeg2_packets_frame(
                &pkts,
                fps,
                color,
                bit_depth,
                par,
                interlaced,
                &local_sel,
                gop_bytes,
            )?;
            f.media.container = "mkv".to_owned();
            f.media.frame_index = display_idx as u64;
            f.media.frame_count = track.packets.len() as u64;
            f.media.duration_ms = duration_ms;
            f.media.time_ms = time_ms;
            f.media.timecode = format_smpte_timecode(display_idx as u64, fps);
            return Ok(f);
        }
        "V_MS/VFW/FOURCC" => {
            let pkt = read_pkt(&mut file, target_decode_idx, resident_bytes)?;
            let res_with_pkt = resident_bytes.saturating_add(pkt.len());
            if crate::media_pipeline::vc3_mezzanine::has_vc3_prefix(&pkt)
                || (pkt.len() >= 5 && pkt[0..5] == [0x00, 0x00, 0x02, 0x80, 0x01]) {
                let container_cicp =
                    container_color_explicit.then(|| preview_color_to_cicp(&color));
                let dec = crate::mezzanine_codecs::decode_dnx_frame_within_budget_with_color(
                    &pkt,
                    res_with_pkt,
                    container_cicp,
                )?;
                drop(pkt);
                return mezzanine_to_frame_with_source_color(
                    dec,
                    "mkv",
                    display_idx as u64,
                    track.packets.len() as u64,
                    fps,
                    time_ms,
                    duration_ms,
                    resident_bytes,
                    container_color_explicit.then_some(&color),
                    par,
                );
            }
            if pkt.len() >= 8 && &pkt[4..8] == b"icpf" {
                let dec =
                    crate::mezzanine_codecs::decode_prores_frame_within_budget(&pkt, res_with_pkt)?;
                drop(pkt);
                return mezzanine_to_frame(
                    dec,
                    "mkv",
                    display_idx as u64,
                    track.packets.len() as u64,
                    fps,
                    time_ms,
                    duration_ms,
                    resident_bytes,
                );
            }
            return crate::preview_av_codecs::decode_via_os_media_reader(
                path,
                selector,
                Some(color),
                "mkv",
                "vfw",
                resident_bytes,
            );
        }
        "V_UNCOMPRESSED" => {
            let pkt = read_pkt(&mut file, target_decode_idx, resident_bytes)?;
            let dec = crate::mezzanine_codecs::decode_uncompressed_rgb_within_budget(
                &pkt,
                track.width as usize,
                track.height as usize,
                "raw ",
                resident_bytes.saturating_add(pkt.len()),
            )?;
            drop(pkt);
            return mezzanine_to_frame(
                dec,
                "mkv",
                display_idx as u64,
                track.packets.len() as u64,
                fps,
                time_ms,
                duration_ms,
                resident_bytes,
            );
        }
        other => {
            return crate::preview_av_codecs::decode_via_os_media_reader(
                path,
                selector,
                Some(color),
                "mkv",
                other,
                resident_bytes,
            );
        }
    };

    let media = MediaMetadata {
        kind: "video".to_owned(),
        container: "mkv".to_owned(),
        codec: codec_label,
        bit_depth,
        channels: 3,
        has_alpha: false,
        frame_index: display_idx as u64,
        frame_count: track.packets.len() as u64,
        duration_ms,
        fps,
        pixel_aspect: par,
        time_ms,
        timecode: format_smpte_timecode(display_idx as u64, fps),
        interlaced,
    };
    FrameData::from_rgba16_within_budget(
        width,
        height,
        rgba16,
        bit_depth,
        false,
        color,
        media,
        resident_bytes,
    )
}

fn read_mpeg2_frame(
    path: &Path,
    program_stream: bool,
    selector: &FrameSelector,
    resident_bytes: usize,
    color: ColorMetadata,
    bit_depth: u8,
    par: (u32, u32),
    interlaced: bool,
) -> Result<FrameData, String> {
    let info = source::probe(path)?;
    let fps = if info.fps.0 > 0 && info.fps.1 > 0 {
        info.fps
    } else {
        (25, 1)
    };
    let video = if program_stream {
        let mut demux = PsDemuxer::open(path)?;
        let mut bytes = Vec::new();
        while let Some(chunk) = demux.next_chunk()? {
            if chunk.kind == EsKind::Video {
                let next_len = bytes
                    .len()
                    .checked_add(chunk.data.len())
                    .ok_or("MPEG-2 PS stream size overflow")?;
                check_preview_allocation(next_len, resident_bytes)?;
                bytes.extend_from_slice(&chunk.data);
            }
        }
        bytes
    } else {
        read_file_within_budget(path, resident_bytes)?
    };

    let mut decoder = Mpeg2Reader::new();
    decoder.push(&video);
    decoder.finish();
    drop(video);
    let mut frames = Vec::new();
    loop {
        let batch = decoder.next_pictures()?;
        if batch.is_empty() {
            break;
        }
        frames.extend(batch);
    }
    let idx = resolve_frame_index(selector, fps, frames.len(), None)?;
    let frame_count = frames.len() as u64;
    let pic = &frames[idx];
    let pic_w = pic.width as u32;
    let pic_h = pic.height as u32;
    let rgba16 = yuv420p_to_rgba16(
        &pic.y,
        &pic.cb,
        &pic.cr,
        pic.width,
        pic.height,
        &color,
        resident_bytes,
    )?;
    drop(frames);
    let cadence = Cadence::from_parts(fps.0, fps.1);
    let time_ms = cadence.time_at(idx as u64);
    let duration_ms = cadence.time_at(frame_count);
    let media = MediaMetadata {
        kind: "video".to_owned(),
        container: if program_stream { "mpeg2_ps" } else { "mpeg2_es" }.to_owned(),
        codec: "mpeg2video".to_owned(),
        bit_depth,
        channels: 3,
        has_alpha: false,
        frame_index: idx as u64,
        frame_count,
        duration_ms,
        fps,
        pixel_aspect: par,
        time_ms,
        timecode: format_smpte_timecode(idx as u64, fps),
        interlaced,
    };
    FrameData::from_rgba16_within_budget(
        pic_w,
        pic_h,
        rgba16,
        bit_depth,
        false,
        color,
        media,
        resident_bytes,
    )
}

fn read_transport_frame(
    path: &Path,
    selector: &FrameSelector,
    resident_bytes: usize,
    color: ColorMetadata,
    bit_depth: u8,
    par: (u32, u32),
    interlaced: bool,
) -> Result<FrameData, String> {
    let bytes = read_file_within_budget(path, resident_bytes)?;
    let tracks = transport::demux(&bytes)?;
    drop(bytes);
    let video_track = tracks
        .into_iter()
        .find(|t| {
            matches!(
                t.codec,
                transport::Codec::Video | transport::Codec::H264 | transport::Codec::Hevc
            )
        })
        .ok_or_else(|| format!("{}: transport stream has no decodable video track", path.display()))?;
    match video_track.codec {
        transport::Codec::Video => {
            let fps = crate::media_pipeline::mpeg2::find_sequence_header(&video_track.bytes)
                .map(|s| (s.frame_rate_num, s.frame_rate_den))
                .unwrap_or((25, 1));
            let mut decoder = Mpeg2Reader::new();
            decoder.push(&video_track.bytes);
            decoder.finish();
            drop(video_track);
            let mut frames = Vec::new();
            loop {
                let batch = decoder.next_pictures()?;
                if batch.is_empty() {
                    break;
                }
                frames.extend(batch);
            }
            let idx = resolve_frame_index(selector, fps, frames.len(), None)?;
            let frame_count = frames.len() as u64;
            let pic = &frames[idx];
            let pic_w = pic.width as u32;
            let pic_h = pic.height as u32;
            let rgba16 = yuv420p_to_rgba16(
                &pic.y,
                &pic.cb,
                &pic.cr,
                pic.width,
                pic.height,
                &color,
                resident_bytes,
            )?;
            drop(frames);
            let cadence = Cadence::from_parts(fps.0, fps.1);
            let media = MediaMetadata {
                kind: "video".to_owned(),
                container: "mpeg2_ts".to_owned(),
                codec: "mpeg2video".to_owned(),
                bit_depth,
                channels: 3,
                has_alpha: false,
                frame_index: idx as u64,
                frame_count,
                duration_ms: cadence.time_at(frame_count),
                fps,
                pixel_aspect: par,
                time_ms: cadence.time_at(idx as u64),
                timecode: format_smpte_timecode(idx as u64, fps),
                interlaced,
            };
            FrameData::from_rgba16_within_budget(
                pic_w,
                pic_h,
                rgba16,
                bit_depth,
                false,
                color,
                media,
                resident_bytes,
            )
        }
        transport::Codec::H264 => {
            let mut decoder = BaselineH264Decoder::from_annexb(&video_track.bytes)?;
            let frames = decoder.decode_annexb_stream(&video_track.bytes)?;
            drop(video_track);
            let fps = (25, 1);
            let idx = resolve_frame_index(selector, fps, frames.len(), None)?;
            let frame_count = frames.len() as u64;
            let pic = &frames[idx];
            let pic_w = pic.width as u32;
            let pic_h = pic.height as u32;
            let rgba16 = yuv420p_to_rgba16(
                &pic.y,
                &pic.u,
                &pic.v,
                pic.width,
                pic.height,
                &color,
                resident_bytes,
            )?;
            drop(frames);
            let cadence = Cadence::from_parts(fps.0, fps.1);
            let media = MediaMetadata {
                kind: "video".to_owned(),
                container: "mpeg2_ts".to_owned(),
                codec: "h264".to_owned(),
                bit_depth,
                channels: 3,
                has_alpha: false,
                frame_index: idx as u64,
                frame_count,
                duration_ms: cadence.time_at(frame_count),
                fps,
                pixel_aspect: par,
                time_ms: cadence.time_at(idx as u64),
                timecode: format_smpte_timecode(idx as u64, fps),
                interlaced,
            };
            FrameData::from_rgba16_within_budget(
                pic_w,
                pic_h,
                rgba16,
                bit_depth,
                false,
                color,
                media,
                resident_bytes,
            )
        }
        transport::Codec::Hevc => crate::preview_av_codecs::decode_hevc_annexb_frame(
            &video_track.bytes,
            selector,
            color,
            bit_depth,
            par,
            interlaced,
            resident_bytes,
        ),
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// High-precision P6 PPM (8-bit and 16-bit), P7 PAM (8/16-bit RGBA), BMP, PNG
// ---------------------------------------------------------------------------

struct PpmHeaderReader<'a> {
    reader: std::io::BufReader<&'a mut std::fs::File>,
    pos: u64,
    peeked: Option<u8>,
}

impl<'a> PpmHeaderReader<'a> {
    fn new(file: &'a mut std::fs::File) -> Self {
        Self {
            reader: std::io::BufReader::with_capacity(4096, file),
            pos: 0,
            peeked: None,
        }
    }

    fn peek(&mut self) -> Result<Option<u8>, String> {
        if self.peeked.is_none() {
            let mut b = [0u8; 1];
            match self.reader.read(&mut b) {
                Ok(0) => return Ok(None),
                Ok(_) => self.peeked = Some(b[0]),
                Err(e) => return Err(e.to_string()),
            }
        }
        Ok(self.peeked)
    }

    fn next_byte(&mut self) -> Result<Option<u8>, String> {
        let b = self.peek()?;
        if b.is_some() {
            self.peeked = None;
            self.pos += 1;
        }
        Ok(b)
    }

    fn next_token(&mut self) -> Result<String, String> {
        const MAX_TOKEN_BYTES: usize = 64;
        while let Some(b) = self.peek()? {
            if b == b'#' {
                self.next_byte()?;
                while let Some(cb) = self.next_byte()? {
                    if cb == b'\n' {
                        break;
                    }
                }
            } else if b.is_ascii_whitespace() {
                self.next_byte()?;
            } else {
                break;
            }
        }
        let mut buf = Vec::new();
        while let Some(b) = self.peek()? {
            if b.is_ascii_whitespace() {
                break;
            }
            if buf.len() >= MAX_TOKEN_BYTES {
                return Err("PPM header token is too long".into());
            }
            self.next_byte()?;
            buf.push(b);
        }
        if buf.is_empty() {
            return Err("Truncated PNM header".into());
        }
        String::from_utf8(buf).map_err(|e| e.to_string())
    }
}

fn scale_maxval_to_u16(value: u32, maxval: u32) -> u16 {
    if maxval == 65_535 {
        value as u16
    } else if maxval == 255 {
        (value * 257) as u16
    } else {
        ((u64::from(value) * 65_535 + u64::from(maxval) / 2) / u64::from(maxval.max(1))) as u16
    }
}

fn read_ppm(
    path: &Path,
    resident: usize,
    decode_chunk_override: Option<usize>,
) -> Result<FrameData, String> {
    let io_error = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut file = std::fs::File::open(path).map_err(io_error)?;
    let file_len = file.metadata().map_err(io_error)?.len();

    let (width, height, maxval, bytes_per_sample, pixels, payload_len, data_offset) = {
        let mut hdr = PpmHeaderReader::new(&mut file);
        if hdr.next_token()? != "P6" {
            return Err(format!("{}: only binary P6 PPM is supported", path.display()));
        }
        let width = hdr
            .next_token()?
            .parse::<u32>()
            .map_err(|_| format!("{}: invalid picture width", path.display()))?;
        let height = hdr
            .next_token()?
            .parse::<u32>()
            .map_err(|_| format!("{}: invalid picture height", path.display()))?;
        let maxval = hdr
            .next_token()?
            .parse::<u32>()
            .map_err(|_| format!("{}: invalid PPM maxval", path.display()))?;
        if maxval == 0 || maxval > 65_535 {
            return Err(format!("{}: unsupported PPM maxval {maxval}", path.display()));
        }
        if width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
            return Err(format!("{}: invalid picture dimensions", path.display()));
        }
        let bytes_per_sample = if maxval > 255 { 2usize } else { 1usize };
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| format!("{}: the picture is too large", path.display()))?;
        let payload_len = pixels
            .checked_mul(3)
            .and_then(|n| n.checked_mul(bytes_per_sample))
            .ok_or_else(|| format!("{}: the picture is too large", path.display()))?;
        let sep_pos = hdr.pos;
        let Some(sep) = hdr.next_byte()? else {
            return Err(format!("{}: invalid PPM data separator", path.display()));
        };
        if !sep.is_ascii_whitespace() {
            return Err(format!("{}: invalid PPM data separator", path.display()));
        }
        let next_is_lf = sep == b'\r' && hdr.peek()? == Some(b'\n');
        let data_offset = if next_is_lf
            && file_len.checked_sub(sep_pos + 2) == Some(payload_len as u64)
        {
            sep_pos + 2
        } else {
            sep_pos + 1
        };
        if file_len.checked_sub(data_offset) != Some(payload_len as u64) {
            return Err(format!("{}: PPM pixel count mismatch", path.display()));
        }
        (
            width,
            height,
            maxval,
            bytes_per_sample,
            pixels,
            payload_len,
            data_offset,
        )
    };
    file.seek(SeekFrom::Start(data_offset)).map_err(io_error)?;

    let bit_depth = if maxval > 255 { 16 } else { 8 };
    let rgba16_samples = pixels
        .checked_mul(4)
        .ok_or_else(|| format!("{}: the picture is too large", path.display()))?;
    let rgba16_bytes = rgba16_samples
        .checked_mul(std::mem::size_of::<u16>())
        .ok_or_else(|| format!("{}: the picture is too large", path.display()))?;
    let rgb_bytes = pixels
        .checked_mul(3)
        .ok_or_else(|| format!("{}: the picture is too large", path.display()))?;
    let frame_bytes = rgba16_bytes
        .checked_add(rgb_bytes)
        .ok_or_else(|| format!("{}: the picture is too large", path.display()))?;

    // Atomically reserve the retained pixel buffers (`rgba16` + `rgb`) against
    // the shared process-wide R16 memory ledger BEFORE allocating so concurrent
    // previews cannot race past the active memory ceiling.
    let frame_lease = reserve_preview_memory(frame_bytes, resident)?;

    let (rgba16, rgb, workers, peak_bytes, used_chunk_bytes) = if bytes_per_sample == 1 {
        // Stream 8-bit payload directly into the retained RGB display buffer so
        // no separate full-file copy is ever live alongside `rgb` + `rgba16`.
        let mut rgb = Vec::new();
        rgb.try_reserve_exact(rgb_bytes)
            .map_err(|e| format!("Cannot allocate preview: {e}"))?;
        rgb.resize(rgb_bytes, 0);
        file.read_exact(&mut rgb).map_err(io_error)?;
        let mut rgba16 = Vec::new();
        rgba16
            .try_reserve_exact(rgba16_samples)
            .map_err(|e| format!("Cannot allocate preview: {e}"))?;
        rgba16.resize(rgba16_samples, 0);
        let workers = if maxval == 255 {
            let rgb_ref = &rgb;
            parallel_chunks_1(&mut rgba16, 4, |start_px, dst_band| {
                let count = dst_band.len() / 4;
                let src_band = &rgb_ref[start_px * 3..(start_px + count) * 3];
                for (src, dst) in src_band.chunks_exact(3).zip(dst_band.chunks_exact_mut(4)) {
                    dst[0] = u16::from(src[0]) * 257;
                    dst[1] = u16::from(src[1]) * 257;
                    dst[2] = u16::from(src[2]) * 257;
                    dst[3] = 65_535;
                }
            })
        } else {
            parallel_chunks_2(&mut rgba16, 4, &mut rgb, 3, |_start_px, dst16, rgb_band| {
                for (dst, px) in dst16.chunks_exact_mut(4).zip(rgb_band.chunks_exact_mut(3)) {
                    let r16 = scale_maxval_to_u16(u32::from(px[0]), maxval);
                    let g16 = scale_maxval_to_u16(u32::from(px[1]), maxval);
                    let b16 = scale_maxval_to_u16(u32::from(px[2]), maxval);
                    dst[0] = r16;
                    dst[1] = g16;
                    dst[2] = b16;
                    dst[3] = 65_535;
                    px[0] = narrow_u16_to_u8(r16);
                    px[1] = narrow_u16_to_u8(g16);
                    px[2] = narrow_u16_to_u8(b16);
                }
            })
        };
        (rgba16, rgb, workers, frame_bytes, None)
    } else {
        // Stream 16-bit payload with runtime-configurable chunk sizing in
        // Standard/Performance (atomically reserved against remaining R16
        // headroom alongside `frame_lease`) and uncapped chunking in YOLO mode
        // (reading the full payload in one pass when OS memory allows, with
        // truthful allocation-failure recovery if physical RAM is tight).
        let configured = decode_chunk_override.unwrap_or_else(preview_decode_chunk_bytes);
        if configured > 0 && configured < MIN_PREVIEW_DECODE_CHUNK_BYTES {
            return Err(format!(
                "The decode_chunk_bytes must be 0 (automatic) or at least {MIN_PREVIEW_DECODE_CHUNK_BYTES} bytes, got {configured}"
            ));
        }
        let is_yolo = crate::memory_budget::shared_mode().is_yolo();
        let (chunk_lease, mut chunk_buf) = if is_yolo {
            let mut desired = payload_len.max(MIN_PREVIEW_DECODE_CHUNK_BYTES);
            let mut buf = Vec::new();
            loop {
                let aligned = (desired / MIN_PREVIEW_DECODE_CHUNK_BYTES)
                    .max(1)
                    .saturating_mul(MIN_PREVIEW_DECODE_CHUNK_BYTES);
                let lease = reserve_preview_memory(aligned, resident)?;
                if buf.try_reserve_exact(aligned).is_ok() {
                    buf.resize(aligned, 0);
                    break (lease, buf);
                }
                drop(lease);
                if aligned <= MIN_PREVIEW_DECODE_CHUNK_BYTES {
                    return Err("Cannot allocate preview: out of memory".into());
                }
                desired = (aligned / 2).max(MIN_PREVIEW_DECODE_CHUNK_BYTES);
            }
        } else {
            let preferred = if configured == 0 {
                payload_len
            } else {
                payload_len.min(configured)
            };
            let (lease, granted) = crate::memory_budget::reserve_host_chunk(
                preferred as u64,
                MIN_PREVIEW_DECODE_CHUNK_BYTES as u64,
                MIN_PREVIEW_DECODE_CHUNK_BYTES as u64,
                resident as u64,
            )?;
            let granted_len = usize::try_from(granted)
                .map_err(|_| format!("{}: chunk size overflow", path.display()))?;
            let mut buf = Vec::new();
            buf.try_reserve_exact(granted_len)
                .map_err(|e| format!("Cannot allocate preview: {e}"))?;
            buf.resize(granted_len, 0);
            (lease, buf)
        };
        let chunk_bytes = chunk_buf.len();
        let chunk_pixels = (chunk_bytes / 6).max(1);

        let mut rgba16 = Vec::new();
        rgba16
            .try_reserve_exact(rgba16_samples)
            .map_err(|e| format!("Cannot allocate preview: {e}"))?;
        rgba16.resize(rgba16_samples, 0);
        let mut rgb = Vec::new();
        rgb.try_reserve_exact(rgb_bytes)
            .map_err(|e| format!("Cannot allocate preview: {e}"))?;
        rgb.resize(rgb_bytes, 0);

        let mut max_workers = 1usize;
        let mut offset = 0usize;
        while offset < pixels {
            let take = (pixels - offset).min(chunk_pixels);
            let slice = &mut chunk_buf[..take * 6];
            file.read_exact(slice).map_err(io_error)?;
            let src_ref: &[u8] = slice;
            let dst16_slice = &mut rgba16[offset * 4..(offset + take) * 4];
            let dst8_slice = &mut rgb[offset * 3..(offset + take) * 3];
            let chunk_workers =
                parallel_chunks_2(dst16_slice, 4, dst8_slice, 3, |start_px, dst16, dst8| {
                    let count = dst16.len() / 4;
                    let src_band = &src_ref[start_px * 6..(start_px + count) * 6];
                    for ((src, d16), d8) in src_band
                        .chunks_exact(6)
                        .zip(dst16.chunks_exact_mut(4))
                        .zip(dst8.chunks_exact_mut(3))
                    {
                        let r = scale_maxval_to_u16(
                            u32::from(u16::from_be_bytes([src[0], src[1]])),
                            maxval,
                        );
                        let g = scale_maxval_to_u16(
                            u32::from(u16::from_be_bytes([src[2], src[3]])),
                            maxval,
                        );
                        let b = scale_maxval_to_u16(
                            u32::from(u16::from_be_bytes([src[4], src[5]])),
                            maxval,
                        );
                        d16[0] = r;
                        d16[1] = g;
                        d16[2] = b;
                        d16[3] = 65_535;
                        d8[0] = narrow_u16_to_u8(r);
                        d8[1] = narrow_u16_to_u8(g);
                        d8[2] = narrow_u16_to_u8(b);
                    }
                });
            max_workers = max_workers.max(chunk_workers);
            offset += take;
        }
        let peak_bytes = frame_bytes.saturating_add(chunk_bytes);
        drop(chunk_buf);
        drop(chunk_lease);
        (rgba16, rgb, max_workers, peak_bytes, Some(chunk_bytes))
    };
    drop(file);

    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "ppm".to_owned(),
        codec: if bit_depth == 16 { "raw_rgb16" } else { "raw_rgb8" }.to_owned(),
        bit_depth,
        channels: 3,
        has_alpha: false,
        ..Default::default()
    };
    FrameData::from_rgba16_and_rgb_leased(
        width,
        height,
        rgba16,
        rgb,
        bit_depth,
        false,
        ColorMetadata::default(),
        media,
        DecodeTelemetry {
            workers,
            peak_bytes,
            chunk_bytes: used_chunk_bytes,
        },
        frame_lease,
    )
}

/// Read binary P7 PAM (8-bit or 16-bit RGB, RGBA, Grayscale, Grayscale+Alpha).
fn read_pam(path: &Path, resident: usize) -> Result<FrameData, String> {
    let bytes = reserve_file_within_budget(path, resident)?;
    let mut pos = 0usize;
    let mut read_line = || -> Option<&str> {
        if pos >= bytes.len() {
            return None;
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos] != b'\n' {
            pos += 1;
        }
        let end = pos;
        if pos < bytes.len() && bytes[pos] == b'\n' {
            pos += 1;
        }
        std::str::from_utf8(&bytes[start..end])
            .ok()
            .map(|s| s.trim_end_matches('\r'))
    };
    if read_line() != Some("P7") {
        return Err(format!("{}: invalid PAM header", path.display()));
    }
    let mut width = 0u32;
    let mut height = 0u32;
    let mut depth = 0u8;
    let mut maxval = 0u32;
    let mut tupltype = String::new();
    let mut ended = false;
    while let Some(line) = read_line() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "ENDHDR" {
            ended = true;
            break;
        }
        let mut parts = trimmed.split_whitespace();
        let key = parts.next().unwrap_or("");
        let val = parts.next().unwrap_or("");
        match key {
            "WIDTH" => width = val.parse().map_err(|_| "Invalid PAM WIDTH")?,
            "HEIGHT" => height = val.parse().map_err(|_| "Invalid PAM HEIGHT")?,
            "DEPTH" => depth = val.parse().map_err(|_| "Invalid PAM DEPTH")?,
            "MAXVAL" => maxval = val.parse().map_err(|_| "Invalid PAM MAXVAL")?,
            "TUPLTYPE" => tupltype = val.to_owned(),
            _ => {}
        }
    }
    if !ended || width == 0 || height == 0 || !matches!(depth, 1..=4) || maxval == 0 || maxval > 65_535
    {
        return Err(format!("{}: invalid PAM header parameters", path.display()));
    }
    let bps = if maxval > 255 { 2usize } else { 1usize };
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("PAM dimensions overflow")?;
    let expected = pixels
        .checked_mul(usize::from(depth))
        .and_then(|n| n.checked_mul(bps))
        .ok_or("PAM pixel size overflow")?;
    let payload = bytes
        .get(pos..)
        .filter(|s| s.len() == expected)
        .ok_or_else(|| format!("{}: PAM pixel count mismatch", path.display()))?;

    let mut rgba16 = reserve_u16_buffer(pixels * 4, resident)?;
    let has_alpha = matches!(depth, 2 | 4) || tupltype.contains("ALPHA");
    let read_sample = |slice: &[u8], idx: usize| -> u16 {
        let v = if bps == 1 {
            u32::from(slice[idx])
        } else {
            u32::from(u16::from_be_bytes([slice[idx * 2], slice[idx * 2 + 1]]))
        };
        scale_maxval_to_u16(v, maxval)
    };
    let conv_workers = parallel_chunks_1(&mut rgba16, 4, |start_px, dst_band| {
        let count = dst_band.len() / 4;
        for i in 0..count {
            let p = start_px + i;
            let base = p * usize::from(depth);
            let dst = i * 4;
            match depth {
                1 => {
                    let g = read_sample(payload, base);
                    dst_band[dst] = g;
                    dst_band[dst + 1] = g;
                    dst_band[dst + 2] = g;
                    dst_band[dst + 3] = 65_535;
                }
                2 => {
                    let g = read_sample(payload, base);
                    let a = read_sample(payload, base + 1);
                    dst_band[dst] = g;
                    dst_band[dst + 1] = g;
                    dst_band[dst + 2] = g;
                    dst_band[dst + 3] = a;
                }
                3 => {
                    dst_band[dst] = read_sample(payload, base);
                    dst_band[dst + 1] = read_sample(payload, base + 1);
                    dst_band[dst + 2] = read_sample(payload, base + 2);
                    dst_band[dst + 3] = 65_535;
                }
                4 => {
                    dst_band[dst] = read_sample(payload, base);
                    dst_band[dst + 1] = read_sample(payload, base + 1);
                    dst_band[dst + 2] = read_sample(payload, base + 2);
                    dst_band[dst + 3] = read_sample(payload, base + 3);
                }
                _ => unreachable!(),
            }
        }
    });
    let peak_with_file = bytes
        .len()
        .saturating_add(rgba16.len().saturating_mul(std::mem::size_of::<u16>()));
    drop(bytes);
    let bit_depth = if maxval > 255 { 16 } else { 8 };
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "pam".to_owned(),
        codec: match (bit_depth, has_alpha) {
            (16, true) => "raw_rgba16",
            (16, false) => "raw_rgb16",
            (_, true) => "raw_rgba8",
            (_, false) => "raw_rgb8",
        }
        .to_owned(),
        bit_depth,
        channels: if has_alpha { 4 } else { 3 },
        has_alpha,
        ..Default::default()
    };
    let mut frame = FrameData::from_leased_rgba16(
        width,
        height,
        rgba16,
        bit_depth,
        has_alpha,
        ColorMetadata::default(),
        media,
        resident,
    )?;
    frame.decode.workers = frame.decode.workers.max(conv_workers);
    frame.decode.peak_bytes = frame.decode.peak_bytes.max(peak_with_file);
    Ok(frame)
}

/// Read a Radiance HDR picture as a still source. The decoded light values
/// ride a 16-bit carrier: pictures that reach past 1.0 travel on the PQ curve
/// against the 10000 nit reference, and pictures that stay at or below 1.0
/// travel as linear light. Source CIE 1931 `PRIMARIES` are preserved when the
/// header carries them.
fn read_hdr(path: &Path, resident: usize) -> Result<FrameData, String> {
    let bytes = reserve_file_within_budget(path, resident)?;
    let decoded = crate::radiance_hdr::decode_with_resident(&bytes, resident)?;
    let width = decoded.width as usize;
    let height = decoded.height as usize;
    let peak = decoded
        .pixels
        .iter()
        .flat_map(|pixel| pixel.iter().copied())
        .fold(0.0f64, f64::max);
    let hdr = peak > 1.0;
    let pixels = decoded.pixels.len();
    let mut rgba16 = reserve_u16_buffer(pixels * 4, resident)?;
    for dst_row in 0..height {
        let src_row = if decoded.top_down {
            dst_row
        } else {
            height - 1 - dst_row
        };
        for col in 0..width {
            let channels = decoded.pixels[src_row * width + col];
            let base = (dst_row * width + col) * 4;
            for c in 0..3 {
                let light = channels[c].max(0.0);
                let signal = if hdr {
                    TransferFunction::PerceptualQuantiser
                        .from_linear(light / crate::hdr_color::QUANTISER_PEAK)
                } else {
                    light.min(1.0)
                };
                rgba16[base + c] = (signal * 65_535.0).round().clamp(0.0, 65_535.0) as u16;
            }
            rgba16[base + 3] = 65_535;
        }
    }
    let peak_with_file = bytes
        .len()
        .saturating_add(decoded.leased_bytes() as usize)
        .saturating_add(rgba16.len().saturating_mul(std::mem::size_of::<u16>()));
    let decoded_width = decoded.width;
    let decoded_height = decoded.height;
    let decoded_primaries = decoded.primaries;
    drop(decoded);
    drop(bytes);
    let primaries_name = decoded_primaries
        .as_ref()
        .and_then(crate::radiance_hdr::primaries_name)
        .unwrap_or(if hdr { "bt2020" } else { "bt709" });
    let space_name = if primaries_name == "bt709" && !hdr {
        "srgb"
    } else {
        primaries_name
    };
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "radiance_hdr".to_owned(),
        codec: "rgbe".to_owned(),
        bit_depth: 16,
        channels: 3,
        has_alpha: false,
        ..Default::default()
    };
    let color = ColorMetadata {
        primaries: primaries_name.to_owned(),
        transfer: if hdr { "pq" } else { "linear" }.to_owned(),
        matrix: "rgb".to_owned(),
        range: "full".to_owned(),
        space: space_name.to_owned(),
        hdr: hdr || primaries_name == "bt2020",
        content_peak_nits: if hdr { 1000.0 } else { 100.0 },
        display_peak_nits: if hdr { 1000.0 } else { 100.0 },
        ..Default::default()
    };
    let mut frame = FrameData::from_leased_rgba16(
        decoded_width,
        decoded_height,
        rgba16,
        16,
        false,
        color,
        media,
        resident,
    )?;
    frame.decode.peak_bytes = frame.decode.peak_bytes.max(peak_with_file);
    Ok(frame)
}

/// Read uncompressed 24-bit BGR or 32-bit BGRA BMP into 16-bit RGBA.
fn read_bmp(path: &Path, resident: usize) -> Result<FrameData, String> {
    let data = reserve_file_within_budget(path, resident)?;
    if data.len() < 54 || &data[0..2] != b"BM" {
        return Err(format!("{}: invalid BMP header", path.display()));
    }
    let pixel_offset = u32::from_le_bytes([data[10], data[11], data[12], data[13]]) as usize;
    let dib_size = u32::from_le_bytes([data[14], data[15], data[16], data[17]]);
    if dib_size < 40 {
        return Err(format!("{}: unsupported BMP DIB header", path.display()));
    }
    let width_i = i32::from_le_bytes([data[18], data[19], data[20], data[21]]);
    let height_i = i32::from_le_bytes([data[22], data[23], data[24], data[25]]);
    let planes = u16::from_le_bytes([data[26], data[27]]);
    let bpp = u16::from_le_bytes([data[28], data[29]]);
    let compression = u32::from_le_bytes([data[30], data[31], data[32], data[33]]);
    if width_i <= 0 || height_i == 0 || planes != 1 || !matches!(bpp, 24 | 32) {
        return Err(format!("{}: unsupported BMP geometry or depth {bpp}", path.display()));
    }
    if !matches!(compression, 0 | 3) {
        return Err(format!("{}: compressed BMP is unsupported", path.display()));
    }
    let width = width_i as u32;
    let height = height_i.unsigned_abs();
    let top_down = height_i < 0;
    let bpp_bytes = usize::from(bpp / 8);
    let row_stride = ((width as usize) * bpp_bytes).div_ceil(4) * 4;
    let needed = pixel_offset
        .checked_add(row_stride.checked_mul(height as usize).ok_or("BMP overflow")?)
        .ok_or("BMP offset overflow")?;
    if data.len() < needed {
        return Err(format!("{}: truncated BMP raster", path.display()));
    }
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("BMP dimensions overflow")?;
    let mut rgba16 = reserve_u16_buffer(pixels * 4, resident)?;
    let has_alpha = bpp == 32;
    let w = width as usize;
    let h = height as usize;
    let data_ref: &[u8] = &data;
    let conv_workers = parallel_chunks_1(&mut rgba16, w * 4, |start_row, band| {
        let rows = band.len() / (w * 4);
        for r in 0..rows {
            let y = start_row + r;
            let src_y = if top_down { y } else { (h - 1) - y };
            let row =
                &data_ref[pixel_offset + src_y * row_stride..pixel_offset + (src_y + 1) * row_stride];
            let dst_row = &mut band[r * w * 4..(r + 1) * w * 4];
            for x in 0..w {
                let s = x * bpp_bytes;
                let d = x * 4;
                dst_row[d] = u16::from(row[s + 2]) * 257;
                dst_row[d + 1] = u16::from(row[s + 1]) * 257;
                dst_row[d + 2] = u16::from(row[s]) * 257;
                dst_row[d + 3] = if has_alpha {
                    u16::from(row[s + 3]) * 257
                } else {
                    65_535
                };
            }
        }
    });
    let peak_with_file = data
        .len()
        .saturating_add(rgba16.len().saturating_mul(std::mem::size_of::<u16>()));
    drop(data);
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "bmp".to_owned(),
        codec: if has_alpha { "raw_bgra8" } else { "raw_bgr8" }.to_owned(),
        bit_depth: 8,
        channels: if has_alpha { 4 } else { 3 },
        has_alpha,
        ..Default::default()
    };
    let mut frame = FrameData::from_leased_rgba16(
        width,
        height,
        rgba16,
        8,
        has_alpha,
        ColorMetadata::default(),
        media,
        resident,
    )?;
    frame.decode.workers = frame.decode.workers.max(conv_workers);
    frame.decode.peak_bytes = frame.decode.peak_bytes.max(peak_with_file);
    Ok(frame)
}

// ---------------------------------------------------------------------------
// Full Pure-Rust RFC 1951 DEFLATE + RFC 2083 PNG Decoder (8/16-bit + Alpha + HDR chunks)
// ---------------------------------------------------------------------------

fn crc32_png(kind: &[u8; 4], payload: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in kind.iter().chain(payload.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                0xedb8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32_zlib(data: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    (s2 << 16) | s1
}

struct BitStream<'a> {
    data: &'a [u8],
    byte: usize,
    bit: u8,
}

impl<'a> BitStream<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte: 0,
            bit: 0,
        }
    }

    fn read_bits(&mut self, count: u8) -> Result<u32, String> {
        let mut out = 0u32;
        for i in 0..count {
            let b = *self
                .data
                .get(self.byte)
                .ok_or("Truncated PNG DEFLATE stream")?;
            out |= u32::from((b >> self.bit) & 1) << i;
            self.bit += 1;
            if self.bit == 8 {
                self.bit = 0;
                self.byte += 1;
            }
        }
        Ok(out)
    }

    fn align_byte(&mut self) {
        if self.bit != 0 {
            self.bit = 0;
            self.byte += 1;
        }
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if usize::from(l) >= counts.len() {
                return Err("Invalid PNG Huffman code length".into());
            }
            if l > 0 {
                counts[usize::from(l)] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut sum = 0u16;
        for bits in 1..16 {
            offsets[bits] = sum;
            sum = sum
                .checked_add(counts[bits])
                .ok_or("PNG Huffman table overflow")?;
        }
        let mut symbols = vec![0u16; sum as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[usize::from(l)] as usize;
                symbols[idx] = sym as u16;
                offsets[usize::from(l)] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, bits: &mut BitStream<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= bits.read_bits(1)? as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("Invalid PNG Huffman code".into())
    }
}

pub fn inflate_zlib_into_public(
    data: &[u8],
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<(), String> {
    inflate_zlib_into(data, out, max_bytes)
}

fn inflate_zlib_into(data: &[u8], out: &mut Vec<u8>, max_bytes: usize) -> Result<(), String> {
    if data.len() < 6 {
        return Err("Truncated PNG zlib stream".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0f) != 8 || (cmf >> 4) > 7 || ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err("Invalid PNG zlib header".into());
    }
    if flg & 0x20 != 0 {
        return Err("Preset zlib dictionary in PNG is unsupported".into());
    }
    let mut bits = BitStream::new(&data[2..]);
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let final_block = bits.read_bits(1)?;
        let btype = bits.read_bits(2)?;
        match btype {
            0 => {
                bits.align_byte();
                if bits.byte + 4 > bits.data.len() {
                    return Err("Truncated stored PNG block".into());
                }
                let len = u16::from_le_bytes([bits.data[bits.byte], bits.data[bits.byte + 1]]);
                let nlen = u16::from_le_bytes([bits.data[bits.byte + 2], bits.data[bits.byte + 3]]);
                if len != !nlen {
                    return Err("Corrupt stored PNG block length".into());
                }
                bits.byte += 4;
                let end = bits.byte + usize::from(len);
                if end > bits.data.len() {
                    return Err("Truncated stored PNG block data".into());
                }
                if out.len().saturating_add(usize::from(len)) > max_bytes {
                    return Err("PNG inflated size exceeds memory budget".into());
                }
                out.extend_from_slice(&bits.data[bits.byte..end]);
                bits.byte = end;
            }
            1 | 2 => {
                let (lit_tbl, dist_tbl) = if btype == 1 {
                    let mut lit = vec![0u8; 288];
                    lit[..144].fill(8);
                    lit[144..256].fill(9);
                    lit[256..280].fill(7);
                    lit[280..288].fill(8);
                    let dist = vec![5u8; 32];
                    (HuffTable::from_lengths(&lit)?, HuffTable::from_lengths(&dist)?)
                } else {
                    let hlit = bits.read_bits(5)? as usize + 257;
                    let hdist = bits.read_bits(5)? as usize + 1;
                    let hclen = bits.read_bits(4)? as usize + 4;
                    let mut cl = [0u8; 19];
                    for i in 0..hclen {
                        cl[CL_ORDER[i]] = bits.read_bits(3)? as u8;
                    }
                    let cl_tbl = HuffTable::from_lengths(&cl)?;
                    let total = hlit + hdist;
                    let mut lens = Vec::with_capacity(total);
                    while lens.len() < total {
                        let sym = cl_tbl.decode(&mut bits)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last().ok_or("Invalid PNG repeat code")?;
                                let repeat = bits.read_bits(2)? as usize + 3;
                                for _ in 0..repeat {
                                    if lens.len() >= total {
                                        return Err("PNG code length table overflow".into());
                                    }
                                    lens.push(prev);
                                }
                            }
                            17 => {
                                let repeat = bits.read_bits(3)? as usize + 3;
                                for _ in 0..repeat {
                                    if lens.len() >= total {
                                        return Err("PNG code length table overflow".into());
                                    }
                                    lens.push(0);
                                }
                            }
                            18 => {
                                let repeat = bits.read_bits(7)? as usize + 11;
                                for _ in 0..repeat {
                                    if lens.len() >= total {
                                        return Err("PNG code length table overflow".into());
                                    }
                                    lens.push(0);
                                }
                            }
                            _ => return Err("Invalid PNG code-length symbol".into()),
                        }
                    }
                    (
                        HuffTable::from_lengths(&lens[..hlit])?,
                        HuffTable::from_lengths(&lens[hlit..])?,
                    )
                };
                loop {
                    let sym = lit_tbl.decode(&mut bits)?;
                    if sym < 256 {
                        if out.len() >= max_bytes {
                            return Err("PNG inflated size exceeds memory budget".into());
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = usize::from(sym) - 257;
                        if li >= LEN_BASE.len() {
                            return Err("Invalid PNG length symbol".into());
                        }
                        let length =
                            usize::from(LEN_BASE[li]) + bits.read_bits(LEN_EXTRA[li])? as usize;
                        let di = usize::from(dist_tbl.decode(&mut bits)?);
                        if di >= DIST_BASE.len() {
                            return Err("Invalid PNG distance symbol".into());
                        }
                        let dist =
                            usize::from(DIST_BASE[di]) + bits.read_bits(DIST_EXTRA[di])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("Invalid PNG back-reference distance".into());
                        }
                        if out.len().saturating_add(length) > max_bytes {
                            return Err("PNG inflated size exceeds memory budget".into());
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err("Invalid PNG DEFLATE block type".into()),
        }
        if final_block != 0 {
            break;
        }
    }
    bits.align_byte();
    if bits.byte + 4 <= bits.data.len() {
        let expected = u32::from_be_bytes([
            bits.data[bits.byte],
            bits.data[bits.byte + 1],
            bits.data[bits.byte + 2],
            bits.data[bits.byte + 3],
        ]);
        if adler32_zlib(out) != expected {
            return Err("PNG zlib checksum mismatch".into());
        }
    }
    Ok(())
}

fn png_paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = i32::from(a) + i32::from(b) - i32::from(c);
    let pa = (p - i32::from(a)).abs();
    let pb = (p - i32::from(b)).abs();
    let pc = (p - i32::from(c)).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn png_defilter(filter: u8, row: &mut [u8], prev: &[u8], bpp: usize) -> Result<(), String> {
    match filter {
        0 => Ok(()),
        1 => {
            for i in bpp..row.len() {
                row[i] = row[i].wrapping_add(row[i - bpp]);
            }
            Ok(())
        }
        2 => {
            for i in 0..row.len() {
                row[i] = row[i].wrapping_add(prev[i]);
            }
            Ok(())
        }
        3 => {
            for i in 0..row.len() {
                let left = if i >= bpp { u16::from(row[i - bpp]) } else { 0 };
                let up = u16::from(prev[i]);
                row[i] = row[i].wrapping_add(((left + up) >> 1) as u8);
            }
            Ok(())
        }
        4 => {
            for i in 0..row.len() {
                let left = if i >= bpp { row[i - bpp] } else { 0 };
                let up = prev[i];
                let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
                row[i] = row[i].wrapping_add(png_paeth(left, up, up_left));
            }
            Ok(())
        }
        other => Err(format!("Unsupported PNG scanline filter {other}")),
    }
}

/// Read an 8-bit or 16-bit PNG (RGB, RGBA, Gray, Gray+Alpha, Indexed+tRNS, Adam7)
/// preserving native 16-bit samples, real alpha, and `cICP`/`sRGB`/`gAMA`/`mDCv`/`cLLi` metadata.
fn read_png(path: &Path, resident: usize) -> Result<FrameData, String> {
    let data = reserve_file_within_budget(path, resident)?;
    if data.len() < 8 || data[..8] != [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        return Err(format!("{}: invalid PNG signature", path.display()));
    }

    // Pre-scan chunk lengths from the already-leased file buffer so IDAT/PLTE/tRNS
    // allocations are atomically reserved in the R16 ledger BEFORE allocating.
    let mut scan_off = 8usize;
    let mut idat_total = 0usize;
    let mut aux_total = 0usize;
    while scan_off + 12 <= data.len() {
        let clen = u32::from_be_bytes([
            data[scan_off],
            data[scan_off + 1],
            data[scan_off + 2],
            data[scan_off + 3],
        ]) as usize;
        let kind = [
            data[scan_off + 4],
            data[scan_off + 5],
            data[scan_off + 6],
            data[scan_off + 7],
        ];
        if scan_off.checked_add(12).and_then(|n| n.checked_add(clen)).is_none_or(|end| end > data.len()) {
            return Err(format!("{}: truncated PNG chunk", path.display()));
        }
        match &kind {
            b"IDAT" => {
                idat_total = idat_total
                    .checked_add(clen)
                    .ok_or("PNG IDAT size overflow")?;
            }
            b"PLTE" | b"tRNS" => {
                aux_total = aux_total
                    .checked_add(clen)
                    .ok_or("PNG ancillary chunk size overflow")?;
            }
            b"IEND" => break,
            _ => {}
        }
        scan_off += 12 + clen;
    }

    let compressed_lease = reserve_preview_memory(idat_total, resident)?;
    let aux_lease = reserve_preview_memory(aux_total, resident)?;
    let mut compressed = Vec::new();
    compressed
        .try_reserve_exact(idat_total)
        .map_err(|e| format!("Cannot allocate preview: {e}"))?;

    let mut offset = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette = Vec::new();
    let mut trns = None;
    let mut ended = false;
    let mut color = ColorMetadata::default();

    while offset + 12 <= data.len() {
        let clen = u32::from_be_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]) as usize;
        let kind = [
            data[offset + 4],
            data[offset + 5],
            data[offset + 6],
            data[offset + 7],
        ];
        if offset + 12 + clen > data.len() {
            return Err(format!("{}: truncated PNG chunk", path.display()));
        }
        let payload = &data[offset + 8..offset + 8 + clen];
        let expected_crc = u32::from_be_bytes([
            data[offset + 8 + clen],
            data[offset + 9 + clen],
            data[offset + 10 + clen],
            data[offset + 11 + clen],
        ]);
        if crc32_png(&kind, payload) != expected_crc {
            return Err(format!("{}: PNG chunk CRC mismatch", path.display()));
        }
        match &kind {
            b"IHDR" => {
                if clen != 13 {
                    return Err(format!("{}: invalid PNG IHDR length", path.display()));
                }
                width = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                height = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                depth = payload[8];
                color_type = payload[9];
                if payload[10] != 0 || payload[11] != 0 || payload[12] > 1 {
                    return Err(format!("{}: unsupported PNG compression/filter/interlace", path.display()));
                }
                interlace = payload[12];
            }
            b"PLTE" => {
                palette.clear();
                palette
                    .try_reserve_exact(payload.len())
                    .map_err(|e| format!("Cannot allocate preview: {e}"))?;
                palette.extend_from_slice(payload);
            }
            b"tRNS" => {
                let mut t = Vec::new();
                t.try_reserve_exact(payload.len())
                    .map_err(|e| format!("Cannot allocate preview: {e}"))?;
                t.extend_from_slice(payload);
                trns = Some(t);
            }
            b"IDAT" => {
                compressed.extend_from_slice(payload);
            }
            b"cICP" if clen == 4 => {
                let primaries = match payload[0] {
                    9 => "bt2020",
                    12 => "display_p3",
                    6 | 5 => "bt601",
                    _ => "bt709",
                };
                let transfer = match payload[1] {
                    16 => "pq",
                    18 => "hlg",
                    8 => "linear",
                    13 => "srgb",
                    _ => "bt709",
                };
                let full_range = payload[3] != 0;
                color.primaries = primaries.to_owned();
                color.space = primaries.to_owned();
                color.transfer = transfer.to_owned();
                color.range = if full_range { "full" } else { "limited" }.to_owned();
                color.hdr = matches!(transfer, "pq" | "hlg") || primaries == "bt2020";
                color.content_peak_nits = if matches!(transfer, "pq" | "hlg") {
                    1000.0
                } else {
                    100.0
                };
                color.display_peak_nits = color.content_peak_nits;
                color.target_space = color.space.clone();
                color.target_transfer = color.transfer.clone();
            }
            b"sRGB" if clen == 1 => {
                if !color.hdr {
                    color.space = "srgb".to_owned();
                    color.transfer = "srgb".to_owned();
                    color.primaries = "bt709".to_owned();
                    color.target_space = "srgb".to_owned();
                    color.target_transfer = "srgb".to_owned();
                }
            }
            b"mDCv" if clen == 24 => {
                let max_l = u32::from_be_bytes([payload[16], payload[17], payload[18], payload[19]]);
                if max_l > 0 {
                    let nits = f64::from(max_l) / 10_000.0;
                    color.mastering_max_nits = Some(nits);
                    if color.hdr {
                        color.content_peak_nits = nits.max(100.0);
                    }
                }
            }
            b"cLLi" if clen == 8 => {
                let max_cll = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                let max_fall = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                if max_cll > 0 {
                    let cll = (max_cll / 10_000).min(u32::from(u16::MAX)) as u16;
                    color.max_cll = Some(cll.max(1));
                    if color.hdr {
                        color.content_peak_nits = f64::from(cll.max(100));
                    }
                }
                if max_fall > 0 {
                    color.max_fall = Some(((max_fall / 10_000).min(u32::from(u16::MAX)) as u16).max(1));
                }
            }
            b"IEND" => {
                ended = true;
                break;
            }
            _ => {}
        }
        offset += 12 + clen;
    }

    let file_len = data.len();
    drop(data);
    let mut peak_bytes = file_len
        .saturating_add(compressed.len())
        .saturating_add(aux_total);

    if !ended || width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
        return Err(format!("{}: invalid or incomplete PNG", path.display()));
    }
    let channels: usize = match color_type {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err(format!("{}: unsupported PNG colour type {color_type}", path.display())),
    };
    let allowed: &[u8] = match color_type {
        0 => &[1, 2, 4, 8, 16],
        3 => &[1, 2, 4, 8],
        _ => &[8, 16],
    };
    if !allowed.contains(&depth) {
        return Err(format!("{}: unsupported PNG bit depth {depth}", path.display()));
    }
    if color_type == 3 && palette.is_empty() {
        return Err(format!("{}: indexed PNG missing PLTE", path.display()));
    }

    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("PNG dimensions overflow")?;
    const ADAM7: [(usize, usize, usize, usize); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    let (expected_raw_len, max_stride) = if interlace == 0 {
        let bits_per_row = (width as usize)
            .checked_mul(channels)
            .and_then(|n| n.checked_mul(usize::from(depth)))
            .ok_or("PNG raster size overflow")?;
        let stride = bits_per_row.div_ceil(8);
        let expected = stride
            .checked_add(1)
            .and_then(|s| s.checked_mul(height as usize))
            .ok_or("PNG raster size overflow")?;
        (expected, stride)
    } else {
        let mut total = 0usize;
        let mut max_s = 0usize;
        for (x0, y0, dx, dy) in ADAM7 {
            if x0 >= width as usize || y0 >= height as usize {
                continue;
            }
            let pw = (width as usize - x0).div_ceil(dx);
            let ph = (height as usize - y0).div_ceil(dy);
            let bits_per_row = pw
                .checked_mul(channels)
                .and_then(|n| n.checked_mul(usize::from(depth)))
                .ok_or("PNG Adam7 size overflow")?;
            let stride = bits_per_row.div_ceil(8);
            let need = stride
                .checked_add(1)
                .and_then(|s| s.checked_mul(ph))
                .ok_or("PNG Adam7 size overflow")?;
            total = total.checked_add(need).ok_or("PNG Adam7 size overflow")?;
            max_s = max_s.max(stride);
        }
        (total, max_s)
    };

    // Reserve the exact inflated scanline buffer BEFORE calling inflate_zlib_into
    // so decompression never allocates unreserved bytes.
    let raw_lease = reserve_preview_memory(expected_raw_len, resident)?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(expected_raw_len)
        .map_err(|e| format!("Cannot allocate preview: {e}"))?;
    inflate_zlib_into(&compressed, &mut raw, expected_raw_len)?;
    peak_bytes = peak_bytes.max(compressed.len().saturating_add(raw.len()));
    drop(compressed);
    drop(compressed_lease);
    let mut rgba16 = reserve_u16_buffer(pixels * 4, resident)?;
    let scratch_len = max_stride
        .checked_mul(2)
        .ok_or("PNG scanline scratch overflow")?;
    let mut scanline_scratch = reserve_byte_buffer(scratch_len, resident)?;
    peak_bytes = peak_bytes.max(
        raw.len()
            .saturating_add(rgba16.len().saturating_mul(std::mem::size_of::<u16>()))
            .saturating_add(scratch_len),
    );
    let bpp = (channels * usize::from(depth)).div_ceil(8).max(1);
    let has_alpha = matches!(color_type, 4 | 6) || trns.is_some();

    let decode_pixel = |row: &[u8], x: usize| -> Result<[u16; 4], String> {
        let d = usize::from(depth);
        let read_bits = |bit_off: usize| -> Result<u32, String> {
            let mut val = 0u32;
            for b in 0..d {
                let pos = bit_off + b;
                let byte = *row.get(pos / 8).ok_or("Truncated PNG scanline")?;
                val = (val << 1) | u32::from((byte >> (7 - (pos % 8))) & 1);
            }
            Ok(val)
        };
        let to16 = |v: u32| -> u16 {
            let maxv = (1u32 << d) - 1;
            scale_maxval_to_u16(v, maxv)
        };
        let base = x * channels * d;
        match color_type {
            0 => {
                let v = read_bits(base)?;
                let g = to16(v);
                let a = trns
                    .as_deref()
                    .and_then(|t| (t.len() == 2).then(|| u32::from(u16::from_be_bytes([t[0], t[1]]))))
                    .map(|key| if key == v { 0 } else { 65_535 })
                    .unwrap_or(65_535);
                Ok([g, g, g, a])
            }
            2 => {
                let r = read_bits(base)?;
                let g = read_bits(base + d)?;
                let b = read_bits(base + 2 * d)?;
                let a = trns
                    .as_deref()
                    .filter(|t| t.len() == 6)
                    .map(|t| {
                        let kr = u32::from(u16::from_be_bytes([t[0], t[1]]));
                        let kg = u32::from(u16::from_be_bytes([t[2], t[3]]));
                        let kb = u32::from(u16::from_be_bytes([t[4], t[5]]));
                        if kr == r && kg == g && kb == b { 0 } else { 65_535 }
                    })
                    .unwrap_or(65_535);
                Ok([to16(r), to16(g), to16(b), a])
            }
            3 => {
                let idx = read_bits(base)? as usize;
                let p = idx * 3;
                if p + 2 >= palette.len() {
                    return Err("PNG palette index out of bounds".into());
                }
                let a = trns
                    .as_deref()
                    .and_then(|t| t.get(idx).copied())
                    .map(|v| u16::from(v) * 257)
                    .unwrap_or(65_535);
                Ok([
                    u16::from(palette[p]) * 257,
                    u16::from(palette[p + 1]) * 257,
                    u16::from(palette[p + 2]) * 257,
                    a,
                ])
            }
            4 => {
                let g = to16(read_bits(base)?);
                let a = to16(read_bits(base + d)?);
                Ok([g, g, g, a])
            }
            6 => {
                let r = to16(read_bits(base)?);
                let g = to16(read_bits(base + d)?);
                let b = to16(read_bits(base + 2 * d)?);
                let a = to16(read_bits(base + 3 * d)?);
                Ok([r, g, b, a])
            }
            _ => unreachable!(),
        }
    };

    let mut pos = 0usize;
    if interlace == 0 {
        let stride = max_stride;
        if raw.len() < expected_raw_len {
            return Err(format!("{}: truncated PNG raster", path.display()));
        }
        let (prev, curr) = scanline_scratch.split_at_mut(stride);
        prev.fill(0);
        for y in 0..height as usize {
            let filter = raw[pos];
            pos += 1;
            curr.copy_from_slice(&raw[pos..pos + stride]);
            pos += stride;
            png_defilter(filter, curr, prev, bpp)?;
            for x in 0..width as usize {
                let px = decode_pixel(curr, x)?;
                let dst = (y * width as usize + x) * 4;
                rgba16[dst..dst + 4].copy_from_slice(&px);
            }
            prev.copy_from_slice(curr);
        }
    } else {
        for (x0, y0, dx, dy) in ADAM7 {
            if x0 >= width as usize || y0 >= height as usize {
                continue;
            }
            let pw = (width as usize - x0).div_ceil(dx);
            let ph = (height as usize - y0).div_ceil(dy);
            let stride = (pw * channels * usize::from(depth)).div_ceil(8);
            let need = (stride + 1)
                .checked_mul(ph)
                .ok_or("PNG Adam7 size overflow")?;
            if pos + need > raw.len() {
                return Err(format!("{}: truncated interlaced PNG raster", path.display()));
            }
            let (prev_full, curr_full) = scanline_scratch.split_at_mut(max_stride);
            let prev = &mut prev_full[..stride];
            let curr = &mut curr_full[..stride];
            prev.fill(0);
            for py in 0..ph {
                let filter = raw[pos];
                pos += 1;
                curr.copy_from_slice(&raw[pos..pos + stride]);
                pos += stride;
                png_defilter(filter, curr, prev, bpp)?;
                let y = y0 + py * dy;
                for px_i in 0..pw {
                    let px = decode_pixel(curr, px_i)?;
                    let x = x0 + px_i * dx;
                    let dst = (y * width as usize + x) * 4;
                    rgba16[dst..dst + 4].copy_from_slice(&px);
                }
                prev.copy_from_slice(curr);
            }
        }
    }

    drop(scanline_scratch);
    drop(raw);
    drop(raw_lease);
    drop(palette);
    drop(trns);
    drop(aux_lease);
    let bit_depth = if depth == 16 { 16 } else { 8 };
    let media = MediaMetadata {
        kind: "image".to_owned(),
        container: "png".to_owned(),
        codec: match (bit_depth, has_alpha) {
            (16, true) => "png_rgba16",
            (16, false) => "png_rgb16",
            (_, true) => "png_rgba8",
            (_, false) => "png_rgb8",
        }
        .to_owned(),
        bit_depth,
        channels: if has_alpha { 4 } else { 3 },
        has_alpha,
        ..Default::default()
    };
    let mut frame = FrameData::from_leased_rgba16(
        width,
        height,
        rgba16,
        bit_depth,
        has_alpha,
        color,
        media,
        resident,
    )?;
    frame.decode.peak_bytes = frame.decode.peak_bytes.max(peak_bytes);
    Ok(frame)
}

// ---------------------------------------------------------------------------
// Output Encoders (PPM 8/16-bit, PAM 8/16-bit RGBA, PNG 8/16-bit RGBA/RGB, BMP 32-bit)
// ---------------------------------------------------------------------------

/// Supported preview output extensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Ppm,
    Pam,
    Png,
    Bmp,
    Tiff,
}

impl OutputFormat {
    pub fn from_path(path: &Path) -> Result<Self, String> {
        match path.extension().and_then(|e| e.to_str()) {
            Some(ext) if ext.eq_ignore_ascii_case("ppm") => Ok(Self::Ppm),
            Some(ext) if ext.eq_ignore_ascii_case("pam") => Ok(Self::Pam),
            Some(ext) if ext.eq_ignore_ascii_case("png") => Ok(Self::Png),
            Some(ext) if ext.eq_ignore_ascii_case("bmp") => Ok(Self::Bmp),
            Some(ext) if ext.eq_ignore_ascii_case("tif") || ext.eq_ignore_ascii_case("tiff") => {
                Ok(Self::Tiff)
            }
            Some(ext) => Err(format!(
                "The preview output must use .ppm, .pam, .png, .bmp, .tif or .tiff, got .{ext}"
            )),
            None => Err(
                "The preview output must use .ppm, .pam, .png, .bmp, .tif or .tiff".into()
            ),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Ppm => "ppm",
            Self::Pam => "pam",
            Self::Png => "png",
            Self::Bmp => "bmp",
            Self::Tiff => "tiff",
        }
    }
}

fn write_new_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let result = file.write_all(bytes).and_then(|_| file.sync_all());
    if let Err(error) = result {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(format!("{}: {error}", path.display()));
    }
    Ok(())
}

/// Write a rendered [`FrameData`] in the format indicated by `path` (`.ppm`,
/// `.pam`, `.png`, `.bmp`, `.tif` or `.tiff`), never overwriting an existing
/// file.
pub fn write_output_frame(
    path: &Path,
    frame: &FrameData,
    bit_depth: u8,
) -> Result<OutputFormat, String> {
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(format!(
            "The preview output path {} must not contain parent directory traversal (..)",
            path.display()
        ));
    }
    let format = OutputFormat::from_path(path)?;
    let depth = if bit_depth == 16 { 16u8 } else { 8u8 };
    match format {
        OutputFormat::Ppm => {
            if depth == 16 {
                let mut out = format!("P6\n{} {}\n65535\n", frame.width, frame.height).into_bytes();
                out.reserve((frame.width as usize) * (frame.height as usize) * 6);
                for px in frame.rgba16.chunks_exact(4) {
                    out.extend_from_slice(&px[0].to_be_bytes());
                    out.extend_from_slice(&px[1].to_be_bytes());
                    out.extend_from_slice(&px[2].to_be_bytes());
                }
                write_new_file(path, &out)?;
            } else {
                let mut out = format!("P6\n{} {}\n255\n", frame.width, frame.height).into_bytes();
                out.extend_from_slice(&frame.rgb);
                write_new_file(path, &out)?;
            }
        }
        OutputFormat::Pam => {
            let maxval = if depth == 16 { 65_535 } else { 255 };
            let mut out = format!(
                "P7\nWIDTH {}\nHEIGHT {}\nDEPTH 4\nMAXVAL {maxval}\nTUPLTYPE RGB_ALPHA\nENDHDR\n",
                frame.width, frame.height
            )
            .into_bytes();
            if depth == 16 {
                out.reserve(frame.rgba16.len() * 2);
                for &s in &frame.rgba16 {
                    out.extend_from_slice(&s.to_be_bytes());
                }
            } else {
                out.extend_from_slice(&frame.to_rgba8());
            }
            write_new_file(path, &out)?;
        }
        OutputFormat::Png => {
            let bytes = encode_png_rgba(frame, depth);
            write_new_file(path, &bytes)?;
        }
        OutputFormat::Bmp => {
            let bytes = encode_bmp_bgra(frame);
            write_new_file(path, &bytes)?;
        }
        OutputFormat::Tiff => {
            let bytes = crate::tiff::encode(
                frame.width,
                frame.height,
                &frame.rgba16,
                frame.has_alpha,
                crate::tiff::PixelFormat::Rgba,
                if depth == 16 { 16 } else { 8 },
                crate::tiff::SampleFormat::Unsigned,
                &crate::tiff::EncodeOptions::default(),
            )?;
            write_new_file(path, &bytes)?;
        }
    }
    Ok(format)
}

fn png_push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc32_png(kind, payload).to_be_bytes());
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut z = Vec::with_capacity(raw.len() + raw.len() / 65_535 * 5 + 16);
    z.extend_from_slice(&[0x78, 0x01]);
    if raw.is_empty() {
        z.extend_from_slice(&[1, 0, 0, 0xff, 0xff]);
    } else {
        let mut chunks = raw.chunks(65_535).peekable();
        while let Some(chunk) = chunks.next() {
            z.push(if chunks.peek().is_none() { 1 } else { 0 });
            let len = chunk.len() as u16;
            z.extend_from_slice(&len.to_le_bytes());
            z.extend_from_slice(&(!len).to_le_bytes());
            z.extend_from_slice(chunk);
        }
    }
    z.extend_from_slice(&adler32_zlib(raw).to_be_bytes());
    z
}

/// Pure-Rust lossless 8-bit or 16-bit RGBA PNG encoder with optional `cICP` color metadata
/// and zero provenance / digital-trail metadata chunks.
pub fn encode_png_rgba(frame: &FrameData, bit_depth: u8) -> Vec<u8> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let depth = if bit_depth == 16 { 16u8 } else { 8u8 };
    let bps = if depth == 16 { 2usize } else { 1usize };
    let mut raw = Vec::with_capacity(h * (1 + w * 4 * bps));
    for y in 0..h {
        raw.push(0); // filter None
        let row = &frame.rgba16[y * w * 4..(y + 1) * w * 4];
        if depth == 16 {
            for &s in row {
                raw.extend_from_slice(&s.to_be_bytes());
            }
        } else {
            for &s in row {
                raw.push(narrow_u16_to_u8(s));
            }
        }
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&frame.width.to_be_bytes());
    ihdr.extend_from_slice(&frame.height.to_be_bytes());
    ihdr.extend_from_slice(&[depth, 6, 0, 0, 0]); // RGBA, Deflate, Adaptive, Non-interlaced
    png_push_chunk(&mut out, b"IHDR", &ihdr);
    let primaries: u8 = match frame.color.target_space.as_str() {
        "bt2020" => 9,
        "display_p3" => 12,
        "bt601" => 6,
        _ => 1,
    };
    let transfer: u8 = match frame.color.target_transfer.as_str() {
        "pq" => 16,
        "hlg" => 18,
        "linear" => 8,
        "bt709" => 1,
        _ => 13,
    };
    let full_range: u8 = if frame.color.range == "limited" { 0 } else { 1 };
    png_push_chunk(&mut out, b"cICP", &[primaries, transfer, 0, full_range]);
    png_push_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    png_push_chunk(&mut out, b"IEND", &[]);
    out
}

fn encode_bmp_bgra(frame: &FrameData) -> Vec<u8> {
    let w = frame.width;
    let h = frame.height;
    let row_bytes = (w as usize) * 4;
    let pixel_bytes = row_bytes * (h as usize);
    let file_size = 54 + pixel_bytes;
    let mut out = Vec::with_capacity(file_size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(-(h as i32)).to_le_bytes()); // top-down
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(pixel_bytes as u32).to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for px in frame.rgba16.chunks_exact(4) {
        out.push(narrow_u16_to_u8(px[2]));
        out.push(narrow_u16_to_u8(px[1]));
        out.push(narrow_u16_to_u8(px[0]));
        out.push(narrow_u16_to_u8(px[3]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_file(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "preview-media-io-{}-{nanos}-{name}",
            std::process::id()
        ))
    }

    #[test]
    fn smpte_timecode_supports_all_broadcast_rates_and_rejects_bad_drop_frames() {
        // 30 fps frame 29 and 60 fps frame 59 pass syntax validation and resolve accurately!
        assert!(validate_smpte_timecode_syntax("00:00:00:29").is_ok());
        assert!(validate_smpte_timecode_syntax("00:00:00:59").is_ok());
        assert!(validate_smpte_timecode_syntax("00:00:01;29").is_ok());
        assert!(validate_smpte_timecode_syntax("00:00:01;59").is_ok());
        assert_eq!(parse_smpte_timecode("00:00:00:29", (30, 1)).unwrap(), 29);
        assert_eq!(parse_smpte_timecode("00:00:00:59", (60, 1)).unwrap(), 59);
        assert!(parse_smpte_timecode("00:00:00:24", (24, 1)).is_err());
        // Drop-frame SMPTE ST 12-1 non-existent dropped frames rejected.
        assert!(parse_smpte_timecode("00:01:00;00", (30_000, 1_001)).is_err());
        assert!(parse_smpte_timecode("00:01:00;01", (30_000, 1_001)).is_err());
        assert!(parse_smpte_timecode("00:01:00;02", (30_000, 1_001)).is_ok());
        assert!(parse_smpte_timecode("00:10:00;00", (30_000, 1_001)).is_ok());
        // Full round-trip across 23.976, 24, 25, 29.97 DF, 30, 50, 59.94 DF, 60 fps.
        for fps in [
            (24_000, 1_001),
            (24, 1),
            (25, 1),
            (30_000, 1_001),
            (30, 1),
            (50, 1),
            (60_000, 1_001),
            (60, 1),
        ] {
            for f in [0u64, 1, 23, 24, 29, 30, 59, 60, 1798, 1799, 1800, 17_982, 18_000] {
                let tc = format_smpte_timecode(f, fps);
                let parsed = parse_smpte_timecode(&tc, fps).unwrap();
                assert_eq!(parsed, f, "fps={fps:?} tc={tc}");
            }
        }
    }

    #[test]
    fn to_xrgb_composites_alpha_over_checkerboard_and_backdrop() {
        let _test_lock = budget_test_lock();
        // 16x8 image: (0,0) alpha=0, (8,0) alpha=0, (0,1) 50% red, (1,1) opaque green
        let (w, h) = (16u32, 8u32);
        let mut rgba16 = vec![0u16; (w * h * 4) as usize];
        // Transparent pixels with bright RGB payload must NOT leak when alpha=0!
        rgba16[0..4].copy_from_slice(&[65_535, 0, 65_535, 0]);
        rgba16[8 * 4..8 * 4 + 4].copy_from_slice(&[0, 65_535, 65_535, 0]);
        // Semi-transparent 50% pure red at (0, 1) (inside dark checkerboard cell [64,64,64])
        let p_semi = (1 * w as usize + 0) * 4;
        rgba16[p_semi..p_semi + 4].copy_from_slice(&[65_535, 0, 0, 32_768]);
        // Opaque pure green at (1, 1)
        let p_op = (1 * w as usize + 1) * 4;
        rgba16[p_op..p_op + 4].copy_from_slice(&[0, 65_535, 0, 65_535]);

        let frame = FrameData::from_rgba16(
            w,
            h,
            rgba16,
            16,
            true,
            ColorMetadata::default(),
            MediaMetadata::default(),
        )
        .unwrap();

        let checked = frame.to_xrgb_with_checkerboard(true);
        assert_eq!(checked[0], 0x0040_4040, "alpha=0 at (0,0) renders dark checkerboard");
        assert_eq!(checked[8], 0x0080_8080, "alpha=0 at (8,0) renders light checkerboard");
        let semi = checked[w as usize];
        let (sr, sg, sb) = ((semi >> 16) & 0xff, (semi >> 8) & 0xff, semi & 0xff);
        assert!((sr as i32 - 160).abs() <= 2 && (sg as i32 - 32).abs() <= 2 && (sb as i32 - 32).abs() <= 2);
        assert_eq!(checked[w as usize + 1], 0x0000_FF00, "opaque pixel preserved");

        let on_backdrop = frame.to_xrgb();
        assert_eq!(
            on_backdrop[0], PREVIEW_BACKDROP_XRGB,
            "alpha=0 with checkerboard off composites onto backdrop instead of leaking RGB"
        );
    }

    #[test]
    fn broad_still_and_mezzanine_decoders_round_trip_cleanly() {
        let _test_lock = budget_test_lock();
        // 1. QOI RGBA
        let qoi_path = tmp_file("test.qoi");
        let mut qoi = Vec::new();
        qoi.extend_from_slice(b"qoif");
        qoi.extend_from_slice(&2u32.to_be_bytes());
        qoi.extend_from_slice(&1u32.to_be_bytes());
        qoi.push(4); // RGBA
        qoi.push(0); // sRGB
        qoi.extend_from_slice(&[0xFF, 200, 100, 50, 128]);
        qoi.extend_from_slice(&[0xFF, 10, 220, 30, 255]);
        qoi.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]);
        std::fs::write(&qoi_path, &qoi).unwrap();
        let f_qoi = read_source_frame(&qoi_path, &FrameSelector::default(), 0).unwrap();
        assert_eq!((f_qoi.width, f_qoi.height), (2, 1));
        assert!(f_qoi.has_alpha);
        assert_eq!(f_qoi.rgba16[0], 200 * 257);
        assert_eq!(f_qoi.rgba16[3], 128 * 257);
        let _ = std::fs::remove_file(&qoi_path);

        // 2. TGA 32-bit BGRA with alpha
        let tga_path = tmp_file("test.tga");
        let mut tga = vec![0u8; 18];
        tga[2] = 2; // uncompressed truecolor
        tga[12..14].copy_from_slice(&2u16.to_le_bytes());
        tga[14..16].copy_from_slice(&1u16.to_le_bytes());
        tga[16] = 32;
        tga[17] = 0x28; // top-down, 8-bit alpha
        tga.extend_from_slice(&[30, 120, 240, 64, 10, 20, 30, 255]);
        std::fs::write(&tga_path, &tga).unwrap();
        let f_tga = read_source_frame(&tga_path, &FrameSelector::default(), 0).unwrap();
        assert_eq!(f_tga.media.container, "tga");
        assert!(f_tga.has_alpha);
        assert_eq!(f_tga.rgba16[0], 240 * 257);
        assert_eq!(f_tga.rgba16[3], 64 * 257);
        let _ = std::fs::remove_file(&tga_path);

        // 3. 16-bit Little-Endian TIFF RGB
        let tif_path = tmp_file("test.tiff");
        let mut tif = Vec::new();
        tif.extend_from_slice(b"II");
        tif.extend_from_slice(&42u16.to_le_bytes());
        tif.extend_from_slice(&8u32.to_le_bytes()); // IFD at 8
        let entries: [(u16, u16, u32, u32); 7] = [
            (256, 4, 1, 2),       // width = 2
            (257, 4, 1, 1),       // height = 1
            (258, 3, 3, 98),      // bps = [16,16,16] at offset 98
            (259, 3, 1, 1),       // uncompressed
            (262, 3, 1, 2),       // RGB
            (273, 4, 1, 104),     // strip offset = 104
            (277, 3, 1, 3),       // samples per pixel = 3
        ];
        tif.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, cnt, val) in entries {
            tif.extend_from_slice(&tag.to_le_bytes());
            tif.extend_from_slice(&ty.to_le_bytes());
            tif.extend_from_slice(&cnt.to_le_bytes());
            tif.extend_from_slice(&val.to_le_bytes());
        }
        tif.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0 (now at byte 98)
        assert_eq!(tif.len(), 98);
        for _ in 0..3 {
            tif.extend_from_slice(&16u16.to_le_bytes());
        }
        assert_eq!(tif.len(), 104);
        for s in [50_000u16, 25_000, 12_345, 1_000, 60_000, 40_000] {
            tif.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(&tif_path, &tif).unwrap();
        let f_tif = read_source_frame(&tif_path, &FrameSelector::default(), 0).unwrap();
        assert_eq!(f_tif.media.container, "tiff");
        assert_eq!(f_tif.bit_depth, 16);
        assert_eq!(f_tif.rgba16[0], 50_000);
        assert_eq!(f_tif.rgba16[2], 12_345);
        let _ = std::fs::remove_file(&tif_path);

        // 4. 10-bit YUV4MPEG2 (Y4M) with 60 fps timecode selection
        let y4m_path = tmp_file("test.y4m");
        let mut y4m = b"YUV4MPEG2 W4 H4 F60:1 Ip A1:1 C420p10\n".to_vec();
        for f_idx in 0..30u16 {
            y4m.extend_from_slice(b"FRAME\n");
            let yv = 64u16 + f_idx * 25;
            for _ in 0..16 {
                y4m.extend_from_slice(&yv.to_le_bytes());
            }
            for _ in 0..8 {
                y4m.extend_from_slice(&512u16.to_le_bytes());
            }
        }
        std::fs::write(&y4m_path, &y4m).unwrap();
        let sel = FrameSelector {
            timecode: Some("00:00:00:29".to_owned()),
            ..Default::default()
        };
        let f_y4m = read_source_frame(&y4m_path, &sel, 0).unwrap();
        assert_eq!(f_y4m.media.container, "y4m");
        assert_eq!(f_y4m.bit_depth, 10);
        assert_eq!(f_y4m.media.frame_index, 29);
        assert_eq!(f_y4m.media.timecode, "00:00:00:29");
        let _ = std::fs::remove_file(&y4m_path);

        // 5. IVF VP8 keyframe round-trip
        let ivf_path = tmp_file("test.ivf");
        let mut enc = crate::media_pipeline::vp8::Vp8Encoder::new(32, 32, 18, 2000);
        let pkt = enc.encode_keyframe(&vec![180u8; 32 * 32], &vec![128u8; 16 * 16], &vec![128u8; 16 * 16]);
        let mut ivf = Vec::new();
        ivf.extend_from_slice(b"DKIF");
        ivf.extend_from_slice(&0u16.to_le_bytes());
        ivf.extend_from_slice(&32u16.to_le_bytes());
        ivf.extend_from_slice(b"VP80");
        ivf.extend_from_slice(&32u16.to_le_bytes());
        ivf.extend_from_slice(&32u16.to_le_bytes());
        ivf.extend_from_slice(&30u32.to_le_bytes());
        ivf.extend_from_slice(&1u32.to_le_bytes());
        ivf.extend_from_slice(&1u32.to_le_bytes());
        ivf.extend_from_slice(&0u32.to_le_bytes());
        ivf.extend_from_slice(&(pkt.len() as u32).to_le_bytes());
        ivf.extend_from_slice(&0u64.to_le_bytes());
        ivf.extend_from_slice(&pkt);
        std::fs::write(&ivf_path, &ivf).unwrap();
        let f_ivf = read_source_frame(&ivf_path, &FrameSelector::default(), 0).unwrap();
        assert_eq!(f_ivf.media.codec, "vp8");
        assert_eq!((f_ivf.width, f_ivf.height), (32, 32));
        let _ = std::fs::remove_file(&ivf_path);

        // 6. VHS DISCTAPE1 capture container
        let tape_path = tmp_file("test.disctape");
        let mut tape = Vec::new();
        tape.extend_from_slice(b"DISCTAPE1");
        tape.extend_from_slice(&1u32.to_le_bytes()); // version
        tape.extend_from_slice(&16u32.to_le_bytes()); // width
        tape.extend_from_slice(&16u32.to_le_bytes()); // height
        tape.extend_from_slice(&2u32.to_le_bytes()); // TFF interlaced
        tape.extend_from_slice(&2u64.to_le_bytes()); // 2 frames
        tape.extend_from_slice(&2u32.to_le_bytes()); // stereo
        tape.extend_from_slice(&48_000u32.to_le_bytes());
        tape.extend_from_slice(&0u64.to_le_bytes());
        for yval in [60u8, 200u8] {
            tape.extend_from_slice(&vec![yval; 16 * 16]);
            tape.extend_from_slice(&vec![128u8; 8 * 8 * 2]);
        }
        std::fs::write(&tape_path, &tape).unwrap();
        let f_tape = read_source_frame(
            &tape_path,
            &FrameSelector {
                frame: Some(1),
                ..Default::default()
            },
            0,
        )
        .unwrap();
        assert_eq!(f_tape.media.container, "disctape");
        assert!(f_tape.media.interlaced);
        assert!(f_tape.rgba16[0] > 45_000);
        let _ = std::fs::remove_file(&tape_path);
    }

    #[test]
    fn mkv_h264_b_frames_return_in_presentation_order_for_pts_and_poc() {
        let _test_lock = budget_test_lock();
        use crate::media_pipeline::{
            compute::ComputeTopology,
            h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
            mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter},
            profile::Colour,
            types::MemoryPolicy,
        };

        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let cfg = H264EncoderConfig {
            rate_control: RateControlMode::Cqp { qp: 20 },
            b_frames: 1,
            ..H264EncoderConfig::new(w, h, 25, 4_000)
        };
        let mut enc = RealH264Encoder::with_config(cfg);

        // 7 distinct flat-luma frames in strict ascending brightness:
        // [30, 62, 94, 126, 158, 190, 222].
        let target_lumas: [u8; 7] = [30, 62, 94, 126, 158, 190, 222];
        let mut coded = Vec::new();
        for (idx, &y_val) in target_lumas.iter().enumerate() {
            let y = vec![y_val; w * h];
            let u = vec![128u8; (w / 2) * (h / 2)];
            let v = vec![128u8; (w / 2) * (h / 2)];
            for (frame, _) in enc.encode_picture(&topo, &y, &u, &v, idx as u64 * 40_000, idx == 0) {
                coded.push(frame);
            }
        }
        for (frame, _) in enc.flush_pictures(&topo) {
            coded.push(frame);
        }
        assert_eq!(coded.len(), target_lumas.len());
        // Confirm the bitstream genuinely uses B-frame decode reordering (0, 2, 1, 4, 3, 6, 5).
        let offsets: Vec<i32> = coded.iter().map(|f| f.composition_offset_frames).collect();
        assert_eq!(offsets, vec![0, 1, -1, 1, -1, 1, -1]);

        let avcc = enc.avcc_record();
        let make_track = || MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".to_owned(),
            codec_private: avcc.clone(),
            language: *b"und",
            name: "Video".to_owned(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: w as u32,
                height: h as u32,
                default_duration_ns: 40_000_000,
                colour: Colour::default(),
                bits_per_channel: 8,
            },
        };

        // Case A: Standard Matroska with out-of-order presentation timestamps (PTS).
        let mkv_pts = tmp_file("h264_bframe_pts.mkv");
        {
            let mut writer = MkvWriter::create(&mkv_pts, "H264 B-Frame PTS", &[make_track()])
                .expect("create PTS MKV");
            for frame in &coded {
                writer
                    .write_block(1, frame.pts_us / 1000, frame.keyframe, &frame.avcc_sample)
                    .expect("write PTS block");
            }
            writer.finish(Some(280)).expect("finish PTS MKV");
        }

        // Case B: Matroska with monotonic decode-order timestamps where only H.264 POC
        // carries the B-frame display order.
        let mkv_dts = tmp_file("h264_bframe_poc_only.mkv");
        {
            let mut writer = MkvWriter::create(&mkv_dts, "H264 B-Frame POC", &[make_track()])
                .expect("create POC MKV");
            for (decode_idx, frame) in coded.iter().enumerate() {
                writer
                    .write_block(1, decode_idx as u64 * 40, frame.keyframe, &frame.avcc_sample)
                    .expect("write DTS-stamped block");
            }
            writer.finish(Some(280)).expect("finish POC MKV");
        }

        let mean_rgb_luma = |frame: &FrameData| -> f64 {
            let sum: f64 = frame
                .rgb
                .chunks_exact(3)
                .map(|p| 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]))
                .sum();
            sum / (frame.width as f64 * frame.height as f64)
        };

        for (label, path) in [("pts_mkv", &mkv_pts), ("poc_mkv", &mkv_dts)] {
            let mut observed = Vec::new();
            for i in 0..target_lumas.len() {
                let frame = read_source_frame(
                    path,
                    &FrameSelector {
                        frame: Some(i as u64),
                        ..Default::default()
                    },
                    0,
                )
                .expect("read MKV frame");
                assert_eq!(frame.media.container, "mkv", "{label}");
                assert_eq!(frame.media.codec, "h264", "{label}");
                assert_eq!(frame.media.frame_index, i as u64, "{label}");
                observed.push(mean_rgb_luma(&frame));
            }
            for i in 1..observed.len() {
                assert!(
                    observed[i] > observed[i - 1] + 15.0,
                    "{label}: frames must be in strict presentation order, got luma sequence {observed:?}"
                );
            }

            // Timeline decode must also emit all 7 frames in strict presentation order.
            let (_, _, timeline) = decode_preview_timeline(path, 7).expect("decode MKV timeline");
            assert_eq!(timeline.len(), 7, "{label}");
            let tl_lumas: Vec<f64> = timeline
                .iter()
                .map(|(_, pixels)| {
                    let sum: f64 = pixels
                        .iter()
                        .map(|&px| {
                            let r = ((px >> 16) & 0xff) as f64;
                            let g = ((px >> 8) & 0xff) as f64;
                            let b = (px & 0xff) as f64;
                            0.2126 * r + 0.7152 * g + 0.0722 * b
                        })
                        .sum();
                    sum / pixels.len() as f64
                })
                .collect();
            for i in 1..tl_lumas.len() {
                assert!(
                    tl_lumas[i] > tl_lumas[i - 1] + 15.0,
                    "{label}: timeline must be in presentation order, got {tl_lumas:?}"
                );
            }
        }

        // Verify timestamp selection on PTS MKV selects the B-frame (frame 1 at 40ms), not P-frame (frame 2 at 80ms).
        let at_40 = read_source_frame(
            &mkv_pts,
            &FrameSelector {
                time_ms: Some(40),
                ..Default::default()
            },
            0,
        )
        .expect("read PTS MKV at 40ms");
        let at_80 = read_source_frame(
            &mkv_pts,
            &FrameSelector {
                time_ms: Some(80),
                ..Default::default()
            },
            0,
        )
        .expect("read PTS MKV at 80ms");
        assert_eq!(at_40.media.frame_index, 1);
        assert_eq!(at_80.media.frame_index, 2);
        assert!(
            mean_rgb_luma(&at_80) > mean_rgb_luma(&at_40) + 15.0,
            "40ms B-frame must be darker than 80ms P-frame"
        );

        let _ = std::fs::remove_file(&mkv_pts);
        let _ = std::fs::remove_file(&mkv_dts);
    }

    #[test]
    fn write_output_frame_rejects_parent_dir_traversal() {
        let frame = FrameData::from_rgba16(
            2,
            2,
            vec![32_768u16; 16],
            8,
            false,
            ColorMetadata::default(),
            MediaMetadata::default(),
        )
        .unwrap();
        let err = write_output_frame(Path::new("../escape_preview.png"), &frame, 8)
            .expect_err("parent traversal must be rejected");
        assert!(err.contains(".."), "unexpected error: {err}");
        let err2 = write_output_frame(Path::new("nested/../escape_preview.ppm"), &frame, 8)
            .expect_err("nested parent traversal must be rejected");
        assert!(err2.contains(".."), "unexpected error: {err2}");
    }

    fn budget_test_lock() -> std::sync::MutexGuard<'static, ()> {
        crate::memory_budget::shared_budget_test_lock()
    }

    #[test]
    fn ppm_streaming_decode_accounts_all_live_buffers_and_parallelizes_conversion() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let _test_lock = budget_test_lock();
        struct BudgetGuard(BudgetConfig);
        impl Drop for BudgetGuard {
            fn drop(&mut self) {
                let _ = crate::memory_budget::apply_shared_config(self.0);
            }
        }
        let _guard = BudgetGuard(crate::memory_budget::shared_config());

        let tmp = std::env::temp_dir().join(format!(
            "disc_ppm_budget_parallel_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        let w = 128u32;
        let h = 64u32;
        let pixels = (w * h) as usize;
        let rgba16_bytes = pixels * 8;
        let rgb_bytes = pixels * 3;
        let frame_bytes = rgba16_bytes + rgb_bytes; // 90,112 bytes

        // 1. 8-bit PPM with comment + CRLF separator + distinct pixel values.
        let ppm8_path = tmp.join("grad8.ppm");
        let mut ppm8 = format!("P6\r\n# comment line\r\n{w} {h}\r\n255\r\n").into_bytes();
        for i in 0..pixels {
            ppm8.push((i % 256) as u8);
            ppm8.push(((i * 3) % 256) as u8);
            ppm8.push(((i * 7) % 256) as u8);
        }
        std::fs::write(&ppm8_path, &ppm8).unwrap();

        // 2. 8-bit PPM with custom maxval=15 and whitespace first pixel byte (0x0a).
        let ppm15_path = tmp.join("max15.ppm");
        let mut ppm15 = b"P6\n2 1\n15\n".to_vec();
        ppm15.extend_from_slice(&[10, 5, 15, 0, 15, 8]);
        std::fs::write(&ppm15_path, &ppm15).unwrap();

        // 3. 16-bit PPM (maxval=65535).
        let ppm16_path = tmp.join("grad16.ppm");
        let mut ppm16 = format!("P6\n{w} {h}\n65535\n").into_bytes();
        for i in 0..pixels {
            let r = ((i * 5) % 65_536) as u16;
            let g = ((i * 11) % 65_536) as u16;
            let b = ((i * 17) % 65_536) as u16;
            ppm16.extend_from_slice(&r.to_be_bytes());
            ppm16.extend_from_slice(&g.to_be_bytes());
            ppm16.extend_from_slice(&b.to_be_bytes());
        }
        std::fs::write(&ppm16_path, &ppm16).unwrap();

        // Tight Standard ceiling: larger than RGBA16 alone (65,536) and larger than file (24,600),
        // but smaller than simultaneously live RGBA16 + RGB (90,112). Must refuse!
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes((rgba16_bytes + rgb_bytes / 2) as u64),
            reserve: None,
        });
        let err_ppm = read_source_frame(&ppm8_path, &FrameSelector::default(), 0)
            .expect_err("8-bit PPM must refuse when RGBA16+RGB exceeds Standard ceiling");
        assert!(err_ppm.contains("memory budget"), "unexpected error: {err_ppm}");

        // Direct FrameData::from_rgba16 must also refuse when RGBA16 + newly allocated RGB exceeds ceiling.
        let err_from = FrameData::from_rgba16(
            w,
            h,
            vec![0u16; pixels * 4],
            8,
            false,
            ColorMetadata::default(),
            MediaMetadata::default(),
        )
        .expect_err("from_rgba16 must check RGB allocation against Standard budget");
        assert!(err_from.contains("memory budget"), "unexpected error: {err_from}");

        // Exact Standard ceiling = frame_bytes (90,112): streaming 8-bit PPM has zero extra
        // full-file copy, so it MUST succeed while keeping peak <= 90,112!
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(frame_bytes as u64),
            reserve: None,
        });
        let f8 = read_source_frame(&ppm8_path, &FrameSelector::default(), 0)
            .expect("8-bit streaming PPM fits in exact RGBA16+RGB ceiling");
        assert_eq!(f8.retained_bytes(), frame_bytes);
        assert_eq!(f8.peak_resident_bytes(), frame_bytes);
        assert!(
            crate::memory_budget::shared_reserved_host_bytes() >= frame_bytes as u64,
            "live FrameData must hold an RAII reservation in the shared ledger"
        );
        assert_eq!(f8.rgb[0], 0);
        assert_eq!(f8.rgb[3], 1);
        assert_eq!(f8.rgba16[4], 257);
        assert_eq!(f8.rgba16[5], 3 * 257);
        assert_eq!(f8.rgba16[6], 7 * 257);
        assert_eq!(f8.rgba16[7], 65_535);
        if crate::memory_budget::host_cpu_cores() > 1 {
            assert!(
                f8.decode_workers() > 1,
                "expected multicore decode workers > 1, got {}",
                f8.decode_workers()
            );
        }

        // While `f8` is still alive at exact ceiling, a second preview MUST refuse!
        let err_while_live = read_source_frame(&ppm15_path, &FrameSelector::default(), 0)
            .expect_err("second live preview must refuse while first RAII lease fills ceiling");
        assert!(
            err_while_live.contains("memory budget"),
            "unexpected error: {err_while_live}"
        );
        // Dropping `f8` releases its RAII reservation immediately so `f15` succeeds.
        drop(f8);

        // Custom maxval=15 + whitespace first pixel byte must preserve exact scaled values.
        let f15 = read_source_frame(&ppm15_path, &FrameSelector::default(), 0)
            .expect("maxval=15 PPM decodes after prior frame drops");
        assert_eq!(f15.rgba16[0], scale_maxval_to_u16(10, 15));
        assert_eq!(f15.rgba16[1], scale_maxval_to_u16(5, 15));
        assert_eq!(f15.rgba16[2], 65_535);
        assert_eq!(f15.rgb[0], narrow_u16_to_u8(f15.rgba16[0]));
        assert_eq!(f15.rgb[2], 255);
        drop(f15);

        // 16-bit PPM streaming: exact frame_bytes has 0 headroom for chunk buffer -> refuses.
        let err16 = read_source_frame(&ppm16_path, &FrameSelector::default(), 0)
            .expect_err("16-bit PPM needs streaming chunk headroom");
        assert!(err16.contains("memory budget"), "unexpected error: {err16}");

        // Giving 12 KiB chunk headroom (way less than 48 KiB full file!) allows 16-bit streaming.
        let tight16_ceiling = (frame_bytes + 12 * 1024) as u64;
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(tight16_ceiling),
            reserve: None,
        });
        let f16 = read_source_frame(&ppm16_path, &FrameSelector::default(), 0)
            .expect("16-bit PPM streams within tight Standard ceiling");
        assert_eq!(f16.bit_depth, 16);
        assert!(f16.peak_resident_bytes() as u64 <= tight16_ceiling);
        assert!(f16.peak_resident_bytes() > frame_bytes);
        assert!(f16.decode_chunk_bytes().unwrap_or(0) <= 12 * 1024);
        assert_eq!(f16.rgba16[4], 5);
        assert_eq!(f16.rgba16[5], 11);
        assert_eq!(f16.rgba16[6], 17);
        if crate::memory_budget::host_cpu_cores() > 1 {
            assert!(
                f16.decode_workers() > 1,
                "expected multicore 16-bit PPM decode workers > 1, got {}",
                f16.decode_workers()
            );
        }
        drop(f16);

        // 4. Larger 16-bit PPM (> 256 KiB payload) verifies runtime-configurable chunking
        //    in Standard mode and uncapped full-payload + all-core execution in YOLO mode.
        let lw = 256u32;
        let lh = 256u32;
        let lpixels = (lw * lh) as usize;
        let lpayload = lpixels * 6; // 393,216 bytes (> 256 KiB)
        let lframe_bytes = lpixels * 11; // 720,896 bytes
        let large16_path = tmp.join("large16.ppm");
        {
            let mut bytes = format!("P6\n{lw} {lh}\n65535\n").into_bytes();
            for i in 0..lpixels {
                let r = ((i * 5) % 65_536) as u16;
                let g = ((i * 9) % 65_536) as u16;
                let b = ((i * 13) % 65_536) as u16;
                bytes.extend_from_slice(&r.to_be_bytes());
                bytes.extend_from_slice(&g.to_be_bytes());
                bytes.extend_from_slice(&b.to_be_bytes());
            }
            std::fs::write(&large16_path, &bytes).unwrap();
        }
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes((lframe_bytes + lpayload + 65_536) as u64),
            reserve: None,
        });
        let f_small_chunk =
            read_source_frame_with_chunk(&large16_path, &FrameSelector::default(), 0, Some(65_532))
                .expect("explicit 64 KiB chunk");
        assert_eq!(f_small_chunk.decode_chunk_bytes(), Some(65_532));
        drop(f_small_chunk);

        let f_big_chunk =
            read_source_frame_with_chunk(&large16_path, &FrameSelector::default(), 0, Some(512 * 1024))
                .expect("explicit 512 KiB chunk exceeds 256 KiB default");
        assert_eq!(f_big_chunk.decode_chunk_bytes(), Some(lpayload));
        drop(f_big_chunk);

        let f_auto_chunk =
            read_source_frame_with_chunk(&large16_path, &FrameSelector::default(), 0, Some(0))
                .expect("0 chunk uses automatic headroom");
        assert_eq!(f_auto_chunk.decode_chunk_bytes(), Some(lpayload));
        drop(f_auto_chunk);

        // YOLO mode lifts the ceiling and the 256 KiB chunk cap completely, and uses ALL CPU cores.
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1024),
            reserve: None,
        });
        let f8_yolo = read_source_frame(&ppm8_path, &FrameSelector::default(), 0)
            .expect("YOLO must lift Standard memory cap for 8-bit PPM");
        assert_eq!(f8_yolo.retained_bytes(), frame_bytes);
        let cores = crate::memory_budget::host_cpu_cores();
        assert_eq!(
            f8_yolo.decode_workers(),
            cores,
            "YOLO 8-bit PPM decode must use all {cores} logical CPU cores"
        );
        drop(f8_yolo);

        let f16_yolo = read_source_frame_with_chunk(
            &large16_path,
            &FrameSelector::default(),
            0,
            Some(65_532),
        )
        .expect("YOLO must lift Standard memory and chunk caps for 16-bit PPM");
        assert_eq!(f16_yolo.retained_bytes(), lframe_bytes);
        assert_eq!(
            f16_yolo.decode_chunk_bytes(),
            Some(lpayload),
            "YOLO 16-bit PPM must lift the chunk cap and read the full {lpayload}-byte payload"
        );
        assert_eq!(
            f16_yolo.decode_workers(),
            cores,
            "YOLO 16-bit PPM decode must use all {cores} logical CPU cores"
        );
        drop(f16_yolo);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn concurrent_preview_reservations_enforce_shared_budget_and_release_on_drop() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        use std::sync::{Arc, Barrier};
        let _test_lock = budget_test_lock();
        struct BudgetGuard(BudgetConfig);
        impl Drop for BudgetGuard {
            fn drop(&mut self) {
                let _ = crate::memory_budget::apply_shared_config(self.0);
            }
        }
        let _guard = BudgetGuard(crate::memory_budget::shared_config());

        let tmp = std::env::temp_dir().join(format!(
            "disc_ppm_concurrent_budget_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);
        // 256 x 256 8-bit PPM -> FrameData retained = 720,896 bytes.
        let w = 256u32;
        let h = 256u32;
        let pixels = (w * h) as usize;
        let frame_bytes = pixels * 11; // 720,896 bytes
        let ppm_path = tmp.join("concurrent.ppm");
        let mut raw = format!("P6\n{w} {h}\n255\n").into_bytes();
        raw.resize(raw.len() + pixels * 3, 128);
        std::fs::write(&ppm_path, &raw).unwrap();

        // Ceiling allows 1 live frame (720,896 bytes) + small slack, NEVER 2 concurrent frames (1,441,792 bytes).
        let ceiling = (frame_bytes + frame_bytes / 4) as u64;
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(ceiling),
            reserve: None,
        });

        let workers = 4usize;
        let start_barrier = Arc::new(Barrier::new(workers));
        let hold_barrier = Arc::new(Barrier::new(workers));
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let p = ppm_path.clone();
            let sb = Arc::clone(&start_barrier);
            let hb = Arc::clone(&hold_barrier);
            handles.push(std::thread::spawn(move || {
                sb.wait();
                let res = read_source_frame(&p, &FrameSelector::default(), 0);
                // Hold the decoded FrameData (and its RAII lease) across the barrier so
                // every thread overlaps with all others.
                hb.wait();
                let outcome = match &res {
                    Ok(frame) => Ok(frame.retained_bytes()),
                    Err(e) => Err(e.clone()),
                };
                drop(res);
                outcome
            }));
        }

        let mut ok_count = 0usize;
        let mut budget_err_count = 0usize;
        for h in handles {
            match h.join().unwrap() {
                Ok(bytes) => {
                    assert_eq!(bytes, frame_bytes);
                    ok_count += 1;
                }
                Err(err) => {
                    assert!(
                        err.contains("memory budget"),
                        "unexpected concurrent error: {err}"
                    );
                    budget_err_count += 1;
                }
            }
        }
        assert_eq!(
            ok_count, 1,
            "exactly 1 concurrent preview may hold {frame_bytes} bytes under {ceiling}-byte ceiling"
        );
        assert_eq!(budget_err_count, workers - 1);

        // Once all threads have dropped their FrameData, reservations are freed and a fresh decode succeeds.
        let after = read_source_frame(&ppm_path, &FrameSelector::default(), 0)
            .expect("headroom must recover after RAII leases drop");
        assert_eq!(after.retained_bytes(), frame_bytes);
        drop(after);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn still_decoders_try_clone_leased_xrgb_and_chunk_validation_are_consistent() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let _test_lock = budget_test_lock();
        struct BudgetGuard(BudgetConfig);
        impl Drop for BudgetGuard {
            fn drop(&mut self) {
                let _ = crate::memory_budget::apply_shared_config(self.0);
            }
        }
        let _guard = BudgetGuard(crate::memory_budget::shared_config());

        let tmp = std::env::temp_dir().join(format!(
            "disc_preview_leases_and_chunks_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);

        // 1. Real 64x32 16-bit RGBA PNG written by our encoder.
        let w = 64u32;
        let h = 32u32;
        let pixels = (w * h) as usize;
        let frame_bytes = pixels * 11; // 22,528 bytes
        let png_path = tmp.join("real16.png");
        {
            let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(16 << 20),
                reserve: None,
            });
            let mut rgba16 = vec![0u16; pixels * 4];
            for i in 0..pixels {
                rgba16[i * 4] = ((i * 29) % 65_536) as u16;
                rgba16[i * 4 + 1] = ((i * 53) % 65_536) as u16;
                rgba16[i * 4 + 2] = ((i * 97) % 65_536) as u16;
                rgba16[i * 4 + 3] = 48_000;
            }
            let src = FrameData::from_rgba16(
                w,
                h,
                rgba16,
                16,
                true,
                ColorMetadata::default(),
                MediaMetadata::default(),
            )
            .unwrap();
            write_output_frame(&png_path, &src, 16).unwrap();
        }
        let png_file_len = std::fs::metadata(&png_path).unwrap().len() as usize;
        let png_expected_raw = (w as usize * 4 * 2 + 1) * (h as usize); // 16,416 bytes

        // Ceiling allows reading the PNG file alone, NOT file + IDAT copy -> must refuse before allocating IDAT!
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes((png_file_len + 256) as u64),
            reserve: None,
        });
        let err_png_idat = read_source_frame(&png_path, &FrameSelector::default(), 0)
            .expect_err("PNG IDAT reservation must refuse before allocating when over budget");
        assert!(
            err_png_idat.contains("memory budget"),
            "unexpected PNG IDAT error: {err_png_idat}"
        );

        // Ceiling allows file + IDAT, NOT IDAT + inflated raw scanlines -> must refuse before inflate!
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes((png_file_len + png_expected_raw / 2) as u64),
            reserve: None,
        });
        let err_png_raw = read_source_frame(&png_path, &FrameSelector::default(), 0)
            .expect_err("PNG inflate reservation must refuse before inflating when over budget");
        assert!(
            err_png_raw.contains("memory budget"),
            "unexpected PNG inflate error: {err_png_raw}"
        );

        // Generous Standard ceiling decodes PNG and ties lease to FrameData.
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(256 * 1024),
            reserve: None,
        });
        let base_reserved = crate::memory_budget::shared_reserved_host_bytes();
        let png_frame = read_source_frame(&png_path, &FrameSelector::default(), 0)
            .expect("real 16-bit PNG decodes within budget");
        assert_eq!(png_frame.retained_bytes(), frame_bytes);
        assert!(
            crate::memory_budget::shared_reserved_host_bytes()
                >= base_reserved + frame_bytes as u64,
            "decoded PNG FrameData must hold its RAII lease"
        );

        // 2. FrameData::try_clone enforces Standard budget before allocating, and YOLO stays uncapped.
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base_reserved + frame_bytes as u64 + 1024),
            reserve: None,
        });
        let clone_err = png_frame
            .try_clone()
            .expect_err("FrameData::try_clone must refuse when second copy exceeds Standard ceiling");
        assert!(
            clone_err.contains("memory budget"),
            "unexpected clone error: {clone_err}"
        );

        // Raise ceiling to fit 2 copies -> try_clone succeeds and reserves both copies.
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base_reserved + (frame_bytes as u64) * 2 + 1024),
            reserve: None,
        });
        let cloned = png_frame
            .try_clone()
            .expect("FrameData::try_clone succeeds when 2 copies fit");
        assert!(
            crate::memory_budget::shared_reserved_host_bytes()
                >= base_reserved + (frame_bytes as u64) * 2
        );
        drop(cloned);

        // YOLO lifts the software ceiling for FrameData::try_clone too.
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1024),
            reserve: None,
        });
        let yolo_cloned = png_frame
            .try_clone()
            .expect("YOLO must keep FrameData::try_clone uncapped");
        assert_eq!(yolo_cloned.rgba16, png_frame.rgba16);
        drop(yolo_cloned);

        // 3. Leased XRGB display buffer holds its RAII lease for its full retained lifetime.
        let xrgb_bytes = pixels * std::mem::size_of::<u32>(); // 8,192 bytes
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base_reserved + (frame_bytes as u64) + 64 * 1024),
            reserve: None,
        });
        let leased_xrgb = png_frame
            .to_xrgb_with_checkerboard_leased(true, 0)
            .expect("leased XRGB conversion succeeds");
        assert_eq!(leased_xrgb.retained_bytes(), xrgb_bytes);
        assert_eq!(leased_xrgb.leased_bytes(), xrgb_bytes);
        drop(png_frame);
        // After FrameData is dropped, the XRGB buffer's lease MUST remain live in the shared ledger!
        assert!(
            crate::memory_budget::shared_reserved_host_bytes()
                >= base_reserved + xrgb_bytes as u64,
            "retained XRGB display buffer must not outlive its RAII lease"
        );
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(base_reserved + (xrgb_bytes as u64) + 2048),
            reserve: None,
        });
        assert!(
            reserve_u32_buffer(pixels, 0).is_err(),
            "second XRGB buffer must be blocked while first LeasedU32 holds its lease"
        );
        drop(leased_xrgb);
        let second_xrgb = reserve_u32_buffer(pixels, 0)
            .expect("headroom must recover immediately once LeasedU32 drops");
        drop(second_xrgb);

        // 4. decode_chunk_bytes validation and 16-bit PPM decoding are consistent:
        //    values 1..=5 are rejected cleanly (never bogus memory-budget failure); 0, 6, 7 succeed.
        let ppm16_path = tmp.join("chunk_consistency16.ppm");
        {
            let mut raw = format!("P6\n16 8\n65535\n").into_bytes();
            for i in 0..(16 * 8) {
                let v = ((i * 257) % 65_536) as u16;
                raw.extend_from_slice(&v.to_be_bytes());
                raw.extend_from_slice(&v.to_be_bytes());
                raw.extend_from_slice(&v.to_be_bytes());
            }
            std::fs::write(&ppm16_path, raw).unwrap();
        }
        let _ = crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(4 << 20),
            reserve: None,
        });
        for bad in 1..=5usize {
            assert!(
                validate_decode_chunk_bytes(bad as i64).is_err(),
                "decode_chunk_bytes={bad} must fail validation"
            );
            let err = read_source_frame_with_chunk(
                &ppm16_path,
                &FrameSelector::default(),
                0,
                Some(bad),
            )
            .expect_err("16-bit PPM decode must reject decode_chunk_bytes in 1..=5");
            assert!(
                !err.contains("memory budget"),
                "decode_chunk_bytes={bad} must return a validation error, not a budget error: {err}"
            );
            let chunk_err = crate::memory_budget::reserve_host_chunk(bad as u64, 6, 6, 0)
                .expect_err("reserve_host_chunk must reject preferred < min cleanly");
            assert!(
                !chunk_err.contains("memory budget"),
                "reserve_host_chunk({bad}) must not blame memory budget: {chunk_err}"
            );
        }
        for (good, expected_chunk) in [(6usize, 6usize), (7usize, 6usize), (0usize, 16 * 8 * 6)] {
            assert_eq!(validate_decode_chunk_bytes(good as i64).unwrap(), good);
            let frame = read_source_frame_with_chunk(
                &ppm16_path,
                &FrameSelector::default(),
                0,
                Some(good),
            )
            .unwrap_or_else(|e| panic!("decode_chunk_bytes={good} must succeed: {e}"));
            assert_eq!(frame.decode_chunk_bytes(), Some(expected_chunk));
            assert_eq!(frame.rgba16[4], 257);
            drop(frame);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    // ------------------------------------------------------------------
    // Timestamp-index memory accounting (MP4/MOV & Matroska/WebM) tests.
    // ------------------------------------------------------------------

    /// Restore the shared budget configuration when a test finishes.
    struct TimestampBudgetGuard(crate::memory_budget::BudgetConfig);
    impl Drop for TimestampBudgetGuard {
        fn drop(&mut self) {
            let _ = crate::memory_budget::apply_shared_config(self.0);
        }
    }

    /// Write a constant-rate 24 fps `b64a` video through the real
    /// `Mp4Writer` so the timestamp-index tests parse a genuine container.
    /// `brand` selects the container: `Mp4Brand::Isom` writes an ISO BMFF
    /// movie, `Mp4Brand::QuickTime` writes a QuickTime `.mov`.
    fn write_timestamp_test_movie(path: &std::path::Path, frames: usize, brand: mp4::Mp4Brand) {
        let mut writer = crate::media_pipeline::mp4::Mp4Writer::create(
            path,
            16,
            12,
            24,
            &crate::media_pipeline::MediaTags::default(),
            &[],
        )
        .expect("the timestamp test movie is created");
        writer.set_brand(brand);
        writer.set_video_codec(*b"b64a", [0u8; 4], Vec::new());
        for _ in 0..frames {
            writer
                .write_video_sample(&[0xABu8; 32], true)
                .expect("the timestamp test sample is written");
        }
        writer.finish().expect("the timestamp test movie is finalized");
    }

    /// Write a real Matroska `.mkv` movie (`V_UNCOMPRESSED` RGB24) with
    /// explicit millisecond presentation timestamps via `MkvWriter::create`.
    fn write_timestamp_test_mkv(path: &std::path::Path, timestamps_ms: &[u64]) {
        let track = mkv::MkvTrackSpec {
            track_number: 1,
            codec_id: "V_UNCOMPRESSED".to_owned(),
            codec_private: Vec::new(),
            language: *b"und",
            name: "video".to_owned(),
            default_track: true,
            kind: mkv::MkvTrackKind::Video {
                width: 16,
                height: 12,
                default_duration_ns: 40_000_000,
                colour: Colour::default(),
                bits_per_channel: 8,
            },
        };
        let mut writer = mkv::MkvWriter::create(path, "Timestamp Test MKV", &[track])
            .expect("the timestamp test mkv is created");
        let payload = [0x42u8; 16 * 12 * 3];
        for &pts_ms in timestamps_ms {
            writer
                .write_block(1, pts_ms, true, &payload)
                .expect("the mkv timestamp test block is written");
        }
        writer.finish(None).expect("the timestamp test mkv is finalized");
    }

    /// Write a real WebM `.webm` movie (`DocType = "webm"`, `V_VP8`) with
    /// real VP8 keyframes encoded by `Vp8Encoder` at explicit millisecond
    /// presentation timestamps.
    fn write_timestamp_test_webm(path: &std::path::Path, timestamps_ms: &[u64]) {
        let mut enc = crate::media_pipeline::vp8::Vp8Encoder::new(16, 16, 18, 0);
        let y = vec![128u8; 16 * 16];
        let u = vec![128u8; 8 * 8];
        let v = vec![128u8; 8 * 8];
        let vp8_frame = enc.encode_keyframe(&y, &u, &v);
        let track = mkv::MkvTrackSpec {
            track_number: 1,
            codec_id: "V_VP8".to_owned(),
            codec_private: Vec::new(),
            language: *b"und",
            name: "vp8-video".to_owned(),
            default_track: true,
            kind: mkv::MkvTrackKind::Video {
                width: 16,
                height: 16,
                default_duration_ns: 40_000_000,
                colour: Colour::default(),
                bits_per_channel: 8,
            },
        };
        let mut writer = mkv::MkvWriter::create_webm(path, "Timestamp Test WebM", &[track])
            .expect("the timestamp test webm is created");
        for &pts_ms in timestamps_ms {
            writer
                .write_block(1, pts_ms, true, &vp8_frame)
                .expect("the webm timestamp test block is written");
        }
        writer.finish(None).expect("the timestamp test webm is finalized");
    }

    /// The ledger entries whose scope name begins with `prefix`, as
    /// `(name, system_bytes)` pairs.
    fn ledger_entries_with_prefix(prefix: &str) -> Vec<(String, u64)> {
        let ledger = crate::memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ledger
            .resident_modules()
            .into_iter()
            .filter(|m| m.name.starts_with(prefix))
            .map(|m| (m.name, m.system_bytes))
            .collect()
    }

    /// Sum of reserved system bytes across all ledger entries whose scope
    /// name begins with `prefix`.
    fn ledger_bytes_with_prefix(prefix: &str) -> u64 {
        ledger_entries_with_prefix(prefix)
            .into_iter()
            .fold(0u64, |acc, (_, b)| acc.saturating_add(b))
    }

    /// A constant-rate 24 fps source lands frame `i` at
    /// `floor(i * 1000 / 24)` milliseconds — the precision the timestamp
    /// index must preserve.
    fn expected_cfr_timestamps_ms(frames: usize) -> Vec<u64> {
        (0..frames).map(|i| (i as u64) * 1000 / 24).collect()
    }

    /// Apply `config` to the shared budget and return a guard restoring the
    /// configuration that was in force.
    fn apply_timestamp_budget(
        config: crate::memory_budget::BudgetConfig,
    ) -> TimestampBudgetGuard {
        let previous = crate::memory_budget::shared_config();
        let _ = crate::memory_budget::apply_shared_config(config);
        TimestampBudgetGuard(previous)
    }

    #[test]
    fn mp4_timestamp_index_is_accounted_and_released_in_standard_mode() {
        use crate::memory_budget::{BudgetConfig, BudgetLease, Ceiling, ResourceMode};
        let _test_lock = budget_test_lock();
        let _guard = apply_timestamp_budget(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(8 << 20),
            reserve: None,
        });

        let tmp = std::env::temp_dir().join(format!(
            "preview-media-io-timestamp-standard-{}.mp4",
            std::process::id()
        ));
        write_timestamp_test_movie(&tmp, 6, mp4::Mp4Brand::Isom);

        // A generous Standard ceiling accepts the index and returns the
        // exact presentation timestamps at full precision paired with its
        // live RAII BudgetLease.
        let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
            .expect("a generous Standard ceiling must read the timestamp index")
            .expect("the b64a movie must carry a timestamp index");
        assert_eq!(timestamps.as_slice(), expected_cfr_timestamps_ms(6).as_slice());

        // Temporary parse and display-order leases have already released,
        // while the returned timestamp vector stays charged in the ledger
        // for its full resident lifetime.
        let expected_min_bytes = (6 * std::mem::size_of::<u64>()) as u64;
        assert!(
            timestamps.reserved_bytes() >= expected_min_bytes,
            "live timestamp vector must report its reserved bytes: {}",
            timestamps.reserved_bytes()
        );
        let live_index = ledger_entries_with_prefix("preview_media_io:timestamp_index");
        assert_eq!(
            live_index.len(),
            1,
            "returned timestamp vector must keep its lease pinned in the ledger while alive: {live_index:?}"
        );
        assert_eq!(live_index[0].1, timestamps.reserved_bytes());
        assert!(
            ledger_entries_with_prefix("preview_media_io:timestamp_order").is_empty(),
            "temporary display-order reservation must release before return"
        );
        assert!(
            ledger_entries_with_prefix("mp4_reader:").is_empty(),
            "temporary mp4 parse reservations must release before return"
        );

        // Concurrent work in Standard mode sees the live timestamp charge
        // and cannot double-spend its budget while `timestamps` is resident.
        let live_total = crate::memory_budget::shared_status().resident_system;
        let reserved = timestamps.reserved_bytes();
        assert!(
            live_total >= reserved,
            "shared ledger must account for live timestamp reservation ({live_total} vs {reserved})"
        );
        let _tight = apply_timestamp_budget(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(live_total + reserved / 2),
            reserve: None,
        });
        assert!(
            BudgetLease::reserve("test:concurrent", reserved, false).is_err(),
            "concurrent reservation must be blocked while returned timestamps remain resident"
        );

        // Dropping the returned timestamp vector releases the ledger charge
        // immediately so headroom recovers.
        drop(timestamps);
        let lingering = ledger_entries_with_prefix("preview_media_io:timestamp");
        assert!(
            lingering.is_empty(),
            "timestamp reservations must release when the returned vector drops: {lingering:?}"
        );
        let recovered = BudgetLease::reserve("test:concurrent", reserved, false)
            .expect("headroom must recover immediately once returned timestamps drop");
        drop(recovered);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn mov_timestamp_index_is_accounted_and_released_in_standard_mode() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let _test_lock = budget_test_lock();
        let _guard = apply_timestamp_budget(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(8 << 20),
            reserve: None,
        });

        // QuickTime-brand content is detected as an MP4-family source no
        // matter of the file extension, and its timestamp index is charged
        // against the budget for its entire resident lifetime.
        let tmp = std::env::temp_dir().join(format!(
            "preview-media-io-timestamp-mov-{}.mov",
            std::process::id()
        ));
        write_timestamp_test_movie(&tmp, 6, mp4::Mp4Brand::QuickTime);

        let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
            .expect("a generous Standard ceiling must read the MOV timestamp index")
            .expect("the QuickTime movie must carry a timestamp index");
        assert_eq!(timestamps.as_slice(), expected_cfr_timestamps_ms(6).as_slice());

        // While live: timestamp_index is charged; temporary scopes are released.
        assert_eq!(
            ledger_bytes_with_prefix("preview_media_io:timestamp_index"),
            timestamps.reserved_bytes(),
            "MOV timestamp index must stay charged in the ledger while resident"
        );
        assert!(timestamps.reserved_bytes() >= (6 * std::mem::size_of::<u64>()) as u64);
        assert!(
            ledger_entries_with_prefix("preview_media_io:timestamp_order").is_empty(),
            "MOV display-order reservation must release before return"
        );
        assert!(
            ledger_entries_with_prefix("mp4_reader:").is_empty(),
            "MOV mp4 parse reservations must release before return"
        );

        // Once dropped: ledger is completely clean.
        drop(timestamps);
        let lingering = ledger_entries_with_prefix("preview_media_io:timestamp");
        assert!(
            lingering.is_empty(),
            "MOV timestamp reservations must release on drop: {lingering:?}"
        );
        let readers = ledger_entries_with_prefix("mp4_reader:");
        assert!(
            readers.is_empty(),
            "MOV mp4 parse reservations must remain empty on drop: {readers:?}"
        );

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn mp4_timestamp_index_refusal_is_scoped_and_leaves_the_ledger_clean() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let _test_lock = budget_test_lock();

        let tmp = std::env::temp_dir().join(format!(
            "preview-media-io-timestamp-refusal-{}.mp4",
            std::process::id()
        ));
        write_timestamp_test_movie(&tmp, 1000, mp4::Mp4Brand::Isom);

        // A ceiling below even the `moov` buffer refuses the indexed read
        // with a scoped budget error instead of silently parsing, and the
        // refused load registers nothing in the ledger.
        {
            let _guard = apply_timestamp_budget(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(2048),
                reserve: None,
            });
            let error = read_source_frame_timestamps_ms(&tmp, 0)
                .expect_err("a 2048-byte ceiling must refuse the timestamp index");
            assert!(
                error.contains("resident memory"),
                "the refusal must be a scoped memory-budget error: {error}"
            );
            assert!(
                error.contains("mp4_reader"),
                "the refusal must name the charging scope: {error}"
            );
            let lingering = ledger_entries_with_prefix("preview_media_io:timestamp");
            assert!(
                lingering.is_empty(),
                "a refused indexed read must register no timestamp reservation: {lingering:?}"
            );
            let readers = ledger_entries_with_prefix("mp4_reader:");
            assert!(
                readers.is_empty(),
                "a refused indexed read must register no parse reservation: {readers:?}"
            );
        }

        // An unrelated later operation under the same source succeeds once
        // the ceiling allows the index: the refusal disturbed nothing.
        let _guard = apply_timestamp_budget(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(8 << 20),
            reserve: None,
        });
        let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
            .expect("the same source must read once the ceiling allows the index")
            .expect("the b64a movie must carry a timestamp index");
        assert_eq!(
            timestamps.as_slice(),
            expected_cfr_timestamps_ms(1000).as_slice()
        );
        assert_eq!(
            ledger_bytes_with_prefix("preview_media_io:timestamp_index"),
            timestamps.reserved_bytes(),
            "timestamp index must stay charged while live"
        );
        drop(timestamps);
        let lingering = ledger_entries_with_prefix("preview_media_io:timestamp");
        assert!(
            lingering.is_empty(),
            "timestamp reservations must release on drop after a later success: {lingering:?}"
        );

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn mp4_timestamp_index_boundary_refuses_exactly_at_the_index_reservation() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let _test_lock = budget_test_lock();
        let _guard = apply_timestamp_budget(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(16 << 20),
            reserve: None,
        });

        let frames = 1000usize;
        let tmp = std::env::temp_dir().join(format!(
            "preview-media-io-timestamp-boundary-{}.mp4",
            std::process::id()
        ));
        write_timestamp_test_movie(&tmp, frames, mp4::Mp4Brand::Isom);

        let held = mp4::read_tracks_budgeted(&tmp, false)
            .expect("the parse must succeed under a generous ceiling");
        let tables = held.reserved_bytes();
        assert!(tables > 0, "the parse must reserve the per-sample tables");
        drop(held);

        let order_bytes =
            frames as u64 * std::mem::size_of::<(i128, usize)>() as u64;
        let index_bytes =
            frames as u64 * std::mem::size_of::<u64>() as u64;
        let index_total = order_bytes + index_bytes;
        assert!(index_total > 0);

        {
            let _guard = apply_timestamp_budget(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(tables + order_bytes + index_bytes / 2),
                reserve: None,
            });
            let error = read_source_frame_timestamps_ms(&tmp, 0).expect_err(
                "a ceiling half a timestamp index short must refuse the index",
            );
            assert!(
                error.contains("preview_media_io:timestamp_index"),
                "the refusal must name the timestamp index scope: {error}"
            );
            let lingering = ledger_entries_with_prefix("preview_media_io:timestamp");
            assert!(
                lingering.is_empty(),
                "a refused index must release every reservation: {lingering:?}"
            );
            let readers = ledger_entries_with_prefix("mp4_reader:");
            assert!(
                readers.is_empty(),
                "a refused index must release the parse reservations: {readers:?}"
            );
        }

        // Exactly enough: the whole index fits, the timestamps stay charged
        // while live, and release immediately on drop.
        {
            let _guard = apply_timestamp_budget(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(tables + index_total),
                reserve: None,
            });
            let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
                .expect("an exactly sufficient ceiling must read the index")
                .expect("the b64a movie must carry a timestamp index");
            assert_eq!(
                timestamps.as_slice(),
                expected_cfr_timestamps_ms(frames).as_slice()
            );
            assert_eq!(
                ledger_bytes_with_prefix("preview_media_io:timestamp_index"),
                timestamps.reserved_bytes(),
                "timestamp index must remain charged while resident"
            );
            assert!(
                ledger_entries_with_prefix("preview_media_io:timestamp_order").is_empty(),
                "display-order scratch must be released before return"
            );
            assert!(
                ledger_entries_with_prefix("mp4_reader:").is_empty(),
                "mp4 parse tables must be released before return"
            );
            drop(timestamps);
            let lingering = ledger_entries_with_prefix("preview_media_io:timestamp");
            assert!(
                lingering.is_empty(),
                "timestamp reservations must release on drop: {lingering:?}"
            );
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn mp4_timestamp_index_honors_the_performance_mode_budget() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let _test_lock = budget_test_lock();

        let tmp = std::env::temp_dir().join(format!(
            "preview-media-io-timestamp-performance-{}.mp4",
            std::process::id()
        ));
        write_timestamp_test_movie(&tmp, 1000, mp4::Mp4Brand::Isom);

        // Performance mode charges the index against the configured budget
        // while resident and releases it on drop.
        {
            let _guard = apply_timestamp_budget(BudgetConfig {
                mode: ResourceMode::Performance,
                ceiling: Ceiling::Bytes(8 << 20),
                reserve: None,
            });
            let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
                .expect("the configured Performance budget must read the index")
                .expect("the b64a movie must carry a timestamp index");
            assert_eq!(
                timestamps.as_slice(),
                expected_cfr_timestamps_ms(1000).as_slice()
            );
            assert_eq!(
                ledger_bytes_with_prefix("preview_media_io:timestamp_index"),
                timestamps.reserved_bytes(),
                "Performance mode must keep the timestamp index charged while live"
            );
            drop(timestamps);
            let lingering = ledger_entries_with_prefix("preview_media_io:timestamp");
            assert!(
                lingering.is_empty(),
                "Performance-mode timestamp reservations must release on drop: {lingering:?}"
            );
        }

        // A configured budget below the index refuses the indexed read in
        // Performance mode just as it does in Standard mode.
        {
            let _guard = apply_timestamp_budget(BudgetConfig {
                mode: ResourceMode::Performance,
                ceiling: Ceiling::Bytes(2048),
                reserve: None,
            });
            let error = read_source_frame_timestamps_ms(&tmp, 0)
                .expect_err("a 2048-byte Performance ceiling must refuse the index");
            assert!(
                error.contains("resident memory"),
                "the Performance refusal must be scoped: {error}"
            );
            let readers = ledger_entries_with_prefix("mp4_reader:");
            assert!(
                readers.is_empty(),
                "a refused Performance read must register nothing: {readers:?}"
            );
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn mp4_timestamp_index_yolo_lifts_the_ceiling_without_an_artificial_cap() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let _test_lock = budget_test_lock();
        let _guard = apply_timestamp_budget(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(128),
            reserve: None,
        });

        let tmp = std::env::temp_dir().join(format!(
            "preview-media-io-timestamp-yolo-{}.mp4",
            std::process::id()
        ));
        write_timestamp_test_movie(&tmp, 6, mp4::Mp4Brand::Isom);

        let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
            .expect("YOLO mode must read the timestamp index without an artificial cap")
            .expect("the b64a movie must carry a timestamp index");
        assert_eq!(
            timestamps.as_slice(),
            expected_cfr_timestamps_ms(6).as_slice()
        );
        assert_eq!(
            timestamps.reserved_bytes(),
            0,
            "YOLO lifts software budget reservations"
        );
        assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());
        assert!(ledger_entries_with_prefix("mp4_reader:").is_empty());
        drop(timestamps);
        assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn mp4_timestamp_index_charges_caller_resident_bytes_against_the_budget() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let _test_lock = budget_test_lock();
        let _guard = apply_timestamp_budget(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(8 << 20),
            reserve: None,
        });

        let tmp = std::env::temp_dir().join(format!(
            "preview-media-io-timestamp-resident-{}.mp4",
            std::process::id()
        ));
        write_timestamp_test_movie(&tmp, 6, mp4::Mp4Brand::Isom);

        let headroom = crate::memory_budget::shared_status().headroom_system;
        let too_much = headroom
            .checked_add(1 << 20)
            .expect("the headroom plus one mebibyte must not overflow");
        let error = read_source_frame_timestamps_ms(&tmp, too_much as usize)
            .expect_err("caller resident bytes beyond the headroom must be refused");
        assert!(
            error.contains("memory budget"),
            "the resident-bytes refusal must name the memory budget: {error}"
        );
        let lingering = ledger_entries_with_prefix("preview_media_io:timestamp");
        assert!(
            lingering.is_empty(),
            "a resident-bytes refusal must register no timestamp reservation: {lingering:?}"
        );

        let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
            .expect("zero resident bytes must read the timestamp index")
            .expect("the b64a movie must carry a timestamp index");
        assert_eq!(
            timestamps.as_slice(),
            expected_cfr_timestamps_ms(6).as_slice()
        );
        assert_eq!(
            ledger_bytes_with_prefix("preview_media_io:timestamp_index"),
            timestamps.reserved_bytes()
        );
        drop(timestamps);
        assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn mkv_timestamp_index_is_accounted_while_resident_and_released_on_drop() {
        use crate::memory_budget::{BudgetConfig, BudgetLease, Ceiling, ResourceMode};
        let _test_lock = budget_test_lock();
        let _guard = apply_timestamp_budget(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(8 << 20),
            reserve: None,
        });

        let tmp = std::env::temp_dir().join(format!(
            "preview-media-io-timestamp-mkv-standard-{}.mkv",
            std::process::id()
        ));
        // Include out-of-order presentation timestamps (B-frame style) to
        // verify display-order sorting through the accounted order vector.
        let raw_pts = [0u64, 120, 40, 80, 200, 160];
        let expected_sorted = [0u64, 40, 80, 120, 160, 200];
        write_timestamp_test_mkv(&tmp, &raw_pts);

        let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
            .expect("a generous Standard ceiling must read the MKV timestamp index")
            .expect("the MKV movie must carry a timestamp index");
        assert_eq!(timestamps.as_slice(), expected_sorted.as_slice());

        // While live: timestamp_index stays charged in the ledger; temporary
        // display-order and mkv_reader parse leases are already released.
        let expected_min = (raw_pts.len() * std::mem::size_of::<u64>()) as u64;
        assert!(timestamps.reserved_bytes() >= expected_min);
        let live_index = ledger_entries_with_prefix("preview_media_io:timestamp_index");
        assert_eq!(
            live_index.len(),
            1,
            "MKV timestamp index must stay pinned in the ledger while resident: {live_index:?}"
        );
        assert_eq!(live_index[0].1, timestamps.reserved_bytes());
        assert!(
            ledger_entries_with_prefix("preview_media_io:timestamp_order").is_empty(),
            "MKV display-order reservation must release before return"
        );
        assert!(
            ledger_entries_with_prefix("mkv_reader:").is_empty(),
            "MKV parse reservations must release before return"
        );

        // Concurrent allocation cannot double-spend the resident MKV index.
        let live_total = crate::memory_budget::shared_status().resident_system;
        let reserved = timestamps.reserved_bytes();
        assert!(
            live_total >= reserved,
            "shared ledger must account for live MKV timestamp reservation ({live_total} vs {reserved})"
        );
        let _tight = apply_timestamp_budget(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(live_total + reserved / 2),
            reserve: None,
        });
        assert!(
            BudgetLease::reserve("test:mkv_concurrent", reserved, false).is_err(),
            "concurrent reservation must be blocked while MKV timestamps remain resident"
        );

        // Dropping releases the lease and restores headroom immediately.
        drop(timestamps);
        assert!(
            ledger_entries_with_prefix("preview_media_io:timestamp").is_empty(),
            "MKV timestamp reservation must release when dropped"
        );
        let recovered = BudgetLease::reserve("test:mkv_concurrent", reserved, false)
            .expect("headroom must recover immediately once MKV timestamps drop");
        drop(recovered);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn webm_timestamp_index_is_accounted_while_resident_and_released_on_drop() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let _test_lock = budget_test_lock();
        let _guard = apply_timestamp_budget(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(8 << 20),
            reserve: None,
        });

        let tmp = std::env::temp_dir().join(format!(
            "preview-media-io-timestamp-webm-{}.webm",
            std::process::id()
        ));
        let pts = [0u64, 33, 67, 100, 133, 167, 200, 233];
        write_timestamp_test_webm(&tmp, &pts);
        let raw_bytes = std::fs::read(&tmp).expect("read webm bytes");
        assert!(
            raw_bytes.windows(4).any(|w| w == b"webm"),
            "fixture must declare WebM DocType"
        );
        assert!(
            raw_bytes.windows(5).any(|w| w == b"V_VP8"),
            "fixture must declare V_VP8 codec"
        );

        let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
            .expect("a generous Standard ceiling must read the WebM timestamp index")
            .expect("the WebM movie must carry a timestamp index");
        assert_eq!(timestamps.as_slice(), pts.as_slice());

        // While live: timestamp_index stays pinned; temporary parse/order leases dropped.
        assert!(timestamps.reserved_bytes() >= (pts.len() * std::mem::size_of::<u64>()) as u64);
        assert_eq!(
            ledger_bytes_with_prefix("preview_media_io:timestamp_index"),
            timestamps.reserved_bytes(),
            "WebM timestamp index must stay charged in the ledger while resident"
        );
        assert!(ledger_entries_with_prefix("preview_media_io:timestamp_order").is_empty());
        assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());

        // Once dropped: ledger is clean.
        drop(timestamps);
        assert!(
            ledger_entries_with_prefix("preview_media_io:timestamp").is_empty(),
            "WebM timestamp reservation must release on drop"
        );
        assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn mkv_timestamp_index_boundary_and_modes_are_accounted_and_scoped() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let _test_lock = budget_test_lock();
        let _guard = apply_timestamp_budget(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(16 << 20),
            reserve: None,
        });

        let frames = 1024usize;
        let pts: Vec<u64> = (0..frames).map(|i| (i as u64) * 40).collect();
        let tmp = std::env::temp_dir().join(format!(
            "preview-media-io-timestamp-mkv-boundary-{}.mkv",
            std::process::id()
        ));
        write_timestamp_test_mkv(&tmp, &pts);

        // 1. Tight ceiling below packet table refuses cleanly at mkv_reader.
        {
            let _tight = apply_timestamp_budget(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(2048),
                reserve: None,
            });
            let error = read_source_frame_timestamps_ms(&tmp, 0)
                .expect_err("a 2048-byte ceiling must refuse the MKV packet index");
            assert!(
                error.contains("resident memory"),
                "MKV refusal must be a scoped memory-budget error: {error}"
            );
            assert!(
                error.contains("mkv_reader"),
                "MKV refusal must name the mkv_reader charging scope: {error}"
            );
            assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());
            assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());
        }

        // Measure the exact budgeted MKV packet-index reservation.
        let held = mkv::index_mkv_video_streaming_budgeted(&tmp, false)
            .expect("budgeted MKV parse must succeed under generous ceiling")
            .expect("MKV must carry a video track");
        let tables = held.reserved_bytes();
        assert!(tables > 0, "MKV parse must reserve its packet table");
        drop(held);
        assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());

        let order_bytes = frames as u64 * std::mem::size_of::<(u64, usize)>() as u64;
        let index_bytes = frames as u64 * std::mem::size_of::<u64>() as u64;
        let index_total = order_bytes + index_bytes;

        // 2. Ceiling fitting mkv_reader + order but only half of timestamp_index
        //    refuses specifically at preview_media_io:timestamp_index and cleans up.
        {
            let _boundary = apply_timestamp_budget(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(tables + order_bytes + index_bytes / 2),
                reserve: None,
            });
            let error = read_source_frame_timestamps_ms(&tmp, 0)
                .expect_err("a ceiling half a timestamp index short must refuse MKV index");
            assert!(
                error.contains("preview_media_io:timestamp_index"),
                "MKV boundary refusal must name preview_media_io:timestamp_index: {error}"
            );
            assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());
            assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());
        }

        // 3. Ceiling fitting mkv_reader + order + index succeeds, holds its
        //    lease while resident, and releases on drop.
        {
            let _exact = apply_timestamp_budget(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(tables + index_total),
                reserve: None,
            });
            let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
                .expect("exact-fit ceiling must read MKV timestamps")
                .expect("MKV must carry timestamps");
            assert_eq!(timestamps.as_slice(), pts.as_slice());
            assert_eq!(
                ledger_bytes_with_prefix("preview_media_io:timestamp_index"),
                timestamps.reserved_bytes()
            );
            assert!(ledger_entries_with_prefix("preview_media_io:timestamp_order").is_empty());
            assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());
            drop(timestamps);
            assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());
        }

        // 4. Performance mode honors configured budget while resident and on refusal.
        {
            let _perf = apply_timestamp_budget(BudgetConfig {
                mode: ResourceMode::Performance,
                ceiling: Ceiling::Bytes(8 << 20),
                reserve: None,
            });
            let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
                .expect("Performance mode generous ceiling must read MKV timestamps")
                .expect("MKV must carry timestamps");
            assert_eq!(timestamps.as_slice(), pts.as_slice());
            assert_eq!(
                ledger_bytes_with_prefix("preview_media_io:timestamp_index"),
                timestamps.reserved_bytes()
            );
            drop(timestamps);
            assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());
        }
        {
            let _perf_tight = apply_timestamp_budget(BudgetConfig {
                mode: ResourceMode::Performance,
                ceiling: Ceiling::Bytes(2048),
                reserve: None,
            });
            let error = read_source_frame_timestamps_ms(&tmp, 0)
                .expect_err("Performance mode tight ceiling must refuse MKV timestamps");
            assert!(error.contains("resident memory"), "{error}");
            assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());
            assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());
        }

        // 5. YOLO mode lifts the ceiling without an artificial cap.
        {
            let _yolo = apply_timestamp_budget(BudgetConfig {
                mode: ResourceMode::Yolo,
                ceiling: Ceiling::Bytes(128),
                reserve: None,
            });
            let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
                .expect("YOLO mode must read MKV timestamps without an artificial cap")
                .expect("MKV must carry timestamps");
            assert_eq!(timestamps.as_slice(), pts.as_slice());
            assert_eq!(timestamps.reserved_bytes(), 0);
            assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());
            assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());
            drop(timestamps);
        }

        // 6. Caller resident_bytes beyond headroom is refused cleanly.
        {
            let _std = apply_timestamp_budget(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(8 << 20),
                reserve: None,
            });
            let headroom = crate::memory_budget::shared_status().headroom_system;
            let too_much = headroom.checked_add(1 << 20).expect("no overflow");
            let error = read_source_frame_timestamps_ms(&tmp, too_much as usize)
                .expect_err("caller resident bytes beyond headroom must refuse MKV read");
            assert!(error.contains("memory budget"), "{error}");
            assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());
            assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn mkv_and_webm_timestamp_index_large_codec_id_budget_boundary_is_accounted() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let _test_lock = budget_test_lock();

        let pts = [0u64, 40, 80, 120, 160, 200];
        let large_codec_id = format!("V_CUSTOM/{}", "C".repeat(64 * 1024));
        let codec_id_len = large_codec_id.len() as u64;

        for (label, webm) in [("mkv", false), ("webm", true)] {
            let tmp = std::env::temp_dir().join(format!(
                "preview-media-io-timestamp-large-cid-{}-{}.{label}",
                label,
                std::process::id()
            ));
            let track = mkv::MkvTrackSpec {
                track_number: 1,
                codec_id: large_codec_id.clone(),
                codec_private: Vec::new(),
                language: *b"und",
                name: "large-cid-ts".to_owned(),
                default_track: true,
                kind: mkv::MkvTrackKind::Video {
                    width: 16,
                    height: 16,
                    default_duration_ns: 40_000_000,
                    colour: Colour::default(),
                    bits_per_channel: 8,
                },
            };
            let mut writer = if webm {
                mkv::MkvWriter::create_webm(&tmp, "Large CodecID WebM TS", &[track])
                    .expect("create webm")
            } else {
                mkv::MkvWriter::create(&tmp, "Large CodecID MKV TS", &[track])
                    .expect("create mkv")
            };
            for &pts_ms in &pts {
                writer
                    .write_block(1, pts_ms, true, &[0xAA, 0xBB, 0xCC, 0xDD])
                    .expect("write block");
            }
            writer.finish(None).expect("finish container");

            // Estimate Tracks body size: Tracks header wraps CodecID + small track metadata (~128 B).
            // Under a ceiling of `baseline + codec_id_len + 16 KiB`, `Tracks` (~64.1 KiB) fits cleanly,
            // while copying the 64 KiB `CodecID` beside the live `Tracks` buffer (~128.1 KiB peak)
            // must refuse at `mkv_reader:codec_id`.
            {
                let baseline = crate::memory_budget::shared_status().resident_system;
                let _tight = apply_timestamp_budget(BudgetConfig {
                    mode: ResourceMode::Standard,
                    ceiling: Ceiling::Bytes(baseline + codec_id_len + 16 * 1024),
                    reserve: None,
                });
                let err = read_source_frame_timestamps_ms(&tmp, 0)
                    .expect_err("ceiling fitting Tracks but not Tracks + CodecID must refuse");
                assert!(
                    err.contains("mkv_reader:codec_id"),
                    "{label}: refusal must name mkv_reader:codec_id: {err}"
                );
                assert!(
                    err.contains("resident memory"),
                    "{label}: refusal must name resident memory: {err}"
                );
                assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());
                assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());
            }

            // Under a ceiling fitting Tracks + CodecID + packet/timestamp tables,
            // the timestamp index succeeds, releases `mkv_reader:codec_id` before
            // returning, and keeps `preview_media_io:timestamp_index` alive until drop.
            {
                let baseline = crate::memory_budget::shared_status().resident_system;
                let _fit = apply_timestamp_budget(BudgetConfig {
                    mode: ResourceMode::Standard,
                    ceiling: Ceiling::Bytes(baseline + codec_id_len * 2 + 32 * 1024),
                    reserve: None,
                });
                let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
                    .expect("ceiling fitting Tracks + CodecID + index must succeed")
                    .expect("container carries timestamps");
                assert_eq!(timestamps.as_slice(), pts.as_slice());
                assert!(
                    ledger_entries_with_prefix("mkv_reader:").is_empty(),
                    "{label}: mkv_reader leases including codec_id must release before return"
                );
                assert_eq!(
                    ledger_bytes_with_prefix("preview_media_io:timestamp_index"),
                    timestamps.reserved_bytes()
                );
                drop(timestamps);
                assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());
            }

            // YOLO mode lifts the ceiling even at 128 bytes.
            {
                let _yolo = apply_timestamp_budget(BudgetConfig {
                    mode: ResourceMode::Yolo,
                    ceiling: Ceiling::Bytes(128),
                    reserve: None,
                });
                let timestamps = read_source_frame_timestamps_ms(&tmp, 0)
                    .expect("YOLO mode must lift CodecID budget ceiling")
                    .expect("container carries timestamps");
                assert_eq!(timestamps.as_slice(), pts.as_slice());
                assert_eq!(timestamps.reserved_bytes(), 0);
                drop(timestamps);
            }

            let _ = std::fs::remove_file(&tmp);
        }
    }

    #[test]
    fn large_codec_id_cross_module_mkv_and_timestamp_budget_tests_serialize_cleanly_in_parallel() {
        use crate::memory_budget::{
            enter_local_config, shared_budget_test_lock, shared_status, BudgetConfig, Ceiling,
            ResourceMode,
        };
        use std::sync::{Arc, Barrier};

        let pts = [0u64, 40, 80, 120];
        let large_codec_id = format!("V_CUSTOM/{}", "P".repeat(64 * 1024));
        let codec_id_len = large_codec_id.len() as u64;

        let mkv_path = std::env::temp_dir().join(format!(
            "preview-media-io-cross-mod-large-cid-{}.mkv",
            std::process::id()
        ));
        let webm_path = std::env::temp_dir().join(format!(
            "preview-media-io-cross-mod-large-cid-{}.webm",
            std::process::id()
        ));

        for (path, webm) in [(&mkv_path, false), (&webm_path, true)] {
            let track = mkv::MkvTrackSpec {
                track_number: 1,
                codec_id: large_codec_id.clone(),
                codec_private: Vec::new(),
                language: *b"und",
                name: "cross-mod-cid".to_owned(),
                default_track: true,
                kind: mkv::MkvTrackKind::Video {
                    width: 16,
                    height: 16,
                    default_duration_ns: 40_000_000,
                    colour: Colour::default(),
                    bits_per_channel: 8,
                },
            };
            let mut writer = if webm {
                mkv::MkvWriter::create_webm(path, "Cross-Module WebM", &[track])
                    .expect("create webm")
            } else {
                mkv::MkvWriter::create(path, "Cross-Module MKV", &[track]).expect("create mkv")
            };
            for &pts_ms in &pts {
                writer
                    .write_block(1, pts_ms, true, &[0x10, 0x20, 0x30, 0x40])
                    .expect("write block");
            }
            writer.finish(None).expect("finish container");
        }

        // Launch two concurrent threads mirroring the cross-module `mkv` and
        // `preview_media_io` large-CodecID tests, racing across multiple rounds.
        // Because both synchronize on `shared_budget_test_lock()`, neither can
        // starve the other into refusing early at `mkv_reader:tracks`.
        let barrier = Arc::new(Barrier::new(2));
        let mkv_for_thread = mkv_path.clone();
        let webm_for_thread = webm_path.clone();
        let expected_cid = large_codec_id.clone();

        let b1 = Arc::clone(&barrier);
        let mkv_handle = std::thread::spawn(move || {
            b1.wait();
            for _ in 0..4 {
                let _lock = shared_budget_test_lock();
                let baseline = shared_status().resident_system;
                {
                    let _tight = enter_local_config(BudgetConfig {
                        mode: ResourceMode::Standard,
                        ceiling: Ceiling::Bytes(baseline + codec_id_len + 16 * 1024),
                        reserve: None,
                    });
                    let err = mkv::index_mkv_video_streaming_budgeted(&mkv_for_thread, false)
                        .expect_err("mkv indexer must refuse Tracks + CodecID");
                    assert!(
                        err.contains("mkv_reader:codec_id"),
                        "mkv thread must hit mkv_reader:codec_id boundary: {err}"
                    );
                    assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());
                }
                {
                    let _fit = enter_local_config(BudgetConfig {
                        mode: ResourceMode::Standard,
                        ceiling: Ceiling::Bytes(baseline + codec_id_len * 2 + 32 * 1024),
                        reserve: None,
                    });
                    let held = mkv::index_mkv_video_streaming_budgeted(&mkv_for_thread, false)
                        .expect("mkv indexer must succeed with headroom")
                        .expect("video track present");
                    assert_eq!(held.track().codec_id, expected_cid);
                    assert!(held.reserved_bytes() >= codec_id_len);
                    drop(held);
                    assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());
                }
            }
        });

        let b2 = Arc::clone(&barrier);
        let preview_handle = std::thread::spawn(move || {
            b2.wait();
            for _ in 0..4 {
                let _lock = budget_test_lock();
                let baseline = shared_status().resident_system;
                {
                    let _tight = apply_timestamp_budget(BudgetConfig {
                        mode: ResourceMode::Standard,
                        ceiling: Ceiling::Bytes(baseline + codec_id_len + 16 * 1024),
                        reserve: None,
                    });
                    let err = read_source_frame_timestamps_ms(&webm_for_thread, 0)
                        .expect_err("timestamp reader must refuse Tracks + CodecID");
                    assert!(
                        err.contains("mkv_reader:codec_id"),
                        "preview thread must hit mkv_reader:codec_id boundary: {err}"
                    );
                    assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());
                    assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());
                }
                {
                    let _fit = apply_timestamp_budget(BudgetConfig {
                        mode: ResourceMode::Standard,
                        ceiling: Ceiling::Bytes(baseline + codec_id_len * 2 + 32 * 1024),
                        reserve: None,
                    });
                    let timestamps = read_source_frame_timestamps_ms(&webm_for_thread, 0)
                        .expect("timestamp reader must succeed with headroom")
                        .expect("webm carries timestamps");
                    assert_eq!(timestamps.as_slice(), pts.as_slice());
                    assert!(ledger_entries_with_prefix("mkv_reader:").is_empty());
                    assert_eq!(
                        ledger_bytes_with_prefix("preview_media_io:timestamp_index"),
                        timestamps.reserved_bytes()
                    );
                    drop(timestamps);
                    assert!(ledger_entries_with_prefix("preview_media_io:timestamp").is_empty());
                }
            }
        });

        mkv_handle.join().expect("mkv worker thread must succeed");
        preview_handle
            .join()
            .expect("preview worker thread must succeed");

        let _ = std::fs::remove_file(&mkv_path);
        let _ = std::fs::remove_file(&webm_path);
    }

    #[test]
    fn vc3_preview_preserves_raw_and_mov_container_color_metadata() {
        use crate::media_pipeline::mp4::{self, Mp4Writer};
        use crate::media_pipeline::vc3_mezzanine::{
            Vc3Chroma, Vc3Encoder, Vc3Family, Vc3Picture, Vc3Settings,
        };

        let dir = std::env::temp_dir().join(format!(
            "disc-vc3-preview-color-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Raw .vc3 elementary stream with BT.2020 + PQ + full range tags.
        let raw_path = dir.join("bt2020_pq.vc3");
        let raw_settings = Vc3Settings {
            family: Vc3Family::Hr,
            width: 32,
            height: 16,
            bit_depth: 10,
            chroma: Vc3Chroma::Yuv422,
            bitrate_mbps: 220,
            color_primaries: Some(9),
            color_transfer: Some(16),
            color_matrix: Some(9),
            full_range: Some(true),
            ..Vc3Settings::default()
        };
        let pic = Vc3Picture::uniform(32, 16, 10, Vc3Chroma::Yuv422, false);
        let raw_frame = Vc3Encoder::new(&raw_settings)
            .unwrap()
            .encode_frame(&pic)
            .unwrap();
        std::fs::write(&raw_path, &raw_frame.bytes).unwrap();
        let preview_raw = read_source_frame(&raw_path, &FrameSelector::default(), 0).unwrap();
        assert_eq!(preview_raw.color.primaries, "bt2020");
        assert_eq!(preview_raw.color.transfer, "pq");
        assert_eq!(preview_raw.color.matrix, "bt2020nc");
        assert_eq!(preview_raw.color.range, "full");
        assert!(preview_raw.color.hdr);

        // 2. MOV container with nclx `colr` (Display-P3 primaries=12, HLG transfer=18, BT.2020nc matrix=9, full range)
        // wrapping an untagged VC-3 frame.
        let mov_path = dir.join("display_p3_hlg.mov");
        let untagged_settings = Vc3Settings {
            family: Vc3Family::Hr,
            width: 32,
            height: 16,
            bit_depth: 10,
            chroma: Vc3Chroma::Yuv422,
            bitrate_mbps: 220,
            ..Vc3Settings::default()
        };
        let untagged_frame = Vc3Encoder::new(&untagged_settings)
            .unwrap()
            .encode_frame(&pic)
            .unwrap();
        let mut writer =
            Mp4Writer::create(&mov_path, 32, 16, 25, &crate::media_pipeline::MediaTags::default(), &[])
                .unwrap();
        writer.set_video_codec(*b"AVdh", [0; 4], Vec::new());
        writer.set_color_info(12, 18, 9, true);
        writer.write_video_sample(&untagged_frame.bytes, true).unwrap();
        writer.finish().unwrap();

        let tracks = mp4::read_tracks(&mov_path).unwrap();
        assert_eq!(tracks[0].color_nclx, Some((12, 18, 9, true)));
        let preview_mov = read_source_frame(&mov_path, &FrameSelector::default(), 0).unwrap();
        assert_eq!(preview_mov.color.primaries, "display_p3");
        assert_eq!(preview_mov.color.transfer, "hlg");
        assert_eq!(preview_mov.color.matrix, "bt2020nc");
        assert_eq!(preview_mov.color.range, "full");
        assert!(preview_mov.color.hdr);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
