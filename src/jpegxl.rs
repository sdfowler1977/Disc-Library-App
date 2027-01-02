//! JPEG XL picture coding (ISO/IEC 18181).
//!
//! The module owns a complete write and read path for the modular picture
//! coding mode: the codestream signature, the image size and metadata, the
//! frame header, the table of contents, the meta adaptive tree, the entropy
//! coded sample data and the prefix histogram that carries it. Frames are
//! written as raw codestreams and read back from raw codestreams or from an
//! ISO base media container.
//!
//! Colour and any auxiliary channel are carried as separate full resolution
//! planes. A gradient predictor turns each plane into residuals, and the
//! residuals are prefix coded. Lossless coding reproduces the input samples
//! exactly; lossy coding first quantises the samples to a step derived from the
//! requested quality.

use disc_library::media_pipeline::compute::{parallel_map_admitted, ComputeTopology};
use disc_library::media_pipeline::types::MemoryPolicy;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// The name of the operation this module serves.
pub const OPERATION_NAME: &str = "jpeg_xl_sequence_export";

/// Bit depths the coder carries.
pub const BIT_DEPTHS: [u32; 4] = [8, 10, 12, 16];

/// Supported encoding modes for runtime configuration.
pub const ENCODING_MODES: [&str; 3] = ["auto", "modular", "vardct"];

/// Supported accelerator choices for runtime configuration.
pub const ACCELERATOR_CHOICES: [&str; 4] = ["auto", "gpu", "simd", "cpu"];

/// Supported named colour profiles for runtime configuration.
pub const COLOR_PROFILES: [&str; 10] = [
    "auto",
    "srgb",
    "bt709",
    "display_p3",
    "p3_pq",
    "bt2020_sdr",
    "bt2020_pq",
    "bt2020_hlg",
    "linear_srgb",
    "linear_bt2020",
];

/// Default SDR target peak luminance in nits per ISO/IEC 18181-1.
pub const DEFAULT_SDR_INTENSITY_TARGET: f32 = 255.0;

/// Default PQ (SMPTE ST 2084) peak luminance in nits.
pub const DEFAULT_PQ_INTENSITY_TARGET: f32 = 10_000.0;

/// Default HLG (ARIB STD-B67) reference peak luminance in nits.
pub const DEFAULT_HLG_INTENSITY_TARGET: f32 = 1_000.0;

/// Number of entropy contexts in ISO/IEC 18181-1 Annex B ICC streams.
const NUM_ICC_CONTEXTS: u32 = 41;

/// Size of an ICC.1 profile header in bytes.
const ICC_HEADER_SIZE: usize = 128;

/// ISO/IEC 18181-1 Annex B ICC command opcode for inserting literal bytes.
const ICC_CMD_INSERT: u8 = 1;

/// Default embedded ICC profile size limit (64 MiB); runtime-configurable via
/// `max_icc_profile_bytes` (`0` = uncapped) and automatically uncapped in YOLO mode.
pub const DEFAULT_MAX_ICC_PROFILE_BYTES: u64 = 64 * 1024 * 1024;

/// Minimum decoded frame cache capacity per `PrecisionVideoReader` (the reader
/// retains at least 2 slots for lookback decoding).
pub const MIN_READ_CACHE_FRAMES: usize = 2;

/// Default per-reader frame cache capacity in Standard mode when
/// `read_cache_frames` is `0` (automatic).
pub const DEFAULT_STANDARD_READ_CACHE_FRAMES: usize = 4;

/// Default per-reader frame cache capacity in Performance mode when
/// `read_cache_frames` is `0` (automatic).
pub const DEFAULT_PERFORMANCE_READ_CACHE_FRAMES: usize = 16;

/// Minimum automatic per-reader frame cache capacity in YOLO mode; sources with
/// more frames scale to the full clip without an artificial software cache cap.
pub const DEFAULT_YOLO_MIN_READ_CACHE_FRAMES: usize = 32;

/// Resolves the per-reader frame cache capacity from the requested setting,
/// active memory policy, and clip frame count.
///
/// Positive explicit values are honored (floored at `MIN_READ_CACHE_FRAMES` to
/// match `PrecisionVideoReader`). Zero selects automatically from the active
/// Standard, Performance, or YOLO resource mode.
pub fn resolve_read_cache_frames(
    requested: usize,
    policy: MemoryPolicy,
    frame_count: usize,
) -> usize {
    if requested > 0 {
        requested.max(MIN_READ_CACHE_FRAMES)
    } else {
        match policy {
            MemoryPolicy::Standard => DEFAULT_STANDARD_READ_CACHE_FRAMES,
            MemoryPolicy::Performance => DEFAULT_PERFORMANCE_READ_CACHE_FRAMES,
            MemoryPolicy::Yolo => frame_count.max(DEFAULT_YOLO_MIN_READ_CACHE_FRAMES),
        }
    }
}

/// Default VarDCT quality when `encoding_mode = "vardct"` is requested without an explicit quality.
pub const DEFAULT_VARDCT_QUALITY: u32 = 90;

/// Default number of progressive passes when `progressive = true` and `passes = 0`.
pub const DEFAULT_PROGRESSIVE_PASSES: u32 = 3;

/// Maximum progressive passes supported by `FrameHeader.passes` (`U32(1, 2, 3, 4+u(3))`).
pub const MAX_PASSES: u32 = 11;

/// VarDCT group size shift (`group_dim = 128 << 1 = 256`, `lf_group_dim = 2048`).
const VARDCT_GROUP_SIZE_SHIFT: u32 = 1;
const VARDCT_GROUP_DIM: usize = 128 << VARDCT_GROUP_SIZE_SHIFT;
const VARDCT_LF_GROUP_DIM: usize = VARDCT_GROUP_DIM * 8;

/// Picture coding mode for JPEG XL frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodingMode {
    /// Automatic selection: Modular for lossless, VarDCT for lossy quality.
    Auto,
    /// ISO/IEC 18181-1 Modular coding (lossless or scalar quantised; supports Haar Squeeze progressive).
    Modular,
    /// ISO/IEC 18181-1 VarDCT perceptual XYB+DCT coding (supports multi-pass spectral progressive).
    VarDct,
}

impl EncodingMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Modular => "modular",
            Self::VarDct => "vardct",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "modular" => Ok(Self::Modular),
            "vardct" | "var_dct" => Ok(Self::VarDct),
            other => Err(format!(
                "{OPERATION_NAME}: encoding_mode {other:?} is not one of {}",
                ENCODING_MODES.join(", ")
            )),
        }
    }

    pub fn resolve(self, quality: Option<u32>) -> ResolvedEncodingMode {
        match self {
            Self::Modular => ResolvedEncodingMode::Modular,
            Self::VarDct => ResolvedEncodingMode::VarDct,
            Self::Auto => {
                if quality.is_some() {
                    ResolvedEncodingMode::VarDct
                } else {
                    ResolvedEncodingMode::Modular
                }
            }
        }
    }
}

/// Concrete encoding mode written into the codestream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedEncodingMode {
    Modular,
    VarDct,
}

impl ResolvedEncodingMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Modular => "modular",
            Self::VarDct => "vardct",
        }
    }
}

/// Hardware acceleration dispatch policy for JPEG XL coding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceleratorChoice {
    /// Discover and use compatible GPU -> CPU SIMD -> deterministic multicore scalar CPU.
    Auto,
    /// Prefer GPU compute with truthful fallback to CPU SIMD / scalar CPU.
    Gpu,
    /// Use runtime-dispatched CPU SIMD (AVX2+FMA / SSE4.2 / Arm64 NEON) with scalar fallback.
    Simd,
    /// Force pure deterministic multicore scalar CPU execution.
    Cpu,
}

impl AcceleratorChoice {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Simd => "simd",
            Self::Cpu => "cpu",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "gpu" => Ok(Self::Gpu),
            "simd" | "vector" => Ok(Self::Simd),
            "cpu" | "scalar" => Ok(Self::Cpu),
            other => Err(format!(
                "{OPERATION_NAME}: accelerator {other:?} is not one of {}",
                ACCELERATOR_CHOICES.join(", ")
            )),
        }
    }
}

/// Runtime accelerator execution measurement collected during an export.
#[derive(Debug, Clone)]
struct AcceleratorPlan {
    allow_gpu: bool,
    allow_simd: bool,
    gpu_device: Option<String>,
    simd_backend: &'static str,
    fallback_used: bool,
    fallback_reason: Option<String>,
}

impl AcceleratorPlan {
    fn resolve(requested: AcceleratorChoice, global_accelerators_enabled: bool) -> Self {
        let simd_available = disc_os_ffi::simd_kernels::active_vector_backend(true);
        let has_simd = simd_available != "cpu_scalar";

        if requested == AcceleratorChoice::Cpu {
            return Self {
                allow_gpu: false,
                allow_simd: false,
                gpu_device: None,
                simd_backend: "cpu_scalar",
                fallback_used: false,
                fallback_reason: None,
            };
        }

        if !global_accelerators_enabled {
            return Self {
                allow_gpu: false,
                allow_simd: false,
                gpu_device: None,
                simd_backend: "cpu_scalar",
                fallback_used: true,
                fallback_reason: Some("accelerators disabled by policy".to_owned()),
            };
        }

        if requested == AcceleratorChoice::Simd {
            return Self {
                allow_gpu: false,
                allow_simd: has_simd,
                gpu_device: None,
                simd_backend: if has_simd { simd_available } else { "cpu_scalar" },
                fallback_used: !has_simd,
                fallback_reason: if has_simd {
                    None
                } else {
                    Some("no hardware SIMD ISA detected; fell back to cpu-multicore".to_owned())
                },
            };
        }

        // Auto or Gpu: probe GPU compute safely (respects CUDA_VISIBLE_DEVICES=""
        // without opening CUDA driver on CPU-only hosts).
        let gpu_report = disc_os_ffi::compute::probe_gpu_only();
        match gpu_report.gpu {
            Ok(dev) => {
                return Self {
                    allow_gpu: true,
                    allow_simd: has_simd,
                    gpu_device: Some(dev),
                    simd_backend: if has_simd { simd_available } else { "cpu_scalar" },
                    fallback_used: false,
                    fallback_reason: None,
                };
            }
            Err(gpu_reason) => {
                if has_simd {
                    return Self {
                        allow_gpu: false,
                        allow_simd: true,
                        gpu_device: None,
                        simd_backend: simd_available,
                        fallback_used: requested == AcceleratorChoice::Gpu,
                        fallback_reason: if requested == AcceleratorChoice::Gpu {
                            Some(format!(
                                "{gpu_reason}; fell back to cpu-simd ({simd_available})"
                            ))
                        } else {
                            None
                        },
                    };
                }
                Self {
                    allow_gpu: false,
                    allow_simd: false,
                    gpu_device: None,
                    simd_backend: "cpu_scalar",
                    fallback_used: true,
                    fallback_reason: Some(format!(
                        "{gpu_reason}; fell back to deterministic cpu-multicore"
                    )),
                }
            }
        }
    }
}

/// Thread-safe accumulator of actual measured accelerator work during an export.
#[derive(Default)]
struct AccelCounters {
    gpu_used: AtomicBool,
    simd_used: AtomicBool,
    gpu_fallback: AtomicBool,
    accelerated_bytes: AtomicU64,
    host_device_transfers: AtomicU64,
    gpu_error: Mutex<Option<String>>,
}

impl AccelCounters {
    fn record_simd(&self, backend: &str, bytes: u64) {
        if backend != "cpu_scalar" {
            self.simd_used.store(true, Ordering::Relaxed);
            self.accelerated_bytes.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    fn record_gpu(&self, bytes: u64, transfers: u64) {
        self.gpu_used.store(true, Ordering::Relaxed);
        self.accelerated_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.host_device_transfers
            .fetch_add(transfers, Ordering::Relaxed);
    }

    fn record_gpu_fallback(&self, reason: String) {
        self.gpu_fallback.store(true, Ordering::Relaxed);
        let mut guard = self.gpu_error.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(reason);
        }
    }
}

/// The longest prefix code the format allows.
const MAX_CODE_BITS: usize = 15;

/// Modular group shift (`group_dim = 128 << GROUP_SIZE_SHIFT = 1024`).
const GROUP_SIZE_SHIFT: u32 = 3;

/// Modular group tile dimension in pixels (`128 << 3 = 1024`).
const GROUP_DIM: usize = 128 << GROUP_SIZE_SHIFT;

/// The codestream signature: the bytes `FF 0A`.
const CODESTREAM_SIGNATURE: u32 = 0x0AFF;

// ---------------------------------------------------------------------------
// Bit stream
// ---------------------------------------------------------------------------

/// Writes bits into a byte stream. JPEG XL fills every byte from its least
/// significant bit upward, so the first bit written lands in bit zero.
pub struct BitWriter {
    out: Vec<u8>,
    buffer: u64,
    used: u32,
}

impl BitWriter {
    /// An empty writer.
    pub fn new() -> BitWriter {
        BitWriter {
            out: Vec::new(),
            buffer: 0,
            used: 0,
        }
    }

    /// Appends the low `count` bits of `value`, least significant bit first.
    pub fn write_bits(&mut self, value: u64, count: u32) {
        let mask = if count >= 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        self.buffer |= (value & mask) << self.used;
        self.used += count;
        while self.used >= 8 {
            self.out.push((self.buffer & 0xff) as u8);
            self.buffer >>= 8;
            self.used -= 8;
        }
    }

    /// Appends one bit.
    pub fn write_bool(&mut self, value: bool) {
        self.write_bits(u64::from(value), 1);
    }

    /// Fills the rest of the current byte with zeros.
    pub fn pad_to_byte(&mut self) {
        if self.used > 0 {
            self.out.push((self.buffer & 0xff) as u8);
            self.buffer = 0;
            self.used = 0;
        }
    }


    /// Ends the stream on a byte boundary and returns it.
    pub fn into_bytes(mut self) -> Vec<u8> {
        self.pad_to_byte();
        self.out
    }

    /// The four alternatives a `U32` field may take.
    fn write_u32(&mut self, value: u32, options: [(u32, u32); 4]) -> Result<(), String> {
        for (selector, (offset, bits)) in options.into_iter().enumerate() {
            let fits = if bits == 0 {
                value == offset
            } else {
                value >= offset && value - offset < (1u32 << bits)
            };
            if fits {
                self.write_bits(selector as u64, 2);
                if bits > 0 {
                    self.write_bits(u64::from(value - offset), bits);
                }
                return Ok(());
            }
        }
        Err(format!("the value {value} does not fit a U32 field"))
    }

    /// Writes a `U64` field.
    fn write_u64(&mut self, value: u64) {
        if value == 0 {
            self.write_bits(0, 2);
        } else if value <= 16 {
            self.write_bits(1, 2);
            self.write_bits(value - 1, 4);
        } else if value <= 272 {
            self.write_bits(2, 2);
            self.write_bits(value - 17, 8);
        } else {
            self.write_bits(3, 2);
            self.write_bits(value & 0xfff, 12);
            let mut rest = value >> 12;
            let mut shift = 12u32;
            loop {
                if shift >= 60 {
                    self.write_bits(1, 1);
                    self.write_bits(rest & 0xf, 4);
                    return;
                }
                let chunk = rest & 0xff;
                rest >>= 8;
                if rest == 0 {
                    self.write_bits(0, 1);
                    return;
                }
                self.write_bits(1, 1);
                self.write_bits(chunk, 8);
                shift += 8;
            }
        }
    }

    /// Writes a length prefixed name.
    fn write_name(&mut self, name: &str) -> Result<(), String> {
        let bytes = name.as_bytes();
        self.write_u32(
            bytes.len() as u32,
            [(0, 0), (0, 4), (16, 5), (48, 10)],
        )?;
        for &byte in bytes {
            self.write_bits(u64::from(byte), 8);
        }
        Ok(())
    }
}

/// Packs a signed value the way the format does: even for non negative, odd
/// negative.
fn pack_signed(value: i64) -> u32 {
    if value < 0 {
        ((-value) * 2 - 1) as u32
    } else {
        (value * 2) as u32
    }
}


// ---------------------------------------------------------------------------
// Colour encoding, tone mapping, and ICC profile coding (ISO/IEC 18181-1)
// ---------------------------------------------------------------------------

/// White point in ISO/IEC 18181-1 `ColourEncoding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum WhitePoint {
    /// CIE Standard Illuminant D65 (`x = 0.3127, y = 0.3290`).
    D65,
    /// Custom CIE xy chromaticity scaled by `1_000_000`.
    Custom { x: i32, y: i32 },
    /// CIE Standard Illuminant E (`x = 1/3, y = 1/3`).
    E,
    /// SMPTE ST 428-1 DCI white point (`x = 0.314, y = 0.351`).
    Dci,
}

/// RGB chromaticity primaries in ISO/IEC 18181-1 `ColourEncoding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Primaries {
    /// ITU-R BT.709 / sRGB primaries.
    Srgb,
    /// Custom CIE xy chromaticities scaled by `1_000_000`.
    Custom {
        red: (i32, i32),
        green: (i32, i32),
        blue: (i32, i32),
    },
    /// ITU-R BT.2020 / BT.2100 wide-gamut primaries.
    Bt2100,
    /// SMPTE RP 431-2 / EG 432-1 P3 primaries.
    P3,
}

/// Transfer function in ISO/IEC 18181-1 `ColourEncoding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferFunction {
    /// ITU-R BT.709 transfer characteristic.
    Bt709,
    /// Linear light transfer characteristic.
    Linear,
    /// IEC 61966-2-1 sRGB transfer characteristic.
    Srgb,
    /// SMPTE ST 2084 Perceptual Quantizer (HDR PQ).
    Pq,
    /// SMPTE ST 428-1 DCI gamma 2.6 transfer characteristic.
    Dci,
    /// ARIB STD-B67 Hybrid Log-Gamma (HDR HLG).
    Hlg,
    /// Explicit power-law encoding gamma scaled by `10_000_000` (valid in `1..=10_000_000`).
    Gamma(u32),
}

/// ICC colorimetric rendering intent in ISO/IEC 18181-1 `ColourEncoding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum RenderingIntent {
    Perceptual,
    Relative,
    Saturation,
    Absolute,
}

/// Colour interpretation written into `ImageMetadata.colour_encoding` (and
/// optional codestream `ICCProfile` when `ColourProfile::Icc` is used).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColourProfile {
    /// Parametric CICP/enumerated colour encoding (`want_icc = false`).
    Enumerated {
        white_point: WhitePoint,
        primaries: Primaries,
        transfer: TransferFunction,
        rendering_intent: RenderingIntent,
    },
    /// Embedded ICC profile (`want_icc = true`) carried verbatim in the codestream.
    Icc(Vec<u8>),
}

impl ColourProfile {
    /// Default sRGB profile (represented as `colour_encoding.all_default = true`).
    pub fn srgb() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Srgb,
            transfer: TransferFunction::Srgb,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn bt709() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Srgb,
            transfer: TransferFunction::Bt709,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn display_p3() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::P3,
            transfer: TransferFunction::Srgb,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn p3_pq() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::P3,
            transfer: TransferFunction::Pq,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn bt2020_sdr() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Bt2100,
            transfer: TransferFunction::Bt709,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn bt2020_pq() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Bt2100,
            transfer: TransferFunction::Pq,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn bt2020_hlg() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Bt2100,
            transfer: TransferFunction::Hlg,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn linear_srgb() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Srgb,
            transfer: TransferFunction::Linear,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    pub fn linear_bt2020() -> Self {
        Self::Enumerated {
            white_point: WhitePoint::D65,
            primaries: Primaries::Bt2100,
            transfer: TransferFunction::Linear,
            rendering_intent: RenderingIntent::Relative,
        }
    }

    /// True when this profile matches ISO/IEC 18181-1's `colour_encoding.all_default`.
    pub fn is_all_default(&self) -> bool {
        matches!(
            self,
            Self::Enumerated {
                white_point: WhitePoint::D65,
                primaries: Primaries::Srgb,
                transfer: TransferFunction::Srgb,
                rendering_intent: RenderingIntent::Relative,
            }
        )
    }

    /// Maps ISO/IEC 23091-2 (CICP / MP4 `nclx`) colourimetry into a JPEG XL
    /// `ColourProfile`, descriptive label, and default target luminance in nits.
    pub fn from_cicp(meta: disc_library::time_remap::ColorMetadata) -> (Self, &'static str, f32) {
        let (white_point, primaries) = match meta.primaries {
            9 => (WhitePoint::D65, Primaries::Bt2100),
            11 => (WhitePoint::Dci, Primaries::P3),
            12 => (WhitePoint::D65, Primaries::P3),
            6 | 7 => (
                WhitePoint::D65,
                Primaries::Custom {
                    red: (630_000, 340_000),
                    green: (310_000, 595_000),
                    blue: (155_000, 70_000),
                },
            ),
            5 => (
                WhitePoint::D65,
                Primaries::Custom {
                    red: (640_000, 330_000),
                    green: (290_000, 600_000),
                    blue: (150_000, 60_000),
                },
            ),
            _ => (WhitePoint::D65, Primaries::Srgb),
        };
        let (transfer, default_nits) = match meta.transfer_characteristics {
            1 | 6 | 14 | 15 => (TransferFunction::Bt709, DEFAULT_SDR_INTENSITY_TARGET),
            8 => (TransferFunction::Linear, DEFAULT_SDR_INTENSITY_TARGET),
            13 => (TransferFunction::Srgb, DEFAULT_SDR_INTENSITY_TARGET),
            16 => (TransferFunction::Pq, DEFAULT_PQ_INTENSITY_TARGET),
            17 => (TransferFunction::Dci, DEFAULT_SDR_INTENSITY_TARGET),
            18 => (TransferFunction::Hlg, DEFAULT_HLG_INTENSITY_TARGET),
            4 => (TransferFunction::Gamma(4_545_455), DEFAULT_SDR_INTENSITY_TARGET),
            5 => (TransferFunction::Gamma(3_571_429), DEFAULT_SDR_INTENSITY_TARGET),
            _ => (TransferFunction::Srgb, DEFAULT_SDR_INTENSITY_TARGET),
        };
        let label = match (primaries, transfer) {
            (Primaries::Bt2100, TransferFunction::Pq) => "bt2020_pq",
            (Primaries::Bt2100, TransferFunction::Hlg) => "bt2020_hlg",
            (Primaries::Bt2100, TransferFunction::Linear) => "linear_bt2020",
            (Primaries::Bt2100, _) => "bt2020_sdr",
            (Primaries::P3, TransferFunction::Pq) => "p3_pq",
            (Primaries::P3, TransferFunction::Hlg) => "p3_hlg",
            (Primaries::P3, _) => "display_p3",
            (Primaries::Srgb, TransferFunction::Srgb) => "srgb",
            (Primaries::Srgb, TransferFunction::Bt709) => "bt709",
            (Primaries::Srgb, TransferFunction::Linear) => "linear_srgb",
            (Primaries::Srgb, TransferFunction::Pq) => "bt709_pq",
            (Primaries::Srgb, TransferFunction::Hlg) => "bt709_hlg",
            (Primaries::Custom { .. }, _) => "bt601",
            _ => "custom",
        };
        (
            Self::Enumerated {
                white_point,
                primaries,
                transfer,
                rendering_intent: RenderingIntent::Relative,
            },
            label,
            default_nits,
        )
    }

    /// Maps a named runtime profile into `(ColourProfile, default_intensity_target)`.
    pub fn from_name(name: &str) -> Option<(Self, f32)> {
        match name {
            "srgb" => Some((Self::srgb(), DEFAULT_SDR_INTENSITY_TARGET)),
            "bt709" => Some((Self::bt709(), DEFAULT_SDR_INTENSITY_TARGET)),
            "display_p3" => Some((Self::display_p3(), DEFAULT_SDR_INTENSITY_TARGET)),
            "p3_pq" => Some((Self::p3_pq(), DEFAULT_PQ_INTENSITY_TARGET)),
            "bt2020_sdr" => Some((Self::bt2020_sdr(), DEFAULT_SDR_INTENSITY_TARGET)),
            "bt2020_pq" => Some((Self::bt2020_pq(), DEFAULT_PQ_INTENSITY_TARGET)),
            "bt2020_hlg" => Some((Self::bt2020_hlg(), DEFAULT_HLG_INTENSITY_TARGET)),
            "linear_srgb" => Some((Self::linear_srgb(), DEFAULT_SDR_INTENSITY_TARGET)),
            "linear_bt2020" => Some((Self::linear_bt2020(), DEFAULT_SDR_INTENSITY_TARGET)),
            _ => None,
        }
    }

    fn primaries_label(&self) -> Option<&'static str> {
        match self {
            Self::Enumerated { primaries, .. } => Some(match primaries {
                Primaries::Srgb => "srgb",
                Primaries::P3 => "p3",
                Primaries::Bt2100 => "bt2100",
                Primaries::Custom { .. } => "custom",
            }),
            Self::Icc(_) => None,
        }
    }

    fn transfer_label(&self) -> Option<&'static str> {
        match self {
            Self::Enumerated { transfer, .. } => Some(match transfer {
                TransferFunction::Bt709 => "bt709",
                TransferFunction::Linear => "linear",
                TransferFunction::Srgb => "srgb",
                TransferFunction::Pq => "pq",
                TransferFunction::Dci => "dci",
                TransferFunction::Hlg => "hlg",
                TransferFunction::Gamma(_) => "gamma",
            }),
            Self::Icc(_) => None,
        }
    }

    fn is_hdr_transfer(&self) -> bool {
        matches!(
            self,
            Self::Enumerated {
                transfer: TransferFunction::Pq | TransferFunction::Hlg,
                ..
            }
        )
    }
}

/// HDR/SDR tone mapping metadata carried in `ImageMetadata.tone_mapping`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneMapping {
    /// Upper bound on peak luminance in nits (`255.0` for SDR, `10000.0` for PQ, `1000.0` for HLG).
    pub intensity_target: f32,
    /// Lower bound on luminance in nits.
    pub min_nits: f32,
    /// Whether `linear_below` is relative to display maximum luminance.
    pub relative_to_max_display: bool,
    /// Threshold below which transfer stays linear.
    pub linear_below: f32,
}

impl ToneMapping {
    pub fn sdr_default() -> Self {
        Self {
            intensity_target: DEFAULT_SDR_INTENSITY_TARGET,
            min_nits: 0.0,
            relative_to_max_display: false,
            linear_below: 0.0,
        }
    }

    pub fn with_intensity_target(intensity_target: f32) -> Self {
        Self {
            intensity_target,
            ..Self::sdr_default()
        }
    }

    pub fn is_default(&self) -> bool {
        self.intensity_target == DEFAULT_SDR_INTENSITY_TARGET
            && self.min_nits == 0.0
            && !self.relative_to_max_display
            && self.linear_below == 0.0
    }
}

/// Validates an ICC.1 profile byte slice (header size, `'acsp'` magic, declared
/// profile length, and optional runtime-configurable size ceiling).
///
/// `max_bytes == None` or `Some(0)` lifts the software size cap (such as in
/// YOLO mode or when explicitly configured uncapped). The ICC.1 header's own
/// 32-bit length field remains enforced as a format-integrity check.
pub fn validate_icc_profile_with_limit(
    bytes: &[u8],
    max_bytes: Option<u64>,
) -> Result<(), String> {
    if bytes.len() < ICC_HEADER_SIZE {
        return Err(format!(
            "{OPERATION_NAME}: ICC profile is too short ({} bytes; minimum {ICC_HEADER_SIZE} bytes)",
            bytes.len()
        ));
    }
    if let Some(limit) = max_bytes.filter(|&limit| limit > 0) {
        if (bytes.len() as u64) > limit {
            return Err(format!(
                "{OPERATION_NAME}: ICC profile is too large ({} bytes; configured maximum {limit} bytes; raise max_icc_profile_bytes, set 0 for uncapped, or enable yolo)",
                bytes.len()
            ));
        }
    }
    if u32::try_from(bytes.len()).is_err() {
        return Err(format!(
            "{OPERATION_NAME}: ICC profile ({} bytes) exceeds ICC.1 32-bit header length field",
            bytes.len()
        ));
    }
    if &bytes[36..40] != b"acsp" {
        return Err(format!(
            "{OPERATION_NAME}: ICC profile is missing the required 'acsp' signature"
        ));
    }
    let declared_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if declared_size != bytes.len() {
        return Err(format!(
            "{OPERATION_NAME}: ICC profile header declares {declared_size} bytes but file holds {} bytes",
            bytes.len()
        ));
    }
    Ok(())
}


/// Encodes a finite `f32` into ISO/IEC 18181-1 `F16` (IEEE-754 binary16,
/// rejecting NaN, infinity, and overflow above 65504.0).
fn f32_to_f16(value: f32) -> Result<u16, String> {
    if !value.is_finite() || value.abs() > 65_504.0 {
        return Err(format!("F16 value {value} is out of finite binary16 range"));
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp < -24 {
        return Ok(sign);
    }
    if exp < -14 {
        let mantissa = 0x0080_0000 | frac;
        let shift = (-14 - exp) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let low_mask = (1u32 << shift) - 1;
        let mut rounded = mantissa >> shift;
        let rem = mantissa & low_mask;
        if rem > half || (rem == half && (rounded & 1) != 0) {
            rounded += 1;
        }
        return Ok(sign | (rounded as u16));
    }
    let mut h_exp = (exp + 15) as u32;
    let mut h_frac = frac >> 13;
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0) {
        h_frac += 1;
        if h_frac == 0x400 {
            h_frac = 0;
            h_exp += 1;
        }
    }
    if h_exp >= 31 {
        return Err(format!("F16 value {value} overflows finite binary16"));
    }
    Ok(sign | ((h_exp as u16) << 10) | (h_frac as u16))
}


fn write_enum(writer: &mut BitWriter, value: u32) -> Result<(), String> {
    writer.write_u32(value, [(0, 0), (1, 0), (2, 4), (18, 6)])
}

fn write_custom_xy(writer: &mut BitWriter, x: i32, y: i32) -> Result<(), String> {
    const XY_DIST: [(u32, u32); 4] = [
        (0, 19),
        (524_288, 19),
        (1_048_576, 20),
        (2_097_152, 21),
    ];
    writer.write_u32(pack_signed(i64::from(x)), XY_DIST)?;
    writer.write_u32(pack_signed(i64::from(y)), XY_DIST)
}

fn write_colour_encoding(writer: &mut BitWriter, profile: &ColourProfile) -> Result<(), String> {
    if profile.is_all_default() {
        writer.write_bool(true); // all_default = true (sRGB, D65, Relative, no ICC)
        return Ok(());
    }
    writer.write_bool(false); // all_default = false
    match profile {
        ColourProfile::Icc(_) => {
            writer.write_bool(true); // want_icc = true
            write_enum(writer, 0)?; // colour_space = RGB (0)
            Ok(())
        }
        ColourProfile::Enumerated {
            white_point,
            primaries,
            transfer,
            rendering_intent,
        } => {
            writer.write_bool(false); // want_icc = false
            write_enum(writer, 0)?; // colour_space = RGB (0)
            match *white_point {
                WhitePoint::D65 => write_enum(writer, 1)?,
                WhitePoint::Custom { x, y } => {
                    write_enum(writer, 2)?;
                    write_custom_xy(writer, x, y)?;
                }
                WhitePoint::E => write_enum(writer, 10)?,
                WhitePoint::Dci => write_enum(writer, 11)?,
            }
            match *primaries {
                Primaries::Srgb => write_enum(writer, 1)?,
                Primaries::Custom { red, green, blue } => {
                    write_enum(writer, 2)?;
                    write_custom_xy(writer, red.0, red.1)?;
                    write_custom_xy(writer, green.0, green.1)?;
                    write_custom_xy(writer, blue.0, blue.1)?;
                }
                Primaries::Bt2100 => write_enum(writer, 9)?,
                Primaries::P3 => write_enum(writer, 11)?,
            }
            match *transfer {
                TransferFunction::Gamma(gamma) => {
                    if gamma == 0 || gamma > 10_000_000 {
                        return Err(format!("invalid JPEG XL gamma {gamma}"));
                    }
                    writer.write_bool(true); // have_gamma = true
                    writer.write_bits(u64::from(gamma), 24);
                }
                other => {
                    writer.write_bool(false); // have_gamma = false
                    let code = match other {
                        TransferFunction::Bt709 => 1,
                        TransferFunction::Linear => 8,
                        TransferFunction::Srgb => 13,
                        TransferFunction::Pq => 16,
                        TransferFunction::Dci => 17,
                        TransferFunction::Hlg => 18,
                        TransferFunction::Gamma(_) => unreachable!(),
                    };
                    write_enum(writer, code)?;
                }
            }
            let intent_code = match *rendering_intent {
                RenderingIntent::Perceptual => 0,
                RenderingIntent::Relative => 1,
                RenderingIntent::Saturation => 2,
                RenderingIntent::Absolute => 3,
            };
            write_enum(writer, intent_code)
        }
    }
}

fn write_tone_mapping(writer: &mut BitWriter, tm: &ToneMapping) -> Result<(), String> {
    if tm.is_default() {
        writer.write_bool(true); // all_default = true
        return Ok(());
    }
    if !tm.intensity_target.is_finite() || tm.intensity_target <= 0.0 {
        return Err(format!("invalid intensity_target {}", tm.intensity_target));
    }
    if !tm.min_nits.is_finite() || tm.min_nits < 0.0 || tm.min_nits > tm.intensity_target {
        return Err(format!("invalid min_nits {}", tm.min_nits));
    }
    if !tm.linear_below.is_finite()
        || tm.linear_below < 0.0
        || (tm.relative_to_max_display && tm.linear_below > 1.0)
    {
        return Err(format!("invalid linear_below {}", tm.linear_below));
    }
    writer.write_bool(false); // all_default = false
    writer.write_bits(u64::from(f32_to_f16(tm.intensity_target)?), 16);
    writer.write_bits(u64::from(f32_to_f16(tm.min_nits)?), 16);
    writer.write_bool(tm.relative_to_max_display);
    writer.write_bits(u64::from(f32_to_f16(tm.linear_below)?), 16);
    Ok(())
}

/// Base-128 unsigned varint used by ISO/IEC 18181-1 Annex B ICC streams.
fn encode_icc_varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

/// Initial 128-byte ICC header prediction template per ISO/IEC 18181-1 Annex B.
fn icc_initial_header_prediction(size: u32) -> [u8; ICC_HEADER_SIZE] {
    let mut header = [0u8; ICC_HEADER_SIZE];
    header[0..4].copy_from_slice(&size.to_be_bytes());
    header[8] = 4;
    header[12..16].copy_from_slice(b"mntr");
    header[16..20].copy_from_slice(b"RGB ");
    header[20..24].copy_from_slice(b"XYZ ");
    header[36..40].copy_from_slice(b"acsp");
    header[70] = 246;
    header[71] = 214;
    header[73] = 1;
    header[78] = 211;
    header[79] = 45;
    header
}

/// Updates the adaptive ICC header prediction table at byte offset `pos`.
fn icc_predict_header(icc_prefix: &[u8], header: &mut [u8; ICC_HEADER_SIZE], pos: usize) {
    if pos == 8 && icc_prefix.len() >= 8 {
        header[80..84].copy_from_slice(&icc_prefix[4..8]);
    }
    if pos == 41 && icc_prefix.len() >= 41 {
        if icc_prefix[40] == b'A' {
            header[41..44].copy_from_slice(b"PPL");
        }
        if icc_prefix[40] == b'M' {
            header[41..44].copy_from_slice(b"SFT");
        }
    }
    if pos == 42 && icc_prefix.len() >= 42 {
        if icc_prefix[40] == b'S' && icc_prefix[41] == b'G' {
            header[42..44].copy_from_slice(b"I ");
        }
        if icc_prefix[40] == b'S' && icc_prefix[41] == b'U' {
            header[42..44].copy_from_slice(b"NW");
        }
    }
}

/// Encodes raw ICC profile bytes into the ISO/IEC 18181-1 Annex B predicted
/// byte stream (`output_size`, `commands_size`, `commands`, `data`).
fn predict_icc(icc: &[u8]) -> Result<Vec<u8>, String> {
    if icc.is_empty() {
        return Err("an embedded ICC profile must not be empty".to_owned());
    }
    let size_u32 = u32::try_from(icc.len())
        .map_err(|_| "ICC profile length exceeds 32-bit limit".to_owned())?;
    let mut header = icc_initial_header_prediction(size_u32);
    let header_len = icc.len().min(ICC_HEADER_SIZE);
    let mut data = Vec::with_capacity(icc.len());
    for i in 0..header_len {
        icc_predict_header(&icc[..i], &mut header, i);
        data.push(icc[i].wrapping_sub(header[i]));
    }
    let mut commands = Vec::new();
    if icc.len() > ICC_HEADER_SIZE {
        // `numtags = 0` bypasses tag-table compression and proceeds straight to
        // main content where `kCommandInsert` inserts all remaining bytes verbatim.
        encode_icc_varint(0, &mut commands);
        commands.push(ICC_CMD_INSERT);
        encode_icc_varint((icc.len() - ICC_HEADER_SIZE) as u64, &mut commands);
        data.extend_from_slice(&icc[ICC_HEADER_SIZE..]);
    }
    let mut enc = Vec::with_capacity(20 + commands.len() + data.len());
    encode_icc_varint(icc.len() as u64, &mut enc);
    encode_icc_varint(commands.len() as u64, &mut enc);
    enc.extend_from_slice(&commands);
    enc.extend_from_slice(&data);
    Ok(enc)
}

/// Writes an ISO/IEC 18181-1 Annex B `ICCProfile` stream directly into the
/// codestream bitstream right after `CustomTransformData`.
fn write_icc_profile(writer: &mut BitWriter, icc: &[u8]) -> Result<(), String> {
    let enc = predict_icc(icc)?;
    writer.write_u64(enc.len() as u64);
    let tokens: Vec<u32> = enc.iter().map(|&b| u32::from(b)).collect();
    let config = IntegerConfig::standard();
    let mut coder = EntropyWriter::new(writer, NUM_ICC_CONTEXTS, &tokens, config)?;
    for &token in &tokens {
        coder.write_token(token);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Prefix code
// ---------------------------------------------------------------------------

/// A complete canonical prefix code over a fixed alphabet.
///
/// Precomputes canonical bit patterns for fast encoding and, in test builds,
/// holds the decode table. A single-symbol alphabet (`lengths == [0]`) is
/// represented as a zero-bit degenerate code for symbol zero.
struct PrefixCode {
    codes: Vec<u32>,
    degenerate: bool,
}

impl PrefixCode {
    /// Builds the code from one code length per symbol. A zero length leaves a
    /// symbol out of the code, except when `lengths.len() == 1`, which
    /// represents the JPEG XL single-symbol zero-bit code for symbol zero.
    fn new(lengths: &[u8]) -> Result<PrefixCode, String> {
        if lengths.len() == 1 && lengths[0] == 0 {
            return Ok(PrefixCode {
                codes: vec![0],
                degenerate: true,
            });
        }
        let symbols: Vec<usize> = (0..lengths.len()).filter(|&s| lengths[s] > 0).collect();
        if symbols.is_empty() {
            return Err("a prefix code needs at least one symbol".to_owned());
        }
        let table_bits = lengths
            .iter()
            .map(|&l| l as usize)
            .max()
            .unwrap_or(1)
            .max(1)
            .min(MAX_CODE_BITS);
        if lengths.iter().any(|&l| l as usize > table_bits) {
            return Err("a prefix code is longer than the format allows".to_owned());
        }
        let size = 1usize << table_bits;
        let mut table = vec![(u32::MAX, 0u8); size];
        let mut codes = vec![0u32; lengths.len()];
        let mut code = 0u32;
        let mut previous = 0u8;
        let mut ordered: Vec<(u8, usize)> = symbols.iter().map(|&s| (lengths[s], s)).collect();
        ordered.sort_unstable();
        for &(length, symbol) in &ordered {
            if length > previous {
                code <<= length - previous;
                previous = length;
            }
            codes[symbol] = code;
            let start = (code << (table_bits - length as usize)) as usize;
            let span = 1usize << (table_bits - length as usize);
            if start + span > size {
                return Err("the prefix code does not fit the decode table".to_owned());
            }
            for slot in &mut table[start..start + span] {
                *slot = (symbol as u32, length);
            }
            code += 1;
        }
        // A complete code fills the whole table.
        if table.iter().any(|&(slot, _)| slot == u32::MAX) {
            return Err("the prefix code is not complete".to_owned());
        }
        Ok(PrefixCode {
            codes,
            degenerate: false,
        })
    }

    /// The canonical code of `symbol`, most significant bit first.
    #[inline]
    fn code_of(&self, symbol: usize) -> u32 {
        self.codes[symbol]
    }

}

/// Counts symbol occurrences.
fn count_symbols(values: &[u32], alphabet: usize) -> Vec<u64> {
    let mut counts = vec![0u64; alphabet];
    for &value in values {
        if (value as usize) < alphabet {
            counts[value as usize] += 1;
        }
    }
    counts
}

/// Builds the code lengths of one histogram without activating symbols above
/// the largest symbol present.
///
/// When only symbol zero is present, returns `[0]` so JPEG XL's zero-bit
/// single-symbol alphabet is emitted. When one nonzero symbol is present, pairs
/// it with symbol zero at length 1. When two or more symbols are present,
/// constructs a Huffman code and falls back to a complete length-limited code
/// strictly over the present symbols if Huffman exceeds `MAX_CODE_BITS`.
fn code_lengths_from_counts(counts: &[u64]) -> Vec<u8> {
    let used: Vec<usize> = (0..counts.len()).filter(|&s| counts[s] > 0).collect();
    match used.len() {
        0 => vec![0],
        1 => {
            let sym = used[0];
            if sym == 0 {
                vec![0]
            } else {
                let mut lengths = vec![0u8; sym + 1];
                lengths[0] = 1;
                lengths[sym] = 1;
                lengths
            }
        }
        _ => {
            let lengths = huffman_lengths(counts, &used);
            if lengths.iter().copied().max().unwrap_or(0) as usize <= MAX_CODE_BITS {
                return lengths;
            }
            // Complete length-limited code strictly over `used` symbols:
            // let k = ceil(log2(m)); give the first (2^k - m) symbols length
            // k - 1 and the remaining symbols length k. Kraft sum is exact 1.
            let m = used.len();
            let k = m.next_power_of_two().trailing_zeros() as u8;
            let short_count = (1usize << k) - m;
            let max_sym = *used.last().unwrap_or(&0);
            let mut bounded = vec![0u8; max_sym + 1];
            for (idx, &sym) in used.iter().enumerate() {
                bounded[sym] = if idx < short_count { k - 1 } else { k };
            }
            bounded
        }
    }
}

/// An unconstrained Huffman code over the symbols with positive counts. Every
/// merge raises the depth of its members by one, so replaying the merges gives
/// the final depth of each symbol. The result is a complete code.
fn huffman_lengths(counts: &[u64], used: &[usize]) -> Vec<u8> {
    let mut increments = vec![0u16; counts.len()];
    let mut heap: Vec<(u64, Vec<u32>)> =
        used.iter().map(|&s| (counts[s], vec![s as u32])).collect();
    heap.sort_unstable_by_key(|entry| entry.0);
    while heap.len() > 1 {
        let first = heap.remove(0);
        let second = heap.remove(0);
        for &symbol in &first.1 {
            increments[symbol as usize] += 1;
        }
        for &symbol in &second.1 {
            increments[symbol as usize] += 1;
        }
        let mut members = first.1;
        members.extend_from_slice(&second.1);
        let weight = first.0 + second.0;
        let mut position = 0;
        while position < heap.len() && heap[position].0 <= weight {
            position += 1;
        }
        heap.insert(position, (weight, members));
    }
    increments.iter().map(|&depth| depth as u8).collect()
}

/// Writes a prefix histogram: the code length code lengths, then the code
/// lengths themselves.
fn write_histogram(writer: &mut BitWriter, lengths: &[u8]) -> Result<(), String> {
    // The code length code lengths are fixed and always complete. They must
    // cover every code length the histogram can carry (0 through 15), so the
    // code spans sixteen symbols: unused entries stay one bit wide, the
    // shortest present code length stays four bits, and the rest five.
    const CLCL: [u8; 18] = [1, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 0, 0];
    // The format reads the code length codes in this order.
    const CODE_LENGTH_ORDER: [usize; 18] =
        [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    writer.write_bits(0, 2);
    // Write code length codes in the format order, stopping once their Kraft
    // sum is complete.
    let mut accumulated = 0u32;
    for &index in CODE_LENGTH_ORDER.iter() {
        let length = CLCL[index];
        write_code_length_code(writer, length)?;
        if length != 0 {
            accumulated += 32 >> length;
            if accumulated >= 32 {
                break;
            }
        }
    }
    let code = PrefixCode::new(&CLCL)?;
    let last = lengths
        .iter()
        .rposition(|&length| length > 0)
        .unwrap_or(0);
    for index in 0..=last {
        let symbol = lengths[index] as usize;
        write_prefix_symbol(writer, &code, &CLCL, symbol);
    }
    Ok(())
}

/// Writes one code length code with the fixed code length code lengths.
fn write_code_length_code(writer: &mut BitWriter, length: u8) -> Result<(), String> {
    match length {
        0 => writer.write_bits(0, 2),
        4 => writer.write_bits(1, 2),
        3 => writer.write_bits(2, 2),
        2 => {
            writer.write_bits(3, 2);
            writer.write_bits(0, 1);
        }
        1 => {
            writer.write_bits(3, 2);
            writer.write_bits(1, 1);
            writer.write_bits(0, 1);
        }
        5 => {
            writer.write_bits(3, 2);
            writer.write_bits(1, 1);
            writer.write_bits(1, 1);
        }
        other => return Err(format!("the code length code {other} does not fit the header")),
    }
    Ok(())
}

/// Writes one symbol of a prefix code.
#[inline]
fn write_prefix_symbol(writer: &mut BitWriter, code: &PrefixCode, lengths: &[u8], symbol: usize) {
    if code.degenerate {
        return;
    }
    let length = lengths[symbol];
    let value = code.code_of(symbol);
    for bit in (0..length).rev() {
        writer.write_bits(u64::from((value >> bit) & 1), 1);
    }
}

// ---------------------------------------------------------------------------
// Entropy coded integers
// ---------------------------------------------------------------------------

/// The integer configuration of one entropy coded stream.
///
/// A token below `split` is the value itself and needs no extra bits. A token
/// at or above `split` carries, in its prefix symbol, the number of extra bits
/// that follow; those extra bits together with the token rebuild the value.
/// This coder packs no extra bits into the token itself, so the split exponent
/// is four and the token low and high masks are zero.
struct IntegerConfig {
    split_exponent: u32,
    split: u32,
}

impl IntegerConfig {
    /// The configuration every stream in this coder uses.
    fn standard() -> IntegerConfig {
        IntegerConfig {
            split_exponent: 4,
            split: 1 << 4,
        }
    }

    /// The number of extra bits that follow the prefix symbol for `token`.
    fn extra_bits(&self, token: u32) -> u32 {
        if token < self.split {
            0
        } else {
            32 - token.leading_zeros() - 1
        }
    }

    /// The prefix symbol that carries `token`.
    fn symbol_of(&self, token: u32) -> u32 {
        if token < self.split {
            token
        } else {
            self.split + self.extra_bits(token) - self.split_exponent
        }
    }

    /// Writes the extra bits that follow the symbol for `token`.
    fn write_extra(&self, writer: &mut BitWriter, token: u32) {
        let extra = self.extra_bits(token);
        if extra == 0 {
            return;
        }
        writer.write_bits(u64::from(token & ((1u32 << extra) - 1)), extra);
    }

}

/// Prebuilt entropy coding table that can emit its histogram header in one
/// bitstream section (e.g. `HfGlobal`) and its tokens in one or more separate
/// sections (e.g. `PassGroup`s).
struct EntropyTable {
    code: PrefixCode,
    lengths: Vec<u8>,
    config: IntegerConfig,
}

impl EntropyTable {
    fn build(values: &[u32], config: IntegerConfig) -> Result<Self, String> {
        let symbols: Vec<u32> = values.iter().map(|&token| config.symbol_of(token)).collect();
        let alphabet = symbols
            .iter()
            .copied()
            .max()
            .map_or(1, |symbol| symbol as usize + 1)
            .max(1);
        let counts = count_symbols(&symbols, alphabet);
        let lengths = code_lengths_from_counts(&counts);
        let code = PrefixCode::new(&lengths)?;
        Ok(Self {
            code,
            lengths,
            config,
        })
    }

    fn write_header(&self, writer: &mut BitWriter, num_dist: u32) -> Result<(), String> {
        // LZ77 is disabled.
        writer.write_bool(false);
        // Simple single-cluster map (0 bits per distribution).
        if num_dist > 1 {
            writer.write_bool(true);
            writer.write_bits(0, 2);
        }
        // Prefix coding.
        writer.write_bool(true);
        // Integer configuration.
        writer.write_bits(u64::from(self.config.split_exponent), 4);
        writer.write_bits(0, add_log2_ceil(self.config.split_exponent));
        writer.write_bits(0, add_log2_ceil(self.config.split_exponent));
        write_alphabet_size(writer, self.lengths.len())?;
        if self.lengths.len() > 1 {
            write_histogram(writer, &self.lengths)?;
        }
        Ok(())
    }

    #[inline]
    fn write_token(&self, writer: &mut BitWriter, token: u32) {
        let symbol = self.config.symbol_of(token);
        write_prefix_symbol(writer, &self.code, &self.lengths, symbol as usize);
        self.config.write_extra(writer, token);
    }
}

/// The entropy coder that carries the tokens of one stream.
///
/// The coder writes its header and then its tokens into a shared bit stream, so
/// the tree coder and the sample coder stay bit contiguous. `num_dist` is the
/// number of context distributions the format expects for this stream: six for
/// the meta adaptive tree, one for the sample stream of a single leaf tree.
struct EntropyWriter<'a> {
    writer: &'a mut BitWriter,
    table: EntropyTable,
}

impl<'a> EntropyWriter<'a> {
    /// Creates a coder writing into `writer` for the packed tokens `values`.
    fn new(
        writer: &'a mut BitWriter,
        num_dist: u32,
        values: &[u32],
        config: IntegerConfig,
    ) -> Result<EntropyWriter<'a>, String> {
        let table = EntropyTable::build(values, config)?;
        table.write_header(writer, num_dist)?;
        Ok(EntropyWriter { writer, table })
    }

    /// Writes one already packed token.
    fn write_token(&mut self, token: u32) {
        self.table.write_token(self.writer, token);
    }
}

/// Writes the number of symbols a histogram carries.
fn write_alphabet_size(writer: &mut BitWriter, size: usize) -> Result<(), String> {
    if size <= 1 {
        writer.write_bool(false);
        return Ok(());
    }
    let base = size - 1;
    // floor(log2(base)): the extra bits fill the gap below the next power of two.
    let exponent = (usize::BITS - base.leading_zeros() - 1) as u32;
    let extra = base - (1usize << exponent);
    writer.write_bool(true);
    writer.write_bits(u64::from(exponent), 4);
    writer.write_bits(extra as u64, exponent);
    Ok(())
}

/// The number of bits needed to hold values up to `value`.
fn add_log2_ceil(value: u32) -> u32 {
    (value + 1).next_power_of_two().trailing_zeros()
}

// ---------------------------------------------------------------------------
// Predictors
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Picture coding
// ---------------------------------------------------------------------------

/// A picture held as planar samples at a fixed bit depth.
pub struct Picture {
    /// The image width in samples.
    pub width: usize,
    /// The image height in samples.
    pub height: usize,
    /// The number of channels: three colour channels plus any auxiliary one.
    pub channels: usize,
    /// The bit depth of every sample.
    pub bit_depth: u32,
    /// Planar samples in channel, then row, then column order.
    pub planes: Vec<Vec<u32>>,
    /// Colour encoding / embedded ICC profile carried in the codestream.
    #[allow(dead_code)]
    pub colour_profile: ColourProfile,
    /// HDR/SDR tone-mapping metadata carried in `ImageMetadata.tone_mapping`.
    #[allow(dead_code)]
    pub tone_mapping: ToneMapping,
}


/// How a picture is coded.
#[derive(Debug, Clone, PartialEq)]
pub struct CodingOptions {
    /// The bit depth written into the codestream.
    pub bit_depth: u32,
    /// When set, the samples are quantised to this step before coding (Modular lossy).
    pub quantisation_step: u32,
    /// Concrete coding mode (`Modular` or `VarDct`).
    pub mode: ResolvedEncodingMode,
    /// Quality target in `1..=100` for VarDCT (`None` = lossless Modular / default VarDCT quality).
    pub quality: Option<u32>,
    /// Enable progressive coding (Haar Squeeze pyramid in Modular; multi-pass spectral in VarDCT).
    pub progressive: bool,
    /// Requested pass count (`0` or `1` for single-pass; `>= 2` for multi-pass progressive).
    pub passes: u32,
    /// Colour profile / ICC profile written into `ImageMetadata.colour_encoding`.
    pub colour_profile: ColourProfile,
    /// Tone mapping metadata written into `ImageMetadata.tone_mapping`.
    pub tone_mapping: ToneMapping,
}

impl CodingOptions {

}

/// Bit count `ceil(log2(n))` for `n >= 1` (`0` for `n <= 1`).
fn ceil_log2(n: usize) -> u32 {
    if n <= 1 {
        0
    } else {
        usize::BITS - (n - 1).leading_zeros()
    }
}

/// Writes a picture as a JPEG XL codestream (ISO/IEC 18181-1 Modular,
/// Progressive Modular Squeeze, VarDCT, or Progressive VarDCT).
fn encode_with_accel(
    picture: &Picture,
    options: &CodingOptions,
    accel: &AcceleratorPlan,
    counters: &AccelCounters,
) -> Result<Vec<u8>, String> {
    let width = picture.width as u32;
    let height = picture.height as u32;
    if width == 0 || height == 0 {
        return Err("a JPEG XL picture needs a size".to_owned());
    }
    if picture.channels < 3 {
        return Err("a JPEG XL picture needs three colour channels".to_owned());
    }
    if picture.planes.len() != picture.channels {
        return Err(format!(
            "the picture declares {} channels but carries {} planes",
            picture.channels,
            picture.planes.len()
        ));
    }
    let expected_samples = picture
        .width
        .checked_mul(picture.height)
        .ok_or_else(|| "the picture dimensions overflow".to_owned())?;
    for (idx, plane) in picture.planes.iter().enumerate() {
        if plane.len() != expected_samples {
            return Err(format!(
                "plane {idx} carries {} samples, expected {expected_samples}",
                plane.len()
            ));
        }
    }
    if picture.bit_depth != options.bit_depth {
        return Err(format!(
            "the picture carries {}-bit samples but {} bits were requested for coding",
            picture.bit_depth, options.bit_depth
        ));
    }
    if options.bit_depth == 0 || options.bit_depth > 24 {
        return Err(format!(
            "unsupported JPEG XL integer bit depth {}",
            options.bit_depth
        ));
    }

    match options.mode {
        ResolvedEncodingMode::Modular => {
            encode_modular_codestream(picture, options, accel, counters)
        }
        ResolvedEncodingMode::VarDct => {
            encode_vardct_codestream(picture, options, accel, counters)
        }
    }
}

/// Writes the shared JPEG XL codestream header (`FF 0A`, `SizeHeader`,
/// `ImageMetadata`, `CustomTransformData`, optional `ICCProfile`, and
/// `ZeroPadToByte`).
fn write_codestream_header(
    writer: &mut BitWriter,
    picture: &Picture,
    options: &CodingOptions,
    xyb_encoded: bool,
) -> Result<(), String> {
    let width = picture.width as u32;
    let height = picture.height as u32;
    let extra_channels = picture.channels - 3;

    writer.write_bits(u64::from(CODESTREAM_SIGNATURE), 16);

    // SizeHeader (ISO/IEC 18181-1): small=false, explicit height, ratio=0, explicit width.
    writer.write_bool(false);
    writer.write_u32(height, [(1, 9), (1, 13), (1, 18), (1, 30)])?;
    writer.write_bits(0, 3);
    writer.write_u32(width, [(1, 9), (1, 13), (1, 18), (1, 30)])?;

    let need_extra_fields = !options.tone_mapping.is_default();
    writer.write_bool(false); // all_default = false
    writer.write_bool(need_extra_fields); // extra_fields
    if need_extra_fields {
        writer.write_bits(0, 3); // orientation_minus_1 = 0 (identity)
        writer.write_bool(false); // have_intrinsic_size = false
        writer.write_bool(false); // have_preview = false
        writer.write_bool(false); // have_animation = false
    }
    write_bit_depth(writer, options.bit_depth)?;
    writer.write_bool(false); // modular_16bit_sufficient = false (safe for 8/10/12/16-bit)
    writer.write_u32(extra_channels as u32, [(0, 0), (1, 0), (2, 4), (1, 12)])?;
    for _ in 0..extra_channels {
        write_extra_channel_alpha(writer, options.bit_depth)?;
    }
    writer.write_bool(xyb_encoded); // xyb_encoded
    write_colour_encoding(writer, &options.colour_profile)?;
    if need_extra_fields {
        write_tone_mapping(writer, &options.tone_mapping)?;
    }
    writer.write_u64(0); // ImageMetadata.extensions = 0

    // CustomTransformData (OpsinInverseMatrix + upsampling weights): all_default = true.
    writer.write_bool(true);

    // Embedded ICC profile stream (ISO/IEC 18181-1 Annex B).
    if let ColourProfile::Icc(ref icc) = options.colour_profile {
        write_icc_profile(writer, icc)?;
    }

    // ISO/IEC 18181-1 Clause 11.1: ZeroPadToByte() before FrameHeader.
    writer.pad_to_byte();
    Ok(())
}

/// Writes the non-permuted TOC and section payload bytes.
fn write_toc_and_sections(writer: &mut BitWriter, sections: &[Vec<u8>]) -> Result<(), String> {
    writer.write_bool(false); // permutated_toc = false
    writer.pad_to_byte();
    for section in sections {
        writer.write_u32(
            section.len() as u32,
            [(0, 10), (1024, 14), (17408, 22), (4211712, 30)],
        )?;
    }
    writer.pad_to_byte();
    for section in sections {
        writer.out_extend(section);
    }
    Ok(())
}

/// Encodes a picture in ISO/IEC 18181-1 Modular mode (standard or progressive
/// multi-resolution Haar Squeeze pyramid).
fn encode_modular_codestream(
    picture: &Picture,
    options: &CodingOptions,
    accel: &AcceleratorPlan,
    counters: &AccelCounters,
) -> Result<Vec<u8>, String> {
    let extra_channels = picture.channels - 3;
    let mut writer = BitWriter::new();
    write_codestream_header(&mut writer, picture, options, false)?;

    let use_squeeze = options.progressive && (picture.width > 1 || picture.height > 1);
    let xsize_groups = picture.width.div_ceil(GROUP_DIM);
    let ysize_groups = picture.height.div_ceil(GROUP_DIM);
    let num_groups = xsize_groups * ysize_groups;

    // FrameHeader: RegularFrame, Modular encoding, flags=0, no YCbCr,
    // upsampling=1, group_size_shift=3 (1024x1024), 1 pass, full frame,
    // replace blending, is_last=true, empty name, restoration filter disabled
    // (gab=false, epf_iters=0) for exact lossless sample reconstruction.
    writer.write_bool(false); // all_default = false
    writer.write_bits(0, 2); // frame_type = kRegularFrame (0)
    writer.write_bits(1, 1); // encoding = kModular (1)
    writer.write_u64(0); // flags = 0
    writer.write_bool(false); // do_YCbCr = false
    writer.write_u32(1, [(1, 0), (2, 0), (4, 0), (8, 0)])?; // upsampling = 1
    for _ in 0..extra_channels {
        writer.write_u32(1, [(1, 0), (2, 0), (4, 0), (8, 0)])?; // ec_upsampling = 1
    }
    writer.write_bits(u64::from(GROUP_SIZE_SHIFT), 2); // group_size_shift = 3 (1024)
    writer.write_u32(1, [(1, 0), (2, 0), (3, 0), (4, 3)])?; // passes.num_passes = 1
    writer.write_bool(false); // custom_size_or_origin = false
    writer.write_bits(0, 2); // blending_info.mode = kReplace (0)
    for _ in 0..extra_channels {
        writer.write_bits(0, 2); // ec_blending_info[i].mode = kReplace (0)
    }
    writer.write_bool(true); // is_last = true
    writer.write_name("")?; // name = ""
    writer.write_bool(false); // loop_filter.all_default = false
    writer.write_bool(false); // gab = false
    writer.write_bits(0, 2); // epf_iters = 0
    writer.write_u64(0); // loop_filter.extensions = 0
    writer.write_u64(0); // frame_header.extensions = 0

    let mut sections: Vec<Vec<u8>> = Vec::new();
    if num_groups == 1 {
        let mut body = BitWriter::new();
        body.write_bool(true); // DequantMatrices::DecodeDC all_default = true
        body.write_bool(false); // GlobalModular has_tree = false
        if use_squeeze {
            encode_modular_squeeze_tile(&mut body, picture, 0, 0, picture.width, picture.height)?;
        } else {
            encode_modular_tile(
                &mut body,
                picture,
                0,
                0,
                picture.width,
                picture.height,
                accel,
                counters,
            )?;
        }
        sections.push(body.into_bytes());
    } else {
        let xsize_blocks = picture.width.div_ceil(8);
        let ysize_blocks = picture.height.div_ceil(8);
        let num_dc_groups = xsize_blocks.div_ceil(GROUP_DIM) * ysize_blocks.div_ceil(GROUP_DIM);

        let mut lf_global = BitWriter::new();
        lf_global.write_bool(true); // DequantMatrices::DecodeDC all_default = true
        lf_global.write_bool(false); // GlobalModular has_tree = false
        lf_global.write_bool(false); // GroupHeader.use_global_tree = false
        lf_global.write_bool(true); // GroupHeader.wp_header.all_default = true
        lf_global.write_u32(0, [(0, 0), (1, 0), (2, 4), (18, 8)])?; // nb_transforms = 0
        sections.push(lf_global.into_bytes());

        for _ in 0..num_dc_groups {
            sections.push(Vec::new());
        }
        sections.push(Vec::new());

        for gy in 0..ysize_groups {
            let y0 = gy * GROUP_DIM;
            let th = GROUP_DIM.min(picture.height - y0);
            for gx in 0..xsize_groups {
                let x0 = gx * GROUP_DIM;
                let tw = GROUP_DIM.min(picture.width - x0);
                let mut group = BitWriter::new();
                if use_squeeze {
                    encode_modular_squeeze_tile(&mut group, picture, x0, y0, tw, th)?;
                } else {
                    encode_modular_tile(&mut group, picture, x0, y0, tw, th, accel, counters)?;
                }
                sections.push(group.into_bytes());
            }
        }
    }

    write_toc_and_sections(&mut writer, &sections)?;
    Ok(writer.into_bytes())
}

/// Encodes one modular group (GroupHeader + local single-leaf Gradient MA tree
/// + entropy-coded channel planes for the rectangle `[x0..x0+tw, y0..y0+th)`).
#[allow(clippy::too_many_arguments)]
fn encode_modular_tile(
    writer: &mut BitWriter,
    picture: &Picture,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    accel: &AcceleratorPlan,
    counters: &AccelCounters,
) -> Result<(), String> {
    let (tokens, backend) = disc_os_ffi::simd_kernels::jxl_modular_gradient_residuals_tile(
        &picture.planes,
        picture.width,
        x0,
        y0,
        tw,
        th,
        picture.bit_depth,
        accel.allow_simd,
    );
    counters.record_simd(backend, (picture.channels * tw * th * 4) as u64);
    // GroupHeader: local tree, default WP header, zero transforms.
    writer.write_bool(false); // use_global_tree = false
    writer.write_bool(true); // wp_header.all_default = true
    writer.write_u32(0, [(0, 0), (1, 0), (2, 4), (18, 8)])?; // nb_transforms = 0
    write_tree(writer)?;
    let config = IntegerConfig::standard();
    let mut coder = EntropyWriter::new(writer, 1, &tokens, config)?;
    for &token in &tokens {
        coder.write_token(token);
    }
    Ok(())
}

/// ISO/IEC 18181-1 Annex H.6.2 smooth tendency predictor for reversible Haar Squeeze.
fn squeeze_smooth_tendency(b: i64, a: i64, n: i64) -> i64 {
    if b >= a && a >= n {
        let mut diff = (4 * b - 3 * n - a + 6) / 12;
        if diff - (diff & 1) > 2 * (b - a) {
            diff = 2 * (b - a) + 1;
        }
        if diff + (diff & 1) > 2 * (a - n) {
            diff = 2 * (a - n);
        }
        diff
    } else if b <= a && a <= n {
        let mut diff = (4 * b - 3 * n - a - 6) / 12;
        if diff + (diff & 1) < 2 * (b - a) {
            diff = 2 * (b - a) - 1;
        }
        if diff - (diff & 1) < 2 * (a - n) {
            diff = 2 * (a - n);
        }
        diff
    } else {
        0
    }
}

/// Forward horizontal reversible Haar Squeeze step (ISO/IEC 18181-1 Annex H.6.2).
fn forward_hsqueeze(plane: &[i64], w: usize, h: usize) -> (Vec<i64>, usize, Vec<i64>, usize) {
    let w_avg = w.div_ceil(2);
    let w_res = w / 2;
    let mut avg = vec![0i64; w_avg * h];
    let mut res = vec![0i64; w_res * h];
    for y in 0..h {
        let row = &plane[y * w..(y + 1) * w];
        let a_row = &mut avg[y * w_avg..(y + 1) * w_avg];
        for x in 0..w_res {
            let a = row[2 * x];
            let b = row[2 * x + 1];
            let diff = a - b;
            // Exact inverse of ISO/IEC 18181-1 Annex H.6.2 `first = avg + (diff / 2)`.
            let avg_v = a - (diff / 2);
            a_row[x] = avg_v;
        }
        if w_avg > w_res {
            a_row[w_res] = row[w - 1];
        }
        let r_row = &mut res[y * w_res..(y + 1) * w_res];
        for x in 0..w_res {
            let a = row[2 * x];
            let b = row[2 * x + 1];
            let diff = a - b;
            let prev = if x == 0 { a_row[0] } else { row[2 * x - 1] };
            let next = if x + 1 < w_avg { a_row[x + 1] } else { a_row[x] };
            let tend = squeeze_smooth_tendency(prev, a_row[x], next);
            r_row[x] = diff - tend;
        }
    }
    (avg, w_avg, res, w_res)
}

/// Forward vertical reversible Haar Squeeze step (ISO/IEC 18181-1 Annex H.6.2).
fn forward_vsqueeze(plane: &[i64], w: usize, h: usize) -> (Vec<i64>, usize, Vec<i64>, usize) {
    let h_avg = h.div_ceil(2);
    let h_res = h / 2;
    let mut avg = vec![0i64; w * h_avg];
    let mut res = vec![0i64; w * h_res];
    for y in 0..h_res {
        for x in 0..w {
            let a = plane[(2 * y) * w + x];
            let b = plane[(2 * y + 1) * w + x];
            let diff = a - b;
            avg[y * w + x] = a - (diff / 2);
        }
    }
    if h_avg > h_res {
        avg[h_res * w..(h_res + 1) * w].copy_from_slice(&plane[(h - 1) * w..h * w]);
    }
    for y in 0..h_res {
        for x in 0..w {
            let a = plane[(2 * y) * w + x];
            let b = plane[(2 * y + 1) * w + x];
            let diff = a - b;
            let prev = if y == 0 {
                avg[x]
            } else {
                plane[(2 * y - 1) * w + x]
            };
            let next = if y + 1 < h_avg {
                avg[(y + 1) * w + x]
            } else {
                avg[y * w + x]
            };
            let tend = squeeze_smooth_tendency(prev, avg[y * w + x], next);
            res[y * w + x] = diff - tend;
        }
    }
    (avg, h_avg, res, h_res)
}

/// Encodes one modular tile using ISO/IEC 18181-1's reversible multi-resolution
/// Haar Squeeze pyramid (`TransformId::kSqueeze = 2`, `num_sq = 0` default chain),
/// emitting the coarsest base channels first followed by coarse-to-fine progressive
/// detail subbands with 100% lossless integer invertibility.
fn encode_modular_squeeze_tile(
    writer: &mut BitWriter,
    picture: &Picture,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> Result<(), String> {
    // Build initial signed channels for the tile.
    struct SqueezeChannel {
        w: usize,
        h: usize,
        data: Vec<i64>,
    }
    let mut channels: Vec<SqueezeChannel> = picture
        .planes
        .iter()
        .map(|plane| {
            let mut data = Vec::with_capacity(tw * th);
            for dy in 0..th {
                let row = (y0 + dy) * picture.width + x0;
                for dx in 0..tw {
                    data.push(i64::from(plane[row + dx]));
                }
            }
            SqueezeChannel {
                w: tw,
                h: th,
                data,
            }
        })
        .collect();

    // Replicate ISO/IEC 18181-1 Annex H.6.1 DefaultSqueezeParameters for
    // `begin_c = 0`, `num_c = picture.channels` (first 3 colour channels, then
    // extra channels if any). Wait: DefaultSqueezeParameters squeezes all
    // channels with shift == 0 down to <= 8x8 in alternating H/V steps!
    let mut w = tw;
    let mut h = th;
    let mut residuals: Vec<SqueezeChannel> = Vec::new();
    let mut steps: Vec<(bool, usize, usize)> = Vec::new();
    // Phase 1: balance aspect ratio if non-square, then alternate H and V until <= 8x8.
    let mut cur_w = w;
    let mut cur_h = h;
    // Match ISO/IEC 18181-1 Annex H.6.1 `DefaultSqueezeParameters` exactly:
    // Squeeze colour channels `0..3` first (if width >= height: H then V), and
    // extra channels `3..channels` with identical geometry.
    while cur_w > 8 || cur_h > 8 {
        if cur_w >= cur_h && cur_w > 1 {
            steps.push((true, 0, channels.len()));
            cur_w = cur_w.div_ceil(2);
        }
        if cur_h > 8 && cur_h > 1 {
            steps.push((false, 0, channels.len()));
            cur_h = cur_h.div_ceil(2);
        } else if cur_w <= 8 && cur_h > 1 && cur_h > 8 {
            steps.push((false, 0, channels.len()));
            cur_h = cur_h.div_ceil(2);
        }
    }
    // Emit explicit `SqueezeParams` so there is zero ambiguity between encoder
    // and any ISO/IEC 18181-1 decoder regardless of channel count or aspect ratio!
    let _ = (&mut w, &mut h);
    for &(horizontal, begin_c, num_c) in &steps {
        for c in begin_c..begin_c + num_c {
            let ch = &channels[c];
            if horizontal {
                if ch.w <= 1 {
                    continue;
                }
                let (avg, w_avg, res, w_res) = forward_hsqueeze(&ch.data, ch.w, ch.h);
                let h_cur = ch.h;
                channels[c] = SqueezeChannel {
                    w: w_avg,
                    h: h_cur,
                    data: avg,
                };
                residuals.push(SqueezeChannel {
                    w: w_res,
                    h: h_cur,
                    data: res,
                });
            } else {
                if ch.h <= 1 {
                    continue;
                }
                let (avg, h_avg, res, h_res) = forward_vsqueeze(&ch.data, ch.w, ch.h);
                let w_cur = ch.w;
                channels[c] = SqueezeChannel {
                    w: w_cur,
                    h: h_avg,
                    data: avg,
                };
                residuals.push(SqueezeChannel {
                    w: w_cur,
                    h: h_res,
                    data: res,
                });
            }
        }
    }

    // Channel order after forward Squeeze in ISO/IEC 18181-1 Annex H.6.1:
    // Each in-place forward step inserts its residual channels immediately
    // after `begin_c + num_c`, placing the coarsest residual directly after
    // the base DC channels and the finest residual last:
    //   - Step 0 (finest):   `[base, res_0]`
    //   - Step 1 (medium):   `[base, res_1, res_0]`
    //   - Step 2 (coarsest): `[base, res_2, res_1, res_0]`
    // That ordering puts base DC, coarsest detail, medium detail, and finest
    // detail in progressive decoding order.
    let mut ordered: Vec<SqueezeChannel> = Vec::with_capacity(channels.len() + residuals.len());
    ordered.extend(channels);
    // Reverse the groups of `num_c` residuals so coarsest comes right after base, finest last!
    let group_len = picture.channels;
    let num_groups_res = residuals.len() / group_len;
    for g in (0..num_groups_res).rev() {
        let start = g * group_len;
        for c in 0..group_len {
            let src = &residuals[start + c];
            ordered.push(SqueezeChannel {
                w: src.w,
                h: src.h,
                data: src.data.clone(),
            });
        }
    }

    // GroupHeader: local tree, default WP header, 1 transform (`kSqueeze`) if steps non-empty.
    writer.write_bool(false); // use_global_tree = false
    writer.write_bool(true); // wp_header.all_default = true
    if steps.is_empty() {
        writer.write_u32(0, [(0, 0), (1, 0), (2, 4), (18, 8)])?;
    } else {
        writer.write_u32(1, [(0, 0), (1, 0), (2, 4), (18, 8)])?; // nb_transforms = 1
        writer.write_bits(2, 2); // TransformId::kSqueeze = 2
        writer.write_u32(
            steps.len() as u32,
            [(0, 0), (1, 4), (9, 6), (41, 8)],
        )?;
        for &(horizontal, begin_c, num_c) in &steps {
            writer.write_bool(horizontal);
            writer.write_bool(true); // in_place = true (inserts residuals right after base: coarsest -> finest)
            writer.write_u32(begin_c as u32, [(0, 3), (8, 6), (72, 10), (1096, 13)])?;
            writer.write_u32(num_c as u32, [(1, 0), (2, 0), (3, 0), (4, 4)])?;
        }
    }

    // Single-leaf Zero predictor MA tree (predictor = 0 works cleanly for signed
    // Haar residuals and base DC samples without wrap-around).
    write_tree_with_predictor(writer, 0)?;

    let total_tokens: usize = ordered.iter().map(|ch| ch.data.len()).sum();
    let mut tokens = Vec::with_capacity(total_tokens);
    for ch in &ordered {
        for &val in &ch.data {
            tokens.push(pack_signed(val));
        }
    }
    let config = IntegerConfig::standard();
    let mut coder = EntropyWriter::new(writer, 1, &tokens, config)?;
    for &token in &tokens {
        coder.write_token(token);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// VarDCT encoding (ISO/IEC 18181-1 Clause 11.4 + Annex G + Annex K)
// ---------------------------------------------------------------------------

/// Natural 8x8 zigzag scan order for JPEG XL VarDCT `DCT8x8` (`u * 8 + v`,
/// where `u` is vertical frequency and `v` is horizontal frequency).
const VARDCT_ZIGZAG_8X8: [usize; 64] = [
     0,  8,  1,  2,  9, 16, 24, 17,
    10,  3,  4, 11, 18, 25, 32, 40,
    33, 26, 19, 12,  5,  6, 13, 20,
    27, 34, 41, 48, 56, 49, 42, 35,
    28, 21, 14,  7, 15, 22, 29, 36,
    43, 50, 57, 58, 51, 44, 37, 30,
    23, 31, 38, 45, 52, 59, 60, 53,
    46, 39, 47, 54, 61, 62, 55, 63,
];

/// ISO/IEC 18181-1 default LF/DC dequantization step multipliers (`inv_dc_quant`)
/// for X, Y, B when `LfChannelDequantization.all_default == true`.
const DEFAULT_DC_QUANT: [f32; 3] = [1.0 / 4096.0, 1.0 / 512.0, 1.0 / 256.0];

/// ISO/IEC 18181-1 Annex K default `DCT8x8` dequantization step weights per
/// unit `inv_scale = 65536.0 / (global_scale * quant_field)` for X, Y, B when
/// `DequantMatrices.all_default == true` and `x_qm_scale = b_qm_scale = 2`.
const DCT8_DEQUANT_WEIGHTS: [[f32; 64]; 3] = [
    // X channel (c = 0)
    [
        0.0, 0.0003163, 0.0003183, 0.0003749, 0.0004410, 0.0005245, 0.0006229, 0.0007088,
        0.0003163, 0.0003152, 0.0003283, 0.0003842, 0.0004522, 0.0005234, 0.0005912, 0.0006713,
        0.0003183, 0.0003283, 0.0003632, 0.0004157, 0.0004817, 0.0005441, 0.0006046, 0.0006877,
        0.0003749, 0.0003842, 0.0004157, 0.0004598, 0.0005245, 0.0005749, 0.0006389, 0.0007198,
        0.0004410, 0.0004522, 0.0004817, 0.0005245, 0.0005874, 0.0006548, 0.0007193, 0.0008291,
        0.0005245, 0.0005234, 0.0005441, 0.0005749, 0.0006548, 0.0006713, 0.0007363, 0.0009713,
        0.0006229, 0.0005912, 0.0006046, 0.0006389, 0.0007193, 0.0007363, 0.0009538, 0.0011732,
        0.0007088, 0.0006713, 0.0006877, 0.0007198, 0.0008291, 0.0009713, 0.0011732, 0.0013629,
    ],
    // Y channel (c = 1)
    [
        0.0, 0.0017290, 0.0018328, 0.0019804, 0.0023827, 0.0026456, 0.0030137, 0.0034565,
        0.0017290, 0.0017654, 0.0018294, 0.0020616, 0.0023352, 0.0026756, 0.0030592, 0.0034469,
        0.0018328, 0.0018294, 0.0019834, 0.0021894, 0.0024790, 0.0027462, 0.0031053, 0.0035728,
        0.0019804, 0.0020616, 0.0021894, 0.0023808, 0.0026456, 0.0029426, 0.0033013, 0.0037612,
        0.0023827, 0.0023352, 0.0024790, 0.0026456, 0.0028910, 0.0031927, 0.0035045, 0.0039666,
        0.0026456, 0.0026756, 0.0027462, 0.0029426, 0.0031927, 0.0034469, 0.0038476, 0.0042840,
        0.0030137, 0.0030592, 0.0031053, 0.0033013, 0.0035045, 0.0038476, 0.0041580, 0.0045840,
        0.0034565, 0.0034469, 0.0035728, 0.0037612, 0.0039666, 0.0042840, 0.0045840, 0.0050666,
    ],
    // B channel (c = 2, already decorrelated as B = S' - Y)
    [
        0.0, 0.0033704, 0.0058482, 0.0082714, 0.0114451, 0.0104661, 0.0105160, 0.0133396,
        0.0033704, 0.0042606, 0.0063290, 0.0081032, 0.0104661, 0.0098905, 0.0101959, 0.0128013,
        0.0058482, 0.0063290, 0.0073944, 0.0090259, 0.0103622, 0.0098608, 0.0108816, 0.0134803,
        0.0082714, 0.0081032, 0.0090259, 0.0098905, 0.0104661, 0.0098905, 0.0119939, 0.0141292,
        0.0114451, 0.0104661, 0.0103622, 0.0104661, 0.0114451, 0.0116798, 0.0141878, 0.0169341,
        0.0104661, 0.0098905, 0.0098608, 0.0098905, 0.0116798, 0.0128013, 0.0146449, 0.0174713,
        0.0105160, 0.0101959, 0.0108816, 0.0119939, 0.0141878, 0.0146449, 0.0174395, 0.0190408,
        0.0133396, 0.0128013, 0.0134803, 0.0141292, 0.0169341, 0.0174713, 0.0190408, 0.0197154,
    ],
];

/// Converts a normalized sample in `[0.0, 1.0]` to linear light according to `transfer`.
fn sample_to_linear(v: f32, transfer: TransferFunction, intensity_target: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    match transfer {
        TransferFunction::Linear => v,
        TransferFunction::Srgb => {
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        }
        TransferFunction::Bt709 => {
            if v < 0.081 {
                v / 4.5
            } else {
                ((v + 0.099) / 1.099).powf(1.0 / 0.45)
            }
        }
        TransferFunction::Dci => v.powf(2.6),
        TransferFunction::Gamma(g) => {
            let inv_g = 10_000_000.0 / (g.max(1) as f32);
            v.powf(inv_g)
        }
        TransferFunction::Pq => {
            // SMPTE ST 2084 EOTF normalized against intensity_target.
            let m1 = 2610.0 / 16384.0;
            let m2 = 2523.0 / 4096.0 * 128.0;
            let c1 = 3424.0 / 4096.0;
            let c2 = 2413.0 / 4096.0 * 32.0;
            let c3 = 2392.0 / 4096.0 * 32.0;
            let vp = v.powf(1.0 / m2);
            let num = (vp - c1).max(0.0);
            let den = (c2 - c3 * vp).max(1e-12);
            let nits = 10_000.0 * (num / den).powf(1.0 / m1);
            (nits / intensity_target.max(1.0)).clamp(0.0, 100.0)
        }
        TransferFunction::Hlg => {
            let a = 0.17883277f32;
            let b = 0.28466892f32;
            let c = 0.55991073f32;
            if v <= 0.5 {
                (v * v) / 3.0
            } else {
                (((v - c) / a).exp() + b) / 12.0
            }
        }
    }
}

/// Converts a picture's RGB planes into ISO/IEC 18181-1 perceptual XYB float32
/// planes, using runtime-dispatched SIMD (`jxl_linear_rgb_to_xyb`) with scalar fallback.
fn picture_to_xyb_planes(
    picture: &Picture,
    options: &CodingOptions,
    accel: &AcceleratorPlan,
    counters: &AccelCounters,
) -> [Vec<f32>; 3] {
    let n = picture.width * picture.height;
    let inv_max = 1.0f32 / ((1u32 << picture.bit_depth) - 1) as f32;
    let (primaries, transfer) = match options.colour_profile {
        ColourProfile::Enumerated {
            primaries,
            transfer,
            ..
        } => (primaries, transfer),
        ColourProfile::Icc(_) => (Primaries::Srgb, TransferFunction::Srgb),
    };
    let intensity_target = options.tone_mapping.intensity_target;

    let mut lin_r = vec![0.0f32; n];
    let mut lin_g = vec![0.0f32; n];
    let mut lin_b = vec![0.0f32; n];
    let p_r = &picture.planes[0];
    let p_g = &picture.planes[1];
    let p_b = &picture.planes[2];
    for i in 0..n {
        let mut r = sample_to_linear(p_r[i] as f32 * inv_max, transfer, intensity_target);
        let mut g = sample_to_linear(p_g[i] as f32 * inv_max, transfer, intensity_target);
        let mut b = sample_to_linear(p_b[i] as f32 * inv_max, transfer, intensity_target);
        match primaries {
            Primaries::P3 => {
                let nr = 1.224_940_1 * r - 0.224_940_2 * g;
                let ng = -0.042_056_9 * r + 1.042_057_1 * g;
                let nb = -0.019_637_6 * r - 0.078_636_1 * g + 1.098_273_6 * b;
                r = nr;
                g = ng;
                b = nb;
            }
            Primaries::Bt2100 => {
                let nr = 1.660_491 * r - 0.587_641_1 * g - 0.072_849_9 * b;
                let ng = -0.124_550_5 * r + 1.132_899_9 * g - 0.008_349_4 * b;
                let nb = -0.018_150_8 * r - 0.100_578_9 * g + 1.118_729_7 * b;
                r = nr;
                g = ng;
                b = nb;
            }
            Primaries::Srgb | Primaries::Custom { .. } => {}
        }
        lin_r[i] = r;
        lin_g[i] = g;
        lin_b[i] = b;
    }

    let mut out_x = vec![0.0f32; n];
    let mut out_y = vec![0.0f32; n];
    let mut out_b = vec![0.0f32; n];
    let backend = disc_os_ffi::simd_kernels::jxl_linear_rgb_to_xyb(
        &lin_r,
        &lin_g,
        &lin_b,
        &mut out_x,
        &mut out_y,
        &mut out_b,
        accel.allow_simd,
    );
    counters.record_simd(backend, (n * 3 * 4) as u64);
    [out_x, out_y, out_b]
}

/// Computes forward 2D 8x8 DCT-II on a batch of blocks (`blocks.len() == num_blocks * 64`).
/// Dispatches to GPU (`disc_os_ffi::compute::matmul_gpu`) when available and enabled,
/// falling back truthfully to runtime-dispatched CPU SIMD (`AVX2+FMA` / `NEON`) and
/// deterministic scalar CPU.
fn forward_dct8x8_dispatched(
    blocks: &mut [f32],
    accel: &AcceleratorPlan,
    counters: &AccelCounters,
) {
    let num_blocks = blocks.len() / 64;
    if num_blocks == 0 {
        return;
    }
    if accel.allow_gpu {
        // Compute batched 8x8 2D DCT on GPU via two dense matrix multiplies:
        // Step 1: horizontal pass `tmp = blocks[num_blocks*8 x 8] * D^T[8 x 8]`
        // Step 2: transpose each 8x8 block and multiply by `D^T[8 x 8]`, then transpose back.
        let mat = disc_os_ffi::simd_kernels::jxl_dct8_matrix();
        let mut mat_t = [0.0f32; 64];
        for r in 0..8 {
            for c in 0..8 {
                mat_t[r * 8 + c] = mat[c][r];
            }
        }
        let rows = num_blocks * 8;
        match disc_os_ffi::compute::matmul_gpu(&blocks[..num_blocks * 64], &mat_t, rows, 8, 8) {
            Ok(mut tmp) => {
                // Transpose each 8x8 block in-place for the second 1D DCT pass.
                for blk in tmp.chunks_exact_mut(64) {
                    for r in 0..8 {
                        for c in (r + 1)..8 {
                            blk.swap(r * 8 + c, c * 8 + r);
                        }
                    }
                }
                match disc_os_ffi::compute::matmul_gpu(&tmp, &mat_t, rows, 8, 8) {
                    Ok(mut out) => {
                        for blk in out.chunks_exact_mut(64) {
                            for r in 0..8 {
                                for c in (r + 1)..8 {
                                    blk.swap(r * 8 + c, c * 8 + r);
                                }
                            }
                        }
                        blocks[..num_blocks * 64].copy_from_slice(&out);
                        counters.record_gpu((num_blocks * 64 * 4 * 2) as u64, 4);
                        return;
                    }
                    Err(err) => {
                        counters.record_gpu_fallback(format!(
                            "GPU DCT pass 2 failed ({err}); fell back to CPU"
                        ));
                    }
                }
            }
            Err(err) => {
                counters.record_gpu_fallback(format!(
                    "GPU DCT pass 1 failed ({err}); fell back to CPU"
                ));
            }
        }
    }

    let backend =
        disc_os_ffi::simd_kernels::jxl_forward_dct8x8_batch(blocks, accel.allow_simd);
    counters.record_simd(backend, (num_blocks * 64 * 4) as u64);
}

/// Maps quality `1..=100` to VarDCT `(global_scale, quant_dc, quant_field)` parameters.
/// Higher quality produces larger `global_scale * quant_field` (finer perceptual
/// quantization steps matching ISO/IEC 18181-1 Butteraugli-calibrated DCT8x8 matrices).
fn vardct_quant_params(quality: u32) -> (u32, u32, u32) {
    let q = quality.clamp(1, 100);
    // Approximate Butteraugli target distance from quality 1..=100:
    //   q=100 -> d=0.10 (near visually lossless)
    //   q=90  -> d=1.00 (standard high photographic quality)
    //   q=75  -> d=2.50 (balanced delivery)
    //   q=50  -> d=5.00 (compact)
    //   q=1   -> d=15.0 (heavily compressed)
    let distance = if q >= 90 {
        0.10 + (100 - q) as f32 * 0.09
    } else if q >= 50 {
        1.0 + (90 - q) as f32 * 0.10
    } else {
        5.0 + (50 - q) as f32 * 0.204
    };
    let target_product = (260_000.0 / distance.max(0.10)).clamp(1_024.0, 2_097_152.0);
    // Keep `global_scale` within U32 range `1..=65536` and `quant_field` in `1..=64`.
    let quant_field = (target_product / 24_576.0).round().clamp(1.0, 64.0) as u32;
    let global_scale = (target_product / quant_field as f32)
        .round()
        .clamp(512.0, 65_536.0) as u32;
    let quant_dc = 16u32;
    (global_scale, quant_dc, quant_field)
}

/// Computes the zigzag AC coefficient range `[start..end)` (within `1..64`) assigned
/// to pass `pass_idx` out of `num_passes`.
fn vardct_pass_ac_range(pass_idx: usize, num_passes: usize) -> (usize, usize) {
    if num_passes <= 1 {
        return (1, 64);
    }
    match num_passes {
        2 => match pass_idx {
            0 => (1, 15),
            _ => (15, 64),
        },
        3 => match pass_idx {
            0 => (1, 10),
            1 => (10, 28),
            _ => (28, 64),
        },
        _ => {
            let total = 63usize;
            let start = 1 + (pass_idx * total) / num_passes;
            let end = 1 + ((pass_idx + 1) * total) / num_passes;
            (start, end.min(64))
        }
    }
}

/// Encodes a Modular sub-image of arbitrary signed `i64` channels using a
/// single-leaf MA tree (`predictor = 5` for Gradient or `0` for Zero).
fn encode_modular_signed_subimage(
    writer: &mut BitWriter,
    channels: &[(usize, usize, Vec<i64>)],
    predictor: u32,
) -> Result<(), String> {
    let total: usize = channels.iter().map(|(_, _, d)| d.len()).sum();
    let mut tokens = Vec::with_capacity(total);
    for (w, h, data) in channels {
        if predictor == 0 {
            for &v in data {
                tokens.push(pack_signed(v));
            }
        } else {
            let mut prev_row = vec![0i64; *w];
            let mut cur_row = vec![0i64; *w];
            let mut west = 0i64;
            let mut north = 0i64;
            let mut nw = 0i64;
            for y in 0..*h {
                for x in 0..*w {
                    let pred = (north + west - nw).clamp(west.min(north), west.max(north));
                    let sample = data[y * *w + x];
                    tokens.push(pack_signed(sample - pred));
                    cur_row[x] = sample;
                    if x + 1 >= *w {
                        std::mem::swap(&mut prev_row, &mut cur_row);
                        let first = prev_row[0];
                        north = first;
                        west = first;
                        nw = first;
                    } else {
                        west = sample;
                        if y == 0 {
                            nw = sample;
                            north = sample;
                        } else {
                            nw = north;
                            north = prev_row[x + 1];
                        }
                    }
                }
            }
        }
    }
    writer.write_bool(false); // use_global_tree = false
    writer.write_bool(true); // wp_header.all_default = true
    writer.write_u32(0, [(0, 0), (1, 0), (2, 4), (18, 8)])?; // nb_transforms = 0
    write_tree_with_predictor(writer, predictor)?;
    let config = IntegerConfig::standard();
    let mut coder = EntropyWriter::new(writer, 1, &tokens, config)?;
    for &token in &tokens {
        coder.write_token(token);
    }
    Ok(())
}

/// Encodes a picture in ISO/IEC 18181-1 VarDCT mode (`encoding = 0`, `xyb_encoded = true`),
/// supporting single-pass and multi-pass progressive spectral coding, optional alpha extra
/// channel, colourimetry/HDR profiles, and GPU/SIMD/scalar DCT dispatch.
fn encode_vardct_codestream(
    picture: &Picture,
    options: &CodingOptions,
    accel: &AcceleratorPlan,
    counters: &AccelCounters,
) -> Result<Vec<u8>, String> {
    let extra_channels = picture.channels - 3;
    let quality = options.quality.unwrap_or(DEFAULT_VARDCT_QUALITY);
    let num_passes: usize = if options.passes >= 2 {
        (options.passes as usize).min(MAX_PASSES as usize)
    } else if options.progressive {
        DEFAULT_PROGRESSIVE_PASSES as usize
    } else {
        1
    };

    let (global_scale, quant_dc, quant_field) = vardct_quant_params(quality);
    let inv_global_scale = 65_536.0f32 / (global_scale as f32);

    // 1. Convert RGB -> perceptual XYB float32 planes (SIMD accelerated).
    let xyb = picture_to_xyb_planes(picture, options, accel, counters);

    // 2. Partition into padded 8x8 blocks across the image and run batched 2D DCT-II
    //    (GPU matmul -> CPU SIMD AVX2+FMA/NEON -> scalar CPU fallback).
    let bx_total = picture.width.div_ceil(8);
    let by_total = picture.height.div_ceil(8);
    let total_blocks = bx_total * by_total;

    let mut dct_blocks: [Vec<f32>; 3] = [
        vec![0.0f32; total_blocks * 64],
        vec![0.0f32; total_blocks * 64],
        vec![0.0f32; total_blocks * 64],
    ];
    for c in 0..3 {
        let plane = &xyb[c];
        let out = &mut dct_blocks[c];
        for by in 0..by_total {
            for bx in 0..bx_total {
                let blk_off = (by * bx_total + bx) * 64;
                for dy in 0..8 {
                    let py = (by * 8 + dy).min(picture.height - 1);
                    for dx in 0..8 {
                        let px = (bx * 8 + dx).min(picture.width - 1);
                        out[blk_off + dy * 8 + dx] = plane[py * picture.width + px];
                    }
                }
            }
        }
        forward_dct8x8_dispatched(out, accel, counters);
    }

    // 3. Quantize DC and AC coefficients (XYB B plane is already `S' - Y`,
    //    matching ISO/IEC 18181-1 default ColorCorrelation `base_correlation_b = 1.0`).
    let mut dc_q: [Vec<i64>; 3] = [
        vec![0i64; total_blocks],
        vec![0i64; total_blocks],
        vec![0i64; total_blocks],
    ];
    let mut ac_q: [Vec<[i32; 64]>; 3] = [
        vec![[0i32; 64]; total_blocks],
        vec![[0i32; 64]; total_blocks],
        vec![[0i32; 64]; total_blocks],
    ];

    let ac_scale = inv_global_scale / (quant_field as f32);
    let dc_scale = inv_global_scale / (quant_dc as f32);

    for blk in 0..total_blocks {
        let off = blk * 64;
        for c in 0..3 {
            let step = DEFAULT_DC_QUANT[c] * dc_scale;
            let dc_val = dct_blocks[c][off];
            dc_q[c][blk] = (dc_val / step).round() as i64;
            for k in 1..64 {
                let pos = VARDCT_ZIGZAG_8X8[k];
                let step_ac = DCT8_DEQUANT_WEIGHTS[c][pos] * ac_scale;
                ac_q[c][blk][k] = (dct_blocks[c][off + pos] / step_ac).round() as i32;
            }
        }
    }

    // 4. Write codestream header (`xyb_encoded = true`) and VarDCT FrameHeader.
    let mut writer = BitWriter::new();
    write_codestream_header(&mut writer, picture, options, true)?;

    writer.write_bool(false); // all_default = false
    writer.write_bits(0, 2); // frame_type = kRegularFrame (0)
    writer.write_bits(0, 1); // encoding = kVarDCT (0)
    writer.write_u64(0); // flags = 0
    // (No do_YCbCr bit because xyb_encoded == true; no group_size_shift in VarDCT.)
    writer.write_u32(1, [(1, 0), (2, 0), (4, 0), (8, 0)])?; // upsampling = 1
    for _ in 0..extra_channels {
        writer.write_u32(1, [(1, 0), (2, 0), (4, 0), (8, 0)])?; // ec_upsampling = 1
    }
    writer.write_bits(2, 3); // x_qm_scale = 2 (1.0x)
    writer.write_bits(2, 3); // b_qm_scale = 2 (1.0x)
    // Passes bundle.
    writer.write_u32(num_passes as u32, [(1, 0), (2, 0), (3, 0), (4, 3)])?;
    if num_passes > 1 {
        writer.write_u32(0, [(0, 0), (1, 0), (2, 0), (3, 1)])?; // num_ds = 0
        for _ in 0..(num_passes - 1) {
            writer.write_bits(0, 2); // shift[p] = 0 (spectral frequency progressive)
        }
    }
    writer.write_bool(false); // custom_size_or_origin = false
    writer.write_bits(0, 2); // blending_info.mode = kReplace (0)
    for _ in 0..extra_channels {
        writer.write_bits(0, 2); // ec_blending_info[i].mode = kReplace (0)
    }
    writer.write_bool(true); // is_last = true
    writer.write_name("")?; // name = ""
    // LoopFilter: disabled for deterministic reconstruction matching our DCT.
    writer.write_bool(false); // loop_filter.all_default = false
    writer.write_bool(false); // gab = false
    writer.write_bits(0, 2); // epf_iters = 0
    writer.write_u64(0); // loop_filter.extensions = 0
    writer.write_u64(0); // frame_header.extensions = 0

    // 5. Group geometry.
    let xsize_groups = picture.width.div_ceil(VARDCT_GROUP_DIM);
    let ysize_groups = picture.height.div_ceil(VARDCT_GROUP_DIM);
    let num_groups = xsize_groups * ysize_groups;
    let xsize_lf_groups = picture.width.div_ceil(VARDCT_LF_GROUP_DIM);
    let ysize_lf_groups = picture.height.div_ceil(VARDCT_LF_GROUP_DIM);
    let single_section = num_groups == 1 && num_passes == 1;

    // 6. Build per-pass, per-group AC token streams so each pass's EntropyTable
    //    histogram in `HfGlobal` covers every token written in `PassGroup[p, g]`.
    let mut pass_group_tokens: Vec<Vec<Vec<u32>>> = Vec::with_capacity(num_passes);
    let mut pass_tables: Vec<EntropyTable> = Vec::with_capacity(num_passes);
    for pass in 0..num_passes {
        let (k_start, k_end) = vardct_pass_ac_range(pass, num_passes);
        let mut all_pass_tokens = Vec::new();
        let mut groups_tokens = Vec::with_capacity(num_groups);
        for gy in 0..ysize_groups {
            let by0 = gy * (VARDCT_GROUP_DIM / 8);
            let by1 = (by0 + VARDCT_GROUP_DIM / 8).min(by_total);
            for gx in 0..xsize_groups {
                let bx0 = gx * (VARDCT_GROUP_DIM / 8);
                let bx1 = (bx0 + VARDCT_GROUP_DIM / 8).min(bx_total);
                let mut g_tokens = Vec::new();
                for by in by0..by1 {
                    for bx in bx0..bx1 {
                        let blk = by * bx_total + bx;
                        // ISO/IEC 18181-1 VarDCT AC channel order: Y (1), X (0), B (2).
                        for c in [1usize, 0, 2] {
                            let coeffs = &ac_q[c][blk];
                            let mut nzeros = 0u32;
                            for k in k_start..k_end {
                                if coeffs[k] != 0 {
                                    nzeros += 1;
                                }
                            }
                            g_tokens.push(nzeros);
                            let mut rem = nzeros;
                            let mut k = 1usize;
                            while rem > 0 && k < 64 {
                                let v = if k >= k_start && k < k_end {
                                    coeffs[k]
                                } else {
                                    0
                                };
                                g_tokens.push(pack_signed(i64::from(v)));
                                if v != 0 {
                                    rem -= 1;
                                }
                                k += 1;
                            }
                        }
                    }
                }
                all_pass_tokens.extend_from_slice(&g_tokens);
                groups_tokens.push(g_tokens);
            }
        }
        let table = EntropyTable::build(&all_pass_tokens, IntegerConfig::standard())?;
        pass_tables.push(table);
        pass_group_tokens.push(groups_tokens);
    }

    // Helper closures to write LfGlobal, LfGroup[g], HfGlobal, PassGroup[p, g].
    let write_lf_global = |w: &mut BitWriter| -> Result<(), String> {
        w.write_bool(true); // LfChannelDequantization all_default = true
        // QuantizerParams: global_scale + quant_dc.
        w.write_u32(
            global_scale,
            [(1, 11), (2049, 11), (4097, 12), (8193, 16)],
        )?;
        w.write_u32(quant_dc, [(16, 0), (1, 5), (1, 8), (1, 16)])?;
        w.write_bool(true); // BlockCtxMap all_default = true (15 contexts)
        w.write_bool(true); // ColorCorrelation all_default = true (base_correlation_b = 1.0)
        // GlobalModular.
        w.write_bool(false); // has_tree = false
        if extra_channels > 0 {
            if num_groups == 1 {
                // Extra channels fit inside 1 group -> code them directly in GlobalModular.
                let alpha_ch: Vec<(usize, usize, Vec<i64>)> = picture.planes[3..]
                    .iter()
                    .map(|p| {
                        (
                            picture.width,
                            picture.height,
                            p.iter().map(|&v| i64::from(v)).collect(),
                        )
                    })
                    .collect();
                encode_modular_signed_subimage(w, &alpha_ch, 5)?;
            } else {
                // Empty GroupHeader; alpha tiles are written in PassGroup[0, g].
                w.write_bool(false);
                w.write_bool(true);
                w.write_u32(0, [(0, 0), (1, 0), (2, 4), (18, 8)])?;
            }
        } else {
            // 0 global modular channels: ISO/IEC 18181-1 GlobalModular reads only
            // `has_tree = false` and skips GroupHeader when the channel list is empty.
        }
        Ok(())
    };

    let write_lf_group = |w: &mut BitWriter, lf_gx: usize, lf_gy: usize| -> Result<(), String> {
        let bx0 = lf_gx * (VARDCT_LF_GROUP_DIM / 8);
        let by0 = lf_gy * (VARDCT_LF_GROUP_DIM / 8);
        let lf_bx = (VARDCT_LF_GROUP_DIM / 8).min(bx_total - bx0);
        let lf_by = (VARDCT_LF_GROUP_DIM / 8).min(by_total - by0);
        let nb_blocks = lf_bx * lf_by;

        // 1. LF (VarDCT DC): extra_precision = 0 + 3 Modular channels in order [Y (1), X (0), B (2)].
        w.write_bits(0, 2); // extra_precision = 0
        let mut dc_channels = Vec::with_capacity(3);
        for c in [1usize, 0, 2] {
            let mut data = Vec::with_capacity(nb_blocks);
            for dy in 0..lf_by {
                for dx in 0..lf_bx {
                    data.push(dc_q[c][(by0 + dy) * bx_total + (bx0 + dx)]);
                }
            }
            dc_channels.push((lf_bx, lf_by, data));
        }
        encode_modular_signed_subimage(w, &dc_channels, 5)?;

        // 2. HFMetadata: nb_blocks + 4 Modular channels per ISO/IEC 18181-1 Clause 11.4.2:
        //    xFromY, bFromY, BlockInfo (nb_blocks x 2), EpfSharpness (lf_bx x lf_by).
        let nb_bits = ceil_log2(nb_blocks);
        if nb_bits > 0 {
            w.write_bits((nb_blocks - 1) as u64, nb_bits);
        }
        let cf_w = lf_bx.div_ceil(8);
        let cf_h = lf_by.div_ceil(8);
        let x_from_y = vec![0i64; cf_w * cf_h];
        let b_from_y = vec![0i64; cf_w * cf_h];
        let mut block_info = vec![0i64; nb_blocks * 2];
        // Row 0: AcStrategy = 0 (DCT8x8). Row 1: QuantField - 1.
        for i in 0..nb_blocks {
            block_info[nb_blocks + i] = i64::from(quant_field.saturating_sub(1));
        }
        let epf_sharpness = vec![0i64; nb_blocks];
        let hf_meta_channels = vec![
            (cf_w, cf_h, x_from_y),
            (cf_w, cf_h, b_from_y),
            (nb_blocks, 2, block_info),
            (lf_bx, lf_by, epf_sharpness),
        ];
        encode_modular_signed_subimage(w, &hf_meta_channels, 0)?;
        Ok(())
    };

    let write_hf_global = |w: &mut BitWriter| -> Result<(), String> {
        w.write_bool(true); // DequantMatrices all_default = true
        let preset_bits = ceil_log2(num_groups);
        if preset_bits > 0 {
            w.write_bits(0, preset_bits); // num_hf_presets = 1 (encoded as 0)
        }
        // 495 AC contexts * 15 default block contexts * 1 preset = 7425 distributions.
        let num_ac_dist: u32 = 495 * 15;
        for table in &pass_tables {
            // used_orders = 0 via U32 selector 2 (`[(0x5f, 0), (0x13, 0), (0, 0), (0, 13)]`).
            w.write_bits(2, 2);
            table.write_header(w, num_ac_dist)?;
        }
        Ok(())
    };

    let write_pass_group =
        |w: &mut BitWriter, pass: usize, gx: usize, gy: usize| -> Result<(), String> {
            let g = gy * xsize_groups + gx;
            // hf_preset = 0 (0 bits when num_hf_presets == 1).
            let table = &pass_tables[pass];
            for &tok in &pass_group_tokens[pass][g] {
                table.write_token(w, tok);
            }
            // Multi-group extra channels (Alpha) go in PassGroup[0, g].
            if extra_channels > 0 && num_groups > 1 && pass == 0 {
                let x0 = gx * VARDCT_GROUP_DIM;
                let y0 = gy * VARDCT_GROUP_DIM;
                let tw = VARDCT_GROUP_DIM.min(picture.width - x0);
                let th = VARDCT_GROUP_DIM.min(picture.height - y0);
                let alpha_tile: Vec<(usize, usize, Vec<i64>)> = picture.planes[3..]
                    .iter()
                    .map(|plane| {
                        let mut data = Vec::with_capacity(tw * th);
                        for dy in 0..th {
                            let row = (y0 + dy) * picture.width + x0;
                            for dx in 0..tw {
                                data.push(i64::from(plane[row + dx]));
                            }
                        }
                        (tw, th, data)
                    })
                    .collect();
                encode_modular_signed_subimage(w, &alpha_tile, 5)?;
            }
            Ok(())
        };

    let mut sections: Vec<Vec<u8>> = Vec::new();
    if single_section {
        let mut body = BitWriter::new();
        write_lf_global(&mut body)?;
        write_lf_group(&mut body, 0, 0)?;
        write_hf_global(&mut body)?;
        write_pass_group(&mut body, 0, 0, 0)?;
        sections.push(body.into_bytes());
    } else {
        let mut s_lf_global = BitWriter::new();
        write_lf_global(&mut s_lf_global)?;
        sections.push(s_lf_global.into_bytes());

        for lf_gy in 0..ysize_lf_groups {
            for lf_gx in 0..xsize_lf_groups {
                let mut s_lf = BitWriter::new();
                write_lf_group(&mut s_lf, lf_gx, lf_gy)?;
                sections.push(s_lf.into_bytes());
            }
        }

        let mut s_hf_global = BitWriter::new();
        write_hf_global(&mut s_hf_global)?;
        sections.push(s_hf_global.into_bytes());

        for pass in 0..num_passes {
            for gy in 0..ysize_groups {
                for gx in 0..xsize_groups {
                    let mut s_pg = BitWriter::new();
                    write_pass_group(&mut s_pg, pass, gx, gy)?;
                    sections.push(s_pg.into_bytes());
                }
            }
        }
    }

    write_toc_and_sections(&mut writer, &sections)?;
    Ok(writer.into_bytes())
}

/// Writes an alpha `ExtraChannelInfo` matching `bit_depth`.
///
/// The compact `d_alpha = true` shorthand specifies 8-bit straight alpha.
/// Higher bit depths (10, 12, 16) must write the explicit bundle so decoders
/// preserve full alpha precision instead of scaling by 255.
fn write_extra_channel_alpha(writer: &mut BitWriter, bit_depth: u32) -> Result<(), String> {
    if bit_depth == 8 {
        writer.write_bool(true); // d_alpha = true (8-bit straight alpha)
        return Ok(());
    }
    writer.write_bool(false); // d_alpha = false
    writer.write_u32(0, [(0, 0), (1, 0), (2, 4), (18, 6)])?; // type = ExtraChannel::kAlpha (0)
    write_bit_depth(writer, bit_depth)?;
    writer.write_u32(0, [(0, 0), (3, 0), (4, 0), (1, 3)])?; // dim_shift = 0
    writer.write_name("")?; // name = ""
    writer.write_bool(false); // alpha_associated = false (straight alpha)
    Ok(())
}

/// Writes the bit depth bundle: integer samples at `bit_depth`.
fn write_bit_depth(writer: &mut BitWriter, bit_depth: u32) -> Result<(), String> {
    writer.write_bool(false);
    writer.write_u32(bit_depth, [(8, 0), (10, 0), (12, 0), (1, 6)])
}

impl BitWriter {
    fn out_extend(&mut self, bytes: &[u8]) {
        self.out.extend_from_slice(bytes);
    }
}

/// Writes a single-leaf meta-adaptive tree selecting `predictor` (`0` = Zero, `5` = Gradient).
fn write_tree_with_predictor(writer: &mut BitWriter, predictor: u32) -> Result<(), String> {
    let config = IntegerConfig::standard();
    let tokens = [0u32, predictor, 0, 0, 0];
    let mut coder = EntropyWriter::new(writer, 6, &tokens, config)?;
    for &token in &tokens {
        coder.write_token(token);
    }
    Ok(())
}

/// Writes the single leaf meta adaptive tree with Gradient predictor (5).
fn write_tree(writer: &mut BitWriter) -> Result<(), String> {
    write_tree_with_predictor(writer, 5)
}

// ---------------------------------------------------------------------------
// Operation
// ---------------------------------------------------------------------------

/// One requested export.
#[derive(Debug, Clone)]
pub struct SequenceOptions {
    /// The picture source.
    pub source: PathBuf,
    /// The directory the frames are written into.
    pub output: PathBuf,
    /// The file name pattern; `%d` and `%0Nd` expand to the frame number.
    pub name: String,
    /// The first frame written.
    pub first_frame: u64,
    /// The last frame written, inclusive.
    pub last_frame: u64,
    /// The step between written frames.
    pub frame_step: u64,
    /// The bit depth, or zero to follow the source.
    pub bit_depth: u32,
    /// When set, the samples are quantised (Modular) or DCT-quantised (VarDCT) at `1..=100`.
    pub quality: Option<u32>,
    /// Coding mode (`auto`, `modular`, or `vardct`).
    pub encoding_mode: EncodingMode,
    /// Enable progressive coding (Haar Squeeze pyramid in Modular; multi-pass spectral in VarDCT).
    pub progressive: bool,
    /// Progressive pass count (`0` = automatic; `1..=11`).
    pub passes: u32,
    /// Requested CPU worker count (`0` = automatic multicore default; explicit values honored without clamping).
    pub workers: usize,
    /// Decoded frame cache capacity per video reader (`0` = automatic for active resource mode; positive values floor at 2).
    pub read_cache_frames: usize,
    /// Whether existing output files may be replaced (`false` by default; refuses before writing).
    pub overwrite: bool,
    /// Lift software worker, memory, and ICC ceilings for this export.
    pub yolo: bool,
    /// Colour profile mode (`"auto"` preserves source ICC/HDR/CICP, or an explicit preset).
    pub color_profile: String,
    /// Optional external `.icc`/`.icm` profile path to embed verbatim.
    pub icc_profile: Option<PathBuf>,
    /// Runtime-configurable ICC profile size ceiling in bytes (`0` = uncapped; automatically uncapped in YOLO).
    pub max_icc_profile_bytes: u64,
    /// Optional explicit resident-memory budget ceiling in bytes (`0` = follow active Standard/Performance/YOLO policy; uncapped in YOLO).
    pub memory_budget_bytes: u64,
    /// Optional peak luminance target in nits (`None` = automatic for the selected transfer).
    pub intensity_target: Option<f32>,
    /// Hardware acceleration choice (`auto`, `gpu`, `simd`, or `cpu`).
    pub accelerator: AcceleratorChoice,
}

/// One written frame.
struct WrittenFrame {
    index: u64,
    name: String,
    bytes: usize,
    checksum: u64,
}

/// One planned frame job dispatched to the multicore scheduler.
struct FrameJob {
    index: u64,
    name: String,
    path: PathBuf,
}

/// The result of an export.
pub struct SequenceReport {
    options: SequenceOptions,
    width: usize,
    height: usize,
    bit_depth: u32,
    resolved_mode: ResolvedEncodingMode,
    effective_progressive: bool,
    effective_passes: u32,
    workers: usize,
    read_cache_frames: usize,
    yolo: bool,
    memory_mode: String,
    resident_ceiling_bytes: u64,
    reader_cache_memory_bytes: u64,
    returned_frame_memory_bytes: u64,
    per_worker_memory_bytes: u64,
    admitted_memory_bytes: u64,
    icc_limit_uncapped: bool,
    scheduler_engine: String,
    accelerator_engine: String,
    accelerator_device: String,
    detected_cpu_isa: Vec<&'static str>,
    fallback_used: bool,
    fallback_reason: Option<String>,
    accelerated_bytes: u64,
    host_device_transfers: u64,
    elapsed_us: u64,
    color_profile_label: String,
    color_source: String,
    colour_profile: ColourProfile,
    tone_mapping: ToneMapping,
    frames: Vec<WrittenFrame>,
    bytes: usize,
}

impl SequenceReport {
    fn to_json(&self) -> Value {
        let icc_bytes = match &self.colour_profile {
            ColourProfile::Icc(bytes) => bytes.len(),
            ColourProfile::Enumerated { .. } => 0,
        };
        let is_hdr = self.colour_profile.is_hdr_transfer()
            || self.tone_mapping.intensity_target > DEFAULT_SDR_INTENSITY_TARGET;
        let lossless = self.resolved_mode == ResolvedEncodingMode::Modular
            && self.options.quality.is_none();
        let frames: Vec<Value> = self
            .frames
            .iter()
            .map(|frame| {
                json!({
                    "index": frame.index,
                    "name": frame.name,
                    "bytes": frame.bytes,
                    "checksum": format!("{:016x}", frame.checksum),
                })
            })
            .collect();
        let mut map = serde_json::Map::new();
        map.insert("operation".into(), json!(OPERATION_NAME));
        map.insert("source".into(), json!(self.options.source.display().to_string()));
        map.insert("output".into(), json!(self.options.output.display().to_string()));
        map.insert("name".into(), json!(self.options.name));
        map.insert("first_frame".into(), json!(self.options.first_frame));
        map.insert("last_frame".into(), json!(self.options.last_frame));
        map.insert("frame_step".into(), json!(self.options.frame_step));
        map.insert("width".into(), json!(self.width));
        map.insert("height".into(), json!(self.height));
        map.insert("bit_depth".into(), json!(self.bit_depth));
        map.insert("lossless".into(), json!(lossless));
        map.insert("quality".into(), json!(self.options.quality));
        map.insert("encoding_mode".into(), json!(self.resolved_mode.as_str()));
        map.insert(
            "requested_encoding_mode".into(),
            json!(self.options.encoding_mode.as_str()),
        );
        map.insert("progressive".into(), json!(self.effective_progressive));
        map.insert("passes".into(), json!(self.effective_passes));
        map.insert("color_profile".into(), json!(self.color_profile_label));
        map.insert("color_source".into(), json!(self.color_source));
        map.insert("has_icc_profile".into(), json!(icc_bytes > 0));
        map.insert("icc_profile_bytes".into(), json!(icc_bytes));
        map.insert(
            "max_icc_profile_bytes".into(),
            json!(self.options.max_icc_profile_bytes),
        );
        map.insert("icc_limit_uncapped".into(), json!(self.icc_limit_uncapped));
        map.insert("primaries".into(), json!(self.colour_profile.primaries_label()));
        map.insert(
            "transfer_function".into(),
            json!(self.colour_profile.transfer_label()),
        );
        map.insert("intensity_target".into(), json!(self.tone_mapping.intensity_target));
        map.insert("hdr".into(), json!(is_hdr));
        map.insert("workers".into(), json!(self.workers));
        map.insert("requested_workers".into(), json!(self.options.workers));
        map.insert("read_cache_frames".into(), json!(self.read_cache_frames));
        map.insert(
            "requested_read_cache_frames".into(),
            json!(self.options.read_cache_frames),
        );
        map.insert("overwrite".into(), json!(self.options.overwrite));
        map.insert("yolo".into(), json!(self.yolo));
        map.insert("memory_mode".into(), json!(self.memory_mode));
        map.insert("memory_admitted".into(), json!(true));
        map.insert(
            "resident_ceiling_bytes".into(),
            json!(self.resident_ceiling_bytes),
        );
        map.insert(
            "reader_cache_memory_bytes".into(),
            json!(self.reader_cache_memory_bytes),
        );
        map.insert(
            "returned_frame_memory_bytes".into(),
            json!(self.returned_frame_memory_bytes),
        );
        map.insert(
            "per_worker_memory_bytes".into(),
            json!(self.per_worker_memory_bytes),
        );
        map.insert(
            "admitted_memory_bytes".into(),
            json!(self.admitted_memory_bytes),
        );
        map.insert("scheduler_engine".into(), json!(self.scheduler_engine));
        map.insert(
            "accelerator_requested".into(),
            json!(self.options.accelerator.as_str()),
        );
        map.insert("accelerator_engine".into(), json!(self.accelerator_engine));
        map.insert("accelerator_device".into(), json!(self.accelerator_device));
        map.insert("detected_cpu_isa".into(), json!(self.detected_cpu_isa));
        map.insert("fallback_used".into(), json!(self.fallback_used));
        map.insert("fallback_reason".into(), json!(self.fallback_reason));
        map.insert("accelerated_bytes".into(), json!(self.accelerated_bytes));
        map.insert(
            "host_device_transfers".into(),
            json!(self.host_device_transfers),
        );
        map.insert("elapsed_us".into(), json!(self.elapsed_us));
        map.insert("frame_count".into(), json!(self.frames.len()));
        map.insert("bytes_written".into(), json!(self.bytes));
        map.insert("frames".into(), Value::Array(frames));
        Value::Object(map)
    }
}

/// Validates a user-supplied filename pattern so no frame can traverse or
/// escape the chosen output directory on POSIX or Windows.
pub fn validate_name_pattern(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{OPERATION_NAME}: name must not be empty"));
    }
    if trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains(':')
        || trimmed.contains('\0')
        || trimmed.chars().any(|ch| ch.is_control())
    {
        return Err(format!(
            "{OPERATION_NAME}: invalid name {raw:?}: filename pattern must stay inside the output directory without path separators, drive prefixes, or control characters"
        ));
    }
    if trimmed == "." || trimmed == ".." || trimmed.contains("..") {
        return Err(format!(
            "{OPERATION_NAME}: invalid name {raw:?}: path traversal is not allowed"
        ));
    }
    let mut components = Path::new(trimmed).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => Ok(trimmed.to_owned()),
        _ => Err(format!(
            "{OPERATION_NAME}: invalid name {raw:?}: filename pattern must be a single file name inside the output directory"
        )),
    }
}

/// Validates and returns the expanded `.jxl` filename for one frame index.
fn safe_frame_filename(pattern: &str, index: u64) -> Result<String, String> {
    let base = expand_name(pattern, index);
    if base.is_empty()
        || base.contains('/')
        || base.contains('\\')
        || base.contains(':')
        || base.contains('\0')
        || base == "."
        || base == ".."
        || base.contains("..")
    {
        return Err(format!(
            "{OPERATION_NAME}: expanded name {base:?} escapes the output directory"
        ));
    }
    let file_name = format!("{base}.jxl");
    let path = Path::new(&file_name);
    let mut components = path.components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(part)), None) if part == OsStr::new(&file_name) => Ok(file_name),
        _ => Err(format!(
            "{OPERATION_NAME}: expanded name {file_name:?} is not a single file name inside the output directory"
        )),
    }
}

/// Resolves the compute topology, effective resource mode, and optional
/// thread-local budget override for this export.
fn resolve_export_topology(
    options: &SequenceOptions,
    work_items: usize,
) -> (
    ComputeTopology,
    bool,
    &'static str,
    Option<disc_library::memory_budget::BudgetConfig>,
) {
    let mut topology = disc_library::media_pipeline::active_topology(
        disc_library::overrides::accelerators_enabled(),
    );
    let base_config = disc_library::memory_budget::effective_config();
    let effective_yolo = options.yolo
        || base_config.mode.is_yolo()
        || topology.memory.policy == MemoryPolicy::Yolo;

    let (mode_label, local_budget) = if effective_yolo {
        topology.memory.policy = MemoryPolicy::Yolo;
        topology.memory.resident_ceiling_bytes = u64::MAX;
        let local = if options.yolo && !base_config.mode.is_yolo() {
            Some(disc_library::memory_budget::BudgetConfig {
                mode: disc_library::memory_budget::ResourceMode::Yolo,
                ..base_config
            })
        } else {
            disc_library::memory_budget::local_config()
        };
        ("yolo", local)
    } else {
        let label = if matches!(
            base_config.mode,
            disc_library::memory_budget::ResourceMode::Performance
        ) {
            topology.memory.policy = MemoryPolicy::Performance;
            "performance"
        } else {
            topology.memory.policy = MemoryPolicy::Standard;
            "standard"
        };
        let local = if options.memory_budget_bytes > 0 {
            topology.memory.resident_ceiling_bytes = options.memory_budget_bytes;
            Some(disc_library::memory_budget::BudgetConfig {
                ceiling: disc_library::memory_budget::Ceiling::Bytes(options.memory_budget_bytes),
                ..base_config
            })
        } else {
            // Respect the live measured system policy ceiling too.
            let live_policy = base_config.to_policy(disc_library::memory_budget::measure_system());
            topology.memory.resident_ceiling_bytes = topology
                .memory
                .resident_ceiling_bytes
                .min(live_policy.system_ceiling());
            disc_library::memory_budget::local_config()
        };
        (label, local)
    };

    let auto_workers = topology.resolve_workers(0, work_items);
    topology.default_workers = if options.workers > 0 {
        options.workers.min(work_items.max(1)).max(1)
    } else {
        auto_workers
    };
    (topology, effective_yolo, mode_label, local_budget)
}

/// Breakdown of per-worker resident working set in bytes for encoding one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PerWorkerMemoryEstimate {
    /// Bytes for one decoded 16-bit frame (RGB16/RGBA16 or YUV16+alpha).
    pub single_frame_bytes: u64,
    /// Bytes retained by one `PrecisionVideoReader`'s frame cache (`read_cache_frames`
    /// slots or full loaded clip for non-streaming formats) plus decode-group scratch.
    pub reader_cache_bytes: u64,
    /// Bytes for the cloned frame returned by `PrecisionVideoReader::load_frame` plus
    /// simultaneous conversion / deinterleave staging copy buffers.
    pub returned_frame_copy_bytes: u64,
    /// Bytes for planar `u32` channels, encoded codestream output, and Modular/VarDCT scratch.
    pub encoder_working_bytes: u64,
    /// Total per-worker admitted resident bytes.
    pub total_bytes: u64,
}

/// Estimates per-worker resident working set in bytes, accounting for:
/// - each worker's pooled `PrecisionVideoReader` frame cache (`read_cache_frames`
///   slots, or the full preloaded clip on non-streaming formats) + GOP decode group,
/// - the cloned `PrecisionFrame` returned by `load_frame` + simultaneous conversion /
///   deinterleave copy buffers, and
/// - planar `u32` buffers, encoded codestream output, and Modular/VarDCT scratch.
pub fn estimate_per_worker_memory(
    width: usize,
    height: usize,
    channels: usize,
    mode: ResolvedEncodingMode,
    progressive: bool,
    read_cache_frames: usize,
    streaming_reader: bool,
    loaded_reader_bytes: u64,
    decode_group_bytes: u64,
) -> PerWorkerMemoryEstimate {
    let pixels = (width as u64).saturating_mul(height as u64);
    let ch = (channels as u64).max(3);
    // One decoded 16-bit frame: 6 B/px (RGB16/YUV444) or 8 B/px (RGBA16/YUVA444).
    let single_frame_bytes = pixels.saturating_mul(ch * 2);

    // Reader LRU frame cache: up to `read_cache_frames` decoded frames retained
    // in each worker's reader, or all loaded frames on non-streaming formats,
    // plus any codec decode-group scratch (e.g., HEVC GOP packets/pictures).
    let cached_frames_bytes = (read_cache_frames.max(MIN_READ_CACHE_FRAMES) as u64)
        .saturating_mul(single_frame_bytes);
    let reader_cache_bytes = if streaming_reader {
        cached_frames_bytes
    } else {
        loaded_reader_bytes.max(cached_frames_bytes)
    }
    .saturating_add(decode_group_bytes);

    // `PrecisionVideoReader::load_frame` clones the decoded frame out of its cache
    // (+1 frame) and YUV->RGB16 conversion (`to_picture16`) or `build_picture_accel`
    // staging (`rgb16` + `alpha`) holds a simultaneous copy (+1 frame).
    let returned_frame_copy_bytes = single_frame_bytes.saturating_mul(2);

    // Planar `Picture` (`channels * 4` B/px) + encoded codestream scratch
    // (`channels * 2` B/px worst case + 64 KiB header).
    let planar_and_codestream = pixels
        .saturating_mul(ch * 6)
        .saturating_add(64 * 1024);
    let mode_extra = match mode {
        ResolvedEncodingMode::Modular => {
            let tile_pixels = width.min(GROUP_DIM) as u64 * height.min(GROUP_DIM) as u64;
            let tokens = tile_pixels.saturating_mul(ch * 4);
            if progressive {
                // Haar Squeeze intermediate pyramid buffers (`i64` channels + residuals ~ 2x).
                tokens.saturating_add(tile_pixels.saturating_mul(ch * 16))
            } else {
                tokens
            }
        }
        ResolvedEncodingMode::VarDct => {
            let padded_pixels =
                (width.div_ceil(8) * 8) as u64 * (height.div_ceil(8) * 8) as u64;
            // Linear RGB f32 (12 B/px) + XYB f32 (12 B/px) + DCT blocks f32 (12 B/px)
            // + quantized AC/DC i32 (12 B/px).
            pixels
                .saturating_mul(24)
                .saturating_add(padded_pixels.saturating_mul(24))
        }
    };
    let encoder_working_bytes = planar_and_codestream.saturating_add(mode_extra);
    let total_bytes = reader_cache_bytes
        .saturating_add(returned_frame_copy_bytes)
        .saturating_add(encoder_working_bytes)
        .max(4096);

    PerWorkerMemoryEstimate {
        single_frame_bytes,
        reader_cache_bytes,
        returned_frame_copy_bytes,
        encoder_working_bytes,
        total_bytes,
    }
}

/// Expands a name pattern into a file name while preserving all UTF-8 Unicode
/// characters verbatim.
fn expand_name(pattern: &str, index: u64) -> String {
    let mut out = String::with_capacity(pattern.len() + 8);
    let bytes = pattern.as_bytes();
    let mut position = 0;
    while position < pattern.len() {
        if bytes[position] == b'%' && position + 1 < bytes.len() {
            let mut cursor = position + 1;
            let mut width = String::new();
            while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                width.push(bytes[cursor] as char);
                cursor += 1;
            }
            if cursor < bytes.len() && bytes[cursor] == b'd' {
                let pad: usize = if width.is_empty() {
                    0
                } else {
                    width.parse().unwrap_or(0)
                };
                let number = index.to_string();
                out.push_str(&format!("{number:0>pad$}"));
                position = cursor + 1;
                continue;
            }
        }
        let ch = pattern[position..].chars().next().unwrap();
        out.push(ch);
        position += ch.len_utf8();
    }
    out
}

/// A checksum over the written bytes.
fn checksum(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Reads a required string field.
fn field_str<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
}

/// Reads an optional unsigned field. A panel choice control answers with
/// text and the command line and RPC answer with a number, so both spellings
/// are honoured.
fn field_u64(value: &Value, key: &str) -> Option<u64> {
    match value.get(key) {
        None | Some(Value::Null) => None,
        Some(Value::Number(number)) => number.as_u64(),
        Some(Value::String(text)) => text.trim().parse::<u64>().ok(),
        Some(_) => None,
    }
}

/// Strictly parses an optional unsigned integer field, rejecting invalid types
/// or negative values with a scoped error.
fn parse_optional_usize(value: &Value, key: &str) -> Result<usize, String> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(0),
        Some(Value::Number(number)) => {
            let n = number
                .as_u64()
                .ok_or_else(|| format!("{OPERATION_NAME}: {key} must be a non-negative integer"))?;
            usize::try_from(n)
                .map_err(|_| format!("{OPERATION_NAME}: {key} {n} exceeds platform limits"))
        }
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Ok(0);
            }
            let n = trimmed
                .parse::<u64>()
                .map_err(|_| format!("{OPERATION_NAME}: {key} must be a non-negative integer"))?;
            usize::try_from(n)
                .map_err(|_| format!("{OPERATION_NAME}: {key} {n} exceeds platform limits"))
        }
        Some(_) => Err(format!(
            "{OPERATION_NAME}: {key} must be a non-negative integer"
        )),
    }
}

/// Strictly parses an optional boolean field.
fn parse_optional_bool(value: &Value, key: &str) -> Result<bool, String> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "" | "false" => Ok(false),
            "true" => Ok(true),
            _ => Err(format!("{OPERATION_NAME}: {key} must be a boolean")),
        },
        Some(_) => Err(format!("{OPERATION_NAME}: {key} must be a boolean")),
    }
}

/// Strictly parses an optional positive `intensity_target` in nits (`0` or
/// absent selects the automatic target for the active transfer function).
fn parse_optional_intensity_target(value: &Value, key: &str) -> Result<Option<f32>, String> {
    let parsed: Option<f64> = match value.get(key) {
        None | Some(Value::Null) => None,
        Some(Value::Number(number)) => Some(
            number
                .as_f64()
                .ok_or_else(|| format!("{OPERATION_NAME}: {key} must be a finite number"))?,
        ),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(
                    trimmed
                        .parse::<f64>()
                        .map_err(|_| format!("{OPERATION_NAME}: {key} must be a finite number"))?,
                )
            }
        }
        Some(_) => {
            return Err(format!("{OPERATION_NAME}: {key} must be a finite number"));
        }
    };
    let Some(nits) = parsed else {
        return Ok(None);
    };
    if !nits.is_finite() || nits < 0.0 || nits > 65_504.0 {
        return Err(format!(
            "{OPERATION_NAME}: {key} {nits} must be between 0 and 65504 nits"
        ));
    }
    if nits == 0.0 {
        return Ok(None);
    }
    Ok(Some(nits as f32))
}

/// Validates a named colour profile value.
fn parse_color_profile_name(value: &Value) -> Result<String, String> {
    match value.get("color_profile") {
        None | Some(Value::Null) => Ok("auto".to_owned()),
        Some(Value::String(text)) => {
            let norm = text.trim().to_ascii_lowercase();
            if norm.is_empty() {
                return Ok("auto".to_owned());
            }
            if COLOR_PROFILES.contains(&norm.as_str()) {
                Ok(norm)
            } else {
                Err(format!(
                    "{OPERATION_NAME}: color_profile {text:?} is not one of {}",
                    COLOR_PROFILES.join(", ")
                ))
            }
        }
        Some(_) => Err(format!("{OPERATION_NAME}: color_profile must be a string")),
    }
}

/// Strictly parses an optional unsigned 64-bit integer field, returning `default`
/// when absent or null, and rejecting negative or non-integer values with a scoped error.
fn parse_optional_u64_default(value: &Value, key: &str, default: u64) -> Result<u64, String> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(number)) => number
            .as_u64()
            .ok_or_else(|| format!("{OPERATION_NAME}: {key} must be a non-negative integer")),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                Ok(default)
            } else {
                trimmed
                    .parse::<u64>()
                    .map_err(|_| format!("{OPERATION_NAME}: {key} must be a non-negative integer"))
            }
        }
        Some(_) => Err(format!(
            "{OPERATION_NAME}: {key} must be a non-negative integer"
        )),
    }
}

/// Builds the options of one export from a request.
pub fn options_from_request(request: &Value) -> Result<SequenceOptions, String> {
    let source = field_str(request, "source")
        .ok_or_else(|| format!("{OPERATION_NAME}: needs a source"))?;
    let output = field_str(request, "output")
        .ok_or_else(|| format!("{OPERATION_NAME}: needs an output directory"))?;
    let name = match request.get("name") {
        None | Some(Value::Null) => "frame_%04d".to_owned(),
        Some(Value::String(raw)) => {
            if raw.is_empty() {
                "frame_%04d".to_owned()
            } else {
                validate_name_pattern(raw)?
            }
        }
        Some(_) => {
            return Err(format!("{OPERATION_NAME}: name must be a string"));
        }
    };
    let first_frame = field_u64(request, "first_frame").unwrap_or(0);
    let last_frame = field_u64(request, "last_frame");
    let frame_step = field_u64(request, "frame_step").unwrap_or(1);
    if frame_step == 0 {
        return Err(format!("{OPERATION_NAME}: the frame step must not be zero"));
    }
    let bit_depth = match field_u64(request, "bit_depth") {
        None | Some(0) => 0,
        Some(depth) => {
            if BIT_DEPTHS.contains(&(depth as u32)) {
                depth as u32
            } else {
                return Err(format!(
                    "{OPERATION_NAME}: the bit depth {depth} is not one of {}",
                    BIT_DEPTHS
                        .iter()
                        .map(u32::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        }
    };
    let quality = match field_u64(request, "quality") {
        None | Some(0) => None,
        Some(quality) => {
            if (1..=100).contains(&quality) {
                Some(quality as u32)
            } else {
                return Err(format!(
                    "{OPERATION_NAME}: the quality {quality} is outside 1 to 100"
                ));
            }
        }
    };
    let encoding_mode = match request.get("encoding_mode") {
        None | Some(Value::Null) => EncodingMode::Auto,
        Some(Value::String(raw)) => EncodingMode::parse(raw)?,
        Some(_) => {
            return Err(format!("{OPERATION_NAME}: encoding_mode must be a string"));
        }
    };
    let progressive_flag = parse_optional_bool(request, "progressive")?;
    let passes_u64 = parse_optional_u64_default(request, "passes", 0)?;
    if passes_u64 > u64::from(MAX_PASSES) {
        return Err(format!(
            "{OPERATION_NAME}: passes {passes_u64} exceeds ISO/IEC 18181-1 maximum {MAX_PASSES}"
        ));
    }
    let passes = passes_u64 as u32;
    let progressive = progressive_flag || passes >= 2;
    let workers = parse_optional_usize(request, "workers")?;
    let read_cache_frames = parse_optional_usize(request, "read_cache_frames")?;
    let overwrite = parse_optional_bool(request, "overwrite")?;
    let yolo = parse_optional_bool(request, "yolo")?;
    let color_profile = parse_color_profile_name(request)?;
    let icc_profile = match request.get("icc_profile") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        }
        Some(_) => {
            return Err(format!("{OPERATION_NAME}: icc_profile must be a file path string"));
        }
    };
    let max_icc_profile_bytes =
        parse_optional_u64_default(request, "max_icc_profile_bytes", DEFAULT_MAX_ICC_PROFILE_BYTES)?;
    let memory_budget_bytes = parse_optional_u64_default(request, "memory_budget_bytes", 0)?;
    let intensity_target = parse_optional_intensity_target(request, "intensity_target")?;
    let accelerator = match request.get("accelerator") {
        None | Some(Value::Null) => AcceleratorChoice::Auto,
        Some(Value::String(raw)) => AcceleratorChoice::parse(raw)?,
        Some(_) => {
            return Err(format!("{OPERATION_NAME}: accelerator must be a string"));
        }
    };
    Ok(SequenceOptions {
        source: PathBuf::from(source),
        output: PathBuf::from(output),
        name,
        first_frame,
        last_frame: last_frame.unwrap_or(u64::MAX),
        frame_step,
        bit_depth,
        quality,
        encoding_mode,
        progressive,
        passes,
        workers,
        read_cache_frames,
        overwrite,
        yolo,
        color_profile,
        icc_profile,
        max_icc_profile_bytes,
        memory_budget_bytes,
        intensity_target,
        accelerator,
    })
}

/// The quantisation step a quality selects for Modular lossy coding.
fn quantisation_step(bit_depth: u32, quality: u32) -> u32 {
    let span = (1u32 << bit_depth).saturating_sub(1);
    1 + (span * (100 - quality)) / 400
}

/// Resolves the output colour profile, descriptive label, provenance source,
/// and HDR/SDR tone mapping from explicit options and probed source metadata.
fn resolve_export_color(
    options: &SequenceOptions,
    header: &crate::footage::PrecisionHeader,
    effective_yolo: bool,
    resident_ceiling_bytes: u64,
) -> Result<(ColourProfile, String, String, ToneMapping, bool), String> {
    let icc_limit_uncapped = effective_yolo || options.max_icc_profile_bytes == 0;
    let effective_icc_limit = if icc_limit_uncapped {
        None
    } else {
        Some(options.max_icc_profile_bytes)
    };

    let (profile, label, source_kind, default_nits) = if let Some(ref icc_path) =
        options.icc_profile
    {
        let meta = std::fs::metadata(icc_path).map_err(|error| {
            format!(
                "{OPERATION_NAME}: failed to read icc_profile {}: {error}",
                icc_path.display()
            )
        })?;
        let file_len = meta.len();
        if let Some(limit) = effective_icc_limit {
            if file_len > limit {
                return Err(format!(
                    "{OPERATION_NAME}: ICC profile is too large ({file_len} bytes; configured maximum {limit} bytes; raise max_icc_profile_bytes, set 0 for uncapped, or enable yolo)"
                ));
            }
        }
        if !effective_yolo && file_len > resident_ceiling_bytes {
            return Err(format!(
                "{OPERATION_NAME}: ICC profile ({file_len} bytes) exceeds active resident memory ceiling ({resident_ceiling_bytes} bytes)"
            ));
        }
        let bytes = std::fs::read(icc_path).map_err(|error| {
            format!(
                "{OPERATION_NAME}: failed to read icc_profile {}: {error}",
                icc_path.display()
            )
        })?;
        validate_icc_profile_with_limit(&bytes, effective_icc_limit)?;
        (
            ColourProfile::Icc(bytes),
            "icc".to_owned(),
            "explicit_icc".to_owned(),
            DEFAULT_SDR_INTENSITY_TARGET,
        )
    } else if !options.color_profile.is_empty() && options.color_profile != "auto" {
        let (profile, default_nits) = ColourProfile::from_name(&options.color_profile)
            .ok_or_else(|| {
                format!(
                    "{OPERATION_NAME}: color_profile {:?} is not one of {}",
                    options.color_profile,
                    COLOR_PROFILES.join(", ")
                )
            })?;
        (
            profile,
            options.color_profile.clone(),
            "explicit_profile".to_owned(),
            default_nits,
        )
    } else if let Some(ref source_icc) = header.icc_profile {
        validate_icc_profile_with_limit(source_icc, effective_icc_limit)?;
        (
            ColourProfile::Icc(source_icc.clone()),
            "icc".to_owned(),
            "source_icc".to_owned(),
            DEFAULT_SDR_INTENSITY_TARGET,
        )
    } else if header.color_explicit {
        let (profile, label, default_nits) = ColourProfile::from_cicp(header.color);
        (
            profile,
            label.to_owned(),
            "source_cicp".to_owned(),
            default_nits,
        )
    } else {
        (
            ColourProfile::srgb(),
            "srgb".to_owned(),
            "default_srgb".to_owned(),
            DEFAULT_SDR_INTENSITY_TARGET,
        )
    };

    let target_nits = options.intensity_target.unwrap_or(default_nits);
    if !target_nits.is_finite() || target_nits <= 0.0 || target_nits > 65_504.0 {
        return Err(format!(
            "{OPERATION_NAME}: intensity_target {target_nits} must be in (0, 65504] nits"
        ));
    }
    let _ = f32_to_f16(target_nits)?;
    let tone_mapping = ToneMapping::with_intensity_target(target_nits);
    Ok((profile, label, source_kind, tone_mapping, icc_limit_uncapped))
}

/// Writes the frames of one source across the product's memory-admitted multicore
/// scheduler with GPU/SIMD acceleration, deterministic CPU fallback, and exact
/// output ordering.
pub fn export(options: &SequenceOptions) -> Result<SequenceReport, String> {
    let start_time = Instant::now();
    let validated_name = validate_name_pattern(&options.name)?;
    if options.frame_step == 0 {
        return Err(format!("{OPERATION_NAME}: the frame step must not be zero"));
    }

    let reader = crate::footage::PrecisionVideoReader::open(&options.source, MIN_READ_CACHE_FRAMES)
        .map_err(|error| format!("{}: {error}", options.source.display()))?;
    let (width, height, frame_count, header_bit_depth, source_alpha, streaming_reader, loaded_reader_bytes, decode_group_bytes) = {
        let header = reader.header();
        let streaming = reader.is_streaming();
        let loaded = if streaming {
            0
        } else {
            reader.cache_resident_bytes()
        };
        let decode_group = reader.decode_group_bytes()?;
        (
            header.width,
            header.height,
            header.frame_count,
            header.bit_depth,
            header.has_alpha,
            streaming,
            loaded,
            decode_group,
        )
    };
    if width == 0 || height == 0 || frame_count == 0 {
        return Err(format!("{}: the source carries no picture", options.source.display()));
    }

    let last_frame = if options.last_frame == u64::MAX {
        frame_count.saturating_sub(1) as u64
    } else {
        options.last_frame.min(frame_count.saturating_sub(1) as u64)
    };
    if options.first_frame > last_frame {
        return Err(format!(
            "{OPERATION_NAME}: the frame range {} to {} is empty",
            options.first_frame, last_frame
        ));
    }

    // Build and validate every output path before creating the directory or
    // writing any file.
    let mut jobs = Vec::new();
    let mut seen_names = HashSet::new();
    let mut index = options.first_frame;
    while index <= last_frame {
        let file_name = safe_frame_filename(&validated_name, index)?;
        if !seen_names.insert(file_name.clone()) {
            return Err(format!(
                "{OPERATION_NAME}: name pattern {:?} collides on {file_name:?}; include a frame placeholder such as %04d",
                options.name
            ));
        }
        let path = options.output.join(&file_name);
        jobs.push(FrameJob {
            index,
            name: file_name,
            path,
        });
        match index.checked_add(options.frame_step) {
            Some(next) => index = next,
            None => break,
        }
    }

    // Resolve topology, effective YOLO/Standard/Performance mode, and optional
    // thread-local budget override BEFORE admitting ICC bytes or frame work.
    let (topology, effective_yolo, memory_mode, local_budget) =
        resolve_export_topology(options, jobs.len());
    let _local_budget_guard = local_budget.map(disc_library::memory_budget::enter_local_config);

    let effective_read_cache_frames = resolve_read_cache_frames(
        options.read_cache_frames,
        topology.memory.policy,
        frame_count,
    );
    let reader = reader.with_cache_capacity(effective_read_cache_frames);

    let (colour_profile, color_profile_label, color_source, tone_mapping, icc_limit_uncapped) =
        resolve_export_color(
            options,
            reader.header(),
            effective_yolo,
            topology.memory.resident_ceiling_bytes,
        )?;

    let bit_depth = if options.bit_depth == 0 {
        match header_bit_depth {
            8 | 10 | 12 | 16 => u32::from(header_bit_depth),
            other => other.max(8) as u32,
        }
    } else {
        options.bit_depth
    };
    let bit_depth = BIT_DEPTHS
        .iter()
        .copied()
        .find(|depth| *depth >= bit_depth)
        .unwrap_or(16);
    let channels = if source_alpha { 4 } else { 3 };

    let resolved_mode = options.encoding_mode.resolve(options.quality);
    let effective_progressive = options.progressive || options.passes >= 2;
    let effective_passes = match resolved_mode {
        ResolvedEncodingMode::VarDct => {
            if options.passes >= 2 {
                options.passes.min(MAX_PASSES)
            } else if effective_progressive {
                DEFAULT_PROGRESSIVE_PASSES
            } else {
                1
            }
        }
        ResolvedEncodingMode::Modular => 1,
    };

    let quantisation = match resolved_mode {
        ResolvedEncodingMode::Modular => options
            .quality
            .map(|quality| quantisation_step(bit_depth, quality)),
        ResolvedEncodingMode::VarDct => None,
    };

    let coding = CodingOptions {
        bit_depth,
        quantisation_step: quantisation.unwrap_or(1),
        mode: resolved_mode,
        quality: options.quality,
        progressive: effective_progressive,
        passes: effective_passes,
        colour_profile: colour_profile.clone(),
        tone_mapping,
    };

    // Estimate resident memory working set: retained ICC + job receipts + per-worker buffers
    // (including each reader's frame cache, cloned returned frames, and encoder working set).
    let icc_retained = match &colour_profile {
        ColourProfile::Icc(bytes) => bytes.len() as u64,
        ColourProfile::Enumerated { .. } => 0,
    };
    let retained_bytes = icc_retained
        .saturating_add((jobs.len() as u64).saturating_mul(256));
    let worker_mem = estimate_per_worker_memory(
        width,
        height,
        channels,
        resolved_mode,
        effective_progressive,
        effective_read_cache_frames,
        streaming_reader,
        loaded_reader_bytes,
        decode_group_bytes,
    );
    let per_worker_bytes = worker_mem.total_bytes;

    // Pre-check R16 resident-memory admission BEFORE creating the output directory
    // so a refused request leaves zero filesystem side effects.
    if !effective_yolo {
        let min_workers = if options.workers > 0 {
            options.workers.min(jobs.len()).max(1) as u64
        } else {
            1
        };
        let min_needed = retained_bytes.saturating_add(per_worker_bytes.saturating_mul(min_workers));
        let ceiling = topology.memory.resident_ceiling_bytes;
        if min_needed > ceiling {
            return Err(format!(
                "{OPERATION_NAME}: export requires {min_needed} bytes ({min_workers} worker(s) x {per_worker_bytes} bytes + {retained_bytes} retained bytes), exceeding resident memory ceiling of {ceiling} bytes in {memory_mode} mode"
            ));
        }
    }

    let accel_plan = AcceleratorPlan::resolve(options.accelerator, topology.accelerators_enabled);
    let accel_counters = AccelCounters::default();

    preflight_overwrite(&options.output, &jobs, options.overwrite)?;

    std::fs::create_dir_all(&options.output)
        .map_err(|error| format!("{}: {error}", options.output.display()))?;

    let reader_pool: Mutex<Vec<crate::footage::PrecisionVideoReader>> = Mutex::new(vec![reader]);
    let source_path = &options.source;
    let overwrite = options.overwrite;

    let (outcomes, receipt, admission) = parallel_map_admitted(
        &topology,
        OPERATION_NAME,
        options.workers,
        per_worker_bytes,
        retained_bytes,
        &jobs,
        |job| -> Result<WrittenFrame, String> {
            let _worker_budget =
                local_budget.map(disc_library::memory_budget::enter_local_config);
            let mut local_reader = {
                let mut guard = reader_pool.lock().unwrap_or_else(|e| e.into_inner());
                guard.pop()
            };
            if local_reader.is_none() {
                local_reader = Some(
                    crate::footage::PrecisionVideoReader::open(
                        source_path,
                        effective_read_cache_frames,
                    )
                    .map_err(|error| format!("{}: {error}", source_path.display()))?,
                );
            }
            let mut active_reader = local_reader.unwrap();
            let frame_result = active_reader
                .load_frame(job.index as usize)
                .map_err(|error| format!("frame {}: {error}", job.index));
            {
                let mut guard = reader_pool.lock().unwrap_or_else(|e| e.into_inner());
                guard.push(active_reader);
            }
            let jxl_picture = {
                let frame = frame_result?;
                let picture = match frame {
                    crate::footage::PrecisionFrame::Rgb16(picture) => picture,
                    crate::footage::PrecisionFrame::Yuv(picture) => picture.to_picture16(),
                };
                build_picture_accel(
                    &picture,
                    source_alpha,
                    channels,
                    bit_depth,
                    quantisation,
                    &accel_plan,
                    &accel_counters,
                )
            };
            let encoded = encode_with_accel(&jxl_picture, &coding, &accel_plan, &accel_counters)?;
            write_frame_bytes(&job.path, &encoded, overwrite)?;
            Ok(WrittenFrame {
                index: job.index,
                name: job.name.clone(),
                bytes: encoded.len(),
                checksum: checksum(&encoded),
            })
        },
    )?;

    let mut frames = Vec::with_capacity(outcomes.len());
    let mut bytes = 0usize;
    for outcome in outcomes {
        let written = outcome?;
        bytes += written.bytes;
        frames.push(written);
    }

    let gpu_used = accel_counters.gpu_used.load(Ordering::Relaxed);
    let simd_used = accel_counters.simd_used.load(Ordering::Relaxed);
    let gpu_runtime_fallback = accel_counters.gpu_fallback.load(Ordering::Relaxed);
    let runtime_gpu_err = accel_counters
        .gpu_error
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();

    let (accelerator_engine, accelerator_device) = if gpu_used && simd_used {
        (
            format!("gpu+cpu-simd-{}", accel_plan.simd_backend),
            accel_plan
                .gpu_device
                .clone()
                .unwrap_or_else(|| "gpu:0".to_owned()),
        )
    } else if gpu_used {
        (
            "gpu".to_owned(),
            accel_plan
                .gpu_device
                .clone()
                .unwrap_or_else(|| "gpu:0".to_owned()),
        )
    } else if simd_used {
        (
            format!("cpu-simd-{}", accel_plan.simd_backend),
            format!("cpu:0:{}", accel_plan.simd_backend),
        )
    } else {
        (receipt.engine.clone(), "cpu:0".to_owned())
    };

    let fallback_used = accel_plan.fallback_used || gpu_runtime_fallback;
    let fallback_reason = runtime_gpu_err.or_else(|| accel_plan.fallback_reason.clone());

    Ok(SequenceReport {
        options: SequenceOptions {
            name: validated_name,
            last_frame,
            ..Clone::clone(options)
        },
        width,
        height,
        bit_depth,
        resolved_mode,
        effective_progressive,
        effective_passes,
        workers: receipt.threads.max(1),
        read_cache_frames: effective_read_cache_frames,
        yolo: effective_yolo,
        memory_mode: memory_mode.to_owned(),
        resident_ceiling_bytes: admission.resident_ceiling_bytes,
        reader_cache_memory_bytes: worker_mem.reader_cache_bytes,
        returned_frame_memory_bytes: worker_mem.returned_frame_copy_bytes,
        per_worker_memory_bytes: admission.per_worker_bytes,
        admitted_memory_bytes: admission.admitted_bytes,
        icc_limit_uncapped,
        scheduler_engine: receipt.engine,
        accelerator_engine,
        accelerator_device,
        detected_cpu_isa: disc_os_ffi::simd_kernels::detected_cpu_isa(),
        fallback_used,
        fallback_reason,
        accelerated_bytes: accel_counters.accelerated_bytes.load(Ordering::Relaxed),
        host_device_transfers: accel_counters.host_device_transfers.load(Ordering::Relaxed),
        elapsed_us: start_time.elapsed().as_micros() as u64,
        color_profile_label,
        color_source,
        colour_profile,
        tone_mapping,
        frames,
        bytes,
    })
}

/// Preflights the destination directory and every planned frame path before
/// creating directories or writing any output file.
fn preflight_overwrite(output: &Path, jobs: &[FrameJob], overwrite: bool) -> Result<(), String> {
    if let Ok(meta) = std::fs::metadata(output) {
        if !meta.is_dir() {
            return Err(format!(
                "{OPERATION_NAME}: output path {} is not a directory",
                output.display()
            ));
        }
    } else if output.symlink_metadata().is_ok() {
        return Err(format!(
            "{OPERATION_NAME}: output path {} is not a directory",
            output.display()
        ));
    }
    if !overwrite && output.exists() {
        for job in jobs {
            if job.path.symlink_metadata().is_ok() {
                return Err(format!(
                    "{OPERATION_NAME}: refusing to overwrite existing output {} (set overwrite=true to replace existing files)",
                    job.path.display()
                ));
            }
        }
    }
    Ok(())
}

/// Writes one encoded frame, enforcing `create_new` when `overwrite` is false
/// so concurrent creation cannot silently overwrite an existing file.
fn write_frame_bytes(path: &Path, bytes: &[u8], overwrite: bool) -> Result<(), String> {
    if overwrite {
        std::fs::write(path, bytes).map_err(|error| format!("{}: {error}", path.display()))
    } else {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|error| {
                if error.kind() == std::io::ErrorKind::AlreadyExists {
                    format!(
                        "{OPERATION_NAME}: refusing to overwrite existing output {} (set overwrite=true to replace existing files)",
                        path.display()
                    )
                } else {
                    format!("{}: {error}", path.display())
                }
            })?;
        file.write_all(bytes)
            .map_err(|error| format!("{}: {error}", path.display()))
    }
}

/// Builds the planar picture from a decoded 16-bit RGB/RGBA frame using the
/// runtime-dispatched SIMD scaling & deinterleaving kernel with bit-exact scalar fallback.
fn build_picture_accel(
    picture: &disc_library::time_remap::Picture,
    source_alpha: bool,
    channels: usize,
    bit_depth: u32,
    quantisation: Option<u32>,
    accel: &AcceleratorPlan,
    counters: &AccelCounters,
) -> Picture {
    let width = picture.width() as usize;
    let height = picture.height() as usize;
    let pixels = picture.pixels();
    let alpha = if source_alpha && channels == 4 {
        Some(picture.alpha().map_or_else(
            || vec![0xffffu16; width * height],
            |plane| plane.to_vec(),
        ))
    } else {
        None
    };

    let mut rgb16 = Vec::with_capacity(pixels.len() * 3);
    for colour in pixels {
        rgb16.push(colour.r);
        rgb16.push(colour.g);
        rgb16.push(colour.b);
    }

    let mut planes = vec![vec![0u32; width * height]; channels];
    let backend = disc_os_ffi::simd_kernels::jxl_scale_deinterleave_rgb16(
        &rgb16,
        alpha.as_deref(),
        bit_depth,
        quantisation.unwrap_or(1),
        &mut planes,
        accel.allow_simd,
    );
    counters.record_simd(backend, (width * height * channels * 2) as u64);

    Picture {
        width,
        height,
        channels,
        bit_depth,
        planes,
        colour_profile: ColourProfile::srgb(),
        tone_mapping: ToneMapping::sdr_default(),
    }
}

/// Runs the operation.
pub fn operation(request: &Value) -> Result<Value, String> {
    let options = options_from_request(request)?;
    export(&options).map(|report| report.to_json())
}

