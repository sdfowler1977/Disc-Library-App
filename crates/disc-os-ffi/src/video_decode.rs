//! Hardware video decoding through the operating system's graphics video
//! decoder interface.
//!
//! The decoder is driven in process: platform graphics libraries are loaded at
//! run time and every call goes through the documented operating-system video
//! decoder COM interfaces. No external program is started and no third-party
//! decoder is linked into the product.
//!
//! The module answers four questions truthfully on every platform:
//!
//! * which compatible hardware graphics adapters exist and what decoder
//!   profiles each adapter offers,
//! * what current operating-system video-memory budget and process residency
//!   each adapter holds (`QueryVideoMemoryInfo`),
//! * whether a picture can be decoded into an NV12 or P010 surface,
//! * and, when the operating system cannot help, why it cannot.
//!
//! On a platform without a supported OS video decoder every entry point stays
//! available and reports the decoder as unavailable instead of pretending that
//! a picture was decoded.

/// A COM GUID laid out in the exact binary ABI expected by the operating system.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

impl Guid {
    /// Build a GUID from the canonical `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`
    /// form written as one 128-bit integer.
    pub const fn from_u128(value: u128) -> Self {
        Guid {
            data1: (value >> 96) as u32,
            data2: (value >> 80) as u16,
            data3: (value >> 64) as u16,
            data4: (value as u64).to_be_bytes(),
        }
    }

    /// The raw 16-byte little-endian COM representation of this GUID.
    pub fn to_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.data1.to_le_bytes());
        out[4..6].copy_from_slice(&self.data2.to_le_bytes());
        out[6..8].copy_from_slice(&self.data3.to_le_bytes());
        out[8..16].copy_from_slice(&self.data4);
        out
    }
}

/// The video codecs the hardware decoder can be asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VideoCodec {
    /// ITU-T H.264 / ISO 14496-10.
    H264,
    /// ITU-T H.265 / ISO 23008-2.
    Hevc,
    /// Alliance for Open Media AV1.
    Av1,
}

impl VideoCodec {
    /// The name the product uses for the codec.
    pub fn label(self) -> &'static str {
        match self {
            VideoCodec::H264 => "h264",
            VideoCodec::Hevc => "hevc",
            VideoCodec::Av1 => "av1",
        }
    }
}

/// The bit depth of the decoded pictures.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BitDepth {
    /// Eight bits per sample.
    Eight,
    /// Ten bits per sample, carried in sixteen-bit words.
    Ten,
}

impl BitDepth {
    /// The number of bits one sample carries.
    pub fn bits(self) -> u32 {
        match self {
            BitDepth::Eight => 8,
            BitDepth::Ten => 10,
        }
    }
}

/// The surface layout a decoded picture is written into.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PixelFormat {
    /// Eight-bit 4:2:0 with an interleaved chroma plane (`DXGI_FORMAT_NV12`).
    Nv12,
    /// Ten-bit 4:2:0 with an interleaved chroma plane (`DXGI_FORMAT_P010`),
    /// where each sample is MSB-aligned in a 16-bit word on the GPU surface
    /// and shifted to canonical LSB-aligned `0..=1023` values on planar readback.
    P010,
}

impl PixelFormat {
    /// The name the product uses for the layout.
    pub fn label(self) -> &'static str {
        match self {
            PixelFormat::Nv12 => "nv12",
            PixelFormat::P010 => "p010",
        }
    }

    /// The bit depth the layout carries.
    pub fn bit_depth(self) -> BitDepth {
        match self {
            PixelFormat::Nv12 => BitDepth::Eight,
            PixelFormat::P010 => BitDepth::Ten,
        }
    }
}

/// A decoder profile the operating system may offer for a codec.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DecoderProfile {
    /// The codec the profile decodes.
    pub codec: VideoCodec,
    /// The primary bit depth the profile carries.
    pub bit_depth: BitDepth,
    /// Whether the profile supports 8-bit 4:2:0 (`NV12`) output.
    pub supports_8bit: bool,
    /// Whether the profile supports 10-bit 4:2:0 (`P010`) output.
    pub supports_10bit: bool,
    /// The profile identifier the operating system uses.
    pub guid: Guid,
    /// A short name for the profile.
    pub label: &'static str,
}

impl DecoderProfile {
    /// Whether this profile carries the requested codec and bit depth.
    pub fn supports(&self, codec: VideoCodec, bit_depth: BitDepth) -> bool {
        if self.codec != codec {
            return false;
        }
        match bit_depth {
            BitDepth::Eight => self.supports_8bit,
            BitDepth::Ten => self.supports_10bit,
        }
    }
}

/// H.264 VLD without film grain technology.
pub const H264_VLD_NOFGT: Guid = Guid::from_u128(0x1b81be68_a0c7_11d3_b984_00c04f2e73c5);
/// H.264 VLD with film grain technology.
pub const H264_VLD_FGT: Guid = Guid::from_u128(0x1b81be69_a0c7_11d3_b984_00c04f2e73c5);
/// HEVC Main profile (8-bit 4:2:0).
pub const HEVC_VLD_MAIN: Guid = Guid::from_u128(0x5b11d51b_2f4c_4452_bcc3_09f2a1160cc0);
/// HEVC Main 10 profile (8/10-bit 4:2:0).
pub const HEVC_VLD_MAIN10: Guid = Guid::from_u128(0x107af0e0_ef1a_4d19_aba8_67a163073d13);
/// AV1 Profile 0 (Main: 8-bit and 10-bit 4:2:0).
pub const AV1_VLD_PROFILE0: Guid = Guid::from_u128(0xb8be4ccb_cf53_46ba_8d59_d6b8a6da5d2a);
/// AV1 Profile 1 (High: 8-bit and 10-bit 4:4:4).
pub const AV1_VLD_PROFILE1: Guid = Guid::from_u128(0x6936ff0f_45b1_4163_9cc1_646ef6946108);
/// AV1 Profile 2 (Professional: 8/10/12-bit 4:2:0, 4:2:2, and 4:4:4).
pub const AV1_VLD_PROFILE2: Guid = Guid::from_u128(0x0c5f2aa1_e541_4089_bb7b_98110a19d7c8);

/// Every decoder profile the product asks the operating system about.
pub fn decoder_profiles() -> &'static [DecoderProfile] {
    &PROFILES
}

static PROFILES: [DecoderProfile; 7] = [
    DecoderProfile {
        codec: VideoCodec::H264,
        bit_depth: BitDepth::Eight,
        supports_8bit: true,
        supports_10bit: false,
        guid: H264_VLD_NOFGT,
        label: "h264_vld_nofgt",
    },
    DecoderProfile {
        codec: VideoCodec::H264,
        bit_depth: BitDepth::Eight,
        supports_8bit: true,
        supports_10bit: false,
        guid: H264_VLD_FGT,
        label: "h264_vld_fgt",
    },
    DecoderProfile {
        codec: VideoCodec::Hevc,
        bit_depth: BitDepth::Eight,
        supports_8bit: true,
        supports_10bit: false,
        guid: HEVC_VLD_MAIN,
        label: "hevc_vld_main",
    },
    DecoderProfile {
        codec: VideoCodec::Hevc,
        bit_depth: BitDepth::Ten,
        supports_8bit: true,
        supports_10bit: true,
        guid: HEVC_VLD_MAIN10,
        label: "hevc_vld_main10",
    },
    // Under the AV1 specification, Profile 0 (Main) carries both 8-bit NV12
    // and 10-bit P010 4:2:0 streams.
    DecoderProfile {
        codec: VideoCodec::Av1,
        bit_depth: BitDepth::Eight,
        supports_8bit: true,
        supports_10bit: true,
        guid: AV1_VLD_PROFILE0,
        label: "av1_vld_profile0",
    },
    // AV1 Profile 1 is 4:4:4, not 4:2:0 NV12/P010.
    DecoderProfile {
        codec: VideoCodec::Av1,
        bit_depth: BitDepth::Ten,
        supports_8bit: false,
        supports_10bit: false,
        guid: AV1_VLD_PROFILE1,
        label: "av1_vld_profile1",
    },
    // AV1 Profile 2 supports 8/10/12-bit including 4:2:0 P010 fallback.
    DecoderProfile {
        codec: VideoCodec::Av1,
        bit_depth: BitDepth::Ten,
        supports_8bit: true,
        supports_10bit: true,
        guid: AV1_VLD_PROFILE2,
        label: "av1_vld_profile2",
    },
];

/// The profiles that can carry a given codec and 4:2:0 bit depth, best first.
pub fn profiles_for(codec: VideoCodec, bit_depth: BitDepth) -> Vec<&'static DecoderProfile> {
    PROFILES
        .iter()
        .filter(|profile| profile.supports(codec, bit_depth))
        .collect()
}

/// The part of a decoded picture the container shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CropRect {
    /// The first column of the picture that is shown.
    pub left: u32,
    /// The first row of the picture that is shown.
    pub top: u32,
    /// The width of the shown picture.
    pub width: u32,
    /// The height of the shown picture.
    pub height: u32,
}

/// The planes of one decoded picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Planes {
    /// Eight-bit 4:2:0 luma and chroma planes (`0..=255`).
    Eight {
        /// The luma plane.
        y: Vec<u8>,
        /// The blue difference chroma plane.
        u: Vec<u8>,
        /// The red difference chroma plane.
        v: Vec<u8>,
    },
    /// Ten-bit 4:2:0 luma and chroma planes, carried as canonical LSB-aligned
    /// 10-bit sample values (`0..=1023`) inside `u16` words.
    Ten {
        /// The luma plane.
        y: Vec<u16>,
        /// The blue difference chroma plane.
        u: Vec<u16>,
        /// The red difference chroma plane.
        v: Vec<u16>,
    },
}

/// One decoded picture in the product's planar form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanarFrame {
    /// The width of the shown picture.
    pub width: u32,
    /// The height of the shown picture.
    pub height: u32,
    /// The planes of the picture.
    pub planes: Planes,
}

impl PlanarFrame {
    /// The width of one luma row in samples (bytes for 8-bit, `u16` words for 10-bit).
    pub fn luma_stride(&self) -> usize {
        match &self.planes {
            Planes::Eight { y, .. } => y.len() / self.height.max(1) as usize,
            Planes::Ten { y, .. } => y.len() / self.height.max(1) as usize,
        }
    }

    /// Total byte size of the planar samples held in host memory.
    pub fn byte_len(&self) -> usize {
        match &self.planes {
            Planes::Eight { y, u, v } => y.len() + u.len() + v.len(),
            Planes::Ten { y, u, v } => (y.len() + u.len() + v.len()) * 2,
        }
    }
}

/// One buffer of compressed data handed to the hardware decoder.
///
/// The kinds mirror the compressed buffer types defined by the Direct3D 11
/// video decoder: picture parameters describe the picture, the inverse
/// quantization matrix supplies custom scaling lists, the bitstream holds
/// the compressed slices, and slice control locates each slice inside the
/// bitstream.
#[derive(Clone, Copy, Debug)]
pub struct DecoderBuffer<'a> {
    /// What the buffer holds.
    pub kind: BufferKind,
    /// The bytes of the buffer.
    pub payload: &'a [u8],
    /// Macroblock count reported in `D3D11_VIDEO_DECODER_BUFFER_DESC::NumMBsInBuffer`
    /// (zero for picture parameters and quantization matrices).
    pub num_mbs_in_buffer: u32,
}

impl<'a> DecoderBuffer<'a> {
    /// Construct a decoder buffer with `num_mbs_in_buffer = 0`.
    pub const fn new(kind: BufferKind, payload: &'a [u8]) -> Self {
        DecoderBuffer {
            kind,
            payload,
            num_mbs_in_buffer: 0,
        }
    }

    /// Construct a decoder buffer with an explicit macroblock count.
    pub const fn with_mbs(kind: BufferKind, payload: &'a [u8], num_mbs_in_buffer: u32) -> Self {
        DecoderBuffer {
            kind,
            payload,
            num_mbs_in_buffer,
        }
    }
}

/// The kind of a compressed buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BufferKind {
    /// The parameters of the picture being decoded.
    PictureParameters,
    /// The scaling matrices of the picture being decoded.
    InverseQuantizationMatrix,
    /// The compressed data of the picture being decoded.
    Bitstream,
    /// The place of every slice inside the bitstream.
    SliceControl,
}

/// What a decoder session is asked to produce.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DecodeRequest {
    /// The codec of the stream.
    pub codec: VideoCodec,
    /// The bit depth of the stream.
    pub bit_depth: BitDepth,
    /// The surface layout the picture is written into.
    pub pixel_format: PixelFormat,
    /// The coded width of the stream.
    pub coded_width: u32,
    /// The coded height of the stream.
    pub coded_height: u32,
    /// The part of the coded picture the container shows.
    pub crop: CropRect,
    /// How many pictures the session holds at once.
    ///
    /// The picture being decoded and the pictures it refers to need a place
    /// of their own, so the session keeps a texture array of surfaces and the
    /// caller selects which slice the picture is written into.
    pub surface_count: u32,
}

impl DecodeRequest {
    /// Check the structural invariants of the request before a device is opened.
    ///
    /// Dimension and surface-pool ceilings are intentionally NOT hardcoded here:
    /// they are validated against the selected adapter's actual Direct3D 11
    /// feature-level capabilities, hardware video decoder profile support, and
    /// active memory budget when the session opens.
    pub fn validate(&self) -> Result<(), String> {
        if self.coded_width == 0 || self.coded_height == 0 {
            return Err("hardware decoder needs a coded picture size".into());
        }
        if self.coded_width % 2 != 0 || self.coded_height % 2 != 0 {
            return Err("hardware decoder needs an even picture size".into());
        }
        if self.pixel_format.bit_depth() != self.bit_depth {
            return Err(format!(
                "{} cannot carry {} bit samples",
                self.pixel_format.label(),
                self.bit_depth.bits()
            ));
        }
        if profiles_for(self.codec, self.bit_depth).is_empty() {
            return Err(format!(
                "no {} {} bit decoder profile is known",
                self.codec.label(),
                self.bit_depth.bits()
            ));
        }
        let crop = self.crop;
        if crop.width == 0 || crop.height == 0 {
            return Err("hardware decoder needs a visible picture size".into());
        }
        if crop.left % 2 != 0 || crop.top % 2 != 0 {
            return Err("hardware decoder crop must start on an even sample".into());
        }
        if crop.width % 2 != 0 || crop.height % 2 != 0 {
            return Err("hardware decoder crop must hold whole chroma samples".into());
        }
        let crop_right = crop
            .left
            .checked_add(crop.width)
            .ok_or("hardware decoder crop overflows coded width")?;
        let crop_bottom = crop
            .top
            .checked_add(crop.height)
            .ok_or("hardware decoder crop overflows coded height")?;
        if crop_right > self.coded_width || crop_bottom > self.coded_height {
            return Err("hardware decoder crop leaves the coded picture".into());
        }
        if self.surface_count == 0 {
            return Err("hardware decoder needs at least one surface".into());
        }
        let bpp = match self.pixel_format {
            PixelFormat::Nv12 => 1u64,
            PixelFormat::P010 => 2u64,
        };
        let total_surfaces = u64::from(self.surface_count)
            .checked_add(1)
            .ok_or("hardware decoder surface count overflows")?;
        u64::from(self.coded_width)
            .checked_mul(u64::from(self.coded_height))
            .and_then(|pixels| pixels.checked_mul(bpp))
            .and_then(|plane| plane.checked_mul(3))
            .and_then(|bytes2| (bytes2 / 2).checked_mul(total_surfaces))
            .ok_or("hardware decoder surface pool byte size overflows")?;
        Ok(())
    }

    /// Bytes occupied by one coded 4:2:0 surface in the requested pixel format.
    pub fn single_surface_bytes(&self) -> u64 {
        let pixels = u64::from(self.coded_width).saturating_mul(u64::from(self.coded_height));
        match self.pixel_format {
            PixelFormat::Nv12 => pixels.saturating_mul(3) / 2,
            PixelFormat::P010 => pixels.saturating_mul(3),
        }
    }

    /// Nominal byte footprint of the decode surface array plus the staging
    /// readback texture (without driver pitch/tile alignment padding).
    pub fn surface_pool_bytes(&self) -> u64 {
        self.single_surface_bytes()
            .saturating_mul(u64::from(self.surface_count).saturating_add(1))
    }

    /// Driver-aligned byte footprint of the decode surface array plus the
    /// staging readback texture.
    ///
    /// Uses `measured_row_pitch` once a live staging map has reported the
    /// driver's exact row stride; before first map, applies conservative
    /// 256-byte row-pitch, 32-row tile-height, and 64 KiB allocation
    /// granularity matching graphics driver surface layouts.
    pub fn aligned_surface_pool_bytes(&self, measured_row_pitch: Option<u32>) -> u64 {
        let bpp = match self.pixel_format {
            PixelFormat::Nv12 => 1u64,
            PixelFormat::P010 => 2u64,
        };
        let min_row_bytes = u64::from(self.coded_width).saturating_mul(bpp);
        let row_pitch = match measured_row_pitch {
            Some(pitch) if u64::from(pitch) >= min_row_bytes => u64::from(pitch),
            _ => align_up_u64(min_row_bytes, 256),
        };
        let aligned_height = align_up_u64(u64::from(self.coded_height), 32);
        let one_surface = align_up_u64(
            row_pitch.saturating_mul(aligned_height.saturating_mul(3) / 2),
            64 * 1024,
        );
        one_surface.saturating_mul(u64::from(self.surface_count).saturating_add(1))
    }
}

fn align_up_u64(value: u64, align: u64) -> u64 {
    if align <= 1 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value.saturating_add(align - rem)
    }
}

/// Documented Direct3D 11 `Texture2D` resource limits `(max_dimension, max_array_size)`
/// for `feature_level` per Microsoft's Direct3D 11 Resource Limits specification:
///
/// - Feature Level 11_0 (`0xb000`) and higher: 16,384 x 16,384, up to 2,048 array slices
/// - Feature Level 10_0 / 10_1 (`0xa000`..`0xafff`): 8,192 x 8,192, up to 512 array slices
/// - Feature Level 9_3 (`0x9300`..`0x9fff`): 4,096 x 4,096, 1 array slice
/// - Feature Level 9_1 / 9_2 (`0x9100`..`0x92ff`): 2,048 x 2,048, 1 array slice
/// - Unknown / unavailable (`0`): `(0, 0)`
pub fn d3d11_texture2d_limits(feature_level: u32) -> (u32, u32) {
    if feature_level >= 0xb000 {
        (16_384, 2_048)
    } else if feature_level >= 0xa000 {
        (8_192, 512)
    } else if feature_level >= 0x9300 {
        (4_096, 1)
    } else if feature_level > 0 {
        (2_048, 1)
    } else {
        (0, 0)
    }
}

/// Compute surface dimensions padded in 16-pixel increments to accommodate a
/// known compressed bitstream size (`min_bitstream_bytes`) on drivers whose
/// per-frame D3D11VA bitstream buffer scales with `SampleWidth * SampleHeight * 3 / 2`.
///
/// Bounded by the selected adapter's actual `max_texture_dimension` rather than
/// any fixed software cap.
pub fn compute_bitstream_padded_dimensions(
    coded_width: u32,
    coded_height: u32,
    min_bitstream_bytes: usize,
    max_texture_dimension: u32,
) -> (u32, u32) {
    let mut base_width = coded_width;
    let mut base_height = coded_height;
    if min_bitstream_bytes == 0 || max_texture_dimension == 0 {
        return (base_width, base_height);
    }
    let max_dim = u64::from(max_texture_dimension);
    let target_bytes = min_bitstream_bytes as u64;
    let nominal_bs = u64::from(base_width)
        .saturating_mul(u64::from(base_height))
        .saturating_mul(3)
        / 2;
    if nominal_bs < target_bytes {
        let row_denom = (u64::from(base_width).saturating_mul(3)).max(1);
        let needed_h = target_bytes.saturating_mul(2).saturating_add(row_denom - 1) / row_denom;
        let aligned_h = align_up_u64(needed_h, 16);
        if aligned_h <= max_dim {
            base_height = base_height.max(aligned_h as u32);
        } else {
            let max_dim_3 = max_dim.saturating_mul(3).max(1);
            let scale_w = align_up_u64(
                target_bytes.saturating_mul(2).saturating_add(max_dim_3 - 1) / max_dim_3,
                16,
            )
            .min(max_dim);
            base_width = base_width.max(scale_w as u32);
            base_height = max_texture_dimension;
        }
    }
    (base_width, base_height)
}

/// Validate a decoder surface-pool allocation against the selected adapter's
/// feature-level `Texture2D` capabilities and active memory budget (`max_pool_bytes`).
pub fn validate_adapter_surface_allocation(
    coded_width: u32,
    coded_height: u32,
    surface_count: u32,
    feature_level: u32,
    aligned_pool_bytes: u64,
    max_pool_bytes: Option<u64>,
) -> Result<(), String> {
    let (max_dim, max_array) = d3d11_texture2d_limits(feature_level);
    if max_dim > 0 && (coded_width > max_dim || coded_height > max_dim) {
        return Err(format!(
            "hardware decoder picture size {coded_width}x{coded_height} exceeds selected adapter maximum texture dimension {max_dim} (feature level 0x{feature_level:04x})"
        ));
    }
    if max_array > 0 && surface_count > max_array {
        return Err(format!(
            "hardware decoder surface pool of {surface_count} surfaces exceeds selected adapter maximum texture array size {max_array} (feature level 0x{feature_level:04x})"
        ));
    }
    if let Some(limit) = max_pool_bytes {
        if aligned_pool_bytes > limit {
            return Err(format!(
                "hardware video decoder surface pool ({coded_width}x{coded_height} x {surface_count} surfaces, {aligned_pool_bytes} aligned bytes) exceeds adapter memory budget ({limit} bytes)"
            ));
        }
    }
    Ok(())
}

/// Live operating-system video-memory budget and process residency reported by
/// `IDXGIAdapter3::QueryVideoMemoryInfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VideoMemoryBudget {
    /// Current OS-assigned usable video-memory budget for this process in bytes.
    pub os_budget_bytes: u64,
    /// Current process video-memory usage in bytes.
    pub current_usage_bytes: u64,
    /// Remaining headroom within the current OS budget (`os_budget_bytes - current_usage_bytes`).
    pub available_bytes: u64,
    /// Video memory available for explicit OS reservation in bytes.
    pub available_for_reservation_bytes: u64,
    /// Video memory currently reserved by this process in bytes.
    pub current_reservation_bytes: u64,
    /// Non-local (shared) segment OS budget in bytes when reported.
    pub non_local_budget_bytes: u64,
    /// Non-local (shared) segment current process usage in bytes when reported.
    pub non_local_current_usage_bytes: u64,
    /// Whether `IDXGIAdapter3::QueryVideoMemoryInfo` returned a live OS budget.
    pub live_os_budget: bool,
}

impl VideoMemoryBudget {
    /// Current usable video-memory ceiling in bytes.
    ///
    /// Prefers the live OS-assigned `Budget` from `QueryVideoMemoryInfo`,
    /// falling back to static adapter descriptor totals only when the host OS
    /// or driver does not expose `IDXGIAdapter3`.
    pub fn usable_budget_bytes(
        &self,
        fallback_dedicated: u64,
        fallback_shared: u64,
        unified: bool,
    ) -> u64 {
        if self.live_os_budget {
            if self.os_budget_bytes > 0 {
                return self.os_budget_bytes;
            }
            if self.non_local_budget_bytes > 0 {
                return self.non_local_budget_bytes;
            }
        }
        if unified {
            fallback_shared.max(fallback_dedicated)
        } else {
            fallback_dedicated
        }
    }

    /// Current available headroom within the usable OS video-memory budget.
    pub fn usable_available_bytes(
        &self,
        fallback_dedicated: u64,
        fallback_shared: u64,
        unified: bool,
    ) -> u64 {
        if self.live_os_budget {
            if self.os_budget_bytes > 0 {
                return self.available_bytes;
            }
            if self.non_local_budget_bytes > 0 {
                return self
                    .non_local_budget_bytes
                    .saturating_sub(self.non_local_current_usage_bytes);
            }
        }
        self.usable_budget_bytes(fallback_dedicated, fallback_shared, unified)
    }

    /// Current process video-memory residency reported by the OS for the
    /// active segment (0 when the host did not report a live OS budget).
    pub fn usable_current_usage_bytes(&self) -> u64 {
        if !self.live_os_budget {
            return 0;
        }
        if self.os_budget_bytes > 0 {
            self.current_usage_bytes
        } else if self.non_local_budget_bytes > 0 {
            self.non_local_current_usage_bytes
        } else {
            0
        }
    }
}

/// Nominal, driver-aligned, and OS-measured residency footprint of an open
/// hardware decoder session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceFootprint {
    /// Nominal unaligned 4:2:0 surface array + staging byte count.
    pub nominal_bytes: u64,
    /// Driver pitch/tile/64 KiB aligned surface array + staging byte count.
    pub aligned_bytes: u64,
    /// Measured OS process video-memory usage delta (`CurrentUsage` after
    /// open/decode minus `CurrentUsage` before open).
    pub measured_os_residency_delta_bytes: u64,
    /// Latest measured OS process total video-memory usage in bytes.
    pub process_video_memory_usage_bytes: u64,
    /// Latest measured OS usable video-memory budget in bytes.
    pub os_video_memory_budget_bytes: u64,
    /// Live staging `RowPitch` in bytes once observed (0 before first readback).
    pub measured_row_pitch: u32,
}

impl SurfaceFootprint {
    /// Conservative reserved byte count accounting for both driver allocation
    /// granularity and live OS residency measurement.
    pub fn effective_reserved_bytes(&self) -> u64 {
        self.aligned_bytes
            .max(self.measured_os_residency_delta_bytes)
            .max(self.nominal_bytes)
    }
}

/// What the operating system offers for hardware video decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capabilities {
    /// Whether a hardware decoder could be opened.
    pub available: bool,
    /// Why the decoder is or is not available.
    pub reason: String,
    /// The name of the adapter the decoder runs on.
    pub adapter: String,
    /// Lowercase 16-hex-character graphics adapter LUID when available.
    pub adapter_luid: String,
    /// The graphics feature level of that adapter.
    pub feature_level: u32,
    /// Maximum Texture2D width/height supported by this adapter's feature level.
    pub max_texture_dimension: u32,
    /// Maximum Texture2D array slices supported by this adapter's feature level.
    pub max_texture_array_size: u32,
    /// Dedicated video memory reported by the adapter descriptor in bytes.
    pub dedicated_video_memory: u64,
    /// Shared system memory reported by the adapter descriptor in bytes.
    pub shared_system_memory: u64,
    /// Whether the adapter uses unified/coherent physical memory with the CPU.
    pub unified_memory: bool,
    /// Live OS video-memory budget and current process usage captured at probe time.
    pub video_memory: VideoMemoryBudget,
    /// The decoder profiles the adapter offers.
    pub profiles: Vec<ProfileSupport>,
}

/// One decoder profile the adapter offers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ProfileSupport {
    /// The profile the adapter offers.
    pub profile: DecoderProfile,
    /// Whether pictures can be written into an NV12 surface.
    pub nv12: bool,
    /// Whether pictures can be written into a P010 surface.
    pub p010: bool,
}

impl ProfileSupport {
    /// Whether this recognized profile supports at least one output pixel format
    /// that the product's decoder readback path can consume (`NV12` or `P010`).
    pub fn has_supported_output_format(&self) -> bool {
        self.nv12 || self.p010
    }

    /// Whether the profile can carry the requested codec, bit depth, and
    /// matching 4:2:0 output pixel format on this adapter.
    pub fn carries(&self, codec: VideoCodec, bit_depth: BitDepth) -> bool {
        if !self.profile.supports(codec, bit_depth) {
            return false;
        }
        match bit_depth {
            BitDepth::Eight => self.nv12,
            BitDepth::Ten => self.p010,
        }
    }
}

/// Derive `(available, reason)` from the recognized decoder profiles probed on
/// an adapter.
///
/// An adapter is reported `available` only when at least one recognized profile
/// supports at least one output pixel format (`NV12` or `P010`).
pub fn capabilities_availability(profiles: &[ProfileSupport]) -> (bool, String) {
    if profiles.is_empty() {
        return (
            false,
            "the adapter offers no video decoder profile".to_owned(),
        );
    }
    if profiles
        .iter()
        .any(ProfileSupport::has_supported_output_format)
    {
        (true, String::new())
    } else {
        (
            false,
            "the adapter offers no video decoder profile with NV12 or P010 output support"
                .to_owned(),
        )
    }
}

/// Validate a per-frame readback crop rectangle against an allocated 4:2:0
/// decoder surface of size `surface_width` x `surface_height`.
///
/// `left` and `top` must align to even 4:2:0 chroma sample origins, and the
/// visible rectangle (including the ceiling-rounded chroma extent for odd
/// AV1 frame dimensions) must stay within the allocated surface.
pub fn validate_readback_crop(
    crop: CropRect,
    surface_width: u32,
    surface_height: u32,
) -> Result<(), String> {
    if crop.width == 0 || crop.height == 0 {
        return Err("hardware decoder readback crop has no visible picture".into());
    }
    if crop.left % 2 != 0 || crop.top % 2 != 0 {
        return Err("hardware decoder readback crop must start on an even sample".into());
    }
    let crop_right = crop
        .left
        .checked_add(crop.width)
        .ok_or("hardware decoder readback crop overflows surface width")?;
    let crop_bottom = crop
        .top
        .checked_add(crop.height)
        .ok_or("hardware decoder readback crop overflows surface height")?;
    if crop_right > surface_width || crop_bottom > surface_height {
        return Err(format!(
            "hardware decoder readback crop ({}x{} at {},{}) leaves allocated surface ({surface_width}x{surface_height})",
            crop.width, crop.height, crop.left, crop.top
        ));
    }
    Ok(())
}

/// Ask the operating system what hardware video decoding the default adapter offers.
///
/// Call [`enumerate_adapters`] to inspect every compatible hardware adapter or
/// [`probe_adapter`] to inspect a specific pinned adapter LUID.
pub fn probe() -> Capabilities {
    use std::sync::OnceLock;
    static CACHED: OnceLock<Capabilities> = OnceLock::new();
    CACHED.get_or_init(|| platform::probe_adapter(None)).clone()
}

/// Enumerate every compatible hardware adapter on the host and probe its
/// supported video decoder profiles and live OS video-memory budget.
///
/// Software/WARP adapters are excluded so only genuine hardware video decode
/// adapters are returned.
pub fn enumerate_adapters() -> Vec<Capabilities> {
    platform::enumerate_adapters()
}

/// Query the live operating-system video-memory budget and current process
/// usage (`IDXGIAdapter3::QueryVideoMemoryInfo`) for `adapter_luid` (or the
/// default hardware adapter when `None`).
pub fn query_adapter_memory(adapter_luid: Option<&str>) -> Option<VideoMemoryBudget> {
    platform::query_adapter_memory(adapter_luid)
}

/// Ask the operating system what hardware video decoding a specific adapter offers.
///
/// Passing `None` queries the default hardware adapter. Passing `Some(luid)`
/// selects the adapter whose 16-hex-character LUID matches `luid`.
pub fn probe_adapter(adapter_luid: Option<&str>) -> Capabilities {
    match adapter_luid {
        None => probe(),
        Some(luid) => platform::probe_adapter(Some(luid)),
    }
}

/// An open hardware decoder session.
pub struct Decoder {
    inner: platform::Session,
}

impl Decoder {
    /// Open a decoder on the default hardware adapter.
    pub fn open(request: &DecodeRequest) -> Result<Self, String> {
        Self::open_on_adapter(request, None)
    }

    /// Open a decoder on the adapter identified by `adapter_luid` (or the
    /// default hardware adapter when `None`).
    pub fn open_on_adapter(
        request: &DecodeRequest,
        adapter_luid: Option<&str>,
    ) -> Result<Self, String> {
        Self::open_on_adapter_with_min_bitstream(request, adapter_luid, 0)
    }

    /// Open a decoder on `adapter_luid`, ensuring the allocated decoder
    /// surface dimensions are large enough for drivers whose compressed
    /// bitstream buffer scales with `SampleWidth * SampleHeight` to hold at
    /// least `min_bitstream_bytes` bytes.
    pub fn open_on_adapter_with_min_bitstream(
        request: &DecodeRequest,
        adapter_luid: Option<&str>,
        min_bitstream_bytes: usize,
    ) -> Result<Self, String> {
        Self::open_on_adapter_with_options(request, adapter_luid, min_bitstream_bytes, None)
    }

    /// Open a decoder on `adapter_luid`, validating requested and
    /// driver-adjusted surface dimensions and render-target buffer counts
    /// against the selected adapter's actual capabilities and optional active
    /// memory budget (`max_pool_bytes`; `None` when uncapped, e.g. YOLO mode).
    pub fn open_on_adapter_with_options(
        request: &DecodeRequest,
        adapter_luid: Option<&str>,
        min_bitstream_bytes: usize,
        max_pool_bytes: Option<u64>,
    ) -> Result<Self, String> {
        request.validate()?;
        platform::Session::open_with_options(
            request,
            adapter_luid,
            min_bitstream_bytes,
            max_pool_bytes,
        )
        .map(|inner| Decoder { inner })
    }

    /// Decode one access unit into the planar form the product uses, cropping
    /// to the session's default `request.crop`.
    pub fn decode(
        &mut self,
        surface: u32,
        buffers: &[DecoderBuffer<'_>],
    ) -> Result<PlanarFrame, String> {
        let crop = self.inner.request().crop;
        self.decode_with_crop(surface, buffers, crop)
    }

    /// Decode one access unit into the planar form the product uses, reading
    /// back the explicit per-frame visible `crop` rectangle inside the
    /// session's allocated surface.
    ///
    /// Dynamic-resolution codecs such as AV1 allocate surfaces at the sequence
    /// maximum size while individual frames (via `frame_size_override_flag` or
    /// super-resolution) output smaller visible dimensions.
    pub fn decode_with_crop(
        &mut self,
        surface: u32,
        buffers: &[DecoderBuffer<'_>],
        crop: CropRect,
    ) -> Result<PlanarFrame, String> {
        if buffers.is_empty() {
            return Err("hardware decoder needs at least one buffer".into());
        }
        let bitstream = buffers
            .iter()
            .find(|buffer| buffer.kind == BufferKind::Bitstream)
            .ok_or("hardware decoder needs the compressed data")?;
        if bitstream.payload.is_empty() {
            return Err("hardware decoder received empty compressed data".into());
        }
        for buffer in buffers {
            if buffer.kind != BufferKind::Bitstream && buffer.payload.is_empty() {
                return Err(format!(
                    "hardware decoder received an empty {:?} buffer",
                    buffer.kind
                ));
            }
        }
        let (surf_w, surf_h) = self.inner.surface_dimensions();
        validate_readback_crop(crop, surf_w, surf_h)?;
        self.inner.decode_with_crop(surface, buffers, crop)
    }

    /// Decode one access unit into GPU decoder surface `surface` without
    /// staging readback (used to populate a hardware DPB reference slice in
    /// the VPU's native internal surface layout).
    pub fn decode_to_surface(
        &mut self,
        surface: u32,
        buffers: &[DecoderBuffer<'_>],
    ) -> Result<(), String> {
        if buffers.is_empty() {
            return Err("hardware decoder needs at least one buffer".into());
        }
        let bitstream = buffers
            .iter()
            .find(|buffer| buffer.kind == BufferKind::Bitstream)
            .ok_or("hardware decoder needs the compressed data")?;
        if bitstream.payload.is_empty() {
            return Err("hardware decoder received empty compressed data".into());
        }
        for buffer in buffers {
            if buffer.kind != BufferKind::Bitstream && buffer.payload.is_empty() {
                return Err(format!(
                    "hardware decoder received an empty {:?} buffer",
                    buffer.kind
                ));
            }
        }
        self.inner.decode_to_surface(surface, buffers)
    }

    /// Upload planar YUV samples into a decoder reference surface array slice
    /// (for example, post-superres reference pictures when the driver's hardware
    /// decoder decodes coded planes without in-loop super-resolution scaling).
    pub fn write_surface(&mut self, surface: u32, frame: &PlanarFrame) -> Result<(), String> {
        let (surf_w, surf_h) = self.inner.surface_dimensions();
        if frame.width == 0 || frame.height == 0 {
            return Err(
                "hardware decoder surface write requires non-empty frame dimensions".into(),
            );
        }
        if frame.width > surf_w || frame.height > surf_h {
            return Err(format!(
                "hardware decoder surface write ({}x{}) exceeds allocated surface ({surf_w}x{surf_h})",
                frame.width, frame.height
            ));
        }
        self.inner.write_surface(surface, frame)
    }

    /// The request the session was opened for (with `surface_count` raised to
    /// the driver's minimum render-target count when required).
    pub fn request(&self) -> &DecodeRequest {
        self.inner.request()
    }

    /// The actual number of surfaces allocated in the decoder texture array.
    pub fn surface_count(&self) -> u32 {
        self.inner.request().surface_count
    }

    /// The allocated GPU texture width and height in pixels (at least the
    /// stream's coded dimensions, padded when required by driver minimums or
    /// compressed bitstream buffer sizing).
    pub fn surface_dimensions(&self) -> (u32, u32) {
        self.inner.surface_dimensions()
    }

    /// The adapter description reported by the open device.
    pub fn adapter(&self) -> &str {
        self.inner.adapter()
    }

    /// Lowercase 16-hex-character LUID of the open adapter.
    pub fn adapter_luid(&self) -> &str {
        self.inner.adapter_luid()
    }

    /// Whether the open device uses unified/coherent physical memory.
    pub fn unified_memory(&self) -> bool {
        self.inner.unified_memory()
    }

    /// Dedicated video memory reported by the open adapter in bytes.
    pub fn dedicated_video_memory(&self) -> u64 {
        self.inner.dedicated_video_memory()
    }

    /// Shared system memory reported by the open adapter in bytes.
    pub fn shared_system_memory(&self) -> u64 {
        self.inner.shared_system_memory()
    }

    /// Query the live OS video-memory budget and current process usage for the
    /// open session's adapter.
    pub fn query_video_memory(&self) -> VideoMemoryBudget {
        self.inner.query_video_memory()
    }

    /// Nominal, driver-aligned, and OS-measured residency footprint of this
    /// open decoder session.
    pub fn surface_footprint(&self) -> SurfaceFootprint {
        self.inner.surface_footprint()
    }
}

/// Turn an NV12 surface into planar 8-bit luma and chroma planes.
///
/// `stride` is the row pitch in bytes chosen by the driver, `coded_height` is
/// the full coded surface height in luma rows (where the interleaved UV plane
/// starts at byte offset `stride * coded_height`), and `crop` names the visible
/// rectangle inside the coded picture.
pub fn planar_from_nv12(
    surface: &[u8],
    stride: usize,
    coded_height: u32,
    crop: CropRect,
) -> Result<Planes, String> {
    let coded_h = coded_height as usize;
    let left = crop.left as usize;
    let top = crop.top as usize;
    let width = crop.width as usize;
    let height = crop.height as usize;
    if coded_h == 0 || coded_h % 2 != 0 {
        return Err("nv12 surface needs a positive even coded height".into());
    }
    if width == 0 || height == 0 {
        return Err("nv12 surface has no visible picture".into());
    }
    if left % 2 != 0 || top % 2 != 0 {
        return Err("nv12 crop must align to 4:2:0 chroma samples".into());
    }
    let chroma_w = width.div_ceil(2);
    let chroma_h = height.div_ceil(2);
    let chroma_row_bytes = chroma_w.checked_mul(2).ok_or("nv12 crop overflows")?;
    let right = left.checked_add(width).ok_or("nv12 crop overflows")?;
    let chroma_right = left
        .checked_add(chroma_row_bytes)
        .ok_or("nv12 crop overflows")?;
    let bottom = top.checked_add(height).ok_or("nv12 crop overflows")?;
    let chroma_bottom = (top / 2)
        .checked_add(chroma_h)
        .ok_or("nv12 crop overflows")?;
    if right > stride || chroma_right > stride {
        return Err("nv12 crop exceeds surface row stride".into());
    }
    if bottom > coded_h || chroma_bottom > coded_h / 2 {
        return Err("nv12 crop exceeds coded surface height".into());
    }
    let chroma_base = stride
        .checked_mul(coded_h)
        .ok_or("nv12 surface size overflows")?;
    let chroma_total = stride
        .checked_mul(coded_h / 2)
        .ok_or("nv12 surface size overflows")?;
    let needed = chroma_base
        .checked_add(chroma_total)
        .ok_or("nv12 surface size overflows")?;
    if surface.len() < needed {
        return Err("nv12 surface is shorter than its coded rows".into());
    }

    let mut y = Vec::with_capacity(width * height);
    for row in 0..height {
        let start = (top + row) * stride + left;
        y.extend_from_slice(&surface[start..start + width]);
    }
    let mut u = Vec::with_capacity(chroma_w * chroma_h);
    let mut v = Vec::with_capacity(chroma_w * chroma_h);
    for row in 0..chroma_h {
        let start = chroma_base + (top / 2 + row) * stride + left;
        let line = &surface[start..start + chroma_row_bytes];
        for pair in line.chunks_exact(2) {
            u.push(pair[0]);
            v.push(pair[1]);
        }
    }
    Ok(Planes::Eight { y, u, v })
}

/// Turn a DXGI P010 surface into planar 10-bit luma and chroma planes.
///
/// `stride` is the row pitch in bytes chosen by the driver, `coded_height` is
/// the full coded surface height in luma rows (where the interleaved UV plane
/// starts at byte offset `stride * coded_height`), and `crop` names the visible
/// rectangle inside the coded picture.
///
/// DXGI `P010` stores each 10-bit sample MSB-aligned in bits `15..6` of a
/// little-endian `u16`; each sample is shifted right by 6 bits so the returned
/// [`Planes::Ten`] buffers hold canonical LSB-aligned 10-bit values in `0..=1023`.
pub fn planar_from_p010(
    surface: &[u8],
    stride: usize,
    coded_height: u32,
    crop: CropRect,
) -> Result<Planes, String> {
    let coded_h = coded_height as usize;
    let left = crop.left as usize;
    let top = crop.top as usize;
    let width = crop.width as usize;
    let height = crop.height as usize;
    if coded_h == 0 || coded_h % 2 != 0 {
        return Err("p010 surface needs a positive even coded height".into());
    }
    if width == 0 || height == 0 {
        return Err("p010 surface has no visible picture".into());
    }
    if left % 2 != 0 || top % 2 != 0 {
        return Err("p010 crop must align to 4:2:0 chroma samples".into());
    }
    let chroma_w = width.div_ceil(2);
    let chroma_h = height.div_ceil(2);
    let left_bytes = left.checked_mul(2).ok_or("p010 crop overflows")?;
    let row_bytes = width.checked_mul(2).ok_or("p010 crop overflows")?;
    let chroma_row_bytes = chroma_w.checked_mul(4).ok_or("p010 crop overflows")?;
    let right_bytes = left_bytes
        .checked_add(row_bytes)
        .ok_or("p010 crop overflows")?;
    let chroma_right_bytes = left_bytes
        .checked_add(chroma_row_bytes)
        .ok_or("p010 crop overflows")?;
    let bottom = top.checked_add(height).ok_or("p010 crop overflows")?;
    let chroma_bottom = (top / 2)
        .checked_add(chroma_h)
        .ok_or("p010 crop overflows")?;
    if right_bytes > stride || chroma_right_bytes > stride {
        return Err("p010 crop exceeds surface row stride".into());
    }
    if bottom > coded_h || chroma_bottom > coded_h / 2 {
        return Err("p010 crop exceeds coded surface height".into());
    }
    let chroma_base = stride
        .checked_mul(coded_h)
        .ok_or("p010 surface size overflows")?;
    let chroma_total = stride
        .checked_mul(coded_h / 2)
        .ok_or("p010 surface size overflows")?;
    let needed = chroma_base
        .checked_add(chroma_total)
        .ok_or("p010 surface size overflows")?;
    if surface.len() < needed {
        return Err("p010 surface is shorter than its coded rows".into());
    }

    let mut y = Vec::with_capacity(width * height);
    for row in 0..height {
        let start = (top + row) * stride + left_bytes;
        let line = &surface[start..start + row_bytes];
        for word in line.chunks_exact(2) {
            y.push(u16::from_le_bytes([word[0], word[1]]) >> 6);
        }
    }
    let mut u = Vec::with_capacity(chroma_w * chroma_h);
    let mut v = Vec::with_capacity(chroma_w * chroma_h);
    for row in 0..chroma_h {
        let start = chroma_base + (top / 2 + row) * stride + left_bytes;
        let line = &surface[start..start + chroma_row_bytes];
        for pair in line.chunks_exact(4) {
            u.push(u16::from_le_bytes([pair[0], pair[1]]) >> 6);
            v.push(u16::from_le_bytes([pair[2], pair[3]]) >> 6);
        }
    }
    Ok(Planes::Ten { y, u, v })
}

/// Pack 8-bit 4:2:0 planar samples into a DXGI NV12 staging surface, replicating
/// edge samples into any padding beyond `frame.width x frame.height`.
pub fn pack_nv12_from_planar(
    frame: &PlanarFrame,
    dst: &mut [u8],
    stride: usize,
    surface_width: u32,
    surface_height: u32,
) -> Result<(), String> {
    let Planes::Eight { y, u, v } = &frame.planes else {
        return Err("nv12 surface write requires 8-bit planar samples".into());
    };
    let fw = frame.width as usize;
    let fh = frame.height as usize;
    let sw = surface_width as usize;
    let sh = surface_height as usize;
    if fw == 0 || fh == 0 || sw == 0 || sh == 0 || sh % 2 != 0 || sw % 2 != 0 {
        return Err("nv12 surface write requires positive even surface dimensions".into());
    }
    if fw > sw || fh > sh || sw > stride {
        return Err("nv12 surface write exceeds allocated surface bounds".into());
    }
    let fcw = fw.div_ceil(2);
    let fch = fh.div_ceil(2);
    if y.len() < fw * fh || u.len() < fcw * fch || v.len() < fcw * fch {
        return Err("nv12 surface write received truncated planar buffers".into());
    }
    let chroma_base = stride
        .checked_mul(sh)
        .ok_or("nv12 surface size overflows")?;
    let needed = chroma_base
        .checked_add(
            stride
                .checked_mul(sh / 2)
                .ok_or("nv12 surface size overflows")?,
        )
        .ok_or("nv12 surface size overflows")?;
    if dst.len() < needed {
        return Err("nv12 destination buffer is shorter than its coded rows".into());
    }
    for row in 0..sh {
        let src_row = row.min(fh - 1);
        let src = &y[src_row * fw..src_row * fw + fw];
        let dst_off = row * stride;
        dst[dst_off..dst_off + fw].copy_from_slice(src);
        let edge = src[fw - 1];
        dst[dst_off + fw..dst_off + sw].fill(edge);
    }
    let scw = sw / 2;
    let sch = sh / 2;
    for row in 0..sch {
        let src_row = row.min(fch - 1);
        let dst_row = chroma_base + row * stride;
        for col in 0..scw {
            let src_col = col.min(fcw - 1);
            let idx = src_row * fcw + src_col;
            dst[dst_row + col * 2] = u[idx];
            dst[dst_row + col * 2 + 1] = v[idx];
        }
    }
    Ok(())
}

/// Pack LSB-aligned 10-bit 4:2:0 planar samples into a DXGI P010 staging surface
/// (MSB-aligned in `u16`, shifted left by 6), replicating edge samples into padding.
pub fn pack_p010_from_planar(
    frame: &PlanarFrame,
    dst: &mut [u8],
    stride: usize,
    surface_width: u32,
    surface_height: u32,
) -> Result<(), String> {
    let Planes::Ten { y, u, v } = &frame.planes else {
        return Err("p010 surface write requires 10-bit planar samples".into());
    };
    let fw = frame.width as usize;
    let fh = frame.height as usize;
    let sw = surface_width as usize;
    let sh = surface_height as usize;
    if fw == 0 || fh == 0 || sw == 0 || sh == 0 || sh % 2 != 0 || sw % 2 != 0 {
        return Err("p010 surface write requires positive even surface dimensions".into());
    }
    if fw > sw || fh > sh || sw.saturating_mul(2) > stride {
        return Err("p010 surface write exceeds allocated surface bounds".into());
    }
    let fcw = fw.div_ceil(2);
    let fch = fh.div_ceil(2);
    if y.len() < fw * fh || u.len() < fcw * fch || v.len() < fcw * fch {
        return Err("p010 surface write received truncated planar buffers".into());
    }
    let chroma_base = stride
        .checked_mul(sh)
        .ok_or("p010 surface size overflows")?;
    let needed = chroma_base
        .checked_add(
            stride
                .checked_mul(sh / 2)
                .ok_or("p010 surface size overflows")?,
        )
        .ok_or("p010 surface size overflows")?;
    if dst.len() < needed {
        return Err("p010 destination buffer is shorter than its coded rows".into());
    }
    for row in 0..sh {
        let src_row = row.min(fh - 1);
        let src = &y[src_row * fw..src_row * fw + fw];
        let dst_off = row * stride;
        for col in 0..sw {
            let sample = src[col.min(fw - 1)].min(1023) << 6;
            let bytes = sample.to_le_bytes();
            dst[dst_off + col * 2] = bytes[0];
            dst[dst_off + col * 2 + 1] = bytes[1];
        }
    }
    let scw = sw / 2;
    let sch = sh / 2;
    for row in 0..sch {
        let src_row = row.min(fch - 1);
        let dst_row = chroma_base + row * stride;
        for col in 0..scw {
            let src_col = col.min(fcw - 1);
            let idx = src_row * fcw + src_col;
            let ub = (u[idx].min(1023) << 6).to_le_bytes();
            let vb = (v[idx].min(1023) << 6).to_le_bytes();
            let off = dst_row + col * 4;
            dst[off] = ub[0];
            dst[off + 1] = ub[1];
            dst[off + 2] = vb[0];
            dst[off + 3] = vb[1];
        }
    }
    Ok(())
}

/// The operating system side of the decoder on Direct3D 11 hosts.
#[cfg(target_os = "windows")]
mod platform {
    use super::*;
    use std::ffi::c_void;

    type P = *mut c_void;
    type CP = *const c_void;

    // Direct3D 11 and DXGI entry points are opened at run time so a host
    // without the graphics stack still starts and reports the decoder missing.
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: P, flags: u32) -> P;
        fn LoadLibraryW(name: *const u16) -> P;
        fn GetProcAddress(module: P, name: *const u8) -> P;
        fn FreeLibrary(module: P) -> i32;
    }

    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0800;

    struct Library {
        handle: P,
    }

    impl Library {
        fn open(name: &str) -> Option<Library> {
            let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
            // SAFETY: `wide` is NUL-terminated. Prefer System32 loading to
            // avoid current-directory DLL substitution, falling back to the
            // standard loader when needed.
            let mut handle = unsafe {
                LoadLibraryExW(
                    wide.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            };
            if handle.is_null() {
                handle = unsafe { LoadLibraryW(wide.as_ptr()) };
            }
            (!handle.is_null()).then_some(Library { handle })
        }

        fn address(&self, name: &str) -> Option<P> {
            let mut bytes = name.as_bytes().to_vec();
            bytes.push(0);
            // SAFETY: `bytes` is NUL-terminated and `self.handle` is a live
            // module returned by LoadLibrary*.
            let address = unsafe { GetProcAddress(self.handle, bytes.as_ptr()) };
            (!address.is_null()).then_some(address)
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: `self.handle` was returned by LoadLibrary* and is freed once.
            unsafe { FreeLibrary(self.handle) };
        }
    }

    type FnCreateDevice = unsafe extern "system" fn(
        P,
        u32,
        P,
        u32,
        *const u32,
        u32,
        u32,
        *mut P,
        *mut u32,
        *mut P,
    ) -> i32;

    const D3D_DRIVER_TYPE_UNKNOWN: u32 = 0;
    const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
    const D3D11_SDK_VERSION: u32 = 7;
    const D3D11_CREATE_DEVICE_BGRA_SUPPORT: u32 = 0x0020;
    const D3D11_CREATE_DEVICE_VIDEO_SUPPORT: u32 = 0x0800;
    const FEATURE_LEVELS: [u32; 5] = [0xb100, 0xb000, 0xa100, 0xa000, 0x9100];
    const D3D11_USAGE_DEFAULT: u32 = 0;
    const D3D11_USAGE_STAGING: u32 = 3;
    const D3D11_BIND_DECODER: u32 = 0x200;
    const D3D11_CPU_ACCESS_WRITE: u32 = 0x10000;
    const D3D11_CPU_ACCESS_READ: u32 = 0x20000;
    const D3D11_MAP_READ: u32 = 1;
    const D3D11_MAP_WRITE: u32 = 2;
    const D3D11_FEATURE_D3D11_OPTIONS2: u32 = 14;
    const DXGI_FORMAT_NV12: u32 = 0x67;
    const DXGI_FORMAT_P010: u32 = 0x68;
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
    const DXGI_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;
    const DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL: u32 = 1;
    const DXGI_ERROR_NOT_FOUND: i32 = 0x887A_0002u32 as i32;
    const DXGI_ERROR_WAS_STILL_DRAWING: i32 = 0x887A_000Au32 as i32;
    const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
    const E_PENDING: i32 = 0x8000_000Au32 as i32;
    const VDOV_DIMENSION_TEXTURE2D: u32 = 1;
    const BUFFER_PICTURE_PARAMETERS: u32 = 0;
    const BUFFER_INVERSE_QUANTIZATION_MATRIX: u32 = 4;
    const BUFFER_SLICE_CONTROL: u32 = 5;
    const BUFFER_BITSTREAM: u32 = 6;

    pub(super) const IID_ID3D11_VIDEO_DEVICE: Guid =
        Guid::from_u128(0x10ec4d5b_975a_4689_b9e4_d0aac30fe333);
    pub(super) const IID_ID3D11_VIDEO_CONTEXT: Guid =
        Guid::from_u128(0x61f21c45_3c0e_4a74_9cea_67100d9ad5e4);
    const IID_IDXGIDEVICE: Guid = Guid::from_u128(0x54ec77fa_1377_44e6_8c32_88fd5f44c84c);
    const IID_IDXGIFACTORY1: Guid = Guid::from_u128(0x770aae78_f26f_4dba_a829_253c83d1b387);
    pub(super) const IID_IDXGIADAPTER3: Guid =
        Guid::from_u128(0x645967a4_1392_4310_a798_8053ce3e93fd);
    const IID_ID3D10_MULTITHREAD: Guid = Guid::from_u128(0x9b7e4e00_342c_4106_a19f_4f2704f689f0);

    /// `DXGI_QUERY_VIDEO_MEMORY_INFO` populated by `IDXGIAdapter3::QueryVideoMemoryInfo`.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct QueryVideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    /// A Direct3D 11 texture description (`D3D11_TEXTURE2D_DESC`).
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct TextureDesc {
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

    /// Mapped subresource descriptor (`D3D11_MAPPED_SUBRESOURCE`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MappedSubresource {
        data: P,
        row_pitch: u32,
        depth_pitch: u32,
    }

    impl Default for MappedSubresource {
        fn default() -> Self {
            MappedSubresource {
                data: std::ptr::null_mut(),
                row_pitch: 0,
                depth_pitch: 0,
            }
        }
    }

    /// Feature data for `D3D11_FEATURE_D3D11_OPTIONS2`.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FeatureOptions2 {
        ps_specified_stencil_ref_supported: i32,
        typed_uav_load_additional_formats: i32,
        rovs_supported: i32,
        conservative_rasterization_tier: u32,
        tiled_resources_tier: u32,
        map_on_default_textures: i32,
        standard_swizzle: i32,
        unified_memory_architecture: i32,
    }

    /// The description of a video decoder (`D3D11_VIDEO_DECODER_DESC`).
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DecoderDesc {
        guid: Guid,
        sample_width: u32,
        sample_height: u32,
        output_format: u32,
    }

    /// The configuration of a video decoder (`D3D11_VIDEO_DECODER_CONFIG`).
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct DecoderConfig {
        bitstream_encryption: Guid,
        mbcontrol_encryption: Guid,
        residdiff_encryption: Guid,
        bitstream_raw: u32,
        mbcontrol_raster_order: u32,
        residdiff_host: u32,
        spatial_resid8: u32,
        resid8_subtraction: u32,
        spatial_host8or9_clipping: u32,
        spatial_resid_interleaved: u32,
        intra_resid_unsigned: u32,
        residdiff_accelerator: u32,
        host_inverse_scan: u32,
        specific_idct: u32,
        grouped_coefs: u32,
        min_render_target_buffers: u16,
        decoder_specific: u16,
    }

    /// The description of the surface a decoder writes into (`D3D11_VIDEO_DECODER_OUTPUT_VIEW_DESC`).
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct OutputViewDesc {
        decode_profile: Guid,
        view_dimension: u32,
        array_slice: u32,
    }

    /// One compressed buffer handed to the decoder (`D3D11_VIDEO_DECODER_BUFFER_DESC`).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BufferDesc {
        buffer_type: u32,
        buffer_index: u32,
        data_offset: u32,
        data_size: u32,
        first_mb_address: u32,
        num_mbs_in_buffer: u32,
        width: u32,
        height: u32,
        stride: u32,
        reserved_bits: u32,
        iv: P,
        iv_size: u32,
        partial_encryption: i32,
        encrypted_beginning: u32,
        encrypted_skip: u32,
        encrypted_pattern: u32,
    }

    /// `DXGI_ADAPTER_DESC` returned by `IDXGIAdapter::GetDesc` (vtable slot 8).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AdapterDesc {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        luid: [u8; 8],
    }

    impl Default for AdapterDesc {
        fn default() -> Self {
            AdapterDesc {
                description: [0; 128],
                vendor_id: 0,
                device_id: 0,
                sub_sys_id: 0,
                revision: 0,
                dedicated_video_memory: 0,
                dedicated_system_memory: 0,
                shared_system_memory: 0,
                luid: [0; 8],
            }
        }
    }

    /// `DXGI_ADAPTER_DESC1` returned by `IDXGIAdapter1::GetDesc1` (vtable slot 10).
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        luid: [u8; 8],
        flags: u32,
    }

    impl Default for AdapterDesc1 {
        fn default() -> Self {
            AdapterDesc1 {
                description: [0; 128],
                vendor_id: 0,
                device_id: 0,
                sub_sys_id: 0,
                revision: 0,
                dedicated_video_memory: 0,
                dedicated_system_memory: 0,
                shared_system_memory: 0,
                luid: [0; 8],
                flags: 0,
            }
        }
    }

    /// A live COM object released via `IUnknown::Release` on drop.
    struct Object(P);

    impl Drop for Object {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: the pointer is a live COM object and vtable slot 2 is Release.
                unsafe {
                    let table = *self.0.cast::<*const P>();
                    let release: unsafe extern "system" fn(P) -> u32 =
                        std::mem::transmute(*table.add(2));
                    release(self.0);
                }
            }
        }
    }

    macro_rules! call {
        ($object:expr, $slot:expr $(, $ty:ty => $arg:expr)*) => {{
            // SAFETY: the caller passes a live COM interface and matching vtable slot/ABI.
            unsafe {
                let table = *($object.0.cast::<*const P>());
                let call: unsafe extern "system" fn(P $(, $ty)*) -> i32 =
                    std::mem::transmute(*table.add($slot));
                call($object.0 $(, $arg)*)
            }
        }};
    }

    macro_rules! call_void {
        ($object:expr, $slot:expr $(, $ty:ty => $arg:expr)*) => {{
            // SAFETY: the caller passes a live COM interface and matching vtable slot/ABI.
            unsafe {
                let table = *($object.0.cast::<*const P>());
                let call: unsafe extern "system" fn(P $(, $ty)*) =
                    std::mem::transmute(*table.add($slot));
                call($object.0 $(, $arg)*)
            }
        }};
    }

    /// RAII guard that guarantees `ID3D11DeviceContext::Unmap` runs on exit.
    struct MappedGuard<'a> {
        context: &'a Object,
        resource: &'a Object,
    }

    impl Drop for MappedGuard<'_> {
        fn drop(&mut self) {
            // SAFETY: `self.resource` is currently mapped at subresource 0 on `self.context`.
            call_void!(self.context, 15, P => self.resource.0, u32 => 0u32);
        }
    }

    struct AdapterMetadata {
        name: String,
        luid: String,
        dedicated_video_memory: u64,
        shared_system_memory: u64,
        video_memory: VideoMemoryBudget,
        adapter3: Option<Object>,
    }

    /// RAII bundle keeping `dxgi.dll` mapped until `IDXGIFactory1` is released.
    /// Field drop order is significant: `factory` MUST drop before `dxgi`.
    struct DxgiFactory {
        factory: Object,
        dxgi: Library,
    }

    /// RAII bundle keeping `dxgi.dll` mapped until `IDXGIAdapter1` is released.
    /// Field drop order is significant: `adapter` MUST drop before `_dxgi`.
    struct PinnedAdapter {
        adapter: Object,
        _dxgi: Library,
    }

    /// A Direct3D 11 device with its immediate context.
    ///
    /// Field drop order is significant: COM objects (`adapter3`, `context`,
    /// `device`) are dropped before `_dxgi` and `_d3d11` call `FreeLibrary`.
    struct Device {
        adapter3: Option<Object>,
        context: Object,
        device: Object,
        adapter: String,
        adapter_luid: String,
        feature_level: u32,
        dedicated_video_memory: u64,
        shared_system_memory: u64,
        unified_memory: bool,
        video_memory: VideoMemoryBudget,
        _dxgi: Option<Library>,
        _d3d11: Library,
    }

    impl Device {
        fn open(target_luid: Option<&str>) -> Result<Device, String> {
            let d3d11 =
                Library::open("d3d11.dll").ok_or("the Direct3D 11 library is not installed")?;
            let address = d3d11
                .address("D3D11CreateDevice")
                .ok_or("the Direct3D 11 library has no device entry point")?;
            // SAFETY: `D3D11CreateDevice` matches `FnCreateDevice`.
            let create_device: FnCreateDevice = unsafe { std::mem::transmute(address) };

            let dxgi_lib = Library::open("dxgi.dll");
            let pinned_adapter = match target_luid {
                Some(luid) => Some(find_adapter_by_luid(luid)?),
                None => None,
            };
            let adapter_ptr = pinned_adapter
                .as_ref()
                .map_or(std::ptr::null_mut(), |pinned| pinned.adapter.0);
            let driver_type = if pinned_adapter.is_some() {
                D3D_DRIVER_TYPE_UNKNOWN
            } else {
                D3D_DRIVER_TYPE_HARDWARE
            };

            let flag_attempts = [
                D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
                0,
            ];
            let mut created = None;
            let mut last_hr = 0i32;
            for flags in flag_attempts {
                let mut device = std::ptr::null_mut();
                let mut context = std::ptr::null_mut();
                let mut feature_level = 0u32;
                // SAFETY: out parameters are writable and `FEATURE_LEVELS` is a
                // valid array of length `FEATURE_LEVELS.len()`.
                let hr = unsafe {
                    create_device(
                        adapter_ptr,
                        driver_type,
                        std::ptr::null_mut(),
                        flags,
                        FEATURE_LEVELS.as_ptr(),
                        FEATURE_LEVELS.len() as u32,
                        D3D11_SDK_VERSION,
                        &mut device,
                        &mut feature_level,
                        &mut context,
                    )
                };
                if hr >= 0 && !device.is_null() && !context.is_null() {
                    created = Some((Object(device), Object(context), feature_level));
                    break;
                }
                last_hr = hr;
            }
            // Drop the temporary adapter pointer (releasing IDXGIAdapter1 before
            // its dxgi.dll reference) before keeping the device.
            drop(pinned_adapter);
            let Some((device, context, feature_level)) = created else {
                return Err(format!(
                    "no Direct3D 11 hardware device is available (HRESULT 0x{:08x})",
                    last_hr as u32
                ));
            };

            enable_multithread_protection(&device);
            let meta = adapter_metadata_from_device(&device).unwrap_or(AdapterMetadata {
                name: "graphics video device".to_owned(),
                luid: String::new(),
                dedicated_video_memory: 0,
                shared_system_memory: 0,
                video_memory: VideoMemoryBudget::default(),
                adapter3: None,
            });
            let unified_memory = query_unified_memory(
                &device,
                meta.dedicated_video_memory,
                meta.shared_system_memory,
            );
            Ok(Device {
                adapter3: meta.adapter3,
                context,
                device,
                adapter: meta.name,
                adapter_luid: meta.luid,
                feature_level,
                dedicated_video_memory: meta.dedicated_video_memory,
                shared_system_memory: meta.shared_system_memory,
                unified_memory,
                video_memory: meta.video_memory,
                _dxgi: dxgi_lib,
                _d3d11: d3d11,
            })
        }

        fn query_video_memory(&self) -> VideoMemoryBudget {
            self.adapter3
                .as_ref()
                .and_then(query_video_memory_from_adapter3)
                .unwrap_or(self.video_memory)
        }
    }

    fn enable_multithread_protection(device: &Object) {
        if let Ok(mt) = query(device, &IID_ID3D10_MULTITHREAD) {
            // ID3D10Multithread::SetMultithreadProtected is vtable slot 5.
            let _ = call!(mt, 5, i32 => 1i32);
        }
    }

    fn query_unified_memory(
        device: &Object,
        dedicated_video_memory: u64,
        shared_system_memory: u64,
    ) -> bool {
        let mut opts2 = FeatureOptions2::default();
        // ID3D11Device::CheckFeatureSupport is vtable slot 33.
        let hr = call!(
            device,
            33,
            u32 => D3D11_FEATURE_D3D11_OPTIONS2,
            P => (&mut opts2 as *mut FeatureOptions2).cast::<c_void>(),
            u32 => std::mem::size_of::<FeatureOptions2>() as u32
        );
        if hr >= 0 {
            return opts2.unified_memory_architecture != 0;
        }
        // Fallback when running on a driver older than D3D11.3: integrated GPUs
        // report small dedicated carveout (<= 512 MiB) backed by large shared RAM.
        dedicated_video_memory == 0
            || (dedicated_video_memory <= (512 << 20)
                && shared_system_memory >= dedicated_video_memory.saturating_mul(4))
    }

    fn format_luid(luid: [u8; 8]) -> String {
        format!("{:016x}", u64::from_le_bytes(luid))
    }

    fn wide_to_string(buf: &[u16]) -> String {
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..end]).trim().to_owned()
    }

    /// Query live OS video-memory budget and current process usage from an
    /// `IDXGIAdapter3` interface (vtable slot 14: `QueryVideoMemoryInfo`).
    fn query_video_memory_from_adapter3(adapter3: &Object) -> Option<VideoMemoryBudget> {
        let mut local = QueryVideoMemoryInfo::default();
        // IDXGIAdapter3::QueryVideoMemoryInfo is vtable slot 14:
        // `(UINT NodeIndex, DXGI_MEMORY_SEGMENT_GROUP, DXGI_QUERY_VIDEO_MEMORY_INFO*)`.
        let hr_local = call!(
            adapter3,
            14,
            u32 => 0u32,
            u32 => DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
            *mut QueryVideoMemoryInfo => &mut local
        );
        let mut non_local = QueryVideoMemoryInfo::default();
        let hr_non_local = call!(
            adapter3,
            14,
            u32 => 0u32,
            u32 => DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
            *mut QueryVideoMemoryInfo => &mut non_local
        );
        if hr_local < 0 && hr_non_local < 0 {
            return None;
        }
        let (budget, usage, avail_res, cur_res) = if hr_local >= 0 {
            (
                local.budget,
                local.current_usage,
                local.available_for_reservation,
                local.current_reservation,
            )
        } else {
            (0, 0, 0, 0)
        };
        let (nl_budget, nl_usage) = if hr_non_local >= 0 {
            (non_local.budget, non_local.current_usage)
        } else {
            (0, 0)
        };
        Some(VideoMemoryBudget {
            os_budget_bytes: budget,
            current_usage_bytes: usage,
            available_bytes: budget.saturating_sub(usage),
            available_for_reservation_bytes: avail_res,
            current_reservation_bytes: cur_res,
            non_local_budget_bytes: nl_budget,
            non_local_current_usage_bytes: nl_usage,
            live_os_budget: true,
        })
    }

    /// Read adapter name, LUID, static descriptor memory, and live OS video
    /// memory budget directly from the live `ID3D11Device` via
    /// `IDXGIDevice::GetAdapter` -> `IDXGIAdapter::GetDesc` + `IDXGIAdapter3::QueryVideoMemoryInfo`.
    fn adapter_metadata_from_device(device: &Object) -> Option<AdapterMetadata> {
        let dxgi_device = query(device, &IID_IDXGIDEVICE).ok()?;
        let mut adapter_ptr = std::ptr::null_mut();
        // IDXGIDevice::GetAdapter is vtable slot 7.
        let hr = call!(dxgi_device, 7, *mut P => &mut adapter_ptr);
        if hr < 0 || adapter_ptr.is_null() {
            return None;
        }
        let adapter = Object(adapter_ptr);
        let mut desc = AdapterDesc::default();
        // IDXGIAdapter::GetDesc is vtable slot 8.
        let hr = call!(adapter, 8, *mut AdapterDesc => &mut desc);
        if hr < 0 {
            return None;
        }
        let adapter3 = query(&adapter, &IID_IDXGIADAPTER3).ok();
        let video_memory = adapter3
            .as_ref()
            .and_then(query_video_memory_from_adapter3)
            .unwrap_or_default();
        let name = wide_to_string(&desc.description);
        Some(AdapterMetadata {
            name: if name.is_empty() {
                "graphics video device".to_owned()
            } else {
                name
            },
            luid: format_luid(desc.luid),
            dedicated_video_memory: desc.dedicated_video_memory as u64,
            shared_system_memory: desc.shared_system_memory as u64,
            video_memory,
            adapter3,
        })
    }

    fn create_dxgi_factory() -> Result<DxgiFactory, String> {
        let dxgi = Library::open("dxgi.dll").ok_or("DXGI library is not installed")?;
        let address = dxgi
            .address("CreateDXGIFactory1")
            .ok_or("DXGI library has no CreateDXGIFactory1 entry point")?;
        // SAFETY: `CreateDXGIFactory1` has signature `(REFIID, void**) -> HRESULT`.
        let create_factory: unsafe extern "system" fn(*const Guid, *mut P) -> i32 =
            unsafe { std::mem::transmute(address) };
        let mut factory_ptr = std::ptr::null_mut();
        // SAFETY: `IID_IDXGIFACTORY1` is a valid GUID and `factory_ptr` is writable.
        let hr = unsafe { create_factory(&IID_IDXGIFACTORY1, &mut factory_ptr) };
        if hr < 0 || factory_ptr.is_null() {
            return Err(format!(
                "DXGI factory creation failed (HRESULT 0x{:08x})",
                hr as u32
            ));
        }
        Ok(DxgiFactory {
            factory: Object(factory_ptr),
            dxgi,
        })
    }

    /// Locate a specific DXGI adapter by its 16-hex-character LUID using
    /// `IDXGIFactory1::EnumAdapters1(u32, *mut IDXGIAdapter1*)`.
    fn find_adapter_by_luid(target_luid: &str) -> Result<PinnedAdapter, String> {
        let target = target_luid.trim().to_ascii_lowercase();
        let dxgi_factory = create_dxgi_factory()?;
        let mut index = 0u32;
        let mut found = None;
        loop {
            let mut adapter_ptr = std::ptr::null_mut();
            // IDXGIFactory1::EnumAdapters1 is vtable slot 12: `(UINT, IDXGIAdapter1**)`.
            let hr = call!(dxgi_factory.factory, 12, u32 => index, *mut P => &mut adapter_ptr);
            if hr == DXGI_ERROR_NOT_FOUND {
                break;
            }
            if hr < 0 || adapter_ptr.is_null() {
                return Err(format!(
                    "DXGI adapter enumeration failed (HRESULT 0x{:08x})",
                    hr as u32
                ));
            }
            let adapter = Object(adapter_ptr);
            let mut desc = AdapterDesc1::default();
            // IDXGIAdapter1::GetDesc1 is vtable slot 10.
            let dhr = call!(adapter, 10, *mut AdapterDesc1 => &mut desc);
            if dhr >= 0 && format_luid(desc.luid) == target {
                found = Some(adapter);
                break;
            }
            index += 1;
        }
        let Some(adapter) = found else {
            return Err(format!("requested GPU adapter {target_luid} was not found"));
        };
        let DxgiFactory { factory, dxgi } = dxgi_factory;
        // Release IDXGIFactory1 while `dxgi.dll` is still pinned, then transfer
        // the `Library` handle into `PinnedAdapter` so `adapter` drops first.
        drop(factory);
        Ok(PinnedAdapter {
            adapter,
            _dxgi: dxgi,
        })
    }

    /// Query live OS video-memory budget and current usage for `adapter_luid`
    /// (or the first non-software hardware adapter when `None`) without
    /// allocating a full D3D11 device.
    pub fn query_adapter_memory(adapter_luid: Option<&str>) -> Option<VideoMemoryBudget> {
        let target = adapter_luid.map(|s| s.trim().to_ascii_lowercase());
        let dxgi_factory = create_dxgi_factory().ok()?;
        let mut index = 0u32;
        loop {
            let mut adapter_ptr = std::ptr::null_mut();
            let hr = call!(dxgi_factory.factory, 12, u32 => index, *mut P => &mut adapter_ptr);
            if hr == DXGI_ERROR_NOT_FOUND || hr < 0 || adapter_ptr.is_null() {
                break;
            }
            let adapter = Object(adapter_ptr);
            let mut desc = AdapterDesc1::default();
            let dhr = call!(adapter, 10, *mut AdapterDesc1 => &mut desc);
            if dhr >= 0 {
                let is_sw = (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                let matches = match &target {
                    Some(luid) => format_luid(desc.luid) == *luid,
                    None => !is_sw,
                };
                if matches {
                    let adapter3 = query(&adapter, &IID_IDXGIADAPTER3).ok()?;
                    return query_video_memory_from_adapter3(&adapter3);
                }
            }
            index += 1;
        }
        None
    }

    /// Enumerate every non-software hardware adapter via `IDXGIFactory1::EnumAdapters1`
    /// and probe its video decoder profiles and live OS video-memory budget.
    pub fn enumerate_adapters() -> Vec<Capabilities> {
        let mut luids = Vec::new();
        if let Ok(dxgi_factory) = create_dxgi_factory() {
            let mut index = 0u32;
            loop {
                let mut adapter_ptr = std::ptr::null_mut();
                let hr = call!(dxgi_factory.factory, 12, u32 => index, *mut P => &mut adapter_ptr);
                if hr == DXGI_ERROR_NOT_FOUND || hr < 0 || adapter_ptr.is_null() {
                    break;
                }
                let adapter = Object(adapter_ptr);
                let mut desc = AdapterDesc1::default();
                let dhr = call!(adapter, 10, *mut AdapterDesc1 => &mut desc);
                if dhr >= 0 && (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 {
                    let luid = format_luid(desc.luid);
                    if !luids.contains(&luid) {
                        luids.push(luid);
                    }
                }
                index += 1;
            }
        }
        let mut out = Vec::with_capacity(luids.len());
        for luid in luids {
            out.push(probe_adapter(Some(&luid)));
        }
        if out.is_empty() {
            let fallback = probe_adapter(None);
            if fallback.available || !fallback.adapter.is_empty() {
                out.push(fallback);
            }
        }
        out
    }

    /// An open decoder session.
    ///
    /// Field drop order releases child COM views, textures, decoder, and video
    /// context before releasing `device` and unloading platform libraries.
    pub struct Session {
        request: DecodeRequest,
        surface_width: u32,
        surface_height: u32,
        pre_open_usage_bytes: u64,
        measured_os_residency_delta_bytes: u64,
        measured_row_pitch: u32,
        views: Vec<Object>,
        surface_array: Object,
        staging: Object,
        upload_staging: Option<Object>,
        decoder: Object,
        video_context: Object,
        device: Device,
    }

    impl Session {
        pub fn open_with_options(
            request: &DecodeRequest,
            adapter_luid: Option<&str>,
            min_bitstream_bytes: usize,
            max_pool_bytes: Option<u64>,
        ) -> Result<Session, String> {
            let device = Device::open(adapter_luid)?;
            let (max_dim, _max_array) = d3d11_texture2d_limits(device.feature_level);
            validate_adapter_surface_allocation(
                request.coded_width,
                request.coded_height,
                request.surface_count,
                device.feature_level,
                request.aligned_surface_pool_bytes(None),
                max_pool_bytes,
            )?;
            let pre_open_usage_bytes = device.query_video_memory().current_usage_bytes;
            let video_device = query(&device.device, &IID_ID3D11_VIDEO_DEVICE)?;
            let video_context = query(&device.context, &IID_ID3D11_VIDEO_CONTEXT)?;
            let format = match request.pixel_format {
                PixelFormat::Nv12 => DXGI_FORMAT_NV12,
                PixelFormat::P010 => DXGI_FORMAT_P010,
            };
            let mut profile = None;
            for candidate in profiles_for(request.codec, request.bit_depth) {
                let mut supported = 0i32;
                // ID3D11VideoDevice::CheckVideoDecoderFormat is vtable slot 13.
                let hr = call!(
                    video_device,
                    13,
                    *const Guid => &candidate.guid,
                    u32 => format,
                    *mut i32 => &mut supported
                );
                if hr >= 0 && supported != 0 {
                    profile = Some(*candidate);
                    break;
                }
            }
            let Some(profile) = profile else {
                return Err(format!(
                    "the adapter offers no {} {} bit decoder for {}",
                    request.codec.label(),
                    request.bit_depth.bits(),
                    request.pixel_format.label()
                ));
            };

            // Some Windows drivers size the per-frame D3D11VA bitstream buffer
            // directly to `SampleWidth * SampleHeight * 3 / 2`. When a caller
            // already knows a compressed frame exceeds that nominal size (for
            // example, lossless PCM or high-bitrate 10-bit intra frames), pad
            // the allocated surface dimensions in 16-pixel increments up to the
            // selected adapter's actual Texture2D dimension limit while
            // preserving the exact coded and crop rectangles.
            let (base_width, base_height) = compute_bitstream_padded_dimensions(
                request.coded_width,
                request.coded_height,
                min_bitstream_bytes,
                max_dim,
            );

            // Some hardware video engines enforce minimum coded dimensions
            // (for example, 96- or 128-pixel minimum height/width on mobile/SoC
            // decoders) and reject smaller `DecoderDesc` extents with
            // `E_INVALIDARG`. Try the requested/padded dimensions first, then
            // step up to standard hardware minimum extents while keeping
            // `request.crop` intact for planar readback. If bitstream-padded
            // dimensions exceed the codec engine's own limit, also try the
            // exact requested dimensions so the driver decides directly.
            let clamp_dim = |d: u32| if max_dim > 0 { d.min(max_dim) } else { d };
            let candidate_dims = [
                (base_width, base_height),
                (
                    clamp_dim(base_width.max(128)),
                    clamp_dim(base_height.max(96)),
                ),
                (
                    clamp_dim(base_width.max(128)),
                    clamp_dim(base_height.max(128)),
                ),
                (
                    clamp_dim(base_width.max(256)),
                    clamp_dim(base_height.max(256)),
                ),
                (request.coded_width, request.coded_height),
            ];

            let mut opened_decoder: Option<(Object, DecoderConfig, u32, u32)> = None;
            let mut last_error = String::new();
            let mut tried = Vec::with_capacity(candidate_dims.len());
            for (cand_w, cand_h) in candidate_dims {
                if tried.contains(&(cand_w, cand_h)) {
                    continue;
                }
                tried.push((cand_w, cand_h));
                let desc = DecoderDesc {
                    guid: profile.guid,
                    sample_width: cand_w,
                    sample_height: cand_h,
                    output_format: format,
                };
                let config = match select_config(&video_device, &desc, request.codec) {
                    Ok(cfg) => cfg,
                    Err(err) => {
                        last_error = err;
                        continue;
                    }
                };
                let mut decoder_ptr = std::ptr::null_mut();
                // ID3D11VideoDevice::CreateVideoDecoder is vtable slot 3.
                let hr = call!(
                    video_device,
                    3,
                    *const DecoderDesc => &desc,
                    *const DecoderConfig => &config,
                    *mut P => &mut decoder_ptr
                );
                if hr >= 0 && !decoder_ptr.is_null() {
                    opened_decoder = Some((Object(decoder_ptr), config, cand_w, cand_h));
                    break;
                }
                last_error = format!(
                    "the adapter refused a {} decoder (HRESULT 0x{:08x})",
                    request.codec.label(),
                    hr as u32
                );
                if hr != E_INVALIDARG {
                    break;
                }
            }
            let Some((decoder, config, surface_width, surface_height)) = opened_decoder else {
                return Err(if last_error.is_empty() {
                    format!("the adapter refused a {} decoder", request.codec.label())
                } else {
                    last_error
                });
            };
            let min_buffers = u32::from(config.min_render_target_buffers);
            let mut effective_request = *request;
            if effective_request.surface_count < min_buffers {
                effective_request.surface_count = min_buffers;
            }
            let allocated_request = DecodeRequest {
                coded_width: surface_width,
                coded_height: surface_height,
                ..effective_request
            };
            validate_adapter_surface_allocation(
                surface_width,
                surface_height,
                effective_request.surface_count,
                device.feature_level,
                allocated_request.aligned_surface_pool_bytes(None),
                max_pool_bytes,
            )?;

            let staging = create_texture(
                &device.device,
                surface_width,
                surface_height,
                1,
                format,
                D3D11_USAGE_STAGING,
                0,
                D3D11_CPU_ACCESS_READ,
            )?;

            // Allocate one shared ID3D11Texture2D array with `array_size = surface_count`
            // so DXVA reference indices address valid array slices of one resource.
            let surface_array = create_texture(
                &device.device,
                surface_width,
                surface_height,
                effective_request.surface_count,
                format,
                D3D11_USAGE_DEFAULT,
                D3D11_BIND_DECODER,
                0,
            )?;

            let mut views = Vec::with_capacity(effective_request.surface_count as usize);
            for slice in 0..effective_request.surface_count {
                let view_desc = OutputViewDesc {
                    decode_profile: profile.guid,
                    view_dimension: VDOV_DIMENSION_TEXTURE2D,
                    array_slice: slice,
                };
                let mut view_ptr = std::ptr::null_mut();
                // ID3D11VideoDevice::CreateVideoDecoderOutputView is vtable slot 7.
                let hr = call!(
                    video_device,
                    7,
                    P => surface_array.0,
                    *const OutputViewDesc => &view_desc,
                    *mut P => &mut view_ptr
                );
                if hr < 0 || view_ptr.is_null() {
                    return Err(format!(
                        "the adapter refused decoder output view slice {slice} (HRESULT 0x{:08x})",
                        hr as u32
                    ));
                }
                views.push(Object(view_ptr));
            }
            let post_open = device.query_video_memory();
            let measured_os_residency_delta_bytes = post_open
                .current_usage_bytes
                .saturating_sub(pre_open_usage_bytes);
            Ok(Session {
                request: effective_request,
                surface_width,
                surface_height,
                pre_open_usage_bytes,
                measured_os_residency_delta_bytes,
                measured_row_pitch: 0,
                views,
                surface_array,
                staging,
                upload_staging: None,
                decoder,
                video_context,
                device,
            })
        }

        pub fn request(&self) -> &DecodeRequest {
            &self.request
        }

        pub fn surface_dimensions(&self) -> (u32, u32) {
            (self.surface_width, self.surface_height)
        }

        pub fn adapter(&self) -> &str {
            &self.device.adapter
        }

        pub fn adapter_luid(&self) -> &str {
            &self.device.adapter_luid
        }

        pub fn unified_memory(&self) -> bool {
            self.device.unified_memory
        }

        pub fn dedicated_video_memory(&self) -> u64 {
            self.device.dedicated_video_memory
        }

        pub fn shared_system_memory(&self) -> u64 {
            self.device.shared_system_memory
        }

        pub fn query_video_memory(&self) -> VideoMemoryBudget {
            self.device.query_video_memory()
        }

        pub fn surface_footprint(&self) -> SurfaceFootprint {
            let live = self.device.query_video_memory();
            let delta = live
                .current_usage_bytes
                .saturating_sub(self.pre_open_usage_bytes)
                .max(self.measured_os_residency_delta_bytes);
            let measured_pitch = (self.measured_row_pitch > 0).then_some(self.measured_row_pitch);
            let allocated = DecodeRequest {
                coded_width: self.surface_width,
                coded_height: self.surface_height,
                ..self.request
            };
            SurfaceFootprint {
                nominal_bytes: allocated.surface_pool_bytes(),
                aligned_bytes: allocated.aligned_surface_pool_bytes(measured_pitch),
                measured_os_residency_delta_bytes: delta,
                process_video_memory_usage_bytes: live.current_usage_bytes,
                os_video_memory_budget_bytes: live.os_budget_bytes,
                measured_row_pitch: self.measured_row_pitch,
            }
        }

        #[cfg(test)]
        pub fn probe_bitstream_buffer_size(&mut self) -> Result<u32, String> {
            self.begin_frame(0)?;
            let mut size = 0u32;
            let mut data = std::ptr::null_mut();
            let hr = call!(
                self.video_context,
                7,
                P => self.decoder.0,
                u32 => BUFFER_BITSTREAM,
                *mut u32 => &mut size,
                *mut P => &mut data
            );
            if hr >= 0 && !data.is_null() {
                self.release_buffer(BUFFER_BITSTREAM);
            }
            let _ = self.end_frame();
            if hr < 0 {
                Err(format!("0x{:08x}", hr as u32))
            } else {
                Ok(size)
            }
        }

        pub fn decode_with_crop(
            &mut self,
            surface: u32,
            buffers: &[DecoderBuffer<'_>],
            crop: CropRect,
        ) -> Result<PlanarFrame, String> {
            let index = surface as usize;
            if index >= self.views.len() {
                return Err("the hardware decoder has no such surface".into());
            }
            validate_readback_crop(crop, self.surface_width, self.surface_height)?;
            self.submit_decode_buffers(index, buffers)?;
            self.read_back(index, crop)
        }

        pub fn decode_to_surface(
            &mut self,
            surface: u32,
            buffers: &[DecoderBuffer<'_>],
        ) -> Result<(), String> {
            let index = surface as usize;
            if index >= self.views.len() {
                return Err("the hardware decoder has no such surface".into());
            }
            self.submit_decode_buffers(index, buffers)
        }

        fn submit_decode_buffers(
            &mut self,
            index: usize,
            buffers: &[DecoderBuffer<'_>],
        ) -> Result<(), String> {
            self.begin_frame(index)?;
            let mut descs = Vec::with_capacity(buffers.len());
            let mut submitted = false;
            let mut failure: Option<String> = None;
            for buffer in buffers {
                let buffer_type = match buffer.kind {
                    BufferKind::PictureParameters => BUFFER_PICTURE_PARAMETERS,
                    BufferKind::InverseQuantizationMatrix => BUFFER_INVERSE_QUANTIZATION_MATRIX,
                    BufferKind::Bitstream => BUFFER_BITSTREAM,
                    BufferKind::SliceControl => BUFFER_SLICE_CONTROL,
                };
                let mut size = 0u32;
                let mut data = std::ptr::null_mut();
                // ID3D11VideoContext::GetDecoderBuffer is vtable slot 7.
                let hr = call!(
                    self.video_context,
                    7,
                    P => self.decoder.0,
                    u32 => buffer_type,
                    *mut u32 => &mut size,
                    *mut P => &mut data
                );
                if hr < 0 || data.is_null() {
                    failure = Some(format!(
                        "the adapter refused a {:?} buffer (HRESULT 0x{:08x})",
                        buffer.kind, hr as u32
                    ));
                    break;
                }
                if buffer.payload.len() > size as usize {
                    self.release_buffer(buffer_type);
                    failure = Some(format!(
                        "the adapter has no room for the {:?} buffer ({} > {size})",
                        buffer.kind,
                        buffer.payload.len()
                    ));
                    break;
                }
                // SAFETY: `GetDecoderBuffer` returned a writable buffer of `size`
                // bytes and `buffer.payload.len() <= size`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        buffer.payload.as_ptr(),
                        data.cast::<u8>(),
                        buffer.payload.len(),
                    );
                }
                descs.push(BufferDesc {
                    buffer_type,
                    buffer_index: 0,
                    data_offset: 0,
                    data_size: buffer.payload.len() as u32,
                    first_mb_address: 0,
                    num_mbs_in_buffer: buffer.num_mbs_in_buffer,
                    width: 0,
                    height: 0,
                    stride: 0,
                    reserved_bits: 0,
                    iv: std::ptr::null_mut(),
                    iv_size: 0,
                    partial_encryption: 0,
                    encrypted_beginning: 0,
                    encrypted_skip: 0,
                    encrypted_pattern: 0,
                });
                self.release_buffer(buffer_type);
            }
            if failure.is_none() {
                // ID3D11VideoContext::SubmitDecoderBuffers is vtable slot 11.
                let hr = call!(
                    self.video_context,
                    11,
                    P => self.decoder.0,
                    u32 => descs.len() as u32,
                    *const BufferDesc => descs.as_ptr()
                );
                if hr < 0 {
                    failure = Some(format!(
                        "the adapter refused the compressed data (HRESULT 0x{:08x})",
                        hr as u32
                    ));
                } else {
                    submitted = true;
                }
            }
            let end_result = self.end_frame();
            if let Some(reason) = failure {
                return Err(reason);
            }
            end_result?;
            if !submitted {
                return Err("the adapter decoded no picture".into());
            }
            Ok(())
        }

        fn begin_frame(&mut self, surface: usize) -> Result<(), String> {
            for _ in 0..100 {
                // ID3D11VideoContext::DecoderBeginFrame is vtable slot 9.
                let hr = call!(
                    self.video_context,
                    9,
                    P => self.decoder.0,
                    P => self.views[surface].0,
                    u32 => 0u32,
                    CP => std::ptr::null()
                );
                if hr == E_PENDING || hr == DXGI_ERROR_WAS_STILL_DRAWING {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    continue;
                }
                if hr < 0 {
                    return Err(format!(
                        "the adapter could not start a picture (HRESULT 0x{:08x})",
                        hr as u32
                    ));
                }
                return Ok(());
            }
            Err("the adapter stayed busy".into())
        }

        fn end_frame(&mut self) -> Result<(), String> {
            // ID3D11VideoContext::DecoderEndFrame is vtable slot 10 and returns HRESULT.
            let hr = call!(self.video_context, 10, P => self.decoder.0);
            if hr < 0 {
                return Err(format!(
                    "the adapter failed to finish the picture (HRESULT 0x{:08x})",
                    hr as u32
                ));
            }
            Ok(())
        }

        fn release_buffer(&self, buffer_type: u32) {
            // ID3D11VideoContext::ReleaseDecoderBuffer is vtable slot 8.
            let _ = call!(self.video_context, 8, P => self.decoder.0, u32 => buffer_type);
        }

        fn read_back(&mut self, surface: usize, crop: CropRect) -> Result<PlanarFrame, String> {
            // ID3D11DeviceContext::CopySubresourceRegion is vtable slot 46.
            // Copy slice `surface` (MipLevels=1 => SrcSubresource == surface)
            // from the decoder texture array into subresource 0 of the staging texture.
            call_void!(
                self.device.context,
                46,
                P => self.staging.0,
                u32 => 0u32,
                u32 => 0u32,
                u32 => 0u32,
                u32 => 0u32,
                P => self.surface_array.0,
                u32 => surface as u32,
                CP => std::ptr::null()
            );

            let mut mapped = MappedSubresource::default();
            // ID3D11DeviceContext::Map is vtable slot 14:
            // `(pResource, Subresource, MapType, MapFlags, pMappedResource)`.
            let hr = call!(
                self.device.context,
                14,
                P => self.staging.0,
                u32 => 0u32,
                u32 => D3D11_MAP_READ,
                u32 => 0u32,
                *mut MappedSubresource => &mut mapped
            );
            if hr < 0 || mapped.data.is_null() {
                return Err(format!(
                    "the adapter would not hand back the picture (HRESULT 0x{:08x})",
                    hr as u32
                ));
            }
            // Guarantee Unmap executes on every return or error path.
            let _guard = MappedGuard {
                context: &self.device.context,
                resource: &self.staging,
            };

            let stride = mapped.row_pitch as usize;
            if mapped.row_pitch > 0 {
                self.measured_row_pitch = mapped.row_pitch;
            }
            // The chroma plane in a DXGI NV12/P010 texture always starts at
            // `stride * surface_height` (the allocated texture height), even
            // when the surface was padded above `request.coded_height`.
            let surface_height = self.surface_height;
            let height = surface_height as usize;
            let bytes = stride
                .checked_mul(height)
                .and_then(|luma| luma.checked_add(stride.checked_mul(height / 2)?))
                .ok_or("the picture size overflows")?;
            // SAFETY: `Map` succeeded on an NV12/P010 staging texture of height
            // `surface_height` and row pitch `stride`, exposing `height * 3 / 2`
            // rows of `stride` bytes until `_guard` drops and calls `Unmap`.
            let surface_bytes =
                unsafe { std::slice::from_raw_parts(mapped.data.cast::<u8>(), bytes) };
            let planes = match self.request.pixel_format {
                PixelFormat::Nv12 => planar_from_nv12(surface_bytes, stride, surface_height, crop)?,
                PixelFormat::P010 => planar_from_p010(surface_bytes, stride, surface_height, crop)?,
            };
            drop(_guard);
            let post_decode_usage = self.device.query_video_memory().current_usage_bytes;
            let delta = post_decode_usage.saturating_sub(self.pre_open_usage_bytes);
            if delta > self.measured_os_residency_delta_bytes {
                self.measured_os_residency_delta_bytes = delta;
            }
            Ok(PlanarFrame {
                width: crop.width,
                height: crop.height,
                planes,
            })
        }

        pub fn write_surface(&mut self, surface: u32, frame: &PlanarFrame) -> Result<(), String> {
            let index = surface as usize;
            if index >= self.views.len() {
                return Err("the hardware decoder has no such surface".into());
            }
            if self.upload_staging.is_none() {
                let format = match self.request.pixel_format {
                    PixelFormat::Nv12 => DXGI_FORMAT_NV12,
                    PixelFormat::P010 => DXGI_FORMAT_P010,
                };
                self.upload_staging = Some(create_texture(
                    &self.device.device,
                    self.surface_width,
                    self.surface_height,
                    1,
                    format,
                    D3D11_USAGE_STAGING,
                    0,
                    D3D11_CPU_ACCESS_WRITE,
                )?);
            }
            let upload_staging = self
                .upload_staging
                .as_ref()
                .ok_or("hardware decoder upload staging texture is missing")?;
            let mut mapped = MappedSubresource::default();
            // ID3D11DeviceContext::Map is vtable slot 14.
            let hr = call!(
                self.device.context,
                14,
                P => upload_staging.0,
                u32 => 0u32,
                u32 => D3D11_MAP_WRITE,
                u32 => 0u32,
                *mut MappedSubresource => &mut mapped
            );
            if hr < 0 || mapped.data.is_null() {
                return Err(format!(
                    "the adapter refused a surface upload map (HRESULT 0x{:08x})",
                    hr as u32
                ));
            }
            let _guard = MappedGuard {
                context: &self.device.context,
                resource: upload_staging,
            };
            let stride = mapped.row_pitch as usize;
            let height = self.surface_height as usize;
            let bytes = stride
                .checked_mul(height)
                .and_then(|luma| luma.checked_add(stride.checked_mul(height / 2)?))
                .ok_or("the surface upload size overflows")?;
            // SAFETY: `Map(D3D11_MAP_WRITE)` succeeded on an NV12/P010 staging texture
            // of height `surface_height` and row pitch `stride`, exposing `height * 3 / 2`
            // writable rows until `_guard` drops and calls `Unmap`.
            let surface_bytes =
                unsafe { std::slice::from_raw_parts_mut(mapped.data.cast::<u8>(), bytes) };
            match self.request.pixel_format {
                PixelFormat::Nv12 => pack_nv12_from_planar(
                    frame,
                    surface_bytes,
                    stride,
                    self.surface_width,
                    self.surface_height,
                )?,
                PixelFormat::P010 => pack_p010_from_planar(
                    frame,
                    surface_bytes,
                    stride,
                    self.surface_width,
                    self.surface_height,
                )?,
            }
            drop(_guard);

            // ID3D11DeviceContext::CopySubresourceRegion is vtable slot 46.
            // Copy slice 0 of the upload staging texture into slice `surface`
            // of the decoder texture array so subsequent hardware reference
            // reads observe the updated picture.
            call_void!(
                self.device.context,
                46,
                P => self.surface_array.0,
                u32 => surface,
                u32 => 0u32,
                u32 => 0u32,
                u32 => 0u32,
                P => upload_staging.0,
                u32 => 0u32,
                CP => std::ptr::null()
            );
            Ok(())
        }
    }

    /// Choose a decoder configuration matching our submitted buffer layout.
    ///
    /// For H.264 we emit 10-byte `DXVA_Slice_H264_Short` slice control records,
    /// which requires `ConfigBitstreamRaw == 2` (`ConfigBitstreamRaw == 1`
    /// requires long slice control records and must not be paired with short
    /// slice control buffers). Unencrypted configurations are preferred.
    fn select_config(
        video_device: &Object,
        desc: &DecoderDesc,
        codec: VideoCodec,
    ) -> Result<DecoderConfig, String> {
        let mut count = 0u32;
        // ID3D11VideoDevice::GetVideoDecoderConfigCount is vtable slot 14.
        let hr = call!(
            video_device,
            14,
            *const DecoderDesc => desc,
            *mut u32 => &mut count
        );
        if hr < 0 {
            return Err("the adapter cannot describe its decoder configurations".into());
        }
        let mut best: Option<(u32, DecoderConfig)> = None;
        for index in 0..count {
            let mut config = DecoderConfig::default();
            // ID3D11VideoDevice::GetVideoDecoderConfig is vtable slot 15.
            let hr = call!(
                video_device,
                15,
                *const DecoderDesc => desc,
                u32 => index,
                *mut DecoderConfig => &mut config
            );
            if hr < 0 {
                continue;
            }
            let score = match codec {
                VideoCodec::H264 => {
                    if config.bitstream_raw == 2 {
                        2u32
                    } else {
                        continue;
                    }
                }
                VideoCodec::Hevc => match config.bitstream_raw {
                    2 => 2u32,
                    1 => 1u32,
                    _ => continue,
                },
                VideoCodec::Av1 => match config.bitstream_raw {
                    1 => 2u32,
                    2 => 1u32,
                    _ => continue,
                },
            };
            let score = if config.bitstream_encryption == Guid::from_u128(0) {
                score + 16
            } else {
                score
            };
            let better = best.as_ref().map_or(true, |(top, _)| score > *top);
            if better {
                best = Some((score, config));
            }
        }
        best.map(|(_, config)| config)
            .ok_or_else(|| "the adapter offers no usable decoder configuration".to_owned())
    }

    /// Ask a COM object for another interface (`IUnknown::QueryInterface`, slot 0).
    fn query(object: &Object, iid: &Guid) -> Result<Object, String> {
        let mut out = std::ptr::null_mut();
        let hr = call!(object, 0, *const Guid => iid, *mut P => &mut out);
        if hr < 0 || out.is_null() {
            return Err(format!(
                "the device offers no video decoder interface (HRESULT 0x{:08x})",
                hr as u32
            ));
        }
        Ok(Object(out))
    }

    /// Create a 2D texture (`ID3D11Device::CreateTexture2D`, vtable slot 5).
    #[allow(clippy::too_many_arguments)]
    fn create_texture(
        device: &Object,
        width: u32,
        height: u32,
        array_size: u32,
        format: u32,
        usage: u32,
        bind_flags: u32,
        cpu_access: u32,
    ) -> Result<Object, String> {
        let desc = TextureDesc {
            width,
            height,
            mip_levels: 1,
            array_size,
            format,
            sample_count: 1,
            sample_quality: 0,
            usage,
            bind_flags,
            cpu_access_flags: cpu_access,
            misc_flags: 0,
        };
        let mut texture = std::ptr::null_mut();
        // ID3D11Device::CreateTexture2D signature:
        // `(const D3D11_TEXTURE2D_DESC*, const D3D11_SUBRESOURCE_DATA*, ID3D11Texture2D**)`.
        let hr = call!(
            device,
            5,
            *const TextureDesc => &desc,
            CP => std::ptr::null(),
            *mut P => &mut texture
        );
        if hr < 0 || texture.is_null() {
            return Err(format!(
                "the adapter refused a picture surface (HRESULT 0x{:08x})",
                hr as u32
            ));
        }
        Ok(Object(texture))
    }

    /// Ask the adapter which decoder profiles and output formats it offers.
    pub fn probe_adapter(adapter_luid: Option<&str>) -> Capabilities {
        let device = match Device::open(adapter_luid) {
            Ok(device) => device,
            Err(reason) => {
                return Capabilities {
                    available: false,
                    reason,
                    adapter: String::new(),
                    adapter_luid: String::new(),
                    feature_level: 0,
                    max_texture_dimension: 0,
                    max_texture_array_size: 0,
                    dedicated_video_memory: 0,
                    shared_system_memory: 0,
                    unified_memory: false,
                    video_memory: VideoMemoryBudget::default(),
                    profiles: Vec::new(),
                }
            }
        };
        let (max_texture_dimension, max_texture_array_size) =
            d3d11_texture2d_limits(device.feature_level);
        let video_device = match query(&device.device, &IID_ID3D11_VIDEO_DEVICE) {
            Ok(video_device) => video_device,
            Err(reason) => {
                return Capabilities {
                    available: false,
                    reason,
                    adapter: device.adapter,
                    adapter_luid: device.adapter_luid,
                    feature_level: device.feature_level,
                    max_texture_dimension,
                    max_texture_array_size,
                    dedicated_video_memory: device.dedicated_video_memory,
                    shared_system_memory: device.shared_system_memory,
                    unified_memory: device.unified_memory,
                    video_memory: device.video_memory,
                    profiles: Vec::new(),
                }
            }
        };
        // ID3D11VideoDevice::GetVideoDecoderProfileCount is vtable slot 11.
        let count = unsafe {
            let table = *video_device.0.cast::<*const P>();
            let count_fn: unsafe extern "system" fn(P) -> u32 = std::mem::transmute(*table.add(11));
            count_fn(video_device.0)
        };
        let mut offered = Vec::new();
        for index in 0..count {
            let mut guid = Guid::from_u128(0);
            // ID3D11VideoDevice::GetVideoDecoderProfile is vtable slot 12.
            let hr = call!(video_device, 12, u32 => index, *mut Guid => &mut guid);
            if hr < 0 {
                continue;
            }
            let Some(profile) = PROFILES.iter().find(|profile| profile.guid == guid) else {
                continue;
            };
            let mut nv12 = 0i32;
            let mut p010 = 0i32;
            let hr = call!(
                video_device,
                13,
                *const Guid => &profile.guid,
                u32 => DXGI_FORMAT_NV12,
                *mut i32 => &mut nv12
            );
            if hr < 0 {
                nv12 = 0;
            }
            let hr = call!(
                video_device,
                13,
                *const Guid => &profile.guid,
                u32 => DXGI_FORMAT_P010,
                *mut i32 => &mut p010
            );
            if hr < 0 {
                p010 = 0;
            }
            offered.push(ProfileSupport {
                profile: *profile,
                nv12: nv12 != 0,
                p010: p010 != 0,
            });
        }
        let (available, reason) = capabilities_availability(&offered);
        Capabilities {
            available,
            reason,
            adapter: device.adapter,
            adapter_luid: device.adapter_luid,
            feature_level: device.feature_level,
            max_texture_dimension,
            max_texture_array_size,
            dedicated_video_memory: device.dedicated_video_memory,
            shared_system_memory: device.shared_system_memory,
            unified_memory: device.unified_memory,
            video_memory: device.video_memory,
            profiles: offered,
        }
    }
}

/// The operating system side of the decoder on platforms without a Windows video decoder.
#[cfg(not(target_os = "windows"))]
mod platform {
    use super::*;

    /// A decoder session that platforms without a supported OS decoder do not offer.
    pub struct Session {
        request: DecodeRequest,
    }

    impl Session {
        pub fn open_with_options(
            request: &DecodeRequest,
            _adapter_luid: Option<&str>,
            _min_bitstream_bytes: usize,
            _max_pool_bytes: Option<u64>,
        ) -> Result<Session, String> {
            Err(format!(
                "hardware video decoding for {} is not available on {}",
                request.codec.label(),
                std::env::consts::OS
            ))
        }

        pub fn request(&self) -> &DecodeRequest {
            &self.request
        }

        pub fn surface_dimensions(&self) -> (u32, u32) {
            (self.request.coded_width, self.request.coded_height)
        }

        pub fn adapter(&self) -> &str {
            ""
        }

        pub fn adapter_luid(&self) -> &str {
            ""
        }

        pub fn unified_memory(&self) -> bool {
            false
        }

        pub fn dedicated_video_memory(&self) -> u64 {
            0
        }

        pub fn shared_system_memory(&self) -> u64 {
            0
        }

        pub fn query_video_memory(&self) -> VideoMemoryBudget {
            VideoMemoryBudget::default()
        }

        pub fn surface_footprint(&self) -> SurfaceFootprint {
            SurfaceFootprint {
                nominal_bytes: self.request.surface_pool_bytes(),
                aligned_bytes: self.request.aligned_surface_pool_bytes(None),
                ..SurfaceFootprint::default()
            }
        }

        pub fn decode_with_crop(
            &mut self,
            _surface: u32,
            _buffers: &[DecoderBuffer<'_>],
            _crop: CropRect,
        ) -> Result<PlanarFrame, String> {
            Err("hardware video decoding is not available on this platform".into())
        }

        pub fn decode_to_surface(
            &mut self,
            _surface: u32,
            _buffers: &[DecoderBuffer<'_>],
        ) -> Result<(), String> {
            Err("hardware video decoding is not available on this platform".into())
        }

        pub fn write_surface(&mut self, _surface: u32, _frame: &PlanarFrame) -> Result<(), String> {
            Err("hardware video decoding is not available on this platform".into())
        }
    }

    /// Report that this platform has no hardware video decoder.
    pub fn probe_adapter(_adapter_luid: Option<&str>) -> Capabilities {
        Capabilities {
            available: false,
            reason: format!(
                "hardware video decoding is not available on {}",
                std::env::consts::OS
            ),
            adapter: String::new(),
            adapter_luid: String::new(),
            feature_level: 0,
            max_texture_dimension: 0,
            max_texture_array_size: 0,
            dedicated_video_memory: 0,
            shared_system_memory: 0,
            unified_memory: false,
            video_memory: VideoMemoryBudget::default(),
            profiles: Vec::new(),
        }
    }

    pub fn enumerate_adapters() -> Vec<Capabilities> {
        Vec::new()
    }

    pub fn query_adapter_memory(_adapter_luid: Option<&str>) -> Option<VideoMemoryBudget> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crop(width: u32, height: u32) -> CropRect {
        CropRect {
            left: 0,
            top: 0,
            width,
            height,
        }
    }

    #[test]
    fn guid_has_exact_com_abi_layout() {
        assert_eq!(std::mem::size_of::<Guid>(), 16);
        assert_eq!(std::mem::align_of::<Guid>(), 4);

        // Verify in-memory bytes directly via pointer cast, not just helper methods,
        // so repr(Rust) field reordering would immediately fail this test.
        let iid_video_device = Guid::from_u128(0x10ec4d5b_975a_4689_b9e4_d0aac30fe333);
        let raw_vd: [u8; 16] = unsafe { std::mem::transmute(iid_video_device) };
        assert_eq!(
            raw_vd,
            [
                0x5b, 0x4d, 0xec, 0x10, 0x5a, 0x97, 0x89, 0x46, 0xb9, 0xe4, 0xd0, 0xaa, 0xc3, 0x0f,
                0xe3, 0x33
            ]
        );
        assert_eq!(raw_vd, iid_video_device.to_bytes());

        let raw_h264: [u8; 16] = unsafe { std::mem::transmute(H264_VLD_NOFGT) };
        assert_eq!(
            raw_h264,
            [
                0x68, 0xbe, 0x81, 0x1b, 0xc7, 0xa0, 0xd3, 0x11, 0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e,
                0x73, 0xc5
            ]
        );
    }

    #[test]
    fn decoder_profiles_carry_the_documented_identifiers() {
        let h264 = profiles_for(VideoCodec::H264, BitDepth::Eight);
        assert_eq!(h264.len(), 2);
        assert_eq!(h264[0].guid, H264_VLD_NOFGT);
        assert_eq!(h264[1].guid, H264_VLD_FGT);

        let hevc10 = profiles_for(VideoCodec::Hevc, BitDepth::Ten);
        assert_eq!(hevc10.len(), 1);
        assert_eq!(hevc10[0].guid, HEVC_VLD_MAIN10);

        // AV1 Profile 0 carries both 8-bit NV12 and 10-bit P010 4:2:0.
        let av1_8 = profiles_for(VideoCodec::Av1, BitDepth::Eight);
        assert_eq!(av1_8[0].guid, AV1_VLD_PROFILE0);
        let av1_10 = profiles_for(VideoCodec::Av1, BitDepth::Ten);
        assert_eq!(av1_10[0].guid, AV1_VLD_PROFILE0);
        assert!(av1_10.iter().any(|p| p.guid == AV1_VLD_PROFILE2));
        assert!(!av1_10.iter().any(|p| p.guid == AV1_VLD_PROFILE1));
    }

    #[test]
    fn profile_identifiers_are_distinct() {
        let mut seen = Vec::new();
        for profile in decoder_profiles() {
            assert!(!seen.contains(&profile.guid), "duplicate profile");
            seen.push(profile.guid);
        }
        assert_eq!(seen.len(), decoder_profiles().len());
        assert!(seen.contains(&AV1_VLD_PROFILE2));
    }

    #[test]
    fn a_decode_request_is_checked_before_a_device_is_opened() {
        let good = DecodeRequest {
            codec: VideoCodec::H264,
            bit_depth: BitDepth::Eight,
            pixel_format: PixelFormat::Nv12,
            coded_width: 1920,
            coded_height: 1088,
            crop: crop(1920, 1080),
            surface_count: 4,
        };
        assert!(good.validate().is_ok());

        let odd = DecodeRequest {
            coded_width: 1919,
            ..good
        };
        assert!(odd.validate().is_err());

        let mismatched = DecodeRequest {
            pixel_format: PixelFormat::Nv12,
            bit_depth: BitDepth::Ten,
            ..good
        };
        assert!(mismatched.validate().is_err());

        let outside = DecodeRequest {
            crop: CropRect {
                left: 0,
                top: 0,
                width: 1920,
                height: 1200,
            },
            ..good
        };
        assert!(outside.validate().is_err());

        let odd_crop = DecodeRequest {
            crop: CropRect {
                left: 1,
                top: 0,
                width: 1918,
                height: 1080,
            },
            ..good
        };
        assert!(odd_crop.validate().is_err());

        let no_surface = DecodeRequest {
            surface_count: 0,
            ..good
        };
        assert!(no_surface.validate().is_err());

        // Above-8192 resolutions and above-32 surface counts are valid
        // structural requests and must be decided by the selected adapter's
        // actual capabilities and memory budget rather than fixed caps.
        let high_res = DecodeRequest {
            coded_width: 12_288,
            coded_height: 6_912,
            crop: crop(12_288, 6_912),
            surface_count: 48,
            ..good
        };
        assert!(high_res.validate().is_ok());

        let sixteen_k = DecodeRequest {
            coded_width: 16_384,
            coded_height: 8_640,
            crop: crop(16_384, 8_640),
            surface_count: 64,
            ..good
        };
        assert!(sixteen_k.validate().is_ok());
    }

    #[test]
    fn adapter_feature_level_limits_and_bitstream_padding_follow_d3d11_spec() {
        assert_eq!(d3d11_texture2d_limits(0xb100), (16_384, 2_048));
        assert_eq!(d3d11_texture2d_limits(0xb000), (16_384, 2_048));
        assert_eq!(d3d11_texture2d_limits(0xa100), (8_192, 512));
        assert_eq!(d3d11_texture2d_limits(0xa000), (8_192, 512));
        assert_eq!(d3d11_texture2d_limits(0x9300), (4_096, 1));
        assert_eq!(d3d11_texture2d_limits(0x9100), (2_048, 1));
        assert_eq!(d3d11_texture2d_limits(0), (0, 0));

        // On FL 11 (max_dim = 16,384), a 30 MB bitstream request on a 1920x1088
        // stream pads height above 8192 without hitting a fixed 8192 clamp.
        let (pw_fl11, ph_fl11) =
            compute_bitstream_padded_dimensions(1920, 1088, 30_000_000, 16_384);
        assert_eq!(pw_fl11, 1920);
        assert!(ph_fl11 > 8192 && ph_fl11 <= 16_384 && ph_fl11 % 16 == 0);
        assert!(u64::from(pw_fl11) * u64::from(ph_fl11) * 3 / 2 >= 30_000_000);

        // On FL 10 (max_dim = 8,192), the same request respects the adapter's
        // actual 8192 Texture2D dimension ceiling and scales width accordingly.
        let (pw_fl10, ph_fl10) = compute_bitstream_padded_dimensions(1920, 1088, 30_000_000, 8_192);
        assert_eq!(ph_fl10, 8_192);
        assert!(pw_fl10 > 1920 && pw_fl10 <= 8_192 && pw_fl10 % 16 == 0);
        assert!(u64::from(pw_fl10) * u64::from(ph_fl10) * 3 / 2 >= 30_000_000);

        // Adapter-capability & budget validation.
        let req_12k = DecodeRequest {
            codec: VideoCodec::Hevc,
            bit_depth: BitDepth::Ten,
            pixel_format: PixelFormat::P010,
            coded_width: 12_288,
            coded_height: 6_912,
            crop: crop(12_288, 6_912),
            surface_count: 48,
        };
        let aligned = req_12k.aligned_surface_pool_bytes(None);
        // Accepted on FL 11 when within budget or uncapped (YOLO).
        assert!(
            validate_adapter_surface_allocation(12_288, 6_912, 48, 0xb100, aligned, None).is_ok()
        );
        assert!(validate_adapter_surface_allocation(
            12_288,
            6_912,
            48,
            0xb100,
            aligned,
            Some(aligned)
        )
        .is_ok());
        // Rejected when over active memory budget.
        let budget_err = validate_adapter_surface_allocation(
            12_288,
            6_912,
            48,
            0xb100,
            aligned,
            Some(aligned - 1),
        )
        .unwrap_err();
        assert!(budget_err.contains("memory budget"), "got: {budget_err}");
        // Rejected on FL 10 because 12,288 exceeds FL 10's 8,192 Texture2D limit.
        let fl10_err =
            validate_adapter_surface_allocation(12_288, 6_912, 48, 0xa000, aligned, None)
                .unwrap_err();
        assert!(fl10_err.contains("8192"), "got: {fl10_err}");
        // Rejected on FL 11 only above FL 11's actual 2,048 texture-array slice limit.
        let array_err =
            validate_adapter_surface_allocation(1920, 1088, 2_049, 0xb100, 1024, None).unwrap_err();
        assert!(array_err.contains("2048"), "got: {array_err}");
    }

    #[test]
    fn an_nv12_surface_becomes_planar_planes() {
        let width = 4usize;
        let height = 4usize;
        let stride = 8usize;
        let mut surface = vec![0u8; stride * height + stride * height / 2];
        for row in 0..height {
            for column in 0..width {
                surface[row * stride + column] = (row * 10 + column) as u8;
            }
        }
        for row in 0..height / 2 {
            for column in 0..width {
                surface[stride * height + row * stride + column] = (200 + column) as u8;
            }
        }
        let planes = planar_from_nv12(&surface, stride, height as u32, crop(4, 4)).expect("planar");
        match planes {
            Planes::Eight { y, u, v } => {
                assert_eq!(y.len(), 16);
                assert_eq!(u.len(), 4);
                assert_eq!(v.len(), 4);
                assert_eq!(y[0], 0);
                assert_eq!(y[4], 10);
                assert_eq!(u[0], 200);
                assert_eq!(v[0], 201);
            }
            other => panic!("unexpected planes: {other:?}"),
        }
    }

    #[test]
    fn a_cropped_nv12_surface_uses_coded_height_for_chroma_and_checks_bounds() {
        // Simulate a 1088 -> 1080 style surface with coded_height > crop.height
        // and non-zero (left, top) offsets, asserting exact Y, U, and V samples.
        let stride = 16usize;
        let coded_h = 8usize;
        let mut surface = vec![0u8; stride * coded_h + stride * coded_h / 2];
        for row in 0..coded_h {
            for col in 0..stride {
                surface[row * stride + col] = (10 + row * 12 + col) as u8;
            }
        }
        let chroma_base = stride * coded_h;
        for crow in 0..coded_h / 2 {
            for pair in 0..stride / 2 {
                surface[chroma_base + crow * stride + pair * 2] = (140 + crow * 10 + pair) as u8;
                surface[chroma_base + crow * stride + pair * 2 + 1] =
                    (200 + crow * 10 + pair) as u8;
            }
        }

        // Crop (left=4, top=2, width=6, height=4) inside coded_height=8.
        let planes = planar_from_nv12(
            &surface,
            stride,
            coded_h as u32,
            CropRect {
                left: 4,
                top: 2,
                width: 6,
                height: 4,
            },
        )
        .expect("cropped nv12");
        match planes {
            Planes::Eight { y, u, v } => {
                assert_eq!(y.len(), 24);
                assert_eq!(u.len(), 6);
                assert_eq!(v.len(), 6);
                // Luma row 0 comes from coded row 2, col 4..10.
                assert_eq!(y[0], (10 + 2 * 12 + 4) as u8);
                assert_eq!(y[6], (10 + 3 * 12 + 4) as u8);
                // Chroma row 0 comes from coded chroma row top/2 = 1, pair left/2 = 2..5.
                assert_eq!(u[0], 140 + 1 * 10 + 2);
                assert_eq!(v[0], 200 + 1 * 10 + 2);
                assert_eq!(u[2], 140 + 1 * 10 + 4);
                assert_eq!(v[2], 200 + 1 * 10 + 4);
                assert_eq!(u[3], 140 + 2 * 10 + 2);
                assert_eq!(v[3], 200 + 2 * 10 + 2);
            }
            other => panic!("unexpected planes: {other:?}"),
        }

        // Bottom-cropped 1088 -> 1080 case (top=0, height=4, coded_height=8).
        let planes_bottom = planar_from_nv12(
            &surface,
            stride,
            coded_h as u32,
            CropRect {
                left: 0,
                top: 0,
                width: 8,
                height: 4,
            },
        )
        .expect("bottom-cropped nv12");
        match planes_bottom {
            Planes::Eight { u, v, .. } => {
                assert_eq!(u[0], 140);
                assert_eq!(v[0], 200);
                assert_eq!(u[4], 150);
                assert_eq!(v[4], 210);
            }
            other => panic!("unexpected planes: {other:?}"),
        }

        // Out-of-bounds crops must return Err rather than panic.
        assert!(planar_from_nv12(
            &surface,
            stride,
            coded_h as u32,
            CropRect {
                left: 12,
                top: 0,
                width: 8,
                height: 4,
            }
        )
        .is_err());
        assert!(planar_from_nv12(
            &surface,
            stride,
            coded_h as u32,
            CropRect {
                left: 0,
                top: 6,
                width: 8,
                height: 4,
            }
        )
        .is_err());
    }

    #[test]
    fn a_p010_surface_shifts_msb_samples_and_crops_chroma_from_coded_height() {
        let coded_h = 6usize;
        let stride = 16usize; // 8 u16 samples per row
        let mut surface = vec![0u8; stride * coded_h + stride * coded_h / 2];
        for row in 0..coded_h {
            for col in 0..8usize {
                let sample10 = (100 + row * 20 + col) as u16;
                let p010_word = sample10 << 6;
                let off = row * stride + col * 2;
                surface[off..off + 2].copy_from_slice(&p010_word.to_le_bytes());
            }
        }
        let chroma_base = stride * coded_h;
        for crow in 0..coded_h / 2 {
            for pair in 0..4usize {
                let u10 = (500 + crow * 10 + pair) as u16;
                let v10 = (700 + crow * 10 + pair) as u16;
                let off = chroma_base + crow * stride + pair * 4;
                surface[off..off + 2].copy_from_slice(&(u10 << 6).to_le_bytes());
                surface[off + 2..off + 4].copy_from_slice(&(v10 << 6).to_le_bytes());
            }
        }

        let planes = planar_from_p010(
            &surface,
            stride,
            coded_h as u32,
            CropRect {
                left: 2,
                top: 2,
                width: 4,
                height: 2,
            },
        )
        .expect("cropped p010");
        match planes {
            Planes::Ten { y, u, v } => {
                assert_eq!(y.len(), 8);
                assert_eq!(u.len(), 2);
                assert_eq!(v.len(), 2);
                assert_eq!(y[0], 100 + 2 * 20 + 2);
                assert_eq!(y[4], 100 + 3 * 20 + 2);
                assert_eq!(u[0], 500 + 1 * 10 + 1);
                assert_eq!(v[0], 700 + 1 * 10 + 1);
                assert_eq!(u[1], 500 + 1 * 10 + 2);
                assert_eq!(v[1], 700 + 1 * 10 + 2);
            }
            other => panic!("unexpected planes: {other:?}"),
        }

        // OOB crop must fail cleanly without panicking.
        assert!(planar_from_p010(
            &surface,
            stride,
            coded_h as u32,
            CropRect {
                left: 6,
                top: 0,
                width: 4,
                height: 2,
            }
        )
        .is_err());
    }

    #[test]
    fn capability_probe_marks_profiles_without_nv12_or_p010_unavailable() {
        // 1. No recognized profiles -> unavailable with reason.
        let (avail_empty, reason_empty) = capabilities_availability(&[]);
        assert!(!avail_empty);
        assert!(!reason_empty.is_empty());

        // 2. Recognized profiles where both NV12 and P010 are false -> unavailable with reason.
        let h264_profile = *profiles_for(VideoCodec::H264, BitDepth::Eight)[0];
        let av1_profile = *profiles_for(VideoCodec::Av1, BitDepth::Eight)[0];
        let unusable = [
            ProfileSupport {
                profile: h264_profile,
                nv12: false,
                p010: false,
            },
            ProfileSupport {
                profile: av1_profile,
                nv12: false,
                p010: false,
            },
        ];
        assert!(!unusable[0].has_supported_output_format());
        assert!(!unusable[1].has_supported_output_format());
        let (avail_none, reason_none) = capabilities_availability(&unusable);
        assert!(
            !avail_none,
            "adapter with nv12=false and p010=false on all profiles must not report available"
        );
        assert!(
            reason_none.contains("NV12") && reason_none.contains("P010"),
            "unavailable reason should explain missing NV12/P010 support, got: {reason_none}"
        );

        // 3. At least one recognized profile with NV12 or P010 support -> available.
        let with_nv12 = [
            unusable[0],
            ProfileSupport {
                profile: av1_profile,
                nv12: true,
                p010: false,
            },
        ];
        let (avail_nv12, reason_nv12) = capabilities_availability(&with_nv12);
        assert!(avail_nv12);
        assert!(reason_nv12.is_empty());

        let with_p010 = [
            unusable[0],
            ProfileSupport {
                profile: av1_profile,
                nv12: false,
                p010: true,
            },
        ];
        let (avail_p010, reason_p010) = capabilities_availability(&with_p010);
        assert!(avail_p010);
        assert!(reason_p010.is_empty());
    }

    #[test]
    fn dynamic_readback_crop_extracts_smaller_and_odd_av1_frames_from_sequence_max_surface() {
        // Sequence-max allocated surface: 16x12 NV12 (stride 16) and P010 (stride 32).
        assert!(validate_readback_crop(crop(10, 6), 16, 12).is_ok());
        assert!(validate_readback_crop(crop(11, 7), 16, 12).is_ok());
        assert!(validate_readback_crop(crop(17, 6), 16, 12).is_err());
        assert!(validate_readback_crop(crop(0, 6), 16, 12).is_err());
        assert!(validate_readback_crop(
            CropRect {
                left: 1,
                top: 0,
                width: 8,
                height: 6,
            },
            16,
            12
        )
        .is_err());

        // NV12 surface allocated at coded_height = 12, stride = 16; read back dynamic 11x7 crop.
        let stride_nv12 = 16usize;
        let coded_h = 12usize;
        let mut nv12 = vec![0u8; stride_nv12 * coded_h + stride_nv12 * coded_h / 2];
        for r in 0..coded_h {
            for c in 0..stride_nv12 {
                nv12[r * stride_nv12 + c] = (20 + r * 10 + c) as u8;
            }
        }
        let chroma_base = stride_nv12 * coded_h;
        for cr in 0..coded_h / 2 {
            for cp in 0..stride_nv12 / 2 {
                nv12[chroma_base + cr * stride_nv12 + cp * 2] = (100 + cr * 8 + cp) as u8;
                nv12[chroma_base + cr * stride_nv12 + cp * 2 + 1] = (180 + cr * 8 + cp) as u8;
            }
        }
        let planes8 = planar_from_nv12(&nv12, stride_nv12, coded_h as u32, crop(11, 7))
            .expect("dynamic odd NV12 crop");
        match planes8 {
            Planes::Eight { y, u, v } => {
                assert_eq!(y.len(), 11 * 7);
                assert_eq!(u.len(), 6 * 4);
                assert_eq!(v.len(), 6 * 4);
                assert_eq!(y[0], 20);
                assert_eq!(y[6 * 11 + 10], (20 + 6 * 10 + 10) as u8);
                assert_eq!(u[0], 100);
                assert_eq!(v[0], 180);
                assert_eq!(u[3 * 6 + 5], 100 + 3 * 8 + 5);
                assert_eq!(v[3 * 6 + 5], 180 + 3 * 8 + 5);
            }
            other => panic!("unexpected planes: {other:?}"),
        }

        // P010 surface allocated at coded_height = 12, stride = 32; read back dynamic 10x6 and 11x7 crops.
        let stride_p010 = 32usize;
        let mut p010 = vec![0u8; stride_p010 * coded_h + stride_p010 * coded_h / 2];
        for r in 0..coded_h {
            for c in 0..16usize {
                let val = (100 + r * 16 + c) as u16;
                let off = r * stride_p010 + c * 2;
                p010[off..off + 2].copy_from_slice(&(val << 6).to_le_bytes());
            }
        }
        let p010_cb = stride_p010 * coded_h;
        for cr in 0..coded_h / 2 {
            for cp in 0..8usize {
                let uval = (400 + cr * 10 + cp) as u16;
                let vval = (700 + cr * 10 + cp) as u16;
                let off = p010_cb + cr * stride_p010 + cp * 4;
                p010[off..off + 2].copy_from_slice(&(uval << 6).to_le_bytes());
                p010[off + 2..off + 4].copy_from_slice(&(vval << 6).to_le_bytes());
            }
        }
        let planes10 = planar_from_p010(&p010, stride_p010, coded_h as u32, crop(11, 7))
            .expect("dynamic odd P010 crop");
        match planes10 {
            Planes::Ten { y, u, v } => {
                assert_eq!(y.len(), 11 * 7);
                assert_eq!(u.len(), 6 * 4);
                assert_eq!(v.len(), 6 * 4);
                assert_eq!(y[6 * 11 + 10], 100 + 6 * 16 + 10);
                assert_eq!(u[3 * 6 + 5], 400 + 3 * 10 + 5);
                assert_eq!(v[3 * 6 + 5], 700 + 3 * 10 + 5);
            }
            other => panic!("unexpected planes: {other:?}"),
        }
    }

    #[test]
    fn a_short_surface_is_refused() {
        assert!(planar_from_nv12(&[0u8; 3], 8, 4, crop(4, 4)).is_err());
        assert!(planar_from_p010(&[0u8; 3], 8, 2, crop(2, 2)).is_err());
    }

    #[test]
    fn the_platform_reports_what_it_can_decode() {
        let caps = probe();
        if cfg!(target_os = "windows") {
            assert_eq!(
                caps.available,
                caps.profiles
                    .iter()
                    .any(ProfileSupport::has_supported_output_format)
            );
            if caps.available {
                assert!(!caps.adapter.is_empty());
                assert_ne!(caps.adapter, "graphics video device");
                assert!(!caps.adapter_luid.is_empty());
                let (exp_dim, exp_array) = d3d11_texture2d_limits(caps.feature_level);
                assert_eq!(caps.max_texture_dimension, exp_dim);
                assert_eq!(caps.max_texture_array_size, exp_array);
                assert!(
                    caps.video_memory.live_os_budget && caps.video_memory.os_budget_bytes > 0,
                    "expected live OS video-memory budget from QueryVideoMemoryInfo, got {:?}",
                    caps.video_memory
                );
                assert!(caps.video_memory.available_bytes <= caps.video_memory.os_budget_bytes);
                let live_mem = query_adapter_memory(Some(&caps.adapter_luid))
                    .expect("live adapter memory query");
                assert!(live_mem.live_os_budget && live_mem.os_budget_bytes > 0);
                let all = enumerate_adapters();
                assert!(!all.is_empty());
                assert!(all.iter().any(|a| a.adapter_luid == caps.adapter_luid));
            } else {
                assert!(!caps.reason.is_empty());
            }
        } else {
            assert!(!caps.available);
            assert!(!caps.reason.is_empty());
            assert!(caps.profiles.is_empty());
            assert!(caps.adapter.is_empty());
        }
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn dxgi_adapter3_iid_and_memory_info_layout_match_abi() {
        assert_eq!(std::mem::size_of::<platform::QueryVideoMemoryInfo>(), 32);
        let raw_iid: [u8; 16] = unsafe { std::mem::transmute(platform::IID_IDXGIADAPTER3) };
        assert_eq!(
            raw_iid,
            [
                0xa4, 0x67, 0x59, 0x64, 0x92, 0x13, 0x10, 0x43, 0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e,
                0x93, 0xfd
            ]
        );
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn enumerate_and_unknown_luid_release_com_objects_before_unloading_dxgi() {
        // Exercises DXGI factory and adapter RAII drop order directly,
        // including the unknown-LUID error path where `IDXGIFactory1` must be
        // released before `dxgi.dll` is unloaded.
        let adapters = enumerate_adapters();
        let _ = query_adapter_memory(None);
        let missing = probe_adapter(Some("0000000000000000"));
        assert!(!missing.available);
        assert!(
            missing.reason.contains("not found") || !missing.reason.is_empty(),
            "unexpected missing-adapter reason: {}",
            missing.reason
        );
        for adapter in &adapters {
            if !adapter.adapter_luid.is_empty() {
                let _ = query_adapter_memory(Some(&adapter.adapter_luid));
            }
        }
    }

    #[test]
    fn aligned_surface_pool_accounts_for_driver_pitch_and_granularity() {
        let req = DecodeRequest {
            codec: VideoCodec::H264,
            bit_depth: BitDepth::Eight,
            pixel_format: PixelFormat::Nv12,
            coded_width: 1920,
            coded_height: 1088,
            crop: crop(1920, 1080),
            surface_count: 6,
        };
        let nominal = req.surface_pool_bytes();
        let aligned_est = req.aligned_surface_pool_bytes(None);
        let aligned_wide = req.aligned_surface_pool_bytes(Some(2048));
        assert!(aligned_est >= nominal);
        assert!(aligned_wide >= aligned_est);
        assert_eq!(aligned_est % (64 * 1024), 0);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn live_adapter_opens_above_32_surfaces_and_enforces_adapter_capabilities_and_budget() {
        let caps = probe();
        if !caps.available {
            return;
        }
        assert!(caps.max_texture_dimension >= 8192);
        assert!(caps.max_texture_array_size >= 512);

        // 1. Opening with 40 surfaces (> old fixed 32-surface software limit)
        // must succeed on the live hardware adapter when within budget.
        let req_40 = DecodeRequest {
            codec: VideoCodec::H264,
            bit_depth: BitDepth::Eight,
            pixel_format: PixelFormat::Nv12,
            coded_width: 320,
            coded_height: 240,
            crop: crop(320, 240),
            surface_count: 40,
        };
        let dec_40 =
            Decoder::open_on_adapter_with_options(&req_40, Some(&caps.adapter_luid), 0, None)
                .expect("live D3D11VA adapter must accept 40 surfaces without a 32-surface cap");
        assert!(dec_40.surface_count() >= 40);
        drop(dec_40);

        // 2. Active memory budget ceiling must cleanly refuse the same 40-surface
        // pool before CreateTexture2D when the pool exceeds the budget.
        let budget_err =
            Decoder::open_on_adapter_with_options(&req_40, Some(&caps.adapter_luid), 0, Some(1024))
                .err()
                .expect("tight adapter memory budget must refuse 40-surface pool");
        assert!(
            budget_err.contains("memory budget"),
            "unexpected budget error: {budget_err}"
        );

        // 3. Dimensions above 8192 (up to the adapter's feature-level limit) must
        // pass pre-device validation and be decided by the actual D3D11 driver,
        // never rejected by an artificial 8192 software cap.
        if caps.max_texture_dimension > 8192 {
            let above_8k = DecodeRequest {
                codec: VideoCodec::Hevc,
                bit_depth: BitDepth::Eight,
                pixel_format: PixelFormat::Nv12,
                coded_width: 9600,
                coded_height: 5400,
                crop: crop(9600, 5400),
                surface_count: 4,
            };
            assert!(above_8k.validate().is_ok());
            match Decoder::open_on_adapter_with_options(
                &above_8k,
                Some(&caps.adapter_luid),
                0,
                None,
            ) {
                Ok(dec) => assert_eq!(dec.request().coded_width, 9600),
                Err(err) => {
                    assert!(
                        !err.contains("picture size is out of range"),
                        "must be decided by driver, not fixed 8192 check: {err}"
                    );
                }
            }
        }

        // 4. Exceeding the adapter's actual feature-level maximum texture
        // dimension must report the adapter's feature-level limit.
        let beyond_adapter = DecodeRequest {
            coded_width: caps.max_texture_dimension + 16,
            coded_height: 256,
            crop: crop(caps.max_texture_dimension + 16, 256),
            surface_count: 4,
            ..req_40
        };
        let fl_err = Decoder::open_on_adapter_with_options(
            &beyond_adapter,
            Some(&caps.adapter_luid),
            0,
            None,
        )
        .err()
        .expect("dimensions exceeding adapter feature-level max must be refused");
        assert!(
            fl_err.contains(&caps.max_texture_dimension.to_string()),
            "expected adapter max_texture_dimension in error, got: {fl_err}"
        );
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_session_exposes_bitstream_buffer_probe_helper() {
        let probe_fn: fn(&mut platform::Session) -> Result<u32, String> =
            platform::Session::probe_bitstream_buffer_size;
        let _ = probe_fn;
    }

    #[test]
    fn pack_nv12_and_p010_roundtrip_with_odd_dimensions_and_padding() {
        // 8-bit NV12 with odd frame dimensions inside larger even surface
        let frame8 = PlanarFrame {
            width: 11,
            height: 7,
            planes: Planes::Eight {
                y: (0..77u8).map(|i| 16 + i * 2).collect(),
                u: (0..24u8).map(|i| 80 + i * 3).collect(),
                v: (0..24u8).map(|i| 140 + i * 2).collect(),
            },
        };
        let stride8 = 32usize;
        let mut nv12 = vec![0u8; stride8 * 12 * 3 / 2];
        pack_nv12_from_planar(&frame8, &mut nv12, stride8, 16, 12).expect("pack nv12");
        let unpacked8 = planar_from_nv12(&nv12, stride8, 12, crop(11, 7)).expect("unpack nv12");
        assert_eq!(unpacked8, frame8.planes);
        // Verify edge replication into padded column 11..16 on row 0
        assert_eq!(nv12[11], nv12[10]);
        assert_eq!(nv12[15], nv12[10]);

        // 10-bit P010 with odd frame dimensions inside larger even surface
        let frame10 = PlanarFrame {
            width: 11,
            height: 7,
            planes: Planes::Ten {
                y: (0..77u16).map(|i| 64 + i * 9).collect(),
                u: (0..24u16).map(|i| 300 + i * 11).collect(),
                v: (0..24u16).map(|i| 600 + i * 7).collect(),
            },
        };
        let stride10 = 64usize;
        let mut p010 = vec![0u8; stride10 * 12 * 3 / 2];
        pack_p010_from_planar(&frame10, &mut p010, stride10, 16, 12).expect("pack p010");
        let unpacked10 = planar_from_p010(&p010, stride10, 12, crop(11, 7)).expect("unpack p010");
        assert_eq!(unpacked10, frame10.planes);
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn non_windows_session_reports_platform_unavailable() {
        let req = DecodeRequest {
            codec: VideoCodec::H264,
            bit_depth: BitDepth::Eight,
            pixel_format: PixelFormat::Nv12,
            coded_width: 320,
            coded_height: 240,
            crop: crop(320, 240),
            surface_count: 4,
        };
        let err = Decoder::open(&req)
            .err()
            .expect("non-Windows D3D11VA session must report unavailable");
        assert!(
            err.contains(std::env::consts::OS),
            "expected OS name in error, got: {err}"
        );
        assert!(enumerate_adapters().is_empty());
        assert!(query_adapter_memory(None).is_none());
    }
}
