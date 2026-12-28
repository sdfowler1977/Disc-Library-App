//! DDS texture import and export for stills and image sequences.
//!
//! A DDS file is a fixed 124-byte header, an optional 20-byte DirectX 10
//! extension header, and the pixel data of every mipmap level, base level
//! first. This module writes and reads that container across uncompressed
//! 8-bit RGBA, 16-bit unsigned RGBA, 16-bit half-float RGBA, and block
//! compressed BC1, BC2, BC3, BC4, BC5, BC6H, and BC7 layouts implemented
//! entirely in-house in Rust.
//!
//! Both directions preserve source precision, alpha, and rational frame rates
//! end to end, schedule independent frame and block work across CPU workers
//! under the active R16 resource budget (honoring explicit worker counts and
//! lifting software caps in YOLO mode), and reject escaping filename prefixes
//! before touching the filesystem.

use std::fs;
use std::path::{Component, Path, PathBuf};

use disc_library::mezzanine_codecs::{encode_prores_rgba16, ProResProfile};
use disc_library::time_remap::{Colour, Picture};
use serde_json::{json, Map, Value};

use crate::dds_bc::{
    decode_bc4_snorm_block_u16, decode_bc4_unorm_block, decode_bc5_snorm_block_u16,
    decode_bc5_unorm_block, decode_bc6h_block, decode_bc7_block, encode_bc4_unorm_block,
    encode_bc5_unorm_block, encode_bc6h_uf16_block, encode_bc7_unorm_block, f16_to_u16_unorm,
    f32_to_u16_unorm, u16_unorm_to_f16,
};
use crate::footage::{pack_b64a, PrecisionFrame, PrecisionVideoReader};
use crate::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use crate::memory_budget::{
    self, BudgetConfig, BudgetLease, BudgetPolicy, Ceiling, MemoryCapacity, ResourceMode,
    UNBOUNDED_CEILING,
};

/// The operation name the served surface publishes this operation under.
pub const OPERATION: &str = "dds_sequence";

/// The actions the operation answers, in the order the panels list them.
pub const ACTIONS: &[&str] = &["export", "import", "status"];

/// The four bytes that open every DDS file.
const DDS_MAGIC: u32 = 0x2053_4444;

/// The size of the magic in bytes.
const DDS_MAGIC_SIZE: usize = 4;

/// The size of the classic DDS header in bytes.
const DDS_HEADER_SIZE: usize = 124;

/// The size of the DDS pixel format structure in bytes.
const DDS_PIXELFORMAT_SIZE: usize = 32;

/// The size of the DirectX 10 extension header in bytes.
const DDS_HEADER_DXT10_SIZE: usize = 20;

/// Header flags.
const DDSD_CAPS: u32 = 0x0000_0001;
const DDSD_HEIGHT: u32 = 0x0000_0002;
const DDSD_WIDTH: u32 = 0x0000_0004;
const DDSD_PITCH: u32 = 0x0000_0008;
const DDSD_PIXELFORMAT: u32 = 0x0000_1000;
const DDSD_MIPMAPCOUNT: u32 = 0x0002_0000;
const DDSD_LINEARSIZE: u32 = 0x0008_0000;

/// Surface caps flags.
const DDSCAPS_COMPLEX: u32 = 0x0000_0008;
const DDSCAPS_TEXTURE: u32 = 0x0000_1000;
const DDSCAPS_MIPMAP: u32 = 0x0040_0000;

/// Pixel format flags.
const DDPCAPS_ALPHAPIXELS: u32 = 0x0000_0001;
const DDPCAPS_ALPHA: u32 = 0x0000_0002;
const DDPCAPS_FOURCC: u32 = 0x0000_0004;
const DDPCAPS_RGB: u32 = 0x0000_0040;

/// FourCC codes.
const DX10_FOURCC: u32 = 0x3031_5844; // "DX10"
const DXT1_FOURCC: u32 = 0x3154_5844; // "DXT1"
const DXT3_FOURCC: u32 = 0x3354_5844; // "DXT3"
const DXT5_FOURCC: u32 = 0x3554_5844; // "DXT5"
const ATI1_FOURCC: u32 = 0x3149_5441; // "ATI1"
const BC4U_FOURCC: u32 = 0x5534_4342; // "BC4U"
const BC4S_FOURCC: u32 = 0x5334_4342; // "BC4S"
const ATI2_FOURCC: u32 = 0x3249_5441; // "ATI2"
const BC5U_FOURCC: u32 = 0x5535_4342; // "BC5U"
const BC5S_FOURCC: u32 = 0x5335_4342; // "BC5S"

/// Legacy D3DFMT numeric FourCC codes for high-precision uncompressed formats.
const D3DFMT_A16B16G16R16: u32 = 36;
const D3DFMT_A16B16G16R16F: u32 = 113;
const D3DFMT_A32B32G32R32F: u32 = 116;

/// DXGI format constants.
const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R16G16B16A16_UNORM: u32 = 11;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
const DXGI_FORMAT_BC1_UNORM: u32 = 70;
const DXGI_FORMAT_BC1_UNORM_SRGB: u32 = 72;
const DXGI_FORMAT_BC2_UNORM: u32 = 74;
const DXGI_FORMAT_BC2_UNORM_SRGB: u32 = 75;
const DXGI_FORMAT_BC3_UNORM: u32 = 77;
const DXGI_FORMAT_BC3_UNORM_SRGB: u32 = 78;
const DXGI_FORMAT_BC4_UNORM: u32 = 80;
const DXGI_FORMAT_BC4_SNORM: u32 = 81;
const DXGI_FORMAT_BC5_UNORM: u32 = 83;
const DXGI_FORMAT_BC5_SNORM: u32 = 84;
const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: u32 = 91;
const DXGI_FORMAT_BC6H_UF16: u32 = 95;
const DXGI_FORMAT_BC6H_SF16: u32 = 96;
const DXGI_FORMAT_BC7_UNORM: u32 = 98;
const DXGI_FORMAT_BC7_UNORM_SRGB: u32 = 99;

/// The resource dimension of a two dimensional texture.
const DXGI_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;

/// Default reader frame cache capacities for Standard and Performance modes.
const STANDARD_READ_CACHE_FRAMES: usize = 4;
const PERFORMANCE_READ_CACHE_FRAMES: usize = 8;

/// Reference 1080p RGBA16 frame footprint (bytes) used to size automatic YOLO
/// cache capacity from measured host memory without fixed software caps.
const YOLO_REFERENCE_FRAME_BYTES: u64 = 1920 * 1080 * 8;

/// Bytes per mebibyte for `memory_budget_mb`.
const BYTES_PER_MIB: u64 = 1024 * 1024;

/// Default bitrate (kbps) used when H.264 import is selected without a custom
/// `bitrate_kbps` override.
pub const DEFAULT_IMPORT_BITRATE_KBPS: u32 = 8_000;

/// The compression a written or read DDS file carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// Uncompressed 8-bit-per-channel RGBA (`B8G8R8A8_UNORM`).
    UncompressedRgba,
    /// Uncompressed 16-bit-per-channel RGBA (`R16G16B16A16_UNORM`).
    UncompressedRgba16,
    /// Uncompressed 16-bit half-float RGBA (`R16G16B16A16_FLOAT`).
    UncompressedRgba16f,
    /// BC1 (DXT1): two RGB565 endpoints and 2-bit selectors per texel.
    Bc1,
    /// BC2 (DXT3): explicit 4-bit alpha plane beside a BC1 colour block.
    Bc2,
    /// BC3 (DXT5): interpolated 3-bit alpha plane beside a BC1 colour block.
    Bc3,
    /// BC4 (ATI1): single-channel interpolated 3-bit block compression.
    Bc4,
    /// BC5 (ATI2): dual-channel (RG) interpolated 3-bit block compression.
    Bc5,
    /// BC6H (`BC6H_UF16`): 16-bit half-float HDR RGB block compression.
    Bc6,
    /// BC7 (`BC7_UNORM`): multi-mode high-precision RGBA block compression.
    Bc7,
}

impl Compression {
    /// The compression a name stands for.
    pub fn from_name(name: &str) -> Result<Compression, String> {
        Ok(match name.trim().to_ascii_lowercase().as_str() {
            "uncompressed_rgba" | "rgba" | "rgba8" | "a8r8g8b8" | "none" => {
                Compression::UncompressedRgba
            }
            "uncompressed_rgba16" | "rgba16" | "r16g16b16a16" | "r16g16b16a16_unorm" => {
                Compression::UncompressedRgba16
            }
            "uncompressed_rgba16f" | "rgba16f" | "r16g16b16a16f" | "r16g16b16a16_float" => {
                Compression::UncompressedRgba16f
            }
            "bc1" | "dxt1" => Compression::Bc1,
            "bc2" | "dxt3" => Compression::Bc2,
            "bc3" | "dxt5" => Compression::Bc3,
            "bc4" | "ati1" | "bc4u" | "bc4_unorm" => Compression::Bc4,
            "bc5" | "ati2" | "bc5u" | "bc5_unorm" => Compression::Bc5,
            "bc6" | "bc6h" | "bc6u" | "bc6h_uf16" => Compression::Bc6,
            "bc7" | "bc7_unorm" => Compression::Bc7,
            other => {
                return Err(format!(
                    "unknown compression {other}; choose uncompressed_rgba, uncompressed_rgba16, uncompressed_rgba16f, bc1, bc2, bc3, bc4, bc5, bc6 or bc7"
                ))
            }
        })
    }

    /// The canonical name this compression is reported under.
    pub fn name(self) -> &'static str {
        match self {
            Compression::UncompressedRgba => "uncompressed_rgba",
            Compression::UncompressedRgba16 => "uncompressed_rgba16",
            Compression::UncompressedRgba16f => "uncompressed_rgba16f",
            Compression::Bc1 => "bc1",
            Compression::Bc2 => "bc2",
            Compression::Bc3 => "bc3",
            Compression::Bc4 => "bc4",
            Compression::Bc5 => "bc5",
            Compression::Bc6 => "bc6",
            Compression::Bc7 => "bc7",
        }
    }

    /// The four character code of the classic header, when it has one.
    pub fn fourcc(self) -> Option<u32> {
        match self {
            Compression::UncompressedRgba => None,
            Compression::UncompressedRgba16 => Some(D3DFMT_A16B16G16R16),
            Compression::UncompressedRgba16f => Some(D3DFMT_A16B16G16R16F),
            Compression::Bc1 => Some(DXT1_FOURCC),
            Compression::Bc2 => Some(DXT3_FOURCC),
            Compression::Bc3 => Some(DXT5_FOURCC),
            Compression::Bc4 => Some(ATI1_FOURCC),
            Compression::Bc5 => Some(ATI2_FOURCC),
            Compression::Bc6 | Compression::Bc7 => None,
        }
    }

    /// Whether the DDS specification requires a DX10 extension header for this format.
    pub fn requires_dx10(self) -> bool {
        matches!(self, Compression::Bc6 | Compression::Bc7)
    }

    /// The DXGI format of this compression in a DirectX 10 header.
    pub fn dxgi_format(self) -> u32 {
        match self {
            Compression::UncompressedRgba => DXGI_FORMAT_B8G8R8A8_UNORM,
            Compression::UncompressedRgba16 => DXGI_FORMAT_R16G16B16A16_UNORM,
            Compression::UncompressedRgba16f => DXGI_FORMAT_R16G16B16A16_FLOAT,
            Compression::Bc1 => DXGI_FORMAT_BC1_UNORM,
            Compression::Bc2 => DXGI_FORMAT_BC2_UNORM,
            Compression::Bc3 => DXGI_FORMAT_BC3_UNORM,
            Compression::Bc4 => DXGI_FORMAT_BC4_UNORM,
            Compression::Bc5 => DXGI_FORMAT_BC5_UNORM,
            Compression::Bc6 => DXGI_FORMAT_BC6H_UF16,
            Compression::Bc7 => DXGI_FORMAT_BC7_UNORM,
        }
    }

    /// The effective output bit depth per channel for this format.
    pub fn bit_depth(self) -> u8 {
        match self {
            Compression::UncompressedRgba16
            | Compression::UncompressedRgba16f
            | Compression::Bc6 => 16,
            _ => 8,
        }
    }

    /// Whether this format preserves an alpha channel.
    pub fn carries_alpha(self) -> bool {
        matches!(
            self,
            Compression::UncompressedRgba
                | Compression::UncompressedRgba16
                | Compression::UncompressedRgba16f
                | Compression::Bc2
                | Compression::Bc3
                | Compression::Bc7
        )
    }

    /// The bytes one 4×4 block of this compression holds.
    fn bytes_per_block(self) -> usize {
        match self {
            Compression::UncompressedRgba
            | Compression::UncompressedRgba16
            | Compression::UncompressedRgba16f => 0,
            Compression::Bc1 | Compression::Bc4 => 8,
            Compression::Bc2
            | Compression::Bc3
            | Compression::Bc5
            | Compression::Bc6
            | Compression::Bc7 => 16,
        }
    }

    /// Bytes per pixel for uncompressed formats.
    fn bytes_per_pixel(self) -> usize {
        match self {
            Compression::UncompressedRgba => 4,
            Compression::UncompressedRgba16 | Compression::UncompressedRgba16f => 8,
            _ => 0,
        }
    }

    /// Whether this compression stores pixels in 4×4 blocks.
    fn block_compressed(self) -> bool {
        self.bytes_per_block() > 0
    }

    /// The number of 4×4 blocks across a surface edge.
    fn blocks(edge: u32) -> u64 {
        u64::from(edge.div_ceil(4))
    }

    /// The bytes the surface data of one mipmap level holds (checked against overflow).
    fn checked_level_bytes(self, width: u32, height: u32) -> Result<u64, String> {
        if self.block_compressed() {
            Self::blocks(width)
                .checked_mul(Self::blocks(height))
                .and_then(|n| n.checked_mul(self.bytes_per_block() as u64))
                .ok_or_else(|| format!("the DDS surface of {width} by {height} texels overflows size calculation"))
        } else {
            u64::from(width)
                .checked_mul(u64::from(height))
                .and_then(|n| n.checked_mul(self.bytes_per_pixel() as u64))
                .ok_or_else(|| format!("the DDS surface of {width} by {height} texels overflows size calculation"))
        }
    }

    /// The bytes the surface data of one level holds.
    #[cfg(test)]
    fn level_bytes(self, width: u32, height: u32) -> u64 {
        self.checked_level_bytes(width, height).unwrap_or(u64::MAX)
    }
}

/// How the header of a written DDS file is laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderStyle {
    /// Classic 124-byte header alone, describing the format with masks or a FourCC.
    Classic,
    /// Classic header carrying the `DX10` marker followed by a 20-byte DXGI extension header.
    Dx10,
}

impl HeaderStyle {
    /// The header style a name stands for.
    pub fn from_name(name: &str) -> Result<HeaderStyle, String> {
        Ok(match name.trim().to_ascii_lowercase().as_str() {
            "classic" | "dx7" | "legacy" => HeaderStyle::Classic,
            "dx10" | "extended" | "dxt10" => HeaderStyle::Dx10,
            other => return Err(format!("unknown header {other}; choose classic or dx10")),
        })
    }

    /// The name this header style is reported under.
    pub fn name(self) -> &'static str {
        match self {
            HeaderStyle::Classic => "classic",
            HeaderStyle::Dx10 => "dx10",
        }
    }
}

/// Where the alpha of a written picture comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    /// The alpha plane of the source picture, or full coverage when it has none.
    Source,
    /// Full coverage everywhere.
    Opaque,
    /// The colour of every texel multiplied by its alpha.
    Premultiplied,
}

impl AlphaMode {
    /// The alpha mode a name stands for.
    pub fn from_name(name: &str) -> Result<AlphaMode, String> {
        Ok(match name.trim().to_ascii_lowercase().as_str() {
            "source" | "keep" => AlphaMode::Source,
            "opaque" | "discard" | "none" => AlphaMode::Opaque,
            "premultiplied" | "premult" | "premultiplied_alpha" => AlphaMode::Premultiplied,
            other => {
                return Err(format!(
                    "unknown alpha {other}; choose source, opaque or premultiplied"
                ))
            }
        })
    }

    /// The name this alpha mode is reported under.
    pub fn name(self) -> &'static str {
        match self {
            AlphaMode::Source => "source",
            AlphaMode::Opaque => "opaque",
            AlphaMode::Premultiplied => "premultiplied",
        }
    }
}

/// The video codec used when importing a DDS sequence into a movie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportCodec {
    /// Automatically preserve full precision and alpha (`uncompressed_rgba` `b64a`).
    Auto,
    /// Uncompressed 16-bit RGBA (`b64a`), preserving precision, alpha, and exact dimensions.
    UncompressedRgba,
    /// SMPTE RDD 36 ProRes 4444 (`ap4h`) with 16-bit alpha.
    ProRes4444,
    /// SMPTE RDD 36 ProRes 4444 XQ (`ap4x`) with 16-bit alpha.
    ProRes4444Xq,
    /// H.264 (AVC) using the runtime-configured `bitrate_kbps`.
    H264,
}

impl ImportCodec {
    /// Parse an import codec name.
    pub fn from_name(name: &str) -> Result<ImportCodec, String> {
        Ok(match name.trim().to_ascii_lowercase().as_str() {
            "auto" => ImportCodec::Auto,
            "uncompressed_rgba" | "b64a" | "rgba16" => ImportCodec::UncompressedRgba,
            "prores_4444" | "ap4h" => ImportCodec::ProRes4444,
            "prores_4444_xq" | "ap4x" => ImportCodec::ProRes4444Xq,
            "h264" | "avc" => ImportCodec::H264,
            other => {
                return Err(format!(
                    "unknown import_codec {other}; choose auto, uncompressed_rgba, prores_4444, prores_4444_xq or h264"
                ))
            }
        })
    }

    /// Canonical name reported in JSON and settings.
    pub fn name(self) -> &'static str {
        match self {
            ImportCodec::Auto => "auto",
            ImportCodec::UncompressedRgba => "uncompressed_rgba",
            ImportCodec::ProRes4444 => "prores_4444",
            ImportCodec::ProRes4444Xq => "prores_4444_xq",
            ImportCodec::H264 => "h264",
        }
    }

    /// Resolve `Auto` to a concrete lossless precision/alpha-preserving codec.
    fn resolve(self) -> ImportCodec {
        match self {
            ImportCodec::Auto => ImportCodec::UncompressedRgba,
            concrete => concrete,
        }
    }
}

/// Validates a filename prefix so it cannot traverse directories or escape the
/// output folder on any platform.
pub fn validate_prefix(prefix: &str) -> Result<(), String> {
    if prefix.contains('/')
        || prefix.contains('\\')
        || prefix.contains(':')
        || prefix.contains('\0')
        || prefix.chars().any(char::is_control)
        || prefix.contains("..")
        || prefix == "."
    {
        return Err(format!(
            "dds_sequence.prefix must be a plain file name prefix without path separators, drive prefixes, control characters, or '..' traversal, found {prefix:?}"
        ));
    }
    Ok(())
}

/// Verify that a constructed frame file name is strictly a single safe filename
/// inside the output folder.
fn validate_frame_file_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > 255 {
        return Err(format!(
            "the file name {name:?} is empty or longer than 255 bytes"
        ));
    }
    let mut components = Path::new(name).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => {}
        _ => {
            return Err(format!(
                "the file name {name:?} escapes the output folder"
            ));
        }
    }
    let stem = name
        .split('.')
        .next()
        .unwrap_or("")
        .to_ascii_uppercase();
    if matches!(
        stem.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    ) {
        return Err(format!(
            "the file name {name:?} uses a reserved operating-system device name"
        ));
    }
    Ok(())
}

/// Writes a four character code into four bytes.
fn fourcc_bytes(code: u32) -> [u8; 4] {
    code.to_le_bytes()
}

/// Internal decoding variant covering signed/float/uncompressed DXGI extensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeFormat {
    UncompressedRgba8((usize, usize, usize, usize)),
    UncompressedRgba16,
    UncompressedRgba16f,
    UncompressedRgba32f,
    Bc1,
    Bc2,
    Bc3,
    Bc4Unorm,
    Bc4Snorm,
    Bc5Unorm,
    Bc5Snorm,
    Bc6hUf16,
    Bc6hSf16,
    Bc7,
}

impl DecodeFormat {
    fn compression(self) -> Compression {
        match self {
            DecodeFormat::UncompressedRgba8(_) => Compression::UncompressedRgba,
            DecodeFormat::UncompressedRgba16 => Compression::UncompressedRgba16,
            DecodeFormat::UncompressedRgba16f | DecodeFormat::UncompressedRgba32f => {
                Compression::UncompressedRgba16f
            }
            DecodeFormat::Bc1 => Compression::Bc1,
            DecodeFormat::Bc2 => Compression::Bc2,
            DecodeFormat::Bc3 => Compression::Bc3,
            DecodeFormat::Bc4Unorm | DecodeFormat::Bc4Snorm => Compression::Bc4,
            DecodeFormat::Bc5Unorm | DecodeFormat::Bc5Snorm => Compression::Bc5,
            DecodeFormat::Bc6hUf16 | DecodeFormat::Bc6hSf16 => Compression::Bc6,
            DecodeFormat::Bc7 => Compression::Bc7,
        }
    }

    fn bit_depth(self) -> u8 {
        match self {
            DecodeFormat::UncompressedRgba16
            | DecodeFormat::UncompressedRgba16f
            | DecodeFormat::UncompressedRgba32f
            | DecodeFormat::Bc6hUf16
            | DecodeFormat::Bc6hSf16 => 16,
            _ => 8,
        }
    }

    fn has_alpha(self) -> bool {
        match self {
            DecodeFormat::UncompressedRgba8((_, _, _, alpha)) => alpha != usize::MAX,
            DecodeFormat::UncompressedRgba16
            | DecodeFormat::UncompressedRgba16f
            | DecodeFormat::UncompressedRgba32f
            | DecodeFormat::Bc2
            | DecodeFormat::Bc3
            | DecodeFormat::Bc7 => true,
            DecodeFormat::Bc1
            | DecodeFormat::Bc4Unorm
            | DecodeFormat::Bc4Snorm
            | DecodeFormat::Bc5Unorm
            | DecodeFormat::Bc5Snorm
            | DecodeFormat::Bc6hUf16
            | DecodeFormat::Bc6hSf16 => false,
        }
    }
}

/// A decoded DDS picture: the base mipmap level (in both 16-bit full precision
/// and 8-bit view) and the shape of the file it came from.
#[derive(Clone, Debug)]
pub struct DdsImage {
    /// The width of the base level in texels.
    pub width: u32,
    /// The height of the base level in texels.
    pub height: u32,
    /// The compression the file carries.
    pub compression: Compression,
    /// The header style the file uses.
    pub header: HeaderStyle,
    /// The number of mipmap levels the file holds, the base level included.
    pub mip_count: u32,
    /// Effective bit depth per channel carried by the DDS surface (8 or 16).
    pub bit_depth: u8,
    /// Whether the DDS format carried an alpha channel.
    pub has_alpha: bool,
    /// Full 16-bit straight RGBA samples of the base level, four `u16` per texel.
    pub rgba16: Vec<u16>,
    /// 8-bit straight RGBA samples of the base level, four bytes per texel.
    pub rgba: Vec<u8>,
}

/// A parsed DDS header.
#[derive(Clone, Debug)]
struct ParsedHeader {
    width: u32,
    height: u32,
    mip_count: u32,
    format: DecodeFormat,
    header: HeaderStyle,
}

/// The byte offset of a channel inside a little-endian 32-bit pixel, derived
/// from its mask.
fn channel_offset(mask: u32) -> Option<usize> {
    if mask == 0 {
        return None;
    }
    let shift = mask.trailing_zeros();
    if shift % 8 != 0 {
        return None;
    }
    let width = mask.count_ones();
    if width == 0 || width > 8 {
        return None;
    }
    if (mask >> shift) != (1u32 << width) - 1 {
        return None;
    }
    Some((shift / 8) as usize)
}

/// Parses the header of a DDS file without any fixed pixel-dimension ceiling.
fn parse_header(bytes: &[u8]) -> Result<ParsedHeader, String> {
    if bytes.len() < 4 {
        return Err("the file is too short to hold a DDS header".to_owned());
    }
    let read_u32 = |at: usize| -> Result<u32, String> {
        let end = at.checked_add(4).ok_or("the DDS header is cut short")?;
        if bytes.len() < end {
            return Err("the DDS header is cut short".to_owned());
        }
        Ok(u32::from_le_bytes([
            bytes[at],
            bytes[at + 1],
            bytes[at + 2],
            bytes[at + 3],
        ]))
    };
    if read_u32(0)? != DDS_MAGIC {
        return Err("the file does not open with the DDS magic".to_owned());
    }
    let size = read_u32(DDS_MAGIC_SIZE)?;
    if size != DDS_HEADER_SIZE as u32 {
        return Err(format!(
            "the DDS header declares itself to be {size} bytes rather than {DDS_HEADER_SIZE}"
        ));
    }
    let height = read_u32(DDS_MAGIC_SIZE + 8)?;
    let width = read_u32(DDS_MAGIC_SIZE + 12)?;
    let mip_count = read_u32(DDS_MAGIC_SIZE + 24)?;
    if width == 0 || height == 0 {
        return Err("the DDS header names a surface with no texels".to_owned());
    }
    let pixel_format_at = DDS_MAGIC_SIZE + DDS_HEADER_SIZE - 52;
    let pf_size = read_u32(pixel_format_at)?;
    if pf_size != DDS_PIXELFORMAT_SIZE as u32 {
        return Err(format!(
            "the DDS pixel format declares itself to be {pf_size} bytes rather than {DDS_PIXELFORMAT_SIZE}"
        ));
    }
    let pf_flags = read_u32(pixel_format_at + 4)?;
    let pf_fourcc = read_u32(pixel_format_at + 8)?;
    let masks = [
        read_u32(pixel_format_at + 16)?,
        read_u32(pixel_format_at + 20)?,
        read_u32(pixel_format_at + 24)?,
        read_u32(pixel_format_at + 28)?,
    ];
    let mut header_style = HeaderStyle::Classic;
    let format = if pf_flags & DDPCAPS_FOURCC != 0 {
        match pf_fourcc {
            DXT1_FOURCC => DecodeFormat::Bc1,
            DXT3_FOURCC => DecodeFormat::Bc2,
            DXT5_FOURCC => DecodeFormat::Bc3,
            ATI1_FOURCC | BC4U_FOURCC => DecodeFormat::Bc4Unorm,
            BC4S_FOURCC => DecodeFormat::Bc4Snorm,
            ATI2_FOURCC | BC5U_FOURCC => DecodeFormat::Bc5Unorm,
            BC5S_FOURCC => DecodeFormat::Bc5Snorm,
            D3DFMT_A16B16G16R16 => DecodeFormat::UncompressedRgba16,
            D3DFMT_A16B16G16R16F => DecodeFormat::UncompressedRgba16f,
            D3DFMT_A32B32G32R32F => DecodeFormat::UncompressedRgba32f,
            DX10_FOURCC => {
                header_style = HeaderStyle::Dx10;
                let ext_at = DDS_MAGIC_SIZE + DDS_HEADER_SIZE;
                let dxgi = read_u32(ext_at)?;
                match dxgi {
                    DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => {
                        DecodeFormat::UncompressedRgba8((2, 1, 0, 3))
                    }
                    DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => {
                        DecodeFormat::UncompressedRgba8((0, 1, 2, 3))
                    }
                    DXGI_FORMAT_R16G16B16A16_UNORM => DecodeFormat::UncompressedRgba16,
                    DXGI_FORMAT_R16G16B16A16_FLOAT => DecodeFormat::UncompressedRgba16f,
                    DXGI_FORMAT_R32G32B32A32_FLOAT => DecodeFormat::UncompressedRgba32f,
                    DXGI_FORMAT_BC1_UNORM | DXGI_FORMAT_BC1_UNORM_SRGB => DecodeFormat::Bc1,
                    DXGI_FORMAT_BC2_UNORM | DXGI_FORMAT_BC2_UNORM_SRGB => DecodeFormat::Bc2,
                    DXGI_FORMAT_BC3_UNORM | DXGI_FORMAT_BC3_UNORM_SRGB => DecodeFormat::Bc3,
                    DXGI_FORMAT_BC4_UNORM => DecodeFormat::Bc4Unorm,
                    DXGI_FORMAT_BC4_SNORM => DecodeFormat::Bc4Snorm,
                    DXGI_FORMAT_BC5_UNORM => DecodeFormat::Bc5Unorm,
                    DXGI_FORMAT_BC5_SNORM => DecodeFormat::Bc5Snorm,
                    DXGI_FORMAT_BC6H_UF16 => DecodeFormat::Bc6hUf16,
                    DXGI_FORMAT_BC6H_SF16 => DecodeFormat::Bc6hSf16,
                    DXGI_FORMAT_BC7_UNORM | DXGI_FORMAT_BC7_UNORM_SRGB => DecodeFormat::Bc7,
                    other => {
                        return Err(format!(
                            "the DirectX 10 header names DXGI format {other}, which this reader does not decode"
                        ))
                    }
                }
            }
            other => {
                return Err(format!(
                    "the DDS pixel format carries the four character code {}, which this reader does not decode",
                    String::from_utf8_lossy(&fourcc_bytes(other))
                ))
            }
        }
    } else {
        let Some(red) = channel_offset(masks[0]) else {
            return Err(
                "the DDS pixel format is neither a known four character code nor a readable mask set".to_owned(),
            );
        };
        let green =
            channel_offset(masks[1]).ok_or("the DDS red, green and blue masks are not readable")?;
        let blue =
            channel_offset(masks[2]).ok_or("the DDS red, green and blue masks are not readable")?;
        let alpha = channel_offset(masks[3]);
        DecodeFormat::UncompressedRgba8((red, green, blue, alpha.unwrap_or(usize::MAX)))
    };

    Ok(ParsedHeader {
        width,
        height,
        mip_count: if mip_count == 0 { 1 } else { mip_count },
        format,
        header: header_style,
    })
}

/// The number of mipmap levels a surface of the given size holds, base level included.
pub fn mipmap_count(width: u32, height: u32) -> u32 {
    let largest = width.max(height);
    let mut levels = 1u32;
    let mut edge = largest;
    while edge > 1 {
        edge /= 2;
        levels += 1;
    }
    levels
}

/// Builds the whole mipmap chain of an 8-bit RGBA picture, base level first.
pub fn generate_mipmaps(rgba: &[u8], width: u32, height: u32) -> Vec<(u32, u32, Vec<u8>)> {
    let mut chain = vec![(width, height, rgba.to_vec())];
    let mut current_width = width;
    let mut current_height = height;
    while current_width > 1 || current_height > 1 {
        let next_width = (current_width / 2).max(1);
        let next_height = (current_height / 2).max(1);
        let previous = &chain[chain.len() - 1];
        let mut next = vec![0u8; next_width as usize * next_height as usize * 4];
        for y in 0..next_height as usize {
            for x in 0..next_width as usize {
                let mut total = [0u32; 4];
                for dy in 0..2usize {
                    for dx in 0..2usize {
                        let sx = (x * 2 + dx).min(previous.0 as usize - 1);
                        let sy = (y * 2 + dy).min(previous.1 as usize - 1);
                        let at = (sy * previous.0 as usize + sx) * 4;
                        for channel in 0..4 {
                            total[channel] += u32::from(previous.2[at + channel]);
                        }
                    }
                }
                let at = (y * next_width as usize + x) * 4;
                for channel in 0..4 {
                    next[at + channel] = (total[channel] / 4) as u8;
                }
            }
        }
        chain.push((next_width, next_height, next));
        current_width = next_width;
        current_height = next_height;
    }
    chain
}

/// Builds the whole mipmap chain of a 16-bit RGBA picture in full 16-bit precision.
fn generate_mipmaps_16(rgba16: &[u16], width: u32, height: u32) -> Vec<(u32, u32, Vec<u16>)> {
    let mut chain = vec![(width, height, rgba16.to_vec())];
    let mut current_width = width;
    let mut current_height = height;
    while current_width > 1 || current_height > 1 {
        let next_width = (current_width / 2).max(1);
        let next_height = (current_height / 2).max(1);
        let previous = &chain[chain.len() - 1];
        let mut next = vec![0u16; next_width as usize * next_height as usize * 4];
        for y in 0..next_height as usize {
            for x in 0..next_width as usize {
                let mut total = [0u32; 4];
                for dy in 0..2usize {
                    for dx in 0..2usize {
                        let sx = (x * 2 + dx).min(previous.0 as usize - 1);
                        let sy = (y * 2 + dy).min(previous.1 as usize - 1);
                        let at = (sy * previous.0 as usize + sx) * 4;
                        for channel in 0..4 {
                            total[channel] += u32::from(previous.2[at + channel]);
                        }
                    }
                }
                let at = (y * next_width as usize + x) * 4;
                for channel in 0..4 {
                    next[at + channel] = ((total[channel] + 2) / 4) as u16;
                }
            }
        }
        chain.push((next_width, next_height, next));
        current_width = next_width;
        current_height = next_height;
    }
    chain
}

/// Writes one BC1 colour block: two RGB565 endpoints and sixteen 2-bit selectors.
fn encode_bc1_color(block: &[[u8; 4]; 16]) -> [u8; 8] {
    let mut sum = [0u32; 3];
    for texel in block.iter() {
        for channel in 0..3 {
            sum[channel] += u32::from(texel[channel]);
        }
    }
    let mean = [sum[0] / 16, sum[1] / 16, sum[2] / 16];
    let to_u32 = |texel: &[u8; 4]| {
        [
            u32::from(texel[0]),
            u32::from(texel[1]),
            u32::from(texel[2]),
        ]
    };
    let distance = |texel: &[u8; 4], target: [u32; 3]| -> u32 {
        let mut total = 0u32;
        for channel in 0..3 {
            let delta = i32::from(texel[channel]) - target[channel] as i32;
            total += (delta * delta) as u32;
        }
        total
    };
    let mut first = 0usize;
    let mut best = 0u32;
    for (index, texel) in block.iter().enumerate() {
        let found = distance(texel, mean);
        if found > best {
            best = found;
            first = index;
        }
    }
    let mut second = 0usize;
    let mut best = 0u32;
    for (index, texel) in block.iter().enumerate() {
        let found = distance(texel, to_u32(&block[first]));
        if found > best {
            best = found;
            second = index;
        }
    }
    let mut c0 = to_rgb565(&block[first]);
    let mut c1 = to_rgb565(&block[second]);
    if c0 <= c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    if c0 == c1 {
        c1 = c1.saturating_sub(1);
        if c0 == c1 {
            c0 = c0.saturating_add(1);
        }
    }
    let ends: [[u32; 3]; 2] = [
        [
            u32::from(from_rgb565(c0)[0]),
            u32::from(from_rgb565(c0)[1]),
            u32::from(from_rgb565(c0)[2]),
        ],
        [
            u32::from(from_rgb565(c1)[0]),
            u32::from(from_rgb565(c1)[1]),
            u32::from(from_rgb565(c1)[2]),
        ],
    ];
    let palette = [
        ends[0],
        ends[1],
        [
            (2 * ends[0][0] + ends[1][0]) / 3,
            (2 * ends[0][1] + ends[1][1]) / 3,
            (2 * ends[0][2] + ends[1][2]) / 3,
        ],
        [
            (ends[0][0] + 2 * ends[1][0]) / 3,
            (ends[0][1] + 2 * ends[1][1]) / 3,
            (ends[0][2] + 2 * ends[1][2]) / 3,
        ],
    ];
    let mut selectors = 0u32;
    for (index, texel) in block.iter().enumerate() {
        let mut chosen = 0u32;
        let mut best = u32::MAX;
        for (candidate, colour) in palette.iter().enumerate() {
            let mut total = 0u32;
            for channel in 0..3 {
                let delta = i32::from(texel[channel]) - colour[channel] as i32;
                total += (delta * delta) as u32;
            }
            if total < best {
                best = total;
                chosen = candidate as u32;
            }
        }
        selectors |= chosen << (2 * index);
    }
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&selectors.to_le_bytes());
    out
}

/// Writes the eight explicit alpha bytes of a BC2 block.
fn encode_bc2_alpha(block: &[[u8; 4]; 16]) -> [u8; 8] {
    let mut out = [0u8; 8];
    for (index, texel) in block.iter().enumerate() {
        let nibble = ((u32::from(texel[3]) * 15 + 127) / 255) as u8;
        if index % 2 == 0 {
            out[index / 2] |= nibble & 0x0f;
        } else {
            out[index / 2] |= (nibble & 0x0f) << 4;
        }
    }
    out
}

/// Writes the eight alpha bytes of a BC3 block using the BC4 optimal encoder.
fn encode_bc3_alpha(block: &[[u8; 4]; 16]) -> [u8; 8] {
    let mut alphas = [0u8; 16];
    for i in 0..16 {
        alphas[i] = block[i][3];
    }
    encode_bc4_unorm_block(&alphas)
}

/// Expands a 5-6-5 endpoint into 8-bit colour.
fn from_rgb565(value: u16) -> [u8; 3] {
    let red = (value >> 11) & 0x1f;
    let green = (value >> 5) & 0x3f;
    let blue = value & 0x1f;
    [
        ((red << 3) | (red >> 2)) as u8,
        ((green << 2) | (green >> 4)) as u8,
        ((blue << 3) | (blue >> 2)) as u8,
    ]
}

/// Packs 8-bit colour into a 5-6-5 endpoint.
fn to_rgb565(rgb: &[u8]) -> u16 {
    let red = u16::from(rgb[0] >> 3);
    let green = u16::from(rgb[1] >> 2);
    let blue = u16::from(rgb[2] >> 3);
    (red << 11) | (green << 5) | blue
}

/// The 8-bit rounded sample of a 16-bit one.
#[inline]
fn to_byte(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32_768) / 65_535) as u8
}

/// Expand an 8-bit sample to a 16-bit one (`x * 257`).
#[inline]
fn from_byte(sample: u8) -> u16 {
    u16::from(sample) * 257
}

/// Reads one 4×4 block of 8-bit RGBA texels out of a 16-bit RGBA picture.
fn read_block8_from_16(
    rgba16: &[u16],
    width: usize,
    height: usize,
    bx: usize,
    by: usize,
) -> [[u8; 4]; 16] {
    let mut block = [[0u8; 4]; 16];
    for index in 0..16 {
        let x = (bx * 4 + index % 4).min(width - 1);
        let y = (by * 4 + index / 4).min(height - 1);
        let at = (y * width + x) * 4;
        block[index] = [
            to_byte(rgba16[at]),
            to_byte(rgba16[at + 1]),
            to_byte(rgba16[at + 2]),
            to_byte(rgba16[at + 3]),
        ];
    }
    block
}

/// Reads one 4×4 block of RGB half-float texels directly from a 16-bit RGBA picture.
fn read_block_f16_from_16(
    rgba16: &[u16],
    width: usize,
    height: usize,
    bx: usize,
    by: usize,
) -> [[u16; 3]; 16] {
    let mut block = [[0u16; 3]; 16];
    for index in 0..16 {
        let x = (bx * 4 + index % 4).min(width - 1);
        let y = (by * 4 + index / 4).min(height - 1);
        let at = (y * width + x) * 4;
        block[index] = [
            u16_unorm_to_f16(rgba16[at]),
            u16_unorm_to_f16(rgba16[at + 1]),
            u16_unorm_to_f16(rgba16[at + 2]),
        ];
    }
    block
}

/// Encodes a contiguous band of block rows `[start_by .. start_by + rows)` into `dst`.
fn encode_block_rows_16(
    compression: Compression,
    rgba16: &[u16],
    width: usize,
    height: usize,
    blocks_x: usize,
    start_by: usize,
    rows: usize,
    per_block: usize,
    dst: &mut [u8],
) {
    for local_by in 0..rows {
        let by = start_by + local_by;
        let row_offset = local_by * blocks_x * per_block;
        for bx in 0..blocks_x {
            let out = &mut dst[row_offset + bx * per_block..row_offset + (bx + 1) * per_block];
            match compression {
                Compression::Bc1 => {
                    let block = read_block8_from_16(rgba16, width, height, bx, by);
                    out.copy_from_slice(&encode_bc1_color(&block));
                }
                Compression::Bc2 => {
                    let block = read_block8_from_16(rgba16, width, height, bx, by);
                    out[0..8].copy_from_slice(&encode_bc2_alpha(&block));
                    out[8..16].copy_from_slice(&encode_bc1_color(&block));
                }
                Compression::Bc3 => {
                    let block = read_block8_from_16(rgba16, width, height, bx, by);
                    out[0..8].copy_from_slice(&encode_bc3_alpha(&block));
                    out[8..16].copy_from_slice(&encode_bc1_color(&block));
                }
                Compression::Bc4 => {
                    let block = read_block8_from_16(rgba16, width, height, bx, by);
                    let mut red = [0u8; 16];
                    for i in 0..16 {
                        red[i] = block[i][0];
                    }
                    out.copy_from_slice(&encode_bc4_unorm_block(&red));
                }
                Compression::Bc5 => {
                    let block = read_block8_from_16(rgba16, width, height, bx, by);
                    let mut red = [0u8; 16];
                    let mut green = [0u8; 16];
                    for i in 0..16 {
                        red[i] = block[i][0];
                        green[i] = block[i][1];
                    }
                    out.copy_from_slice(&encode_bc5_unorm_block(&red, &green));
                }
                Compression::Bc6 => {
                    let block = read_block_f16_from_16(rgba16, width, height, bx, by);
                    out.copy_from_slice(&encode_bc6h_uf16_block(&block));
                }
                Compression::Bc7 => {
                    let block = read_block8_from_16(rgba16, width, height, bx, by);
                    out.copy_from_slice(&encode_bc7_unorm_block(&block));
                }
                Compression::UncompressedRgba
                | Compression::UncompressedRgba16
                | Compression::UncompressedRgba16f => unreachable!(),
            }
        }
    }
}

/// Writes the surface data of one level of a DDS file from 16-bit RGBA samples,
/// optionally parallelizing block rows across `block_workers` CPU threads.
fn encode_level_16(
    compression: Compression,
    rgba16: &[u16],
    width: u32,
    height: u32,
    block_workers: usize,
) -> Result<Vec<u8>, String> {
    let w = width as usize;
    let h = height as usize;
    let pixels = w
        .checked_mul(h)
        .ok_or("the texture dimensions overflow")?;
    let expected_samples = pixels
        .checked_mul(4)
        .ok_or("the texture sample count overflows")?;
    if rgba16.len() != expected_samples {
        return Err(format!(
            "the picture of {width} by {height} texels does not hold the colour it needs"
        ));
    }
    let level_len = usize::try_from(compression.checked_level_bytes(width, height)?)
        .map_err(|_| "the DDS level size overflows addressable memory".to_owned())?;
    let mut out = Vec::new();
    out.try_reserve_exact(level_len)
        .map_err(|e| format!("could not allocate {level_len} bytes for DDS level: {e}"))?;

    match compression {
        Compression::UncompressedRgba => {
            for texel in rgba16.chunks_exact(4) {
                out.push(to_byte(texel[2]));
                out.push(to_byte(texel[1]));
                out.push(to_byte(texel[0]));
                out.push(to_byte(texel[3]));
            }
        }
        Compression::UncompressedRgba16 => {
            for texel in rgba16.chunks_exact(4) {
                out.extend_from_slice(&texel[0].to_le_bytes());
                out.extend_from_slice(&texel[1].to_le_bytes());
                out.extend_from_slice(&texel[2].to_le_bytes());
                out.extend_from_slice(&texel[3].to_le_bytes());
            }
        }
        Compression::UncompressedRgba16f => {
            for texel in rgba16.chunks_exact(4) {
                out.extend_from_slice(&u16_unorm_to_f16(texel[0]).to_le_bytes());
                out.extend_from_slice(&u16_unorm_to_f16(texel[1]).to_le_bytes());
                out.extend_from_slice(&u16_unorm_to_f16(texel[2]).to_le_bytes());
                out.extend_from_slice(&u16_unorm_to_f16(texel[3]).to_le_bytes());
            }
        }
        _ => {
            let blocks_x = w.div_ceil(4);
            let blocks_y = h.div_ceil(4);
            let per_block = compression.bytes_per_block();
            out.resize(level_len, 0);
            let eff_workers = block_workers.min(blocks_y).max(1);
            if eff_workers <= 1 {
                encode_block_rows_16(
                    compression,
                    rgba16,
                    w,
                    h,
                    blocks_x,
                    0,
                    blocks_y,
                    per_block,
                    &mut out,
                );
            } else {
                let row_bytes = blocks_x * per_block;
                let base_rows = blocks_y / eff_workers;
                let extra_rows = blocks_y % eff_workers;
                std::thread::scope(|scope| {
                    let mut remaining = out.as_mut_slice();
                    let mut start_by = 0usize;
                    for worker_idx in 0..eff_workers {
                        let rows = base_rows + usize::from(worker_idx < extra_rows);
                        if rows == 0 {
                            continue;
                        }
                        let (band, rest) = remaining.split_at_mut(rows * row_bytes);
                        remaining = rest;
                        let by0 = start_by;
                        start_by += rows;
                        scope.spawn(move || {
                            encode_block_rows_16(
                                compression,
                                rgba16,
                                w,
                                h,
                                blocks_x,
                                by0,
                                rows,
                                per_block,
                                band,
                            );
                        });
                    }
                });
            }
        }
    }
    Ok(out)
}

/// Decodes a BC1 colour block. Supports both 4-colour opaque blocks (`c0 > c1`)
/// and 3-colour + 1-bit transparent blocks (`c0 <= c1`) when `allow_punchthrough`
/// is true (BC1), while BC2/BC3 always use the 4-colour table per spec.
fn decode_bc1_color(bytes: &[u8], allow_punchthrough: bool) -> ([[u8; 4]; 16], bool) {
    let c0 = u16::from_le_bytes([bytes[0], bytes[1]]);
    let c1 = u16::from_le_bytes([bytes[2], bytes[3]]);
    let selectors = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let ends = [from_rgb565(c0), from_rgb565(c1)];
    let mut used_transparent = false;
    let palette: [[u8; 4]; 4] = if c0 > c1 || !allow_punchthrough {
        [
            [ends[0][0], ends[0][1], ends[0][2], 255],
            [ends[1][0], ends[1][1], ends[1][2], 255],
            [
                ((2 * u32::from(ends[0][0]) + u32::from(ends[1][0])) / 3) as u8,
                ((2 * u32::from(ends[0][1]) + u32::from(ends[1][1])) / 3) as u8,
                ((2 * u32::from(ends[0][2]) + u32::from(ends[1][2])) / 3) as u8,
                255,
            ],
            [
                ((u32::from(ends[0][0]) + 2 * u32::from(ends[1][0])) / 3) as u8,
                ((u32::from(ends[0][1]) + 2 * u32::from(ends[1][1])) / 3) as u8,
                ((u32::from(ends[0][2]) + 2 * u32::from(ends[1][2])) / 3) as u8,
                255,
            ],
        ]
    } else {
        [
            [ends[0][0], ends[0][1], ends[0][2], 255],
            [ends[1][0], ends[1][1], ends[1][2], 255],
            [
                ((u32::from(ends[0][0]) + u32::from(ends[1][0])) / 2) as u8,
                ((u32::from(ends[0][1]) + u32::from(ends[1][1])) / 2) as u8,
                ((u32::from(ends[0][2]) + u32::from(ends[1][2])) / 2) as u8,
                255,
            ],
            [0, 0, 0, 0],
        ]
    };
    let mut out = [[0u8; 4]; 16];
    for index in 0..16 {
        let chosen = ((selectors >> (2 * index)) & 3) as usize;
        if allow_punchthrough && c0 <= c1 && chosen == 3 {
            used_transparent = true;
        }
        out[index] = palette[chosen];
    }
    (out, used_transparent)
}

/// Decodes the base level of a DDS file into full 16-bit RGBA (`rgba16`) and
/// 8-bit RGBA (`rgba`), respecting the active R16 memory budget and using
/// fallible allocations with no fixed dimension ceiling.
fn decode_level_with_budget(
    format: DecodeFormat,
    bytes: &[u8],
    width: u32,
    height: u32,
    ceiling: u64,
    yolo: bool,
) -> Result<(Vec<u16>, Vec<u8>, bool), String> {
    let w = width as usize;
    let h = height as usize;
    let pixels = w
        .checked_mul(h)
        .ok_or_else(|| format!("the DDS surface of {width} by {height} texels overflows pixel count"))?;
    let rgba16_len = pixels
        .checked_mul(4)
        .ok_or_else(|| format!("the DDS surface of {width} by {height} texels overflows sample count"))?;
    let rgba16_bytes = (rgba16_len as u64)
        .checked_mul(2)
        .ok_or("DDS decode buffer size overflow")?;
    let rgba8_bytes = rgba16_len as u64;
    let total_decode_bytes = rgba16_bytes
        .checked_add(rgba8_bytes)
        .ok_or("DDS decode buffer size overflow")?;

    if !yolo && ceiling != UNBOUNDED_CEILING && total_decode_bytes > ceiling {
        return Err(format!(
            "decoding {width}x{height} DDS requires {total_decode_bytes} bytes of resident memory, exceeding active budget ceiling of {ceiling} bytes (enable yolo or raise memory_budget_mb)"
        ));
    }
    let _lease = BudgetLease::reserve("dds_sequence.decode_level", total_decode_bytes, yolo)?;

    let mut rgba16 = Vec::new();
    rgba16
        .try_reserve_exact(rgba16_len)
        .map_err(|e| format!("could not allocate {rgba16_bytes} bytes for decoded 16-bit DDS buffer: {e}"))?;
    rgba16.resize(rgba16_len, 0);

    let mut has_alpha = format.has_alpha();

    match format {
        DecodeFormat::UncompressedRgba8((red, green, blue, alpha)) => {
            let needed = pixels
                .checked_mul(4)
                .ok_or("uncompressed DDS surface size overflow")?;
            if bytes.len() < needed {
                return Err(format!(
                    "the file holds {} bytes of pixel data where the surface needs {needed}",
                    bytes.len()
                ));
            }
            for index in 0..pixels {
                let at = index * 4;
                rgba16[at] = from_byte(bytes[at + red]);
                rgba16[at + 1] = from_byte(bytes[at + green]);
                rgba16[at + 2] = from_byte(bytes[at + blue]);
                rgba16[at + 3] = if alpha == usize::MAX {
                    65_535
                } else {
                    from_byte(bytes[at + alpha])
                };
            }
        }
        DecodeFormat::UncompressedRgba16 => {
            let needed = pixels
                .checked_mul(8)
                .ok_or("uncompressed 16-bit DDS surface size overflow")?;
            if bytes.len() < needed {
                return Err(format!(
                    "the file holds {} bytes of pixel data where the surface needs {needed}",
                    bytes.len()
                ));
            }
            for index in 0..pixels {
                let src = index * 8;
                let dst = index * 4;
                rgba16[dst] = u16::from_le_bytes([bytes[src], bytes[src + 1]]);
                rgba16[dst + 1] = u16::from_le_bytes([bytes[src + 2], bytes[src + 3]]);
                rgba16[dst + 2] = u16::from_le_bytes([bytes[src + 4], bytes[src + 5]]);
                rgba16[dst + 3] = u16::from_le_bytes([bytes[src + 6], bytes[src + 7]]);
            }
        }
        DecodeFormat::UncompressedRgba16f => {
            let needed = pixels
                .checked_mul(8)
                .ok_or("uncompressed 16-bit float DDS surface size overflow")?;
            if bytes.len() < needed {
                return Err(format!(
                    "the file holds {} bytes of pixel data where the surface needs {needed}",
                    bytes.len()
                ));
            }
            for index in 0..pixels {
                let src = index * 8;
                let dst = index * 4;
                rgba16[dst] = f16_to_u16_unorm(u16::from_le_bytes([bytes[src], bytes[src + 1]]));
                rgba16[dst + 1] =
                    f16_to_u16_unorm(u16::from_le_bytes([bytes[src + 2], bytes[src + 3]]));
                rgba16[dst + 2] =
                    f16_to_u16_unorm(u16::from_le_bytes([bytes[src + 4], bytes[src + 5]]));
                rgba16[dst + 3] =
                    f16_to_u16_unorm(u16::from_le_bytes([bytes[src + 6], bytes[src + 7]]));
            }
        }
        DecodeFormat::UncompressedRgba32f => {
            let needed = pixels
                .checked_mul(16)
                .ok_or("uncompressed 32-bit float DDS surface size overflow")?;
            if bytes.len() < needed {
                return Err(format!(
                    "the file holds {} bytes of pixel data where the surface needs {needed}",
                    bytes.len()
                ));
            }
            for index in 0..pixels {
                let src = index * 16;
                let dst = index * 4;
                for ch in 0..4 {
                    let off = src + ch * 4;
                    let v = f32::from_le_bytes([
                        bytes[off],
                        bytes[off + 1],
                        bytes[off + 2],
                        bytes[off + 3],
                    ]);
                    rgba16[dst + ch] = f32_to_u16_unorm(v);
                }
            }
        }
        _ => {
            let blocks_x = w.div_ceil(4);
            let blocks_y = h.div_ceil(4);
            let per_block = match format {
                DecodeFormat::Bc1 | DecodeFormat::Bc4Unorm | DecodeFormat::Bc4Snorm => 8usize,
                DecodeFormat::Bc2
                | DecodeFormat::Bc3
                | DecodeFormat::Bc5Unorm
                | DecodeFormat::Bc5Snorm
                | DecodeFormat::Bc6hUf16
                | DecodeFormat::Bc6hSf16
                | DecodeFormat::Bc7 => 16usize,
                _ => unreachable!(),
            };
            let needed = blocks_x
                .checked_mul(blocks_y)
                .and_then(|n| n.checked_mul(per_block))
                .ok_or("compressed DDS block count overflow")?;
            if bytes.len() < needed {
                return Err(format!(
                    "the file holds {} bytes of block data where the surface needs {needed}",
                    bytes.len()
                ));
            }

            for by in 0..blocks_y {
                for bx in 0..blocks_x {
                    let at = (by * blocks_x + bx) * per_block;
                    let block_bytes = &bytes[at..at + per_block];
                    let mut block16 = [[0u16; 4]; 16];
                    match format {
                        DecodeFormat::Bc1 => {
                            let (c, punched) = decode_bc1_color(block_bytes, true);
                            if punched {
                                has_alpha = true;
                            }
                            for i in 0..16 {
                                block16[i] = [
                                    from_byte(c[i][0]),
                                    from_byte(c[i][1]),
                                    from_byte(c[i][2]),
                                    from_byte(c[i][3]),
                                ];
                            }
                        }
                        DecodeFormat::Bc2 => {
                            let (c, _) = decode_bc1_color(&block_bytes[8..16], false);
                            for i in 0..16 {
                                let nibble = (block_bytes[i / 2] >> (4 * (i % 2))) & 0x0f;
                                let a = (u32::from(nibble) * 255 / 15) as u8;
                                block16[i] = [
                                    from_byte(c[i][0]),
                                    from_byte(c[i][1]),
                                    from_byte(c[i][2]),
                                    from_byte(a),
                                ];
                            }
                        }
                        DecodeFormat::Bc3 => {
                            let alphas = decode_bc4_unorm_block(&block_bytes[0..8]);
                            let (c, _) = decode_bc1_color(&block_bytes[8..16], false);
                            for i in 0..16 {
                                block16[i] = [
                                    from_byte(c[i][0]),
                                    from_byte(c[i][1]),
                                    from_byte(c[i][2]),
                                    from_byte(alphas[i]),
                                ];
                            }
                        }
                        DecodeFormat::Bc4Unorm => {
                            let vals = decode_bc4_unorm_block(block_bytes);
                            for i in 0..16 {
                                let v = from_byte(vals[i]);
                                block16[i] = [v, v, v, 65_535];
                            }
                        }
                        DecodeFormat::Bc4Snorm => {
                            let vals = decode_bc4_snorm_block_u16(block_bytes);
                            for i in 0..16 {
                                let v = vals[i];
                                block16[i] = [v, v, v, 65_535];
                            }
                        }
                        DecodeFormat::Bc5Unorm => {
                            let (r, g) = decode_bc5_unorm_block(block_bytes);
                            for i in 0..16 {
                                block16[i] = [from_byte(r[i]), from_byte(g[i]), 0, 65_535];
                            }
                        }
                        DecodeFormat::Bc5Snorm => {
                            let (r, g) = decode_bc5_snorm_block_u16(block_bytes);
                            for i in 0..16 {
                                block16[i] = [r[i], g[i], 0, 65_535];
                            }
                        }
                        DecodeFormat::Bc6hUf16 => {
                            let hdr = decode_bc6h_block(block_bytes, false);
                            for i in 0..16 {
                                block16[i] = [
                                    f16_to_u16_unorm(hdr[i][0]),
                                    f16_to_u16_unorm(hdr[i][1]),
                                    f16_to_u16_unorm(hdr[i][2]),
                                    65_535,
                                ];
                            }
                        }
                        DecodeFormat::Bc6hSf16 => {
                            let hdr = decode_bc6h_block(block_bytes, true);
                            for i in 0..16 {
                                block16[i] = [
                                    f16_to_u16_unorm(hdr[i][0]),
                                    f16_to_u16_unorm(hdr[i][1]),
                                    f16_to_u16_unorm(hdr[i][2]),
                                    65_535,
                                ];
                            }
                        }
                        DecodeFormat::Bc7 => {
                            let px = decode_bc7_block(block_bytes);
                            for i in 0..16 {
                                block16[i] = [
                                    from_byte(px[i][0]),
                                    from_byte(px[i][1]),
                                    from_byte(px[i][2]),
                                    from_byte(px[i][3]),
                                ];
                            }
                        }
                        _ => unreachable!(),
                    }

                    for index in 0..16 {
                        let x = bx * 4 + index % 4;
                        let y = by * 4 + index / 4;
                        if x >= w || y >= h {
                            continue;
                        }
                        let dst = (y * w + x) * 4;
                        rgba16[dst] = block16[index][0];
                        rgba16[dst + 1] = block16[index][1];
                        rgba16[dst + 2] = block16[index][2];
                        rgba16[dst + 3] = block16[index][3];
                    }
                }
            }
        }
    }

    let mut rgba8 = Vec::new();
    rgba8
        .try_reserve_exact(rgba16_len)
        .map_err(|e| format!("could not allocate {rgba8_bytes} bytes for decoded 8-bit DDS buffer: {e}"))?;
    for &sample in &rgba16 {
        rgba8.push(to_byte(sample));
    }
    Ok((rgba16, rgba8, has_alpha))
}

/// Writes a whole DDS file from full 16-bit RGBA samples (preserving 16-bit
/// precision through alpha application, mipmap generation, and encoding).
pub fn encode_dds_16(
    rgba16: &[u16],
    width: u32,
    height: u32,
    alpha16: Option<&[u16]>,
    compression: Compression,
    requested_header: HeaderStyle,
    mipmaps: bool,
    alpha_mode: AlphaMode,
    block_workers: usize,
) -> Result<(Vec<u8>, HeaderStyle), String> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("the texture dimensions overflow")?;
    if pixels == 0 {
        return Err("the picture holds no texel".to_owned());
    }
    let expected = pixels
        .checked_mul(4)
        .ok_or("the texture sample count overflows")?;
    if rgba16.len() != expected {
        return Err(format!(
            "the picture of {width} by {height} texels does not hold the colour it needs"
        ));
    }

    let mut resolved = Vec::new();
    resolved
        .try_reserve_exact(expected)
        .map_err(|e| format!("could not allocate RGBA16 working buffer: {e}"))?;
    resolved.extend_from_slice(rgba16);

    if let Some(plane) = alpha16 {
        if plane.len() != pixels {
            return Err(format!(
                "the alpha plane holds {} texels where the picture holds {pixels}",
                plane.len()
            ));
        }
        for index in 0..pixels {
            resolved[index * 4 + 3] = plane[index];
        }
    }
    match alpha_mode {
        AlphaMode::Source => {}
        AlphaMode::Opaque => {
            for index in 0..pixels {
                resolved[index * 4 + 3] = 65_535;
            }
        }
        AlphaMode::Premultiplied => {
            for index in 0..pixels {
                let coverage = u32::from(resolved[index * 4 + 3]);
                for channel in 0..3 {
                    resolved[index * 4 + channel] =
                        ((u32::from(resolved[index * 4 + channel]) * coverage + 32_767) / 65_535)
                            as u16;
                }
            }
        }
    }

    let header = if compression.requires_dx10() {
        HeaderStyle::Dx10
    } else {
        requested_header
    };

    let levels: Vec<(u32, u32, Vec<u16>)> = if mipmaps {
        generate_mipmaps_16(&resolved, width, height)
    } else {
        vec![(width, height, resolved)]
    };
    let mip_count = levels.len() as u32;

    let mut total_payload = 0usize;
    for (lw, lh, _) in &levels {
        let len = usize::try_from(compression.checked_level_bytes(*lw, *lh)?)
            .map_err(|_| "DDS payload size overflows addressable memory".to_owned())?;
        total_payload = total_payload
            .checked_add(len)
            .ok_or("DDS file size overflows addressable memory")?;
    }
    let header_len = DDS_MAGIC_SIZE
        + DDS_HEADER_SIZE
        + if header == HeaderStyle::Dx10 {
            DDS_HEADER_DXT10_SIZE
        } else {
            0
        };
    let total_file_len = header_len
        .checked_add(total_payload)
        .ok_or("DDS file size overflows addressable memory")?;

    let mut out = Vec::new();
    out.try_reserve_exact(total_file_len)
        .map_err(|e| format!("could not allocate {total_file_len} bytes for DDS output: {e}"))?;

    out.extend_from_slice(&DDS_MAGIC.to_le_bytes());
    out.extend_from_slice(&(DDS_HEADER_SIZE as u32).to_le_bytes());
    let mut flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | DDSD_MIPMAPCOUNT;
    let base = &levels[0];
    if compression.block_compressed() {
        flags |= DDSD_LINEARSIZE;
    } else {
        flags |= DDSD_PITCH;
    }
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    let linear = if compression.block_compressed() {
        compression
            .checked_level_bytes(base.0, base.1)?
            .min(u64::from(u32::MAX)) as u32
    } else {
        base.0.saturating_mul(compression.bytes_per_pixel() as u32)
    };
    out.extend_from_slice(&linear.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&mip_count.to_le_bytes());
    for _ in 0..11 {
        out.extend_from_slice(&0u32.to_le_bytes());
    }

    // DDS_PIXELFORMAT.
    out.extend_from_slice(&(DDS_PIXELFORMAT_SIZE as u32).to_le_bytes());
    let uses_masks = header == HeaderStyle::Classic
        && matches!(compression, Compression::UncompressedRgba);
    match (header, compression.fourcc()) {
        (HeaderStyle::Dx10, _) => {
            out.extend_from_slice(&DDPCAPS_FOURCC.to_le_bytes());
            out.extend_from_slice(&DX10_FOURCC.to_le_bytes());
        }
        (_, Some(code)) => {
            out.extend_from_slice(&DDPCAPS_FOURCC.to_le_bytes());
            out.extend_from_slice(&code.to_le_bytes());
        }
        (_, None) => {
            out.extend_from_slice(
                &(DDPCAPS_RGB | DDPCAPS_ALPHAPIXELS | DDPCAPS_ALPHA).to_le_bytes(),
            );
            out.extend_from_slice(&0u32.to_le_bytes());
        }
    }
    let rgb_bit_count = if uses_masks || matches!(compression, Compression::UncompressedRgba) {
        32u32
    } else {
        0u32
    };
    out.extend_from_slice(&rgb_bit_count.to_le_bytes());
    for mask in [0x00FF_0000u32, 0x0000_FF00, 0x0000_00FF, 0xFF00_0000] {
        out.extend_from_slice(
            &if matches!(compression, Compression::UncompressedRgba) {
                mask
            } else {
                0u32
            }
            .to_le_bytes(),
        );
    }

    let mut caps = DDSCAPS_TEXTURE;
    if mip_count > 1 {
        caps |= DDSCAPS_COMPLEX | DDSCAPS_MIPMAP;
    }
    out.extend_from_slice(&caps.to_le_bytes());
    for _ in 0..4 {
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    if header == HeaderStyle::Dx10 {
        out.extend_from_slice(&compression.dxgi_format().to_le_bytes());
        out.extend_from_slice(&DXGI_RESOURCE_DIMENSION_TEXTURE2D.to_le_bytes());
        for _ in 0..3 {
            out.extend_from_slice(&0u32.to_le_bytes());
        }
    }

    for (level_width, level_height, level_pixels) in &levels {
        out.extend_from_slice(&encode_level_16(
            compression,
            level_pixels,
            *level_width,
            *level_height,
            block_workers,
        )?);
    }
    Ok((out, header))
}

/// Writes a whole DDS file from 8-bit RGBA samples.
pub fn encode_dds(
    rgba: &[u8],
    width: u32,
    height: u32,
    alpha: Option<&[u8]>,
    compression: Compression,
    header: HeaderStyle,
    mipmaps: bool,
    alpha_mode: AlphaMode,
) -> Result<Vec<u8>, String> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or("the texture dimensions overflow")?;
    if pixels == 0 {
        return Err("the picture holds no texel".to_owned());
    }
    if rgba.len() != pixels * 4 {
        return Err(format!(
            "the picture of {width} by {height} texels does not hold the colour it needs"
        ));
    }
    let mut resolved = rgba.to_vec();
    if let Some(plane) = alpha {
        if plane.len() != pixels {
            return Err(format!(
                "the alpha plane holds {} texels where the picture holds {pixels}",
                plane.len()
            ));
        }
        for index in 0..pixels {
            resolved[index * 4 + 3] = plane[index];
        }
    }
    match alpha_mode {
        AlphaMode::Source => {}
        AlphaMode::Opaque => {
            for index in 0..pixels {
                resolved[index * 4 + 3] = 255;
            }
        }
        AlphaMode::Premultiplied => {
            for index in 0..pixels {
                let coverage = u32::from(resolved[index * 4 + 3]);
                for channel in 0..3 {
                    resolved[index * 4 + channel] =
                        (u32::from(resolved[index * 4 + channel]) * coverage / 255) as u8;
                }
            }
        }
    }
    let rgba16: Vec<u16> = resolved.iter().map(|&b| from_byte(b)).collect();
    let (bytes, _) = encode_dds_16(
        &rgba16,
        width,
        height,
        None,
        compression,
        header,
        mipmaps,
        AlphaMode::Source,
        1,
    )?;
    Ok(bytes)
}

/// Reads a DDS file and decodes its base mipmap level under the given memory ceiling.
fn decode_dds_with_budget(bytes: &[u8], ceiling: u64, yolo: bool) -> Result<DdsImage, String> {
    let header = parse_header(bytes)?;
    let data_at = DDS_MAGIC_SIZE
        + DDS_HEADER_SIZE
        + if header.header == HeaderStyle::Dx10 {
            DDS_HEADER_DXT10_SIZE
        } else {
            0
        };
    if bytes.len() < data_at {
        return Err("the file holds a header and no pixel data".to_owned());
    }
    let (rgba16, rgba, has_alpha) = decode_level_with_budget(
        header.format,
        &bytes[data_at..],
        header.width,
        header.height,
        ceiling,
        yolo,
    )?;
    Ok(DdsImage {
        width: header.width,
        height: header.height,
        compression: header.format.compression(),
        header: header.header,
        mip_count: header.mip_count,
        bit_depth: header.format.bit_depth(),
        has_alpha,
        rgba16,
        rgba,
    })
}

/// Reads a DDS file and decodes its base mipmap level using the active R16 budget.
pub fn decode_dds(bytes: &[u8]) -> Result<DdsImage, String> {
    let config = memory_budget::effective_config();
    let policy = config.to_policy(memory_budget::measure_system());
    decode_dds_with_budget(bytes, policy.system_ceiling(), config.mode.is_yolo())
}

/// The settings of a DDS sequence operation, gathered from a request.
#[derive(Clone, Debug)]
pub struct SequenceConfig {
    /// The compression the written files carry.
    pub compression: Compression,
    /// The header style the written files use.
    pub header: HeaderStyle,
    /// Whether a full mipmap chain is written beside each picture.
    pub mipmaps: bool,
    /// Where the alpha of a written picture comes from.
    pub alpha: AlphaMode,
    /// The first frame of the sequence.
    pub frame_start: u64,
    /// The last frame of the sequence, when the caller names one.
    pub frame_end: Option<u64>,
    /// The numerator of the frame rate of the sequence, zero to follow the source.
    pub fps_num: u32,
    /// The denominator of the frame rate of the sequence.
    pub fps_den: u32,
    /// The text every written file name starts with.
    pub prefix: String,
    /// The number the first written file carries.
    pub start_number: u64,
    /// The digits the number of a written file is padded to.
    pub digits: u32,
    /// Whether a file that is already there may be written again.
    pub overwrite: bool,
    /// The video codec used for `import`.
    pub import_codec: ImportCodec,
    /// Runtime-configurable H.264 import bitrate in kbps (`0` = automatic).
    pub bitrate_kbps: u32,
    /// Reader frame cache capacity (`0` = automatic per active resource mode).
    pub read_cache_frames: usize,
    /// Optional explicit resident system-memory ceiling in MiB (`0` = active mode default; ignored in YOLO).
    pub memory_budget_mb: u64,
    /// Worker thread budget (`0` = automatic multicore per active resource mode; `> 0` = explicit worker count).
    pub workers: usize,
    /// Whether YOLO mode is active (lifts all software budget caps and maxes CPU cores when `workers == 0`).
    pub yolo: bool,
}

impl Default for SequenceConfig {
    fn default() -> Self {
        SequenceConfig {
            compression: Compression::UncompressedRgba,
            header: HeaderStyle::Classic,
            mipmaps: false,
            alpha: AlphaMode::Source,
            frame_start: 0,
            frame_end: None,
            fps_num: 0,
            fps_den: 1,
            prefix: "frame".to_owned(),
            start_number: 1,
            digits: 4,
            overwrite: false,
            import_codec: ImportCodec::Auto,
            bitrate_kbps: DEFAULT_IMPORT_BITRATE_KBPS,
            read_cache_frames: 0,
            memory_budget_mb: 0,
            workers: 0,
            yolo: false,
        }
    }
}

impl SequenceConfig {
    /// The frame rate the request names, as a pair.
    pub fn rate(&self) -> (u32, u32) {
        (self.fps_num, self.fps_den.max(1))
    }
}

/// Resolved runtime R16 resource policy and scheduling parameters for a DDS run.
#[derive(Clone, Copy, Debug)]
struct ResolvedResources {
    mode: ResourceMode,
    config: BudgetConfig,
    policy: BudgetPolicy,
    overrides_shared: bool,
    total_workers: usize,
    read_cache_frames: usize,
}

fn yolo_available_memory_bytes(capacity: MemoryCapacity) -> u64 {
    if capacity.system_available > 0 {
        capacity.system_available
    } else {
        capacity.system_total
    }
}

fn yolo_cache_frames_from_memory(
    available_bytes: u64,
    frame_bytes: u64,
    workers: usize,
    fallback: usize,
) -> usize {
    if available_bytes == 0 {
        return fallback.max(2);
    }
    let per_worker = available_bytes / (workers.max(1) as u64);
    let fit = per_worker / frame_bytes.max(1);
    usize::try_from(fit).unwrap_or(usize::MAX).max(2)
}

impl ResolvedResources {
    fn resolve(seq: &SequenceConfig) -> Self {
        Self::resolve_with_capacity(seq, memory_budget::measure_system(), memory_budget::host_cpu_cores())
    }

    fn resolve_with_capacity(
        seq: &SequenceConfig,
        capacity: MemoryCapacity,
        cores: usize,
    ) -> Self {
        let cores = cores.max(1);
        let shared = memory_budget::effective_config();
        let mode = if seq.yolo {
            ResourceMode::Yolo
        } else {
            shared.mode
        };
        let ceiling = if mode.is_yolo() {
            Ceiling::Uncapped
        } else if seq.memory_budget_mb > 0 {
            Ceiling::Bytes(seq.memory_budget_mb.saturating_mul(BYTES_PER_MIB))
        } else {
            shared.ceiling
        };
        let budget_config = BudgetConfig {
            mode,
            ceiling,
            reserve: shared.reserve,
        };
        let overrides_shared = seq.yolo || seq.memory_budget_mb > 0;
        let policy = budget_config.to_policy(capacity);

        // Honor explicit user worker count when > 0; otherwise automatic multicore
        // baseline proportional to active resource mode (R4 / R16).
        let total_workers = if seq.workers > 0 {
            seq.workers.max(1)
        } else {
            match mode {
                ResourceMode::Standard => (cores / 2).max(2).min(cores),
                ResourceMode::Performance => cores.saturating_sub(1).max(1),
                ResourceMode::Yolo => cores,
            }
        };

        let read_cache_frames = if seq.read_cache_frames > 0 {
            seq.read_cache_frames
        } else {
            match mode {
                ResourceMode::Standard => STANDARD_READ_CACHE_FRAMES,
                ResourceMode::Performance => PERFORMANCE_READ_CACHE_FRAMES,
                ResourceMode::Yolo => yolo_cache_frames_from_memory(
                    yolo_available_memory_bytes(capacity),
                    YOLO_REFERENCE_FRAME_BYTES,
                    total_workers,
                    PERFORMANCE_READ_CACHE_FRAMES,
                ),
            }
        };

        Self {
            mode,
            config: budget_config,
            policy,
            overrides_shared,
            total_workers,
            read_cache_frames,
        }
    }

    fn is_yolo(&self) -> bool {
        self.mode.is_yolo()
    }

    fn system_ceiling(&self) -> u64 {
        if self.is_yolo() {
            UNBOUNDED_CEILING
        } else {
            self.policy.system_ceiling()
        }
    }

    fn memory_ceiling_json(&self) -> Value {
        let c = self.system_ceiling();
        if c == UNBOUNDED_CEILING {
            json!(null)
        } else {
            json!(c)
        }
    }
}

/// Reads one unsigned integer field.
fn u64_field(fields: &Map<String, Value>, name: &str) -> Result<Option<u64>, String> {
    match fields.get(name) {
        None => Ok(None),
        Some(Value::Number(number)) => Ok(Some(number.as_u64().ok_or_else(|| {
            format!("{name} must be a non-negative whole number")
        })?)),
        Some(other) => Err(format!(
            "{name} must be a non-negative whole number, found {other}"
        )),
    }
}

/// Reads one text field.
fn text_field(fields: &Map<String, Value>, name: &str, fallback: &str) -> Result<String, String> {
    match fields.get(name) {
        None => Ok(fallback.to_owned()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(other) => Err(format!("{name} must be text, found {other}")),
    }
}

/// Reads one boolean field.
fn bool_field(fields: &Map<String, Value>, name: &str) -> Result<bool, String> {
    match fields.get(name) {
        None => Ok(false),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(other) => Err(format!("{name} must be true or false, found {other}")),
    }
}

/// The fields the named action reads.
pub fn allowed_fields_for_action(action: &str) -> Result<&'static [&'static str], String> {
    Ok(match action {
        "export" => &[
            "action",
            "source",
            "output",
            "compression",
            "header",
            "mipmaps",
            "alpha",
            "frame_start",
            "frame_end",
            "fps",
            "denominator",
            "prefix",
            "start_number",
            "digits",
            "overwrite",
            "read_cache_frames",
            "memory_budget_mb",
            "workers",
            "yolo",
        ],
        "import" => &[
            "action",
            "folder",
            "output",
            "import_codec",
            "bitrate_kbps",
            "fps",
            "denominator",
            "overwrite",
            "memory_budget_mb",
            "workers",
            "yolo",
        ],
        "status" => &[
            "action",
            "compression",
            "header",
            "mipmaps",
            "alpha",
            "frame_start",
            "frame_end",
            "fps",
            "denominator",
            "prefix",
            "start_number",
            "digits",
            "overwrite",
            "import_codec",
            "bitrate_kbps",
            "read_cache_frames",
            "memory_budget_mb",
            "workers",
            "yolo",
        ],
        other => return Err(format!("unknown action {other}")),
    })
}

/// Builds the configuration of an operation from a request.
pub fn config_from_request(fields: &Map<String, Value>) -> Result<SequenceConfig, String> {
    let mut config = SequenceConfig::default();
    if let Some(value) = fields.get("compression") {
        let name = value
            .as_str()
            .ok_or_else(|| format!("compression must be text, found {value}"))?;
        config.compression = Compression::from_name(name)?;
    }
    if let Some(value) = fields.get("header") {
        let name = value
            .as_str()
            .ok_or_else(|| format!("header must be text, found {value}"))?;
        config.header = HeaderStyle::from_name(name)?;
    }
    config.mipmaps = bool_field(fields, "mipmaps")?;
    if let Some(value) = fields.get("alpha") {
        let name = value
            .as_str()
            .ok_or_else(|| format!("alpha must be text, found {value}"))?;
        config.alpha = AlphaMode::from_name(name)?;
    }
    if let Some(v) = u64_field(fields, "frame_start")? {
        config.frame_start = v;
    }
    if let Some(value) = fields.get("frame_end") {
        match value {
            Value::Null => config.frame_end = None,
            Value::Number(number) => {
                config.frame_end = Some(number.as_u64().ok_or_else(|| {
                    "frame_end must be a whole number of frames or null".to_owned()
                })?)
            }
            Value::String(text) if text.trim().is_empty() => config.frame_end = None,
            Value::String(text) => {
                let end = text.trim().parse::<u64>().map_err(|_| {
                    format!("frame_end must be a whole number of frames or null, found {value}")
                })?;
                config.frame_end = Some(end);
            }
            other => {
                return Err(format!(
                    "frame_end must be a whole number of frames or null, found {other}"
                ))
            }
        }
    }
    if let Some(v) = u64_field(fields, "fps")? {
        config.fps_num = u32::try_from(v).map_err(|_| "fps exceeds 32-bit range".to_owned())?;
    }
    if let Some(v) = u64_field(fields, "denominator")? {
        config.fps_den =
            u32::try_from(v).map_err(|_| "denominator exceeds 32-bit range".to_owned())?;
    }
    if config.fps_den == 0 {
        return Err("denominator must not be zero".to_owned());
    }
    config.prefix = text_field(fields, "prefix", "frame")?;
    validate_prefix(&config.prefix)?;
    if let Some(v) = u64_field(fields, "start_number")? {
        config.start_number = v;
    }
    if let Some(v) = u64_field(fields, "digits")? {
        config.digits = u32::try_from(v).map_err(|_| "digits exceeds 32-bit range".to_owned())?;
    }
    if config.digits > 12 {
        return Err("digits must not run past twelve".to_owned());
    }
    config.overwrite = bool_field(fields, "overwrite")?;
    if let Some(value) = fields.get("import_codec") {
        let name = value
            .as_str()
            .ok_or_else(|| format!("import_codec must be text, found {value}"))?;
        config.import_codec = ImportCodec::from_name(name)?;
    }
    if let Some(v) = u64_field(fields, "bitrate_kbps")? {
        config.bitrate_kbps =
            u32::try_from(v).map_err(|_| "bitrate_kbps exceeds 32-bit range".to_owned())?;
    }
    if let Some(v) = u64_field(fields, "read_cache_frames")? {
        config.read_cache_frames =
            usize::try_from(v).map_err(|_| "read_cache_frames exceeds addressable range".to_owned())?;
    }
    if let Some(v) = u64_field(fields, "memory_budget_mb")? {
        config.memory_budget_mb = v;
    }
    if let Some(v) = u64_field(fields, "workers")? {
        config.workers =
            usize::try_from(v).map_err(|_| "workers exceeds addressable range".to_owned())?;
    }
    config.yolo = bool_field(fields, "yolo")?;
    Ok(config)
}

/// The name the file of a numbered frame carries.
fn frame_file_name(prefix: &str, number: u64, digits: u32) -> Result<String, String> {
    validate_prefix(prefix)?;
    let mut text = prefix.to_owned();
    let mut padded = number.to_string();
    while padded.len() < digits as usize {
        padded.insert(0, '0');
    }
    text.push_str(&padded);
    text.push_str(".dds");
    validate_frame_file_name(&text)?;
    Ok(text)
}

/// The frames of a sequence that are written.
fn frame_range(config: &SequenceConfig, available: u64) -> Result<(u64, u64), String> {
    if available == 0 {
        return Err("the source holds no frame at the frame rate of the sequence".to_owned());
    }
    let last = match config.frame_end {
        Some(end) => end,
        None => available - 1,
    };
    if last < config.frame_start {
        return Err(format!(
            "the frame range {} to {last} holds no frame",
            config.frame_start
        ));
    }
    if last >= available {
        return Err(format!(
            "the frame range {} to {last} reaches past the {available} frames the source holds at that rate",
            config.frame_start
        ));
    }
    Ok((config.frame_start, last))
}

/// The frame of a source that a frame of the sequence falls on.
fn source_frame_for(sequence: u64, sequence_rate: (u32, u32), source_rate: (u32, u32)) -> u64 {
    let numerator =
        sequence as u128 * u128::from(sequence_rate.1) * u128::from(source_rate.0);
    let denominator = u128::from(sequence_rate.0) * u128::from(source_rate.1);
    (numerator / denominator) as u64
}

/// The number of frames of the sequence that a source of the given length holds.
fn frames_in_source(
    source_frames: u64,
    source_rate: (u32, u32),
    sequence_rate: (u32, u32),
) -> u64 {
    let numerator =
        source_frames as u128 * u128::from(source_rate.1) * u128::from(sequence_rate.0);
    let denominator = u128::from(source_rate.0) * u128::from(sequence_rate.1);
    (numerator / denominator) as u64
}

/// Decoded full-precision 16-bit RGBA frame from a video source.
struct SourceFrame16 {
    rgba16: Vec<u16>,
    alpha16: Option<Vec<u16>>,
}

/// A source of frames, preserving full 16-bit precision and alpha.
struct Reader {
    reader: PrecisionVideoReader,
    width: usize,
    height: usize,
    fps: (u32, u32),
    frame_count: usize,
    bit_depth: u8,
    has_alpha: bool,
}

impl Reader {
    /// Opens a source with the resolved reader frame cache capacity.
    fn open(path: &Path, read_cache_frames: usize) -> Result<Reader, String> {
        let reader = PrecisionVideoReader::open(path, read_cache_frames.max(1))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let header = reader.header().clone();
        if header.frame_count == 0 {
            return Err(format!("{} holds no picture", path.display()));
        }
        Ok(Reader {
            reader,
            width: header.width,
            height: header.height,
            fps: header.fps,
            frame_count: header.frame_count,
            bit_depth: header.bit_depth,
            has_alpha: header.has_alpha,
        })
    }

    /// Reads one picture of the source as full 16-bit straight-alpha RGBA.
    fn frame16(&mut self, index: usize) -> Result<SourceFrame16, String> {
        let frame = self
            .reader
            .load_frame(index)
            .map_err(|e| format!("picture {index}: {e}"))?;
        let picture = match frame {
            PrecisionFrame::Rgb16(picture) => picture,
            PrecisionFrame::Yuv(picture) => picture.to_picture16(),
        };
        let alpha_slice = picture.alpha();
        let pixel_count = picture.pixels().len();
        let mut rgba16 = Vec::new();
        rgba16
            .try_reserve_exact(pixel_count * 4)
            .map_err(|e| format!("picture {index}: allocation failed: {e}"))?;
        for (i, colour) in picture.pixels().iter().enumerate() {
            rgba16.push(colour.r);
            rgba16.push(colour.g);
            rgba16.push(colour.b);
            rgba16.push(
                alpha_slice
                    .and_then(|plane| plane.get(i))
                    .copied()
                    .unwrap_or(65_535),
            );
        }
        let alpha16 = alpha_slice.map(|s| s.to_vec());
        Ok(SourceFrame16 { rgba16, alpha16 })
    }
}

/// Planned frame export descriptor.
struct ExportTask {
    seq_index: u64,
    number: u64,
    source_index: usize,
    file_name: String,
    path: PathBuf,
}

/// Completed frame export record.
struct ExportedFrame {
    seq_index: u64,
    file_name: String,
    bytes: u64,
}

/// Writes the frames of a source into a folder of DDS files using real multicore
/// scheduling and R16 resource-budget / YOLO enforcement.
fn export_source(
    config: &SequenceConfig,
    source: &Path,
    output: &Path,
) -> Result<Value, String> {
    validate_prefix(&config.prefix)?;
    if !source.is_file() {
        return Err(format!("{} is not a file", source.display()));
    }

    let resources = ResolvedResources::resolve(config);
    let _local_budget = resources
        .overrides_shared
        .then(|| memory_budget::enter_local_config(resources.config));

    let probe = Reader::open(source, resources.read_cache_frames.min(2).max(1))?;
    let source_rate = probe.fps;
    let source_bit_depth = probe.bit_depth;
    let source_has_alpha = probe.has_alpha;
    let width = probe.width;
    let height = probe.height;
    let frame_count = probe.frame_count;
    drop(probe);

    let sequence_rate = if config.fps_num == 0 {
        source_rate
    } else {
        config.rate()
    };
    let available = frames_in_source(frame_count as u64, source_rate, sequence_rate);
    let (first, last) = frame_range(config, available)?;
    let count = last - first + 1;

    // Pre-validate every output filename and overwrite refusal before touching disk.
    let mut tasks = Vec::with_capacity(count as usize);
    for index in 0..count {
        let number = config
            .start_number
            .checked_add(index)
            .ok_or("frame sequence number overflows 64-bit integer range")?;
        let file_name = frame_file_name(&config.prefix, number, config.digits)?;
        let path = output.join(&file_name);
        if path.exists() && !config.overwrite {
            return Err(format!(
                "{file_name} is already there; the export refuses to write over it"
            ));
        }
        let source_index = source_frame_for(first + index, sequence_rate, source_rate) as usize;
        tasks.push(ExportTask {
            seq_index: index,
            number,
            source_index,
            file_name,
            path,
        });
    }

    let effective_header = if config.compression.requires_dx10() {
        HeaderStyle::Dx10
    } else {
        config.header
    };

    // Estimate per-frame resident footprint and check R16 ceiling outside YOLO.
    let decoded_frame_bytes = (width as u64)
        .checked_mul(height as u64)
        .and_then(|n| n.checked_mul(8))
        .ok_or("source frame byte footprint overflows")?;
    let encoded_base_bytes = config
        .compression
        .checked_level_bytes(width as u32, height as u32)?;
    let per_worker_bytes = decoded_frame_bytes
        .saturating_add(encoded_base_bytes)
        .saturating_add(if config.mipmaps {
            decoded_frame_bytes / 2
        } else {
            0
        });
    let ceiling = resources.system_ceiling();
    if !resources.is_yolo() && ceiling != UNBOUNDED_CEILING && per_worker_bytes > ceiling {
        return Err(format!(
            "exporting {width}x{height} DDS frame requires {per_worker_bytes} bytes of resident memory, exceeding active {} budget ceiling of {ceiling} bytes",
            resources.mode.key()
        ));
    }

    // Partition total_workers into frame_workers and intra-frame block_workers.
    let max_budget_workers = if resources.is_yolo() || ceiling == UNBOUNDED_CEILING {
        resources.total_workers
    } else {
        usize::try_from((ceiling / per_worker_bytes.max(1)).max(1)).unwrap_or(usize::MAX)
    };
    let frame_workers = resources
        .total_workers
        .min(tasks.len())
        .min(max_budget_workers)
        .max(1);
    let block_workers = (resources.total_workers / frame_workers).max(1);

    fs::create_dir_all(output).map_err(|e| format!("{}: {e}", output.display()))?;

    let mut exported: Vec<ExportedFrame> = if frame_workers <= 1 {
        let mut reader = Reader::open(source, resources.read_cache_frames)?;
        let mut results = Vec::with_capacity(tasks.len());
        for task in &tasks {
            let _lease =
                BudgetLease::reserve("dds_sequence.export_frame", per_worker_bytes, resources.is_yolo())?;
            let frame = reader.frame16(task.source_index)?;
            let (encoded, _) = encode_dds_16(
                &frame.rgba16,
                width as u32,
                height as u32,
                frame.alpha16.as_deref(),
                config.compression,
                effective_header,
                config.mipmaps,
                config.alpha,
                block_workers,
            )
            .map_err(|e| format!("picture {}: {e}", task.number))?;
            fs::write(&task.path, &encoded).map_err(|e| format!("writing {}: {e}", task.file_name))?;
            results.push(ExportedFrame {
                seq_index: task.seq_index,
                file_name: task.file_name.clone(),
                bytes: encoded.len() as u64,
            });
        }
        results
    } else {
        let chunk_size = tasks.len().div_ceil(frame_workers);
        let budget_cfg = resources.config;
        let overrides = resources.overrides_shared;
        let read_cache = resources.read_cache_frames;
        let yolo = resources.is_yolo();
        let compression = config.compression;
        let mipmaps = config.mipmaps;
        let alpha_mode = config.alpha;

        let worker_results: Result<Vec<Vec<ExportedFrame>>, String> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(frame_workers);
                for chunk in tasks.chunks(chunk_size) {
                    handles.push(scope.spawn(move || -> Result<Vec<ExportedFrame>, String> {
                        let _guard = overrides.then(|| memory_budget::enter_local_config(budget_cfg));
                        let mut reader = Reader::open(source, read_cache)?;
                        let mut local = Vec::with_capacity(chunk.len());
                        for task in chunk {
                            let _lease = BudgetLease::reserve(
                                "dds_sequence.export_frame",
                                per_worker_bytes,
                                yolo,
                            )?;
                            let frame = reader.frame16(task.source_index)?;
                            let (encoded, _) = encode_dds_16(
                                &frame.rgba16,
                                width as u32,
                                height as u32,
                                frame.alpha16.as_deref(),
                                compression,
                                effective_header,
                                mipmaps,
                                alpha_mode,
                                block_workers,
                            )
                            .map_err(|e| format!("picture {}: {e}", task.number))?;
                            fs::write(&task.path, &encoded)
                                .map_err(|e| format!("writing {}: {e}", task.file_name))?;
                            local.push(ExportedFrame {
                                seq_index: task.seq_index,
                                file_name: task.file_name.clone(),
                                bytes: encoded.len() as u64,
                            });
                        }
                        Ok(local)
                    }));
                }
                let mut all = Vec::with_capacity(handles.len());
                for handle in handles {
                    let res = handle
                        .join()
                        .map_err(|_| "DDS export worker panicked".to_owned())??;
                    all.push(res);
                }
                Ok(all)
            });
        let mut flat: Vec<ExportedFrame> = worker_results?.into_iter().flatten().collect();
        flat.sort_by_key(|f| f.seq_index);
        flat
    };

    exported.sort_by_key(|f| f.seq_index);
    let written = exported.len() as u64;
    let bytes: u64 = exported.iter().map(|f| f.bytes).sum();
    let first_file = exported
        .first()
        .map(|f| f.file_name.clone())
        .unwrap_or_default();
    let last_file = exported
        .last()
        .map(|f| f.file_name.clone())
        .unwrap_or_default();

    Ok(json!({
        "operation": OPERATION,
        "action": "export",
        "source": source.to_string_lossy(),
        "output": output.to_string_lossy(),
        "frames": written,
        "bytes": bytes,
        "width": width,
        "height": height,
        "compression": config.compression.name(),
        "header": effective_header.name(),
        "mipmaps": config.mipmaps,
        "mip_levels": if config.mipmaps { mipmap_count(width as u32, height as u32) } else { 1 },
        "alpha": config.alpha.name(),
        "source_bit_depth": source_bit_depth,
        "output_bit_depth": config.compression.bit_depth(),
        "source_has_alpha": source_has_alpha,
        "fps": format!("{}/{}", sequence_rate.0, sequence_rate.1),
        "fps_num": sequence_rate.0,
        "fps_den": sequence_rate.1,
        "source_fps": format!("{}/{}", source_rate.0, source_rate.1),
        "frame_start": first,
        "frame_end": last,
        "prefix": config.prefix,
        "start_number": config.start_number,
        "digits": config.digits,
        "first_file": first_file,
        "last_file": last_file,
        "resource_mode": resources.mode.key(),
        "workers": resources.total_workers,
        "frame_workers": frame_workers,
        "block_workers": block_workers,
        "read_cache_frames": resources.read_cache_frames,
        "memory_ceiling_bytes": resources.memory_ceiling_json(),
        "yolo": resources.is_yolo(),
    }))
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum NaturalSegment<'a> {
    /// Non-digit text whose leading byte sorts before ASCII digits (`< b'0'`).
    LowText(&'a str),
    /// Canonical leading-zero-trimmed ASCII digit run for a non-negative frame number.
    Number(&'a str),
    /// Non-digit text whose leading byte sorts after ASCII digits (`> b'9'`).
    HighText(&'a str),
}

impl<'a> NaturalSegment<'a> {
    fn rank(self) -> u8 {
        match self {
            Self::LowText(_) => 0,
            Self::Number(_) => 1,
            Self::HighText(_) => 2,
        }
    }
}

impl Ord for NaturalSegment<'_> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.rank()
            .cmp(&other.rank())
            .then_with(|| match (*self, *other) {
                (Self::LowText(a), Self::LowText(b)) | (Self::HighText(a), Self::HighText(b)) => {
                    a.cmp(b)
                }
                (Self::Number(a), Self::Number(b)) => a.len().cmp(&b.len()).then_with(|| a.cmp(b)),
                _ => std::cmp::Ordering::Equal,
            })
    }
}

impl PartialOrd for NaturalSegment<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

struct NaturalSegments<'a> {
    rest: &'a str,
}

impl<'a> Iterator for NaturalSegments<'a> {
    type Item = NaturalSegment<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let bytes = self.rest.as_bytes();
        let &first = bytes.first()?;
        if first.is_ascii_digit() {
            let end = bytes
                .iter()
                .position(|b| !b.is_ascii_digit())
                .unwrap_or(bytes.len());
            let (seg, tail) = self.rest.split_at(end);
            self.rest = tail;
            Some(NaturalSegment::Number(seg.trim_start_matches('0')))
        } else {
            let end = bytes
                .iter()
                .position(|b| b.is_ascii_digit())
                .unwrap_or(bytes.len());
            let (seg, tail) = self.rest.split_at(end);
            self.rest = tail;
            if first < b'0' {
                Some(NaturalSegment::LowText(seg))
            } else {
                Some(NaturalSegment::HighText(seg))
            }
        }
    }
}

/// Compare two DDS frame paths naturally by parsed numeric runs in the file
/// stem so sequences crossing digit-width boundaries (e.g. `frame999.dds` ->
/// `frame1000.dds`) stay in chronological frame order, breaking numeric ties
/// deterministically by file name and full path.
fn compare_natural_frame_paths(a: &Path, b: &Path) -> std::cmp::Ordering {
    let stem_a = a
        .file_stem()
        .map(|s| s.to_string_lossy())
        .unwrap_or_default();
    let stem_b = b
        .file_stem()
        .map(|s| s.to_string_lossy())
        .unwrap_or_default();
    NaturalSegments { rest: &stem_a }
        .cmp(NaturalSegments { rest: &stem_b })
        .then_with(|| a.file_name().cmp(&b.file_name()))
        .then_with(|| a.cmp(b))
}

/// The DDS files of a folder, ordered naturally by parsed frame number.
fn dds_files(folder: &Path) -> Result<Vec<PathBuf>, String> {
    let entries = fs::read_dir(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let mut found: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", folder.display()))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_dds = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("dds"));
        if is_dds {
            found.push(path);
        }
    }
    found.sort_by(|a, b| compare_natural_frame_paths(a, b));
    Ok(found)
}

/// Removes a staging file automatically if import aborts early.
struct StagingGuard(Option<PathBuf>);

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_file(path);
        }
    }
}

/// Build a 16-bit `Picture` from a decoded DDS image, preserving alpha and 16-bit precision.
fn dds_to_picture16(image: &DdsImage) -> Result<Picture, String> {
    let pixels = (image.width as usize)
        .checked_mul(image.height as usize)
        .ok_or("picture dimensions overflow")?;
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(pixels)
        .map_err(|e| format!("could not allocate 16-bit RGB picture: {e}"))?;
    let mut alpha = if image.has_alpha {
        let mut a = Vec::new();
        a.try_reserve_exact(pixels)
            .map_err(|e| format!("could not allocate 16-bit alpha plane: {e}"))?;
        Some(a)
    } else {
        None
    };
    for i in 0..pixels {
        let base = i * 4;
        rgb.push(Colour::new(
            image.rgba16[base],
            image.rgba16[base + 1],
            image.rgba16[base + 2],
        ));
        if let Some(ref mut plane) = alpha {
            plane.push(image.rgba16[base + 3]);
        }
    }
    Picture::with_alpha(image.width, image.height, rgb, alpha).map_err(|e| e.to_string())
}

/// Prepared per-frame payload ready for deterministic sequential container write.
enum PreparedImportFrame {
    EncodedSample(Vec<u8>),
    Yuv420p {
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    },
}

/// Compute automatic H.264 bitrate (kbps) from dimensions and frame rate when
/// `bitrate_kbps == 0`.
fn effective_h264_bitrate_kbps(
    configured: u32,
    width: usize,
    height: usize,
    fps_num: u32,
    fps_den: u32,
) -> u32 {
    if configured > 0 {
        return configured;
    }
    let pixels_per_sec =
        (width as u64) * (height as u64) * u64::from(fps_num.max(1)) / u64::from(fps_den.max(1));
    // ~0.12 bits per pixel as a clean automatic default, clamped to [500, 100_000] kbps.
    ((pixels_per_sec * 12) / 100_000).clamp(500, 100_000) as u32
}

/// Reads a folder of DDS files back into a movie, preserving precision, alpha,
/// and exact rational frame rates, and scheduling decode/encode across workers
/// under the active R16 resource budget / YOLO policy.
fn import_folder(
    config: &SequenceConfig,
    folder: &Path,
    output: &Path,
) -> Result<Value, String> {
    if !folder.is_dir() {
        return Err(format!("{} is not a folder", folder.display()));
    }
    let files = dds_files(folder)?;
    if files.is_empty() {
        return Err(format!("{} holds no DDS file", folder.display()));
    }
    if output.exists() && !config.overwrite {
        return Err(format!(
            "{} is already there; the import refuses to write over it",
            output.display()
        ));
    }

    let resources = ResolvedResources::resolve(config);
    let _local_budget = resources
        .overrides_shared
        .then(|| memory_budget::enter_local_config(resources.config));
    let ceiling = resources.system_ceiling();
    let yolo = resources.is_yolo();

    // Probe the first file to establish dimensions, precision, alpha, and format.
    let first_bytes = fs::read(&files[0]).map_err(|e| format!("{}: {e}", files[0].display()))?;
    let first_image = decode_dds_with_budget(&first_bytes, ceiling, yolo)
        .map_err(|e| format!("{}: {e}", files[0].display()))?;
    let width = first_image.width;
    let height = first_image.height;
    let compression = first_image.compression;
    let header = first_image.header;
    let mip_count = first_image.mip_count;
    let bit_depth = first_image.bit_depth;
    let has_alpha = first_image.has_alpha;
    drop(first_bytes);
    drop(first_image);

    let (fps_num, fps_den) = if config.fps_num == 0 {
        (24u32, 1u32)
    } else {
        (config.fps_num, config.fps_den.max(1))
    };
    let fps_int = ((u64::from(fps_num) + u64::from(fps_den) / 2) / u64::from(fps_den)).max(1) as u32;

    let resolved_codec = config.import_codec.resolve();
    let (movie_width, movie_height) = match resolved_codec {
        ImportCodec::H264 => (((width as usize) & !1).max(16), ((height as usize) & !1).max(16)),
        _ => (width as usize, height as usize),
    };
    let h264_bitrate = effective_h264_bitrate_kbps(
        config.bitrate_kbps,
        movie_width,
        movie_height,
        fps_num,
        fps_den,
    );

    // Estimate per-frame working memory to size parallel batching under R16 budget.
    let per_frame_bytes = (u64::from(width) * u64::from(height))
        .saturating_mul(20)
        .max(1);
    let max_budget_batch = if yolo || ceiling == UNBOUNDED_CEILING {
        files.len()
    } else {
        usize::try_from((ceiling / per_frame_bytes).max(1)).unwrap_or(usize::MAX)
    };
    let frame_workers = resources
        .total_workers
        .min(files.len())
        .min(max_budget_batch)
        .max(1);
    let batch_size = if yolo || ceiling == UNBOUNDED_CEILING {
        files.len()
    } else {
        max_budget_batch.min(files.len()).max(frame_workers)
    };

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }

    let staging = output.with_file_name(format!(
        ".{}.dds-import-{}.tmp",
        output
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("movie"),
        std::process::id()
    ));
    let mut staging_guard = StagingGuard(Some(staging.clone()));

    let mut writer = Mp4Writer::create(
        &staging,
        movie_width as u32,
        movie_height as u32,
        fps_int,
        &Default::default(),
        &[],
    )?;
    writer.set_picture_rate(fps_num, fps_den)?;

    let mut h264_encoder = None;
    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    match resolved_codec {
        ImportCodec::UncompressedRgba | ImportCodec::Auto => {
            if output
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("mov"))
            {
                writer.set_brand(Mp4Brand::QuickTime);
            }
            writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
            writer.set_video_sample_depth(0x0040);
        }
        ImportCodec::ProRes4444 => {
            writer.set_brand(Mp4Brand::QuickTime);
            writer.set_video_codec(*b"ap4h", [0; 4], Vec::new());
            writer.set_video_sample_depth(0x0028);
        }
        ImportCodec::ProRes4444Xq => {
            writer.set_brand(Mp4Brand::QuickTime);
            writer.set_video_codec(*b"ap4x", [0; 4], Vec::new());
            writer.set_video_sample_depth(0x0030);
        }
        ImportCodec::H264 => {
            let encoder = crate::media_pipeline::h264::RealH264Encoder::new(
                movie_width,
                movie_height,
                fps_int,
                h264_bitrate,
            );
            writer.set_video_config(encoder.avcc_record());
            h264_encoder = Some(encoder);
        }
    }

    let first_path_display = files[0].display().to_string();
    let prepare_one = |path: &Path| -> Result<PreparedImportFrame, String> {
        let raw = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let image =
            decode_dds_with_budget(&raw, ceiling, yolo).map_err(|e| format!("{}: {e}", path.display()))?;
        if image.width != width || image.height != height {
            return Err(format!(
                "{} is {} by {} texels where {} is {} by {}",
                path.display(),
                image.width,
                image.height,
                first_path_display,
                width,
                height
            ));
        }
        match resolved_codec {
            ImportCodec::UncompressedRgba | ImportCodec::Auto => {
                let pic = dds_to_picture16(&image)?;
                Ok(PreparedImportFrame::EncodedSample(pack_b64a(&pic)))
            }
            ImportCodec::ProRes4444 | ImportCodec::ProRes4444Xq => {
                let profile = if matches!(resolved_codec, ImportCodec::ProRes4444Xq) {
                    ProResProfile::Yuv4444Xq
                } else {
                    ProResProfile::Yuv4444
                };
                let sample = encode_prores_rgba16(
                    &image.rgba16,
                    width as usize,
                    height as usize,
                    image.has_alpha,
                    profile,
                    1,
                    1,
                    1,
                )?;
                Ok(PreparedImportFrame::EncodedSample(sample))
            }
            ImportCodec::H264 => {
                let mut padded = vec![0u8; movie_width * movie_height * 3];
                for y in 0..movie_height {
                    let sy = y.min(height as usize - 1);
                    for x in 0..movie_width {
                        let sx = x.min(width as usize - 1);
                        let at = (sy * width as usize + sx) * 4;
                        let to = (y * movie_width + x) * 3;
                        padded[to] = image.rgba[at];
                        padded[to + 1] = image.rgba[at + 1];
                        padded[to + 2] = image.rgba[at + 2];
                    }
                }
                let (y, u, v) = crate::media_pipeline::color::rgb24_to_yuv420p(
                    &padded,
                    movie_width,
                    movie_height,
                )?;
                Ok(PreparedImportFrame::Yuv420p { y, u, v })
            }
        }
    };

    let mut total_bytes = 0u64;
    let mut frame_index = 0usize;
    let budget_cfg = resources.config;
    let overrides = resources.overrides_shared;

    for batch in files.chunks(batch_size) {
        let prepared: Vec<PreparedImportFrame> = if frame_workers <= 1 || batch.len() <= 1 {
            let mut items = Vec::with_capacity(batch.len());
            for path in batch {
                items.push(prepare_one(path)?);
            }
            items
        } else {
            let active_workers = frame_workers.min(batch.len());
            let sub_chunk = batch.len().div_ceil(active_workers);
            let grouped: Result<Vec<Vec<PreparedImportFrame>>, String> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(active_workers);
                    for slice in batch.chunks(sub_chunk) {
                        handles.push(scope.spawn(move || -> Result<Vec<PreparedImportFrame>, String> {
                            let _guard =
                                overrides.then(|| memory_budget::enter_local_config(budget_cfg));
                            let mut out = Vec::with_capacity(slice.len());
                            for path in slice {
                                out.push(prepare_one(path)?);
                            }
                            Ok(out)
                        }));
                    }
                    let mut all = Vec::with_capacity(handles.len());
                    for handle in handles {
                        let res = handle
                            .join()
                            .map_err(|_| "DDS import worker panicked".to_owned())??;
                        all.push(res);
                    }
                    Ok(all)
                });
            grouped?.into_iter().flatten().collect()
        };

        for item in prepared {
            match item {
                PreparedImportFrame::EncodedSample(sample) => {
                    total_bytes = total_bytes.saturating_add(sample.len() as u64);
                    writer.write_video_sample(&sample, true)?;
                }
                PreparedImportFrame::Yuv420p { y, u, v } => {
                    let encoder = h264_encoder
                        .as_mut()
                        .expect("H.264 encoder initialized for H264 codec");
                    let keyframe = frame_index == 0;
                    let pts_us = (frame_index as u128 * 1_000_000u128 * u128::from(fps_den)
                        / u128::from(fps_num.max(1))) as u64;
                    let (compressed, _) =
                        encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
                    total_bytes = total_bytes.saturating_add(compressed.avcc_sample.len() as u64);
                    writer.write_video_sample(&compressed.avcc_sample, keyframe)?;
                }
            }
            frame_index += 1;
        }
    }

    writer.finish()?;
    if output.exists() && config.overwrite {
        let _ = fs::remove_file(output);
    }
    fs::rename(&staging, output).map_err(|e| format!("writing {}: {e}", output.display()))?;
    staging_guard.0 = None;

    let alpha_preserved = has_alpha && !matches!(resolved_codec, ImportCodec::H264);
    let first_file = files
        .first()
        .and_then(|p| p.file_name())
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let last_file = files
        .last()
        .and_then(|p| p.file_name())
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    Ok(json!({
        "operation": OPERATION,
        "action": "import",
        "folder": folder.to_string_lossy(),
        "output": output.to_string_lossy(),
        "frames": files.len(),
        "first_file": first_file,
        "last_file": last_file,
        "bytes": total_bytes,
        "width": width,
        "height": height,
        "movie_width": movie_width,
        "movie_height": movie_height,
        "compression": compression.name(),
        "header": header.name(),
        "mip_levels": mip_count,
        "codec": resolved_codec.name(),
        "import_codec": config.import_codec.name(),
        "bitrate_kbps": if matches!(resolved_codec, ImportCodec::H264) { json!(h264_bitrate) } else { json!(null) },
        "bit_depth": bit_depth,
        "has_alpha": has_alpha,
        "alpha_preserved": alpha_preserved,
        "fps": format!("{fps_num}/{fps_den}"),
        "fps_num": fps_num,
        "fps_den": fps_den,
        "resource_mode": resources.mode.key(),
        "workers": resources.total_workers,
        "frame_workers": frame_workers,
        "batch_size": batch_size,
        "memory_ceiling_bytes": resources.memory_ceiling_json(),
        "yolo": resources.is_yolo(),
    }))
}

/// The answer of the status action.
fn status(config: &SequenceConfig) -> Value {
    let resources = ResolvedResources::resolve(config);
    let effective_header = if config.compression.requires_dx10() {
        HeaderStyle::Dx10
    } else {
        config.header
    };
    json!({
        "operation": OPERATION,
        "action": "status",
        "compression": config.compression.name(),
        "header": effective_header.name(),
        "mipmaps": config.mipmaps,
        "alpha": config.alpha.name(),
        "frame_start": config.frame_start,
        "frame_end": config.frame_end,
        "fps": if config.fps_num == 0 {
            json!(null)
        } else {
            json!(format!("{}/{}", config.fps_num, config.fps_den))
        },
        "prefix": config.prefix,
        "start_number": config.start_number,
        "digits": config.digits,
        "overwrite": config.overwrite,
        "import_codec": config.import_codec.name(),
        "bitrate_kbps": config.bitrate_kbps,
        "read_cache_frames": resources.read_cache_frames,
        "memory_budget_mb": config.memory_budget_mb,
        "resource_mode": resources.mode.key(),
        "workers": resources.total_workers,
        "memory_ceiling_bytes": resources.memory_ceiling_json(),
        "yolo": resources.is_yolo(),
    })
}

/// Runs the operation.
pub fn operation(request: &Value) -> Result<Value, String> {
    let fields = request
        .as_object()
        .ok_or("the request must be an object of fields")?;
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("export")
        .to_owned();
    let allowed = allowed_fields_for_action(&action)?;
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("the {action} action does not read the field {key}"));
        }
    }
    let config = config_from_request(fields)?;
    match action.as_str() {
        "status" => Ok(status(&config)),
        "export" => {
            let source = fields
                .get("source")
                .and_then(Value::as_str)
                .ok_or("the export needs the source it writes the frames from")?;
            let output = fields
                .get("output")
                .and_then(Value::as_str)
                .ok_or("the export needs the folder it writes the frames into")?;
            export_source(&config, Path::new(source), Path::new(output))
        }
        "import" => {
            let folder = fields
                .get("folder")
                .and_then(Value::as_str)
                .ok_or("the import needs the folder it reads the frames from")?;
            let output = fields
                .get("output")
                .and_then(Value::as_str)
                .ok_or("the import needs the movie it writes the frames into")?;
            import_folder(&config, Path::new(folder), Path::new(output))
        }
        other => Err(format!(
            "unknown action {other}; the actions are {}",
            ACTIONS.join(", ")
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 4×4 texture of two primaries with two alpha levels.
    fn block_picture() -> (Vec<u8>, Vec<u8>) {
        let mut rgb = Vec::with_capacity(4 * 4 * 4);
        let mut alpha = Vec::with_capacity(4 * 4);
        for y in 0..4u8 {
            for _ in 0..4 {
                let top = y < 2;
                rgb.push(if top { 255 } else { 0 });
                rgb.push(0);
                rgb.push(if top { 0 } else { 255 });
                rgb.push(if top { 255 } else { 0 });
                alpha.push(if top { 255 } else { 0 });
            }
        }
        (rgb, alpha)
    }

    #[test]
    fn the_count_of_frames_a_source_holds_follows_both_clocks() {
        let source = (24_000, 1_000);
        for (sequence, held) in [
            ((24_000, 1_000), 3),
            ((24_000, 1_001), 2),
            ((30, 1), 3),
            ((24, 1), 3),
            ((24, 1_001), 0),
        ] {
            assert_eq!(frames_in_source(3, source, sequence), held);
        }
        for index in 0..3u64 {
            assert_eq!(source_frame_for(index, source, source), index);
        }
    }

    #[test]
    fn the_uncompressed_round_trip_carries_every_texel() {
        let (rgb, alpha) = block_picture();
        let encoded = encode_dds(
            &rgb,
            4,
            4,
            Some(&alpha),
            Compression::UncompressedRgba,
            HeaderStyle::Classic,
            false,
            AlphaMode::Source,
        )
        .unwrap();
        assert_eq!(&encoded[0..4], &DDS_MAGIC.to_le_bytes());
        let decoded = decode_dds(&encoded).unwrap();
        assert_eq!(decoded.width, 4);
        assert_eq!(decoded.height, 4);
        assert_eq!(decoded.compression, Compression::UncompressedRgba);
        assert_eq!(decoded.header, HeaderStyle::Classic);
        assert_eq!(decoded.mip_count, 1);
        assert_eq!(decoded.rgba, rgb);
        for index in 0..16 {
            assert_eq!(decoded.rgba[index * 4 + 3], alpha[index]);
        }
    }

    #[test]
    fn the_dx10_header_names_the_format_it_carries() {
        let (rgb, alpha) = block_picture();
        for compression in [
            Compression::UncompressedRgba,
            Compression::UncompressedRgba16,
            Compression::UncompressedRgba16f,
            Compression::Bc1,
            Compression::Bc2,
            Compression::Bc3,
            Compression::Bc4,
            Compression::Bc5,
            Compression::Bc6,
            Compression::Bc7,
        ] {
            let encoded = encode_dds(
                &rgb,
                4,
                4,
                Some(&alpha),
                compression,
                HeaderStyle::Dx10,
                false,
                AlphaMode::Source,
            )
            .unwrap();
            let fourcc_at = DDS_MAGIC_SIZE + DDS_HEADER_SIZE - 52 + 8;
            assert_eq!(
                u32::from_le_bytes(encoded[fourcc_at..fourcc_at + 4].try_into().unwrap()),
                DX10_FOURCC,
                "the classic header of a {} file must carry the DX10 marker",
                compression.name()
            );
            let ext_at = DDS_MAGIC_SIZE + DDS_HEADER_SIZE;
            assert_eq!(
                u32::from_le_bytes(encoded[ext_at..ext_at + 4].try_into().unwrap()),
                compression.dxgi_format()
            );
            let decoded = decode_dds(&encoded).unwrap();
            assert_eq!(decoded.header, HeaderStyle::Dx10);
            assert_eq!(decoded.compression, compression);
            assert_eq!(decoded.width, 4);
            assert_eq!(decoded.height, 4);
        }
    }

    #[test]
    fn every_block_compression_round_trips_a_texture_of_two_colours() {
        let (rgb, alpha) = block_picture();
        for compression in [
            Compression::Bc1,
            Compression::Bc2,
            Compression::Bc3,
            Compression::Bc7,
        ] {
            let header = if compression.requires_dx10() {
                HeaderStyle::Dx10
            } else {
                HeaderStyle::Classic
            };
            let encoded = encode_dds(
                &rgb,
                4,
                4,
                Some(&alpha),
                compression,
                header,
                false,
                AlphaMode::Source,
            )
            .unwrap();
            let extra = if header == HeaderStyle::Dx10 {
                DDS_HEADER_DXT10_SIZE
            } else {
                0
            };
            let expected_size =
                DDS_MAGIC_SIZE + DDS_HEADER_SIZE + extra + compression.level_bytes(4, 4) as usize;
            assert_eq!(
                encoded.len(),
                expected_size,
                "the {} file holds the wrong number of bytes",
                compression.name()
            );
            let decoded = decode_dds(&encoded).unwrap();
            assert_eq!(decoded.compression, compression);
            assert_eq!(decoded.width, 4);
            assert_eq!(decoded.height, 4);
            for index in 0..16 {
                let at = index * 4;
                assert_eq!(
                    (decoded.rgba[at], decoded.rgba[at + 1], decoded.rgba[at + 2]),
                    (rgb[at], rgb[at + 1], rgb[at + 2]),
                    "the {} block of texel {index} lost its colour",
                    compression.name()
                );
                if compression != Compression::Bc1 {
                    assert_eq!(
                        decoded.rgba[at + 3],
                        alpha[index],
                        "the {} block of texel {index} lost its alpha",
                        compression.name()
                    );
                }
            }
        }
    }

    #[test]
    fn bc4_bc5_bc6_and_bc7_encode_and_decode_accurately() {
        // BC4: single-channel gradient across 16 texels.
        let mut bc4_rgba = vec![0u8; 4 * 4 * 4];
        for i in 0..16 {
            let r = (i * 17) as u8;
            bc4_rgba[i * 4] = r;
            bc4_rgba[i * 4 + 1] = r;
            bc4_rgba[i * 4 + 2] = r;
            bc4_rgba[i * 4 + 3] = 255;
        }
        let encoded_bc4 = encode_dds(
            &bc4_rgba,
            4,
            4,
            None,
            Compression::Bc4,
            HeaderStyle::Classic,
            false,
            AlphaMode::Source,
        )
        .unwrap();
        assert_eq!(encoded_bc4.len(), DDS_MAGIC_SIZE + DDS_HEADER_SIZE + 8);
        let decoded_bc4 = decode_dds(&encoded_bc4).unwrap();
        assert_eq!(decoded_bc4.compression, Compression::Bc4);
        for i in 0..16 {
            let expected = (i * 17) as i32;
            let got = i32::from(decoded_bc4.rgba[i * 4]);
            assert!(
                (got - expected).abs() <= 20,
                "BC4 texel {i}: got {got}, expected {expected}"
            );
        }

        // BC5: independent red and green ramps.
        let mut bc5_rgba = vec![0u8; 4 * 4 * 4];
        for i in 0..16 {
            bc5_rgba[i * 4] = (i * 17) as u8;
            bc5_rgba[i * 4 + 1] = (255 - i * 17) as u8;
            bc5_rgba[i * 4 + 2] = 0;
            bc5_rgba[i * 4 + 3] = 255;
        }
        let encoded_bc5 = encode_dds(
            &bc5_rgba,
            4,
            4,
            None,
            Compression::Bc5,
            HeaderStyle::Dx10,
            false,
            AlphaMode::Source,
        )
        .unwrap();
        assert_eq!(
            encoded_bc5.len(),
            DDS_MAGIC_SIZE + DDS_HEADER_SIZE + DDS_HEADER_DXT10_SIZE + 16
        );
        let decoded_bc5 = decode_dds(&encoded_bc5).unwrap();
        assert_eq!(decoded_bc5.compression, Compression::Bc5);
        for i in 0..16 {
            let er = (i * 17) as i32;
            let eg = (255 - i * 17) as i32;
            assert!((i32::from(decoded_bc5.rgba[i * 4]) - er).abs() <= 20);
            assert!((i32::from(decoded_bc5.rgba[i * 4 + 1]) - eg).abs() <= 20);
        }

        // BC6H: 16-bit high-precision ramp that preserves sub-8-bit steps.
        let mut bc6_rgba16 = vec![0u16; 4 * 4 * 4];
        for i in 0..16 {
            // Subtle 16-bit ramp across 12000..12300 (less than 1.2 8-bit steps!).
            let v = 12_000u16 + (i as u16) * 20;
            bc6_rgba16[i * 4] = v;
            bc6_rgba16[i * 4 + 1] = 32_768;
            bc6_rgba16[i * 4 + 2] = 48_000;
            bc6_rgba16[i * 4 + 3] = 65_535;
        }
        let (encoded_bc6, eff_header) = encode_dds_16(
            &bc6_rgba16,
            4,
            4,
            None,
            Compression::Bc6,
            HeaderStyle::Classic, // auto-upgrades to DX10 per DDS spec
            false,
            AlphaMode::Source,
            1,
        )
        .unwrap();
        assert_eq!(eff_header, HeaderStyle::Dx10);
        assert_eq!(
            encoded_bc6.len(),
            DDS_MAGIC_SIZE + DDS_HEADER_SIZE + DDS_HEADER_DXT10_SIZE + 16
        );
        let decoded_bc6 = decode_dds(&encoded_bc6).unwrap();
        assert_eq!(decoded_bc6.compression, Compression::Bc6);
        assert_eq!(decoded_bc6.bit_depth, 16);
        for i in 0..16 {
            let er = i32::from(bc6_rgba16[i * 4]);
            let gr = i32::from(decoded_bc6.rgba16[i * 4]);
            assert!(
                (gr - er).abs() <= 256,
                "BC6H texel {i} red: got {gr}, expected {er}"
            );
            assert!(
                (i32::from(decoded_bc6.rgba16[i * 4 + 1]) - 32_768).abs() <= 256,
                "BC6H texel {i} green"
            );
            assert!(
                (i32::from(decoded_bc6.rgba16[i * 4 + 2]) - 48_000).abs() <= 256,
                "BC6H texel {i} blue"
            );
        }

        // BC7: independent colour checkerboard + alpha gradient (exercises Mode 4/5/6/7).
        let mut bc7_rgba = vec![0u8; 4 * 4 * 4];
        for y in 0..4 {
            for x in 0..4 {
                let i = y * 4 + x;
                let red_tile = ((x / 2) + (y / 2)) % 2 == 0;
                bc7_rgba[i * 4] = if red_tile { 255 } else { 0 };
                bc7_rgba[i * 4 + 1] = 0;
                bc7_rgba[i * 4 + 2] = if red_tile { 0 } else { 255 };
                bc7_rgba[i * 4 + 3] = (x * 85) as u8;
            }
        }
        let encoded_bc7 = encode_dds(
            &bc7_rgba,
            4,
            4,
            None,
            Compression::Bc7,
            HeaderStyle::Dx10,
            false,
            AlphaMode::Source,
        )
        .unwrap();
        let decoded_bc7 = decode_dds(&encoded_bc7).unwrap();
        assert_eq!(decoded_bc7.compression, Compression::Bc7);
        assert!(decoded_bc7.has_alpha);
        for i in 0..16 {
            for ch in 0..4 {
                let diff = (i32::from(decoded_bc7.rgba[i * 4 + ch])
                    - i32::from(bc7_rgba[i * 4 + ch]))
                .abs();
                assert!(
                    diff <= 4,
                    "BC7 texel {i} ch {ch}: got {}, expected {}",
                    decoded_bc7.rgba[i * 4 + ch],
                    bc7_rgba[i * 4 + ch]
                );
            }
        }
    }

    #[test]
    fn uncompressed_16bit_preserves_every_16bit_sample_without_8bit_truncation() {
        let mut rgba16 = Vec::with_capacity(4 * 4 * 4);
        for i in 0..16u16 {
            rgba16.push(10_000 + i * 37);
            rgba16.push(20_000 + i * 53);
            rgba16.push(30_000 + i * 71);
            rgba16.push(40_000 + i * 89);
        }
        let (encoded, header) = encode_dds_16(
            &rgba16,
            4,
            4,
            None,
            Compression::UncompressedRgba16,
            HeaderStyle::Dx10,
            false,
            AlphaMode::Source,
            1,
        )
        .unwrap();
        assert_eq!(header, HeaderStyle::Dx10);
        let decoded = decode_dds(&encoded).unwrap();
        assert_eq!(decoded.bit_depth, 16);
        assert!(decoded.has_alpha);
        assert_eq!(decoded.rgba16, rgba16);
    }

    #[test]
    fn surfaces_wider_than_16384_texels_decode_without_a_fixed_dimension_ceiling() {
        let width = 20_000u32;
        let height = 1u32;
        let mut rgba = vec![0u8; width as usize * 4];
        rgba[0..4].copy_from_slice(&[200, 100, 50, 255]);
        rgba[(width as usize - 1) * 4..(width as usize) * 4].copy_from_slice(&[10, 20, 30, 128]);
        let encoded = encode_dds(
            &rgba,
            width,
            height,
            None,
            Compression::UncompressedRgba,
            HeaderStyle::Dx10,
            false,
            AlphaMode::Source,
        )
        .unwrap();
        let decoded = decode_dds(&encoded).unwrap();
        assert_eq!(decoded.width, width);
        assert_eq!(decoded.height, height);
        assert_eq!(&decoded.rgba[0..4], &[200, 100, 50, 255]);
        assert_eq!(
            &decoded.rgba[(width as usize - 1) * 4..(width as usize) * 4],
            &[10, 20, 30, 128]
        );
    }

    #[test]
    fn prefix_validation_rejects_traversal_and_separators() {
        for bad in [
            "../outside",
            "..\\outside",
            "sub/frame",
            "sub\\frame",
            "..",
            ".",
            "a..b",
            "C:frame",
            "frame\0evil",
            "frame\nevil",
        ] {
            assert!(
                validate_prefix(bad).is_err(),
                "prefix {bad:?} must be rejected"
            );
        }
        for good in ["frame", "shot-", "tex_01", "clip.part"] {
            assert!(
                validate_prefix(good).is_ok(),
                "prefix {good:?} should be accepted"
            );
        }
    }

    #[test]
    fn resolved_resources_honor_explicit_workers_and_lift_caps_in_yolo() {
        let cap = MemoryCapacity::new(32 << 30, 24 << 30, 0, 0, false);
        let mut seq = SequenceConfig::default();
        seq.workers = 0;
        seq.yolo = false;
        let auto_std = ResolvedResources::resolve_with_capacity(&seq, cap, 8);
        assert_eq!(auto_std.mode, ResourceMode::Standard);
        assert_eq!(auto_std.total_workers, 4);
        assert_eq!(auto_std.system_ceiling(), 16 << 30);

        seq.workers = 6;
        let explicit = ResolvedResources::resolve_with_capacity(&seq, cap, 8);
        assert_eq!(explicit.total_workers, 6);

        seq.workers = 0;
        seq.yolo = true;
        seq.memory_budget_mb = 1; // ignored in YOLO mode
        let yolo = ResolvedResources::resolve_with_capacity(&seq, cap, 8);
        assert_eq!(yolo.mode, ResourceMode::Yolo);
        assert_eq!(yolo.total_workers, 8);
        assert_eq!(yolo.system_ceiling(), UNBOUNDED_CEILING);
        assert!(yolo.read_cache_frames > STANDARD_READ_CACHE_FRAMES);
    }

    #[test]
    fn the_mipmap_chain_halves_until_it_reaches_one_texel() {
        assert_eq!(mipmap_count(1, 1), 1);
        assert_eq!(mipmap_count(8, 8), 4);
        assert_eq!(mipmap_count(16, 8), 5);
        assert_eq!(mipmap_count(8, 16), 5);

        let mut rgba = vec![0u8; 8 * 8 * 4];
        for index in 0..64 {
            rgba[index * 4] = (index * 4) as u8;
            rgba[index * 4 + 1] = 128;
            rgba[index * 4 + 2] = 200;
            rgba[index * 4 + 3] = 255;
        }
        let chain = generate_mipmaps(&rgba, 8, 8);
        let sizes: Vec<(u32, u32)> = chain.iter().map(|(w, h, _)| (*w, *h)).collect();
        assert_eq!(sizes, vec![(8, 8), (4, 4), (2, 2), (1, 1)]);
        assert_eq!(chain[1].2.len(), 4 * 4 * 4);
        assert_eq!(chain[3].2.len(), 4);
        let odd = generate_mipmaps(&vec![0u8; 5 * 5 * 4], 5, 5);
        let sizes: Vec<(u32, u32)> = odd.iter().map(|(w, h, _)| (*w, *h)).collect();
        assert_eq!(sizes, vec![(5, 5), (2, 2), (1, 1)]);
    }

    #[test]
    fn the_alpha_modes_write_what_they_promise() {
        let rgb = vec![
            200u8, 100, 50, 255, 200, 100, 50, 255, 200, 100, 50, 255, 200, 100, 50, 255,
        ];
        let alpha = vec![128u8; 4];
        let opaque = encode_dds(
            &rgb,
            2,
            2,
            Some(&alpha),
            Compression::UncompressedRgba,
            HeaderStyle::Classic,
            false,
            AlphaMode::Opaque,
        )
        .unwrap();
        let decoded = decode_dds(&opaque).unwrap();
        for index in 0..4 {
            assert_eq!(decoded.rgba[index * 4 + 3], 255);
        }
        let premultiplied = encode_dds(
            &rgb,
            2,
            2,
            Some(&alpha),
            Compression::UncompressedRgba,
            HeaderStyle::Classic,
            false,
            AlphaMode::Premultiplied,
        )
        .unwrap();
        let decoded = decode_dds(&premultiplied).unwrap();
        for index in 0..4 {
            assert_eq!(u32::from(decoded.rgba[index * 4]), 200 * 128 / 255);
            assert_eq!(u32::from(decoded.rgba[index * 4 + 1]), 100 * 128 / 255);
            assert_eq!(u32::from(decoded.rgba[index * 4 + 2]), 50 * 128 / 255);
            assert_eq!(u32::from(decoded.rgba[index * 4 + 3]), 128);
        }
    }

    #[test]
    fn a_file_that_is_not_a_dds_is_refused() {
        let error = decode_dds(b"not a dds file at all").unwrap_err();
        assert!(error.contains("DDS magic"), "{error}");
        let (rgb, alpha) = block_picture();
        let mut encoded = encode_dds(
            &rgb,
            4,
            4,
            Some(&alpha),
            Compression::Bc1,
            HeaderStyle::Classic,
            false,
            AlphaMode::Source,
        )
        .unwrap();
        encoded.truncate(DDS_MAGIC_SIZE + DDS_HEADER_SIZE + 2);
        let error = decode_dds(&encoded).unwrap_err();
        assert!(error.contains("block data"), "{error}");
    }

    #[test]
    fn the_field_gate_refuses_a_field_the_action_does_not_read() {
        let export = allowed_fields_for_action("export").unwrap();
        assert!(export.contains(&"source"));
        assert!(export.contains(&"compression"));
        let import = allowed_fields_for_action("import").unwrap();
        assert!(import.contains(&"folder"));
        assert!(import.contains(&"import_codec"));
        assert!(import.contains(&"bitrate_kbps"));
        assert!(!import.contains(&"compression"));
        assert!(allowed_fields_for_action("nonsense").is_err());

        let mut fields = Map::new();
        fields.insert("action".to_owned(), json!("import"));
        fields.insert("folder".to_owned(), json!("/tmp"));
        fields.insert("output".to_owned(), json!("/tmp/out.mov"));
        fields.insert("compression".to_owned(), json!("bc1"));
        let error = operation(&Value::Object(fields)).unwrap_err();
        assert!(error.contains("does not read the field compression"), "{error}");
    }

    #[test]
    fn the_settings_refuse_a_compression_that_is_not_there() {
        let error = Compression::from_name("bc9").unwrap_err();
        assert!(error.contains("bc7"), "{error}");
        assert_eq!(Compression::from_name("DXT5").unwrap(), Compression::Bc3);
        assert_eq!(Compression::from_name("ATI1").unwrap(), Compression::Bc4);
        assert_eq!(Compression::from_name("ATI2").unwrap(), Compression::Bc5);
        assert_eq!(Compression::from_name("bc6h").unwrap(), Compression::Bc6);
        assert_eq!(Compression::from_name("bc7").unwrap(), Compression::Bc7);
        assert_eq!(HeaderStyle::from_name("DX10").unwrap(), HeaderStyle::Dx10);
        assert_eq!(
            AlphaMode::from_name("premult").unwrap(),
            AlphaMode::Premultiplied
        );
        assert!(AlphaMode::from_name("shiny").is_err());
    }

    #[test]
    fn natural_frame_sort_orders_across_digit_width_boundaries() {
        let mut paths: Vec<PathBuf> = [
            "frame1001.dds",
            "frame999.dds",
            "frame1000.dds",
            "frame998.dds",
            "frame10000.dds",
            "frame001.dds",
            "frame010.dds",
            "frame009.dds",
        ]
        .into_iter()
        .map(|name| PathBuf::from("/seq").join(name))
        .collect();
        paths.sort_by(|a, b| compare_natural_frame_paths(a, b));
        let ordered: Vec<&str> = paths
            .iter()
            .map(|p| p.file_name().unwrap().to_str().unwrap())
            .collect();
        assert_eq!(
            ordered,
            vec![
                "frame001.dds",
                "frame009.dds",
                "frame010.dds",
                "frame998.dds",
                "frame999.dds",
                "frame1000.dds",
                "frame1001.dds",
                "frame10000.dds",
            ]
        );

        // Also check empty prefix, mixed-case extension, multi-segment numbers,
        // and deterministic tie-breaking on equal numeric value with different padding.
        let mut mixed: Vec<PathBuf> = [
            "10.dds",
            "2.DDS",
            "1.dds",
            "01.dds",
            "100.dds",
            "9.dds",
            "shot2_frame10.dds",
            "shot10_frame1.dds",
            "shot2_frame9.dds",
        ]
        .into_iter()
        .map(PathBuf::from)
        .collect();
        mixed.sort_by(|a, b| compare_natural_frame_paths(a, b));
        let mixed_names: Vec<&str> = mixed.iter().map(|p| p.to_str().unwrap()).collect();
        assert_eq!(
            mixed_names,
            vec![
                "01.dds",
                "1.dds",
                "2.DDS",
                "9.dds",
                "10.dds",
                "100.dds",
                "shot2_frame9.dds",
                "shot2_frame10.dds",
                "shot10_frame1.dds",
            ]
        );
    }
}
