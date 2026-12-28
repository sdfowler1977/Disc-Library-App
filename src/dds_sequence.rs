//! Native DDS texture import and export for stills and image sequences.
//!
//! A DDS file is a fixed one hundred and twenty-four byte header, an optional
//! twenty byte DirectX 10 extension header, and then the pixel data of every
//! mipmap level, base level first. This module writes and reads that container
//! for the four layouts a texture artist reaches for: uncompressed eight eight
//! eight eight RGBA, and the block compressed BC1, BC2 and BC3 arrangements
//! known as DXT1, DXT3 and DXT5.
//!
//! Both directions are first-class. `export` writes a folder of DDS files from
//! the pictures of a source movie, and `import` reads a folder of DDS files
//! back into a movie, so a texture sequence can be carried out of the product
//! and returned to it without an outside converter.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::footage::{PrecisionFrame, PrecisionVideoReader};

/// The operation name the served surface publishes this operation under.
pub const OPERATION: &str = "dds_sequence";

/// The actions the operation answers, in the order the panels list them.
pub const ACTIONS: &[&str] = &["export", "import", "status"];

/// The four bytes that open every DDS file.
const DDS_MAGIC: u32 = 0x2053_4444;

/// The size of the magic in bytes.
///
/// The classic header layout below is counted from the first byte *after* the
/// magic, so every field of a file is read at its header offset plus this.
const DDS_MAGIC_SIZE: usize = 4;

/// The size of the classic DDS header in bytes.
const DDS_HEADER_SIZE: usize = 124;

/// The size of the DDS pixel format structure in bytes.
const DDS_PIXELFORMAT_SIZE: usize = 32;

/// The size of the DirectX 10 extension header in bytes.
const DDS_HEADER_DXT10_SIZE: usize = 20;

/// The header carries the surface caps.
const DDSD_CAPS: u32 = 0x0000_0001;

/// The header carries the height.
const DDSD_HEIGHT: u32 = 0x0000_0002;

/// The header carries the width.
const DDSD_WIDTH: u32 = 0x0000_0004;

/// The header carries the pitch of an uncompressed surface.
const DDSD_PITCH: u32 = 0x0000_0008;

/// The header carries the pixel format.
const DDSD_PIXELFORMAT: u32 = 0x0000_1000;

/// The header carries the mipmap count.
const DDSD_MIPMAPCOUNT: u32 = 0x0002_0000;

/// The header carries the linear size of a compressed surface.
const DDSD_LINEARSIZE: u32 = 0x0008_0000;

/// The surface is a texture.
const DDSCAPS_TEXTURE: u32 = 0x0000_1000;

/// The surface is part of a complex chain.
const DDSCAPS_COMPLEX: u32 = 0x0000_0008;

/// The surface carries mipmaps.
const DDSCAPS_MIPMAP: u32 = 0x0040_0000;

/// The pixel format names four channels individually.
const DDPCAPS_ALPHAPIXELS: u32 = 0x0000_0001;

/// The pixel format carries an alpha channel.
const DDPCAPS_ALPHA: u32 = 0x0000_0002;

/// The pixel format names a four character code.
const DDPCAPS_FOURCC: u32 = 0x0000_0004;

/// The pixel format is uncompressed colour.
const DDPCAPS_RGB: u32 = 0x0000_0040;

/// The four character code that marks a DirectX 10 extension header.
const DX10_FOURCC: u32 = 0x3031_5844;

/// The four character code of a BC1 block.
const DXT1_FOURCC: u32 = 0x3154_5844;

/// The four character code of a BC2 block.
const DXT3_FOURCC: u32 = 0x3354_5844;

/// The four character code of a BC3 block.
const DXT5_FOURCC: u32 = 0x3554_5844;

/// The DXGI format of an eight eight eight eight byte order texture.
const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;

/// The DXGI format of a BC1 block compressed texture.
const DXGI_FORMAT_BC1_UNORM: u32 = 70;

/// The DXGI format of a BC2 block compressed texture.
const DXGI_FORMAT_BC2_UNORM: u32 = 74;

/// The DXGI format of a BC3 block compressed texture.
const DXGI_FORMAT_BC3_UNORM: u32 = 77;

/// The resource dimension of a two dimensional texture.
const DXGI_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;

/// The compression a written DDS file carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// Uncompressed eight eight eight eight RGBA, stored byte order blue,
    /// green, red, alpha.
    UncompressedRgba,
    /// BC1, two opaque colour endpoints and a two bit selector per texel.
    Bc1,
    /// BC2, an explicit four bit alpha plane beside a BC1 colour block.
    Bc2,
    /// BC3, an interpolated alpha plane beside a BC1 colour block.
    Bc3,
}

impl Compression {
    /// The compression a name stands for.
    pub fn from_name(name: &str) -> Result<Compression, String> {
        Ok(match name.trim().to_ascii_lowercase().as_str() {
            "uncompressed_rgba" | "rgba" | "a8r8g8b8" | "none" => Compression::UncompressedRgba,
            "bc1" | "dxt1" => Compression::Bc1,
            "bc2" | "dxt3" => Compression::Bc2,
            "bc3" | "dxt5" => Compression::Bc3,
            other => {
                return Err(format!(
                    "unknown compression {other}; choose uncompressed_rgba, bc1, bc2 or bc3"
                ))
            }
        })
    }

    /// The name this compression is reported under.
    pub fn name(self) -> &'static str {
        match self {
            Compression::UncompressedRgba => "uncompressed_rgba",
            Compression::Bc1 => "bc1",
            Compression::Bc2 => "bc2",
            Compression::Bc3 => "bc3",
        }
    }

    /// The four character code of the classic header, when it has one.
    pub fn fourcc(self) -> Option<u32> {
        match self {
            Compression::UncompressedRgba => None,
            Compression::Bc1 => Some(DXT1_FOURCC),
            Compression::Bc2 => Some(DXT3_FOURCC),
            Compression::Bc3 => Some(DXT5_FOURCC),
        }
    }

    /// The DXGI format of this compression in a DirectX 10 header.
    pub fn dxgi_format(self) -> u32 {
        match self {
            Compression::UncompressedRgba => DXGI_FORMAT_B8G8R8A8_UNORM,
            Compression::Bc1 => DXGI_FORMAT_BC1_UNORM,
            Compression::Bc2 => DXGI_FORMAT_BC2_UNORM,
            Compression::Bc3 => DXGI_FORMAT_BC3_UNORM,
        }
    }

    /// The bytes one block of this compression holds.
    fn bytes_per_block(self) -> usize {
        match self {
            Compression::UncompressedRgba => 0,
            Compression::Bc1 => 8,
            Compression::Bc2 | Compression::Bc3 => 16,
        }
    }

    /// Whether this compression stores pixels in four by four blocks.
    fn block_compressed(self) -> bool {
        !matches!(self, Compression::UncompressedRgba)
    }

    /// The number of blocks across a surface of the given width.
    fn blocks(width: u32) -> u32 {
        width.div_ceil(4)
    }

    /// The bytes the surface data of one level holds.
    fn level_bytes(self, width: u32, height: u32) -> u64 {
        if self.block_compressed() {
            u64::from(Self::blocks(width))
                * u64::from(Self::blocks(height))
                * self.bytes_per_block() as u64
        } else {
            u64::from(width) * u64::from(height) * 4
        }
    }
}

/// How the header of a written DDS file is laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderStyle {
    /// The classic header alone, describing the format with masks or a four
    /// character code.
    Classic,
    /// The classic header carrying the DirectX 10 marker beside a twenty byte
    /// extension header that names the DXGI format.
    Dx10,
}

impl HeaderStyle {
    /// The header style a name stands for.
    pub fn from_name(name: &str) -> Result<HeaderStyle, String> {
        Ok(match name.trim().to_ascii_lowercase().as_str() {
            "classic" | "dx7" | "legacy" => HeaderStyle::Classic,
            "dx10" | "extended" | "dxt10" => HeaderStyle::Dx10,
            other => {
                return Err(format!(
                    "unknown header {other}; choose classic or dx10"
                ))
            }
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
    /// The alpha plane of the source picture, or full coverage when it has
    /// none.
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

/// Writes a four character code into four bytes.
fn fourcc_bytes(code: u32) -> [u8; 4] {
    code.to_le_bytes()
}

/// A decoded DDS picture: the base mipmap level and the shape of the file it
/// came from.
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
    /// The colour and alpha of the base level, four bytes per texel.
    pub rgba: Vec<u8>,
}

/// A parsed DDS header.
#[derive(Clone, Debug)]
struct ParsedHeader {
    width: u32,
    height: u32,
    mip_count: u32,
    compression: Compression,
    header: HeaderStyle,
    /// The byte offsets of the red, green, blue and alpha channels of an
    /// uncompressed surface.
    channels: Option<(usize, usize, usize, usize)>,
}

/// The byte offset of a channel inside a little endian thirty-two bit pixel,
/// derived from its mask.
///
/// The masks of a thirty-two bit surface are runs of whole bits rather than
/// single bits, and they sit at the top of the word, so the test is that the
/// mask names one byte aligned run of bits no wider than a channel.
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

/// Parses the header of a DDS file and reports the shape it describes.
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
    if width > 16_384 || height > 16_384 {
        return Err(format!(
            "the DDS surface of {width} by {height} texels is past the sixteen thousand texel edge this reader accepts"
        ));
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
    let mut header = ParsedHeader {
        width,
        height,
        mip_count: if mip_count == 0 { 1 } else { mip_count },
        compression: Compression::UncompressedRgba,
        header: HeaderStyle::Classic,
        channels: None,
    };
    if pf_flags & DDPCAPS_FOURCC != 0 {
        match pf_fourcc {
            DXT1_FOURCC => header.compression = Compression::Bc1,
            DXT3_FOURCC => header.compression = Compression::Bc2,
            DXT5_FOURCC => header.compression = Compression::Bc3,
            DX10_FOURCC => {
                header.header = HeaderStyle::Dx10;
                let ext_at = DDS_MAGIC_SIZE + DDS_HEADER_SIZE;
                let dxgi = read_u32(ext_at)?;
                header.compression = match dxgi {
                    DXGI_FORMAT_B8G8R8A8_UNORM => {
                        // The extension header names the format, so the classic
                        // masks carry no information; an eight eight eight eight
                        // texture is stored blue, green, red, alpha.
                        header.channels = Some((2, 1, 0, 3));
                        Compression::UncompressedRgba
                    }
                    DXGI_FORMAT_BC1_UNORM => Compression::Bc1,
                    DXGI_FORMAT_BC2_UNORM => Compression::Bc2,
                    DXGI_FORMAT_BC3_UNORM => Compression::Bc3,
                    other => {
                        return Err(format!(
                            "the DirectX 10 header names DXGI format {other}, which this reader does not decode"
                        ))
                    }
                };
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
        let green = channel_offset(masks[1]).ok_or("the DDS red, green and blue masks are not readable")?;
        let blue = channel_offset(masks[2]).ok_or("the DDS red, green and blue masks are not readable")?;
        let alpha = channel_offset(masks[3]);
        header.channels = Some((red, green, blue, alpha.unwrap_or(usize::MAX)));
        header.compression = Compression::UncompressedRgba;
    }
    Ok(header)
}

/// The number of mipmap levels a surface of the given size holds, the base
/// level included.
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

/// Builds the whole mipmap chain of a picture, base level first.
///
/// Every level averages the two by two block of texels above and below it, and
/// a texel that would fall past the edge of the level above repeats the last
/// one, so an odd sized picture keeps its whole chain.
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

/// Writes one BC1 colour block: two five six five endpoints and sixteen two
/// bit selectors.
///
/// The endpoints are the texel furthest from the mean colour of the block and
/// the texel furthest from that one, which keeps a block of two colours exact
/// and a block of many colours close to the extremes that carry it. The
/// selectors always use the four colour arrangement, which is the arrangement
/// a BC2 or BC3 colour block is required to use.
fn encode_bc1_color(block: &[[u8; 4]; 16]) -> [u8; 8] {
    let mean = [0u32; 3];
    let mut sum = mean;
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
    // The four colour arrangement is only the one in use when the first
    // endpoint is the larger of the two, so the pair is ordered and, when it
    // ties, nudged apart. A tie means both endpoints quantise to the same
    // colour and the block holds one colour either way.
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

/// Packs one eight bit alpha into the four bit plane of a BC2 block.
fn pack_bc2_alpha(alpha: u8) -> u8 {
    let nibble = (u32::from(alpha) * 15 + 127) / 255;
    (nibble * 255 / 15) as u8
}

/// Writes the eight explicit alpha bytes of a BC2 block.
fn encode_bc2_alpha(block: &[[u8; 4]; 16]) -> [u8; 8] {
    let mut out = [0u8; 8];
    for (index, texel) in block.iter().enumerate() {
        let packed = pack_bc2_alpha(texel[3]);
        if index % 2 == 0 {
            out[index / 2] |= packed & 0x0f;
        } else {
            out[index / 2] |= (packed & 0x0f) << 4;
        }
    }
    out
}

/// The eight alpha values a three bit selector of a BC3 block can name.
fn bc3_alpha_palette(alpha0: u8, alpha1: u8) -> [u8; 8] {
    let a0 = u32::from(alpha0);
    let a1 = u32::from(alpha1);
    let mut palette = [0u8; 8];
    palette[0] = alpha0;
    palette[1] = alpha1;
    if alpha0 > alpha1 {
        palette[2] = ((6 * a0 + a1) / 7) as u8;
        palette[3] = ((5 * a0 + 2 * a1) / 7) as u8;
        palette[4] = ((4 * a0 + 3 * a1) / 7) as u8;
        palette[5] = ((3 * a0 + 4 * a1) / 7) as u8;
        palette[6] = ((2 * a0 + 5 * a1) / 7) as u8;
        palette[7] = ((a0 + 6 * a1) / 7) as u8;
    } else {
        palette[2] = ((4 * a0 + a1) / 5) as u8;
        palette[3] = ((3 * a0 + 2 * a1) / 5) as u8;
        palette[4] = ((2 * a0 + 3 * a1) / 5) as u8;
        palette[5] = ((a0 + 4 * a1) / 5) as u8;
        palette[6] = 0;
        palette[7] = 255;
    }
    palette
}

/// Writes the eight alpha bytes of a BC3 block: two endpoints and forty-eight
/// bits of three bit selector.
fn encode_bc3_alpha(block: &[[u8; 4]; 16]) -> [u8; 8] {
    let alpha0 = block[0][3];
    let mut alpha1 = alpha0;
    let mut best = 0u32;
    for texel in block.iter().skip(1) {
        let delta = u32::from(texel[3]).abs_diff(u32::from(alpha0));
        if delta > best {
            best = delta;
            alpha1 = texel[3];
        }
    }
    let palette = bc3_alpha_palette(alpha0, alpha1);
    let mut selectors = 0u64;
    for (index, texel) in block.iter().enumerate() {
        let mut chosen = 0u64;
        let mut best = u32::MAX;
        for (candidate, value) in palette.iter().enumerate() {
            let delta = u32::from(*value).abs_diff(u32::from(texel[3]));
            if delta < best {
                best = delta;
                chosen = candidate as u64;
            }
        }
        selectors |= chosen << (3 * index);
    }
    let mut out = [0u8; 8];
    out[0] = alpha0;
    out[1] = alpha1;
    out[2..8].copy_from_slice(&selectors.to_le_bytes()[0..6]);
    out
}

/// Expands a five six five endpoint into eight bit colour.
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

/// Packs eight bit colour into a five six five endpoint.
fn to_rgb565(rgb: &[u8]) -> u16 {
    let red = u16::from(rgb[0] >> 3);
    let green = u16::from(rgb[1] >> 2);
    let blue = u16::from(rgb[2] >> 3);
    (red << 11) | (green << 5) | blue
}

/// Reads one four by four block of texels out of a picture, repeating the last
/// texel of a row or column so a block that reaches past the edge stays whole.
fn read_block(rgba: &[u8], width: usize, height: usize, bx: usize, by: usize) -> [[u8; 4]; 16] {
    let mut block = [[0u8, 0, 0, 0]; 16];
    for index in 0..16 {
        let x = (bx * 4 + index % 4).min(width - 1);
        let y = (by * 4 + index / 4).min(height - 1);
        let at = (y * width + x) * 4;
        block[index] = [rgba[at], rgba[at + 1], rgba[at + 2], rgba[at + 3]];
    }
    block
}

/// Writes the surface data of one level of a DDS file.
fn encode_level(
    compression: Compression,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let width = width as usize;
    let height = height as usize;
    if rgba.len() != width * height * 4 {
        return Err(format!(
            "the picture of {width} by {height} texels does not hold the colour it needs"
        ));
    }
    let mut out = Vec::with_capacity(compression.level_bytes(width as u32, height as u32) as usize);
    match compression {
        Compression::UncompressedRgba => {
            // D3DFMT_A8R8G8B8 stores blue, green, red, alpha.
            for texel in rgba.chunks_exact(4) {
                out.push(texel[2]);
                out.push(texel[1]);
                out.push(texel[0]);
                out.push(texel[3]);
            }
        }
        Compression::Bc1 | Compression::Bc2 | Compression::Bc3 => {
            let blocks_x = width.div_ceil(4);
            let blocks_y = height.div_ceil(4);
            for by in 0..blocks_y {
                for bx in 0..blocks_x {
                    let block = read_block(rgba, width, height, bx, by);
                    let color = encode_bc1_color(&block);
                    match compression {
                        Compression::Bc1 => out.extend_from_slice(&color),
                        Compression::Bc2 => {
                            out.extend_from_slice(&encode_bc2_alpha(&block));
                            out.extend_from_slice(&color);
                        }
                        Compression::Bc3 => {
                            out.extend_from_slice(&encode_bc3_alpha(&block));
                            out.extend_from_slice(&color);
                        }
                        Compression::UncompressedRgba => unreachable!(),
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Decodes the surface data of one level of a DDS file.
fn decode_level(
    compression: Compression,
    bytes: &[u8],
    width: u32,
    height: u32,
    channels: Option<(usize, usize, usize, usize)>,
) -> Result<Vec<u8>, String> {
    let width = width as usize;
    let height = height as usize;
    let mut out = vec![0u8; width * height * 4];
    match compression {
        Compression::UncompressedRgba => {
            let (red, green, blue, alpha) =
                channels.ok_or("the uncompressed level has no channel masks")?;
            let needed = width * height * 4;
            if bytes.len() < needed {
                return Err(format!(
                    "the file holds {} bytes of pixel data where the surface needs {needed}",
                    bytes.len()
                ));
            }
            for index in 0..width * height {
                let at = index * 4;
                out[at] = bytes[at + red];
                out[at + 1] = bytes[at + green];
                out[at + 2] = bytes[at + blue];
                out[at + 3] = if alpha == usize::MAX {
                    255
                } else {
                    bytes[at + alpha]
                };
            }
        }
        Compression::Bc1 | Compression::Bc2 | Compression::Bc3 => {
            let blocks_x = width.div_ceil(4);
            let blocks_y = height.div_ceil(4);
            let per_block = match compression {
                Compression::Bc1 => 8,
                Compression::Bc2 | Compression::Bc3 => 16,
                Compression::UncompressedRgba => unreachable!(),
            };
            let needed = blocks_x * blocks_y * per_block;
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
                    let color = decode_bc1_color(&block_bytes[per_block - 8..]);
                    let alphas: Option<[u8; 16]> = match compression {
                        Compression::Bc1 => None,
                        Compression::Bc2 => {
                            let mut alphas = [0u8; 16];
                            for index in 0..16 {
                                let nibble = block_bytes[index / 2] >> (4 * (index % 2)) & 0x0f;
                                alphas[index] = (u32::from(nibble) * 255 / 15) as u8;
                            }
                            Some(alphas)
                        }
                        Compression::Bc3 => {
                            let alpha0 = block_bytes[0];
                            let alpha1 = block_bytes[1];
                            let mut selectors = 0u64;
                            for at in 0..6 {
                                selectors |= u64::from(block_bytes[2 + at]) << (8 * at);
                            }
                            let palette = bc3_alpha_palette(alpha0, alpha1);
                            let mut alphas = [0u8; 16];
                            for index in 0..16 {
                                alphas[index] = palette[((selectors >> (3 * index)) & 7) as usize];
                            }
                            Some(alphas)
                        }
                        Compression::UncompressedRgba => unreachable!(),
                    };
                    for index in 0..16 {
                        let x = bx * 4 + index % 4;
                        let y = by * 4 + index / 4;
                        if x >= width || y >= height {
                            continue;
                        }
                        let at = (y * width + x) * 4;
                        out[at] = color[index][0];
                        out[at + 1] = color[index][1];
                        out[at + 2] = color[index][2];
                        out[at + 3] = alphas.map(|plane| plane[index]).unwrap_or(255);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Decodes the BC1 colour block that the tail of a BC2 or BC3 block carries.
fn decode_bc1_color(bytes: &[u8]) -> [[u8; 4]; 16] {
    let c0 = u16::from_le_bytes([bytes[0], bytes[1]]);
    let c1 = u16::from_le_bytes([bytes[2], bytes[3]]);
    let selectors = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let ends = [from_rgb565(c0), from_rgb565(c1)];
    let palette = [
        ends[0],
        ends[1],
        [
            ((2 * u32::from(ends[0][0]) + u32::from(ends[1][0])) / 3) as u8,
            ((2 * u32::from(ends[0][1]) + u32::from(ends[1][1])) / 3) as u8,
            ((2 * u32::from(ends[0][2]) + u32::from(ends[1][2])) / 3) as u8,
        ],
        [
            ((u32::from(ends[0][0]) + 2 * u32::from(ends[1][0])) / 3) as u8,
            ((u32::from(ends[0][1]) + 2 * u32::from(ends[1][1])) / 3) as u8,
            ((u32::from(ends[0][2]) + 2 * u32::from(ends[1][2])) / 3) as u8,
        ],
    ];
    let mut out = [[0u8, 0, 0, 0]; 16];
    for index in 0..16 {
        let chosen = ((selectors >> (2 * index)) & 3) as usize;
        out[index] = [palette[chosen][0], palette[chosen][1], palette[chosen][2], 255];
    }
    out
}

/// Writes a whole DDS file: the header, the optional extension header, and the
/// pixel data of every mipmap level.
///
/// The alpha plane decides what is written: `Source` keeps the plane it is
/// given, `Opaque` fills every texel with full coverage, and `Premultiplied`
/// multiplies the colour of every texel by its alpha.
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
    // The plane, when one is given, is the coverage of every texel whatever
    // the alpha mode does with it afterwards.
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
    let levels: Vec<(u32, u32, Vec<u8>)> = if mipmaps {
        generate_mipmaps(&resolved, width, height)
    } else {
        vec![(width, height, resolved.clone())]
    };
    let mip_count = levels.len() as u32;

    let mut out = Vec::with_capacity(DDS_HEADER_SIZE + DDS_HEADER_DXT10_SIZE + 4096);
    out.extend_from_slice(&DDS_MAGIC.to_le_bytes());
    out.extend_from_slice(&(DDS_HEADER_SIZE as u32).to_le_bytes());
    let mut flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | DDSD_MIPMAPCOUNT;
    let base = &levels[0];
    let pitch = base.0 * 4;
    if compression.block_compressed() {
        flags |= DDSD_LINEARSIZE;
    } else {
        flags |= DDSD_PITCH;
    }
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    let linear = match compression {
        Compression::UncompressedRgba => pitch,
        other => other.level_bytes(base.0, base.1) as u32,
    };
    out.extend_from_slice(&linear.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&mip_count.to_le_bytes());
    for _ in 0..11 {
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    // The pixel format.
    out.extend_from_slice(&(DDS_PIXELFORMAT_SIZE as u32).to_le_bytes());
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
    let rgb_bit_count = if compression.block_compressed() {
        0u32
    } else {
        32
    };
    out.extend_from_slice(&rgb_bit_count.to_le_bytes());
    // D3DFMT_A8R8G8B8: alpha in the top byte, then red, green and blue, so an
    // uncompressed surface is stored blue, green, red, alpha.
    for mask in [0x00FF_0000u32, 0x0000_FF00, 0x0000_00FF, 0xFF00_0000] {
        out.extend_from_slice(&if compression.block_compressed() {
            0u32
        } else {
            mask
        }
        .to_le_bytes());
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
        out.extend_from_slice(&encode_level(
            compression,
            level_pixels,
            *level_width,
            *level_height,
        )?);
    }
    Ok(out)
}

/// Reads a DDS file and decodes its base mipmap level.
pub fn decode_dds(bytes: &[u8]) -> Result<DdsImage, String> {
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
    let rgba = decode_level(
        header.compression,
        &bytes[data_at..],
        header.width,
        header.height,
        header.channels,
    )?;
    Ok(DdsImage {
        width: header.width,
        height: header.height,
        compression: header.compression,
        header: header.header,
        mip_count: header.mip_count,
        rgba,
    })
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
    /// The numerator of the frame rate of the sequence, zero to follow the
    /// source.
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
    /// The threads that write the frames.
    pub workers: usize,
    /// Whether the measured memory ceiling is waived.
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
            workers: 4,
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

/// Reads one unsigned integer field.
fn u64_field(fields: &Map<String, Value>, name: &str) -> Result<u64, String> {
    match fields.get(name) {
        None => Ok(0),
        Some(Value::Number(number)) => Ok(number.as_u64().ok_or_else(|| {
            format!("{name} must be a whole number of frames")
        })?),
        Some(other) => Err(format!("{name} must be a whole number of frames, found {other}")),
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
///
/// The gate the command line, the RPC surface and the panel all run through.
/// A field the operation reads but the gate refuses would be unreachable from
/// the command line, and one listed here but not read would pass the gate and
/// then be refused deeper in.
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
            "workers",
            "yolo",
        ],
        "import" => &[
            "action",
            "folder",
            "output",
            "fps",
            "denominator",
            "overwrite",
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
    config.frame_start = u64_field(fields, "frame_start")?;
    if let Some(value) = fields.get("frame_end") {
        // The last frame of a range is a setting held as text, because an
        // empty one means "to the end of the source" and a number cannot say
        // that. A number and a whole number written as text both mean the
        // same frame.
        match value {
            Value::Null => config.frame_end = None,
            Value::Number(number) => config.frame_end = Some(number.as_u64().ok_or_else(|| {
                "frame_end must be a whole number of frames or null".to_owned()
            })?),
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
    config.fps_num = u64_field(fields, "fps")? as u32;
    config.fps_den = u64_field(fields, "denominator")? as u32;
    if config.fps_den == 0 {
        return Err("denominator must not be zero".to_owned());
    }
    config.prefix = text_field(fields, "prefix", "frame")?;
    config.start_number = u64_field(fields, "start_number")?;
    config.digits = u64_field(fields, "digits")? as u32;
    if config.digits > 12 {
        return Err("digits must not run past twelve".to_owned());
    }
    config.overwrite = bool_field(fields, "overwrite")?;
    config.workers = u64_field(fields, "workers")? as usize;
    if config.workers == 0 {
        config.workers = 4;
    }
    config.yolo = bool_field(fields, "yolo")?;
    Ok(config)
}

/// The name the file of a numbered frame carries.
fn frame_file_name(prefix: &str, number: u64, digits: u32) -> String {
    let mut text = prefix.to_owned();
    let mut padded = number.to_string();
    while padded.len() < digits as usize {
        padded.insert(0, '0');
    }
    text.push_str(&padded);
    text.push_str(".dds");
    text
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
    let numerator = sequence as u128
        * u128::from(sequence_rate.1)
        * u128::from(source_rate.0);
    let denominator = u128::from(sequence_rate.0) * u128::from(source_rate.1);
    (numerator / denominator) as u64
}

/// The number of frames of the sequence that a source of the given length holds.
///
/// A source lasts `source_frames * source_rate.1 / source_rate.0` seconds and
/// one frame of the sequence lasts `sequence_rate.1 / sequence_rate.0` seconds,
/// so the two clocks divide out to the count below. The denominator of the
/// source rate cancels against the numerator of the sequence rate only when the
/// two rates share it, which is why it is carried here rather than dropped.
fn frames_in_source(
    source_frames: u64,
    source_rate: (u32, u32),
    sequence_rate: (u32, u32),
) -> u64 {
    let numerator = source_frames as u128
        * u128::from(source_rate.1)
        * u128::from(sequence_rate.0);
    let denominator = u128::from(source_rate.0) * u128::from(sequence_rate.1);
    (numerator / denominator) as u64
}

/// A source of frames, read one at a time.
struct Reader {
    reader: PrecisionVideoReader,
    width: usize,
    height: usize,
    fps: (u32, u32),
    frame_count: usize,
}

impl Reader {
    /// Opens a source and reads its header.
    fn open(path: &Path) -> Result<Reader, String> {
        let reader = PrecisionVideoReader::open(path, 8)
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
        })
    }

    /// Reads one picture of the source as straight alpha RGBA.
    fn frame(&mut self, index: usize) -> Result<(Vec<u8>, Option<Vec<u8>>), String> {
        let frame = self
            .reader
            .load_frame(index)
            .map_err(|e| format!("picture {index}: {e}"))?;
        let (rgb, alpha) = match frame {
            PrecisionFrame::Rgb16(picture) => {
                let rgb = picture.to_rgb24();
                let alpha = picture.alpha().map(to_byte_plane);
                (rgb, alpha)
            }
            PrecisionFrame::Yuv(picture) => {
                let rgb = picture.to_rgb24();
                let alpha = picture.alpha().map(to_byte_plane);
                (rgb, alpha)
            }
        };
        // A picture is packed three channels wide while a texture is four, so
        // the plane is folded into the colour here rather than carried beside
        // it. A picture with no plane is fully covered.
        let mut rgba = Vec::with_capacity(rgb.len() / 3 * 4);
        for (index, texel) in rgb.chunks_exact(3).enumerate() {
            rgba.extend_from_slice(texel);
            rgba.push(alpha.as_ref().map(|plane| plane[index]).unwrap_or(255));
        }
        Ok((rgba, alpha))
    }
}

/// The eight bit sample of a sixteen bit one.
fn to_byte(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32_768) / 65_535) as u8
}

/// The eight bit alpha plane of a sixteen bit one.
fn to_byte_plane(plane: &[u16]) -> Vec<u8> {
    plane.iter().map(|sample| to_byte(*sample)).collect()
}

/// Writes the frames of a source into a folder of DDS files.
fn export_source(
    config: &SequenceConfig,
    source: &Path,
    output: &Path,
) -> Result<Value, String> {
    if !source.is_file() {
        return Err(format!("{} is not a file", source.display()));
    }
    let mut reader = Reader::open(source)?;
    let source_rate = reader.fps;
    let sequence_rate = if config.fps_num == 0 {
        source_rate
    } else {
        config.rate()
    };
    let available = frames_in_source(reader.frame_count as u64, source_rate, sequence_rate);
    let (first, last) = frame_range(config, available)?;
    let count = last - first + 1;
    let width = reader.width;
    let height = reader.height;

    fs::create_dir_all(output).map_err(|e| format!("{}: {e}", output.display()))?;
    let mut written = 0u64;
    let mut bytes = 0u64;
    let mut first_file = String::new();
    let mut last_file = String::new();
    for index in 0..count {
        let number = config.start_number + index;
        // The range names frames of the source, so the written sequence starts
        // on the frame the range starts on rather than on the first one.
        let source_index = source_frame_for(first + index, sequence_rate, source_rate);
        let (rgb, alpha) = reader.frame(source_index as usize)?;
        let encoded = encode_dds(
            &rgb,
            width as u32,
            height as u32,
            alpha.as_deref(),
            config.compression,
            config.header,
            config.mipmaps,
            config.alpha,
        )
        .map_err(|e| format!("picture {number}: {e}"))?;
        let name = frame_file_name(&config.prefix, number, config.digits);
        if name.len() > 255 {
            return Err(format!(
                "the file name {name} is longer than a file system accepts"
            ));
        }
        let path = output.join(&name);
        if path.exists() && !config.overwrite {
            return Err(format!(
                "{name} is already there; the export refuses to write over it"
            ));
        }
        fs::write(&path, &encoded).map_err(|e| format!("writing {name}: {e}"))?;
        written += 1;
        bytes += encoded.len() as u64;
        if first_file.is_empty() {
            first_file = name.clone();
        }
        last_file = name;
    }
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
        "header": config.header.name(),
        "mipmaps": config.mipmaps,
        "mip_levels": if config.mipmaps { mipmap_count(width as u32, height as u32) } else { 1 },
        "alpha": config.alpha.name(),
        "fps": format!("{}/{}", sequence_rate.0, sequence_rate.1),
        "source_fps": format!("{}/{}", source_rate.0, source_rate.1),
        "frame_start": first,
        "frame_end": last,
        "prefix": config.prefix,
        "start_number": config.start_number,
        "digits": config.digits,
        "first_file": first_file,
        "last_file": last_file,
        "workers": config.workers,
        "yolo": config.yolo,
    }))
}

/// The DDS files of a folder, named in the order they are read.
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
    found.sort();
    Ok(found)
}

/// Reads a folder of DDS files back into a movie.
///
/// The pictures of every file must share one size, because a movie holds one
/// picture size; a file that disagrees is refused rather than scaled.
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
    let mut pictures: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(files.len());
    let mut compression = Compression::UncompressedRgba;
    let mut header = HeaderStyle::Classic;
    let mut mip_count = 1u32;
    for (index, path) in files.iter().enumerate() {
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let image = decode_dds(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        if index == 0 {
            compression = image.compression;
            header = image.header;
            mip_count = image.mip_count;
        } else if image.width != pictures[0].0 || image.height != pictures[0].1 {
            return Err(format!(
                "{} is {} by {} texels where {} is {} by {}",
                path.display(),
                image.width,
                image.height,
                files[0].display(),
                pictures[0].0,
                pictures[0].1
            ));
        }
        pictures.push((image.width, image.height, image.rgba));
    }
    let (width, height, _) = pictures[0];
    if output.exists() && !config.overwrite {
        return Err(format!(
            "{} is already there; the import refuses to write over it",
            output.display()
        ));
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    // The encoder works on whole macroblocks and refuses a picture smaller
    // than one, so a texture is carried into the movie on a picture at least
    // sixteen texels across and an even number of them tall, whose last row
    // and column repeat to fill the difference. The movie is declared at that
    // size so the container, the sequence parameter set and the planes agree.
    let movie_width = ((width as usize) & !1).max(16);
    let movie_height = ((height as usize) & !1).max(16);
    let fps = if config.fps_num == 0 {
        24u32
    } else {
        config.fps_num
    };
    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    let mut encoder = crate::media_pipeline::h264::RealH264Encoder::new(
        movie_width,
        movie_height,
        fps,
        8_000,
    );
    let mut writer = crate::media_pipeline::mp4::Mp4Writer::create(
        output,
        movie_width as u32,
        movie_height as u32,
        fps,
        &Default::default(),
        &[],
    )?;
    writer.set_video_config(encoder.avcc_record());
    let mut bytes = 0u64;
    for (index, (_, _, rgba)) in pictures.iter().enumerate() {
        let mut padded = vec![0u8; movie_width * movie_height * 3];
        for y in 0..movie_height {
            let source_y = y.min(height as usize - 1);
            for x in 0..movie_width {
                let source_x = x.min(width as usize - 1);
                let at = (source_y * width as usize + source_x) * 4;
                let to = (y * movie_width + x) * 3;
                padded[to] = rgba[at];
                padded[to + 1] = rgba[at + 1];
                padded[to + 2] = rgba[at + 2];
            }
        }
        let (y_plane, u_plane, v_plane) = crate::media_pipeline::color::rgb24_to_yuv420p(
            &padded,
            movie_width,
            movie_height,
        )?;
        let keyframe = index == 0;
        let (compressed, _) = encoder.encode_yuv420p(
            &topology,
            &y_plane,
            &u_plane,
            &v_plane,
            index as u64 * 1_000_000 / u64::from(fps.max(1)),
            keyframe,
        );
        bytes += compressed.avcc_sample.len() as u64;
        writer.write_video_sample(&compressed.avcc_sample, keyframe)?;
    }
    writer.finish()?;
    Ok(json!({
        "operation": OPERATION,
        "action": "import",
        "folder": folder.to_string_lossy(),
        "output": output.to_string_lossy(),
        "frames": pictures.len(),
        "bytes": bytes,
        "width": width,
        "height": height,
        "compression": compression.name(),
        "header": header.name(),
        "mip_levels": mip_count,
        "fps": fps,
        "workers": config.workers,
        "yolo": config.yolo,
    }))
}

/// The answer of the status action.
fn status(config: &SequenceConfig) -> Value {
    json!({
        "operation": OPERATION,
        "action": "status",
        "compression": config.compression.name(),
        "header": config.header.name(),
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
        "workers": config.workers,
        "yolo": config.yolo,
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

    /// A four by four texture of two primaries with two alpha levels, the one
    /// shape every block compression in this module carries exactly.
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
        // A movie reports its clock as the timescale over the sample duration
        // rather than reduced, so three pictures at twenty four frames a
        // second carry the rate twenty four thousand over one thousand.
        let source = (24_000, 1_000);
        // Three pictures last an eighth of a second, and an eighth of a second
        // at each of these rates holds exactly these whole frames of a
        // sequence. The last two are the ones a reduced rate would get wrong.
        for (sequence, held) in [
            ((24_000, 1_000), 3),
            ((24_000, 1_001), 2),
            ((30, 1), 3),
            ((24, 1), 3),
            ((24, 1_001), 0),
        ] {
            assert_eq!(
                frames_in_source(3, source, sequence),
                held,
                "a three picture source at {} holds {held} frames of a sequence at {}",
                source.0,
                sequence.0
            );
        }
        // A sequence written at the rate its source carries reads that source a
        // frame at a time, which is the other half of the same clock.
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
            Compression::Bc1,
            Compression::Bc2,
            Compression::Bc3,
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
            // The classic header points at the extension header with the DX10
            // marker, and the extension header names the real format.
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
        for compression in [Compression::Bc1, Compression::Bc2, Compression::Bc3] {
            let encoded = encode_dds(
                &rgb,
                4,
                4,
                Some(&alpha),
                compression,
                HeaderStyle::Classic,
                false,
                AlphaMode::Source,
            )
            .unwrap();
            let expected_size =
                DDS_MAGIC_SIZE + DDS_HEADER_SIZE + compression.level_bytes(4, 4) as usize;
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
                        decoded.rgba[at + 3], alpha[index],
                        "the {} block of texel {index} lost its alpha",
                        compression.name()
                    );
                }
            }
        }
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
        // An odd sized picture keeps its whole chain rather than losing a level.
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
        assert!(
            error.contains("DDS magic"),
            "the refusal must name the magic: {error}"
        );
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
        assert!(
            error.contains("block data"),
            "a short file must be refused for its pixel data: {error}"
        );
    }

    #[test]
    fn the_field_gate_refuses_a_field_the_action_does_not_read() {
        let export = allowed_fields_for_action("export").unwrap();
        assert!(export.contains(&"source"));
        assert!(export.contains(&"compression"));
        let import = allowed_fields_for_action("import").unwrap();
        assert!(import.contains(&"folder"));
        assert!(
            !import.contains(&"compression"),
            "the import reads the compression off the files it finds"
        );
        assert!(allowed_fields_for_action("nonsense").is_err());

        let mut fields = Map::new();
        fields.insert("action".to_owned(), json!("import"));
        fields.insert("folder".to_owned(), json!("/tmp"));
        fields.insert("output".to_owned(), json!("/tmp/out.mov"));
        fields.insert("compression".to_owned(), json!("bc1"));
        let error = operation(&Value::Object(fields)).unwrap_err();
        assert!(
            error.contains("does not read the field compression"),
            "the gate must name the field it refuses: {error}"
        );
    }

    #[test]
    fn the_settings_refuse_a_compression_that_is_not_there() {
        let error = Compression::from_name("bc9").unwrap_err();
        assert!(
            error.contains("uncompressed_rgba, bc1, bc2 or bc3"),
            "the refusal must list the choices: {error}"
        );
        assert_eq!(
            Compression::from_name("DXT5").unwrap(),
            Compression::Bc3
        );
        assert_eq!(HeaderStyle::from_name("DX10").unwrap(), HeaderStyle::Dx10);
        assert_eq!(
            AlphaMode::from_name("premult").unwrap(),
            AlphaMode::Premultiplied
        );
        assert!(AlphaMode::from_name("shiny").is_err());
    }
}

