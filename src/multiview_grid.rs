//! The broadcast multiview grid compositor with tally borders, built-in scene
//! labels and safe-area guides.
//!
//! The operation composites a real multiview canvas out of real scene frames:
//! every standard studio multiview layout is reproduced exactly, the Program
//! and Preview tiles carry crisp broadcast tally borders (red `#E53935`, green
//! `#43A047`, neutral inactive `#37474F`), every tile can carry a scene label
//! drawn by a built-in 5x8 bitmap font, and the Program and Preview tiles can
//! carry the broadcast safe-area guides: the action-safe box at ninety percent,
//! the title-safe box at eighty percent and the 4:3 centre-cut vertical guides,
//! all with a configurable colour and opacity.
//!
//! Scene frames are read from real PNG, PPM, BMP or raw RGBA files with the
//! decoders this module carries, and the composited canvas is written as a
//! genuine PNG (with the repository's own encoder) or binary P6 PPM matching
//! the output file extension. Unsupported or missing output extensions are
//! refused before any file is created. A solid colour or a test pattern is a
//! real fallback, but only when a scene descriptor asks for it explicitly; a
//! missing source file is always a real error.
//!
//! Independent scene decoding and disjoint tile rendering execute across a
//! bounded multicore CPU worker pool with deterministic assembly. No
//! subprocess is started, no font is loaded and no image library beyond this
//! module and the repository's own `snapshot_png` code is used.

use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The result of every multiview operation, the way the repository's other
/// operation modules carry it.
pub type R<T> = Result<T, String>;

/// Every layout the multiview supports, in the order the `layouts` action
/// reports them.
pub const LAYOUTS: [&str; 7] = [
    "2x2",
    "8_horizontal_top",
    "8_horizontal_bottom",
    "8_vertical_left",
    "3x3",
    "4x4",
    "24_scenes",
];

/// The layout the operation runs with when nothing is saved or requested.
pub const DEFAULT_LAYOUT: &str = "8_horizontal_top";
/// The canvas width the operation runs with when nothing is saved or requested.
pub const DEFAULT_WIDTH: u32 = 1920;
/// The canvas height the operation runs with when nothing is saved or requested.
pub const DEFAULT_HEIGHT: u32 = 1080;
/// The tally border of the Program tile: the broadcast red.
pub const PROGRAM_BORDER: [u8; 3] = [0xE5, 0x39, 0x35];
/// The tally border of the Preview tile: the broadcast green.
pub const PREVIEW_BORDER: [u8; 3] = [0x43, 0xA0, 0x47];
/// The tally border of every inactive tile: the neutral blue grey.
pub const INACTIVE_BORDER: [u8; 3] = [0x37, 0x47, 0x4F];
/// The colour behind every tile and of the whole canvas.
pub const CANVAS_BACKGROUND: [u8; 3] = [0x10, 0x14, 0x18];
/// The fill of a tile no scene was assigned to.
pub const EMPTY_TILE: [u8; 3] = [0x21, 0x21, 0x21];
/// The guide colour when nothing is requested.
pub const DEFAULT_GUIDE_COLOR: &str = "#FFFFFF";
/// The guide opacity when nothing is requested.
pub const DEFAULT_GUIDE_OPACITY: f64 = 0.9;
/// The tally border thickness when nothing is requested.
pub const DEFAULT_BORDER_WIDTH: u32 = 4;
/// The largest canvas edge the compositor accepts, in pixels.
pub const MAX_CANVAS_EDGE: u32 = 16384;
/// The size of a pattern frame when a descriptor does not name one.
const PATTERN_WIDTH: u32 = 640;
const PATTERN_HEIGHT: u32 = 360;

/// The role a tile of a layout plays in the multiview.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileRole {
    /// The Preview tile, carrying the green tally border.
    Preview,
    /// The Program tile, carrying the red tally border.
    Program,
    /// A scene tile, carrying the neutral inactive border.
    Scene,
}

impl TileRole {
    /// The role as the name the product publishes.
    pub fn label(self) -> &'static str {
        match self {
            TileRole::Preview => "preview",
            TileRole::Program => "program",
            TileRole::Scene => "scene",
        }
    }
}

/// One tile of a layout: its place on the canvas and the role it plays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    /// The position of the tile in the layout, counted from zero.
    pub index: usize,
    /// The role the tile plays.
    pub role: TileRole,
    /// The left edge of the tile, in pixels.
    pub x: u32,
    /// The top edge of the tile, in pixels.
    pub y: u32,
    /// The width of the tile, in pixels.
    pub width: u32,
    /// The height of the tile, in pixels.
    pub height: u32,
}

impl Tile {
    fn to_json(&self, label: Option<&str>, source: Option<&str>, empty: bool) -> Value {
        json!({
            "index": self.index,
            "role": self.role.label(),
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "label": label,
            "source": source,
            "empty": empty,
        })
    }
}

/// One decoded scene frame: every pixel as red, green, blue and alpha.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// The width of the frame, in pixels.
    pub width: u32,
    /// The height of the frame, in pixels.
    pub height: u32,
    /// The pixels, four bytes per pixel in red, green, blue, alpha order.
    pub rgba: Vec<u8>,
}

impl Frame {
    fn from_rgb(width: u32, height: u32, rgb: &[u8]) -> Frame {
        let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
        for (offset, pixel) in rgba.chunks_exact_mut(4).enumerate() {
            pixel[..3].copy_from_slice(&rgb[offset * 3..offset * 3 + 3]);
            pixel[3] = 255;
        }
        Frame { width, height, rgba }
    }

    /// The frame as opaque red, green and blue pixels over black.
    fn to_rgb(&self) -> Vec<u8> {
        let mut rgb = vec![0u8; (self.width as usize) * (self.height as usize) * 3];
        for (pixel, out) in self.rgba.chunks_exact(4).zip(rgb.chunks_exact_mut(3)) {
            let alpha = pixel[3] as u32;
            for channel in 0..3 {
                out[channel] = (pixel[channel] as u32 * alpha / 255) as u8;
            }
        }
        rgb
    }
}

/// The kind of test pattern a scene descriptor can ask for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pattern {
    /// The seven broadcast colour bars.
    Bars,
    /// A horizontal black to white ramp.
    Gradient,
}

/// The content one scene of a multiview render carries.
enum SceneContent {
    /// A real image file read from disk.
    File {
        path: PathBuf,
        expected: Option<(u32, u32)>,
    },
    /// A solid colour, asked for explicitly by the descriptor.
    Solid { rgb: [u8; 3] },
    /// A generated test pattern, asked for explicitly by the descriptor.
    Pattern { pattern: Pattern, size: (u32, u32) },
}

impl SceneContent {
    fn load(&self) -> R<Frame> {
        match self {
            SceneContent::File { path, expected } => load_image_file(path, *expected),
            SceneContent::Solid { rgb } => {
                let width = 64u32;
                let height = 36u32;
                let mut rgba = vec![0u8; (width * height) as usize * 4];
                for pixel in rgba.chunks_exact_mut(4) {
                    pixel[..3].copy_from_slice(rgb);
                    pixel[3] = 255;
                }
                Ok(Frame { width, height, rgba })
            }
            SceneContent::Pattern { pattern, size } => Ok(pattern_frame(*pattern, size.0, size.1)),
        }
    }

    /// The description of the content the tile metadata publishes.
    fn description(&self) -> String {
        match self {
            SceneContent::File { path, .. } => path.display().to_string(),
            SceneContent::Solid { rgb } => format!("#{:02X}{:02X}{:02X}", rgb[0], rgb[1], rgb[2]),
            SceneContent::Pattern { pattern, size } => format!(
                "{}:{}x{}",
                match pattern {
                    Pattern::Bars => "bars",
                    Pattern::Gradient => "gradient",
                },
                size.0,
                size.1
            ),
        }
    }
}

/// Split a whole into `parts` whole pieces, giving the remainder to the
/// leading pieces, so the pieces always add up to the whole.
fn split(total: u32, parts: usize) -> Vec<u32> {
    let parts = parts.max(1);
    let base = total / parts as u32;
    let extra = total % parts as u32;
    (0..parts)
        .map(|index| base + if (index as u32) < extra { 1 } else { 0 })
        .collect()
}

/// The tiles of one layout on a canvas of the given size. The tiles tile the
/// canvas exactly: they never overlap and they never leave a gap.
pub fn layout_tiles(name: &str, width: u32, height: u32) -> R<Vec<Tile>> {
    if width == 0 || width > MAX_CANVAS_EDGE {
        return Err(format!(
            "The canvas width must be between 1 and {MAX_CANVAS_EDGE} pixels"
        ));
    }
    if height == 0 || height > MAX_CANVAS_EDGE {
        return Err(format!(
            "The canvas height must be between 1 and {MAX_CANVAS_EDGE} pixels"
        ));
    }
    let mut tiles = Vec::new();
    match name {
        "2x2" => grid_tiles(&mut tiles, width, height, 2, 2),
        "3x3" => grid_tiles(&mut tiles, width, height, 3, 3),
        "4x4" => grid_tiles(&mut tiles, width, height, 4, 4),
        "24_scenes" => grid_tiles(&mut tiles, width, height, 6, 4),
        "8_horizontal_top" => {
            let top = height / 2;
            let rows = split(height - top, 2);
            let columns = split(width, 2);
            for (column, tile_width) in columns.iter().enumerate() {
                let x = columns[..column].iter().sum();
                tiles.push(Tile {
                    index: tiles.len(),
                    role: if column == 0 {
                        TileRole::Preview
                    } else {
                        TileRole::Program
                    },
                    x,
                    y: 0,
                    width: *tile_width,
                    height: top,
                });
            }
            let scene_columns = split(width, 4);
            for (row, row_height) in rows.iter().enumerate() {
                let y = top + rows[..row].iter().sum::<u32>();
                for (column, tile_width) in scene_columns.iter().enumerate() {
                    let x = scene_columns[..column].iter().sum();
                    tiles.push(Tile {
                        index: tiles.len(),
                        role: TileRole::Scene,
                        x,
                        y,
                        width: *tile_width,
                        height: *row_height,
                    });
                }
            }
        }
        "8_horizontal_bottom" => {
            let bottom = height / 2;
            let rows = split(height - bottom, 2);
            let scene_columns = split(width, 4);
            for (row, row_height) in rows.iter().enumerate() {
                let y = rows[..row].iter().sum::<u32>();
                for (column, tile_width) in scene_columns.iter().enumerate() {
                    let x = scene_columns[..column].iter().sum();
                    tiles.push(Tile {
                        index: tiles.len(),
                        role: TileRole::Scene,
                        x,
                        y,
                        width: *tile_width,
                        height: *row_height,
                    });
                }
            }
            let columns = split(width, 2);
            let y = height - bottom;
            for (column, tile_width) in columns.iter().enumerate() {
                let x = columns[..column].iter().sum();
                tiles.push(Tile {
                    index: tiles.len(),
                    role: if column == 0 {
                        TileRole::Preview
                    } else {
                        TileRole::Program
                    },
                    x,
                    y,
                    width: *tile_width,
                    height: bottom,
                });
            }
        }
        "8_vertical_left" => {
            let left = width / 2;
            let left_rows = split(height, 2);
            for (row, row_height) in left_rows.iter().enumerate() {
                let y = left_rows[..row].iter().sum::<u32>() as usize;
                tiles.push(Tile {
                    index: tiles.len(),
                    role: if row == 0 {
                        TileRole::Preview
                    } else {
                        TileRole::Program
                    },
                    x: 0,
                    y: y as u32,
                    width: left,
                    height: *row_height,
                });
            }
            let scene_columns = split(width - left, 2);
            let scene_rows = split(height, 4);
            for (row, row_height) in scene_rows.iter().enumerate() {
                let y = scene_rows[..row].iter().sum::<u32>() as usize;
                for (column, tile_width) in scene_columns.iter().enumerate() {
                    let x = left + scene_columns[..column].iter().sum::<u32>();
                    tiles.push(Tile {
                        index: tiles.len(),
                        role: TileRole::Scene,
                        x,
                        y: y as u32,
                        width: *tile_width,
                        height: *row_height,
                    });
                }
            }
        }
        other => {
            return Err(format!(
                "Unknown layout '{other}'; expected one of {}",
                LAYOUTS.join(", ")
            ));
        }
    }
    Ok(tiles)
}

/// A plain grid of scene tiles: `columns` across and `rows` down.
fn grid_tiles(tiles: &mut Vec<Tile>, width: u32, height: u32, columns: usize, rows: usize) {
    let column_widths = split(width, columns);
    let row_heights = split(height, rows);
    for (row, row_height) in row_heights.iter().enumerate() {
        let y = row_heights[..row].iter().sum::<u32>();
        for (column, tile_width) in column_widths.iter().enumerate() {
            let x = column_widths[..column].iter().sum();
            tiles.push(Tile {
                index: tiles.len(),
                role: TileRole::Scene,
                x,
                y,
                width: *tile_width,
                height: *row_height,
            });
        }
    }
}

/// The one-line description of a layout the `layouts` action publishes.
fn layout_description(name: &str) -> &'static str {
    match name {
        "2x2" => "Four scene tiles in a two by two grid.",
        "8_horizontal_top" => {
            "Preview and Program on the top row, eight scenes in a two by four grid below."
        }
        "8_horizontal_bottom" => {
            "Eight scenes in a two by four grid on top, Preview and Program on the bottom row."
        }
        "8_vertical_left" => {
            "Preview and Program in the left column, eight scenes in a four by two grid on the right."
        }
        "3x3" => "Nine scene tiles in a three by three grid.",
        "4x4" => "Sixteen scene tiles in a four by four grid.",
        "24_scenes" => "Twenty-four scene tiles in a four by six grid.",
        _ => "",
    }
}

// ---------------------------------------------------------------------------
// The image decoders
// ---------------------------------------------------------------------------

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

fn le_u16(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

fn le_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn le_i32(bytes: &[u8]) -> i32 {
    i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn be_u32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// The PNG chunk name as printable text, for error messages.
fn chunk_name(kind: &[u8; 4]) -> String {
    String::from_utf8_lossy(kind).into_owned()
}

/// The CRC-32 the PNG chunks carry.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// The Adler-32 the zlib stream carries.
fn adler32(bytes: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in bytes {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// Read a real PNG file into a frame.
pub fn decode_png_file(path: &Path) -> R<Frame> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    decode_png(&bytes, path)
}

/// Decode PNG bytes into a frame. The decoder reads the whole chunk chain,
/// verifies every chunk CRC, inflates the zlib image data with a real deflate
/// decoder (stored, fixed and dynamic Huffman blocks) and reverses the five
/// PNG scanline filters. Grey, RGB, grey plus alpha, palette and RGBA pictures
/// at eight or sixteen bits per channel are supported; interlaced pictures are
/// refused with a clear error.
fn decode_png(bytes: &[u8], path: &Path) -> R<Frame> {
    if bytes.len() < 8 || bytes[..8] != PNG_SIGNATURE {
        return Err(format!("{}: not a PNG file", path.display()));
    }
    let mut position = 8usize;
    let mut header: Option<(u32, u32, u8, u8)> = None;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut transparency: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();
    let mut saw_iend = false;
    while position + 8 <= bytes.len() {
        let length = be_u32(&bytes[position..position + 4]) as usize;
        let kind = [
            bytes[position + 4],
            bytes[position + 5],
            bytes[position + 6],
            bytes[position + 7],
        ];
        let data_start = position + 8;
        let data_end = data_start
            .checked_add(length)
            .ok_or_else(|| format!("{}: the chunk length overflows", path.display()))?;
        if data_end + 4 > bytes.len() {
            return Err(format!(
                "{}: the {} chunk is truncated",
                path.display(),
                chunk_name(&kind)
            ));
        }
        let data = &bytes[data_start..data_end];
        let stored_crc = be_u32(&bytes[data_end..data_end + 4]);
        let mut sealed = Vec::with_capacity(4 + data.len());
        sealed.extend_from_slice(&kind);
        sealed.extend_from_slice(data);
        if crc32(&sealed) != stored_crc {
            return Err(format!(
                "{}: the {} chunk fails its CRC check",
                path.display(),
                chunk_name(&kind)
            ));
        }
        match &kind {
            b"IHDR" => {
                if length != 13 {
                    return Err(format!("{}: the IHDR chunk is malformed", path.display()));
                }
                let width = be_u32(&data[0..4]);
                let height = be_u32(&data[4..8]);
                let depth = data[8];
                let color = data[9];
                if width == 0 || height == 0 {
                    return Err(format!("{}: the PNG carries a zero edge", path.display()));
                }
                if data[10] != 0 {
                    return Err(format!(
                        "{}: unsupported PNG compression method {}",
                        path.display(),
                        data[10]
                    ));
                }
                if data[11] != 0 {
                    return Err(format!(
                        "{}: unsupported PNG filter method {}",
                        path.display(),
                        data[11]
                    ));
                }
                if data[12] != 0 {
                    return Err(format!(
                        "{}: interlaced PNGs are not supported",
                        path.display()
                    ));
                }
                header = Some((width, height, depth, color));
            }
            b"PLTE" => {
                if length % 3 != 0 {
                    return Err(format!("{}: the PLTE chunk is malformed", path.display()));
                }
                palette = data.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            }
            b"tRNS" => transparency = data.to_vec(),
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
        position = data_end + 4;
    }
    if !saw_iend {
        return Err(format!("{}: the PNG has no IEND chunk", path.display()));
    }
    let (width, height, depth, color) = header
        .ok_or_else(|| format!("{}: the PNG has no IHDR chunk", path.display()))?;
    if width > MAX_CANVAS_EDGE || height > MAX_CANVAS_EDGE {
        return Err(format!(
            "{}: PNG dimensions {}x{} exceed maximum edge {MAX_CANVAS_EDGE}",
            path.display(),
            width,
            height
        ));
    }
    if idat.is_empty() {
        return Err(format!("{}: the PNG carries no image data", path.display()));
    }
    let channels = match color {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        other => {
            return Err(format!(
                "{}: unsupported PNG color type {other}",
                path.display()
            ))
        }
    };
    let bytes_per_sample = match depth {
        8 => 1,
        16 => 2,
        other => {
            return Err(format!(
                "{}: unsupported PNG bit depth {other}",
                path.display()
            ))
        }
    };
    if color == 3 && depth != 8 {
        return Err(format!(
            "{}: unsupported palette PNG bit depth {depth}",
            path.display()
        ));
    }
    let raw = inflate_zlib(&idat)?;
    let pixel_size = channels as usize * bytes_per_sample as usize;
    let samples = defilter(&raw, width as usize, height as usize, pixel_size)?;
    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    for row in 0..height as usize {
        for column in 0..width as usize {
            let sample_base = row * width as usize * pixel_size + column * pixel_size;
            let high = |offset: usize| samples[sample_base + offset * bytes_per_sample];
            let target = (row * width as usize + column) * 4;
            let (red, green, blue, alpha) = match color {
                0 => {
                    let value = high(0);
                    let alpha = if transparency.len() == 1 && transparency[0] == value {
                        0
                    } else {
                        255
                    };
                    (value, value, value, alpha)
                }
                2 => {
                    let (r, g, b) = (high(0), high(1), high(2));
                    let alpha = if transparency.len() == 3
                        && transparency[0] == r
                        && transparency[1] == g
                        && transparency[2] == b
                    {
                        0
                    } else {
                        255
                    };
                    (r, g, b, alpha)
                }
                3 => {
                    let index = high(0) as usize;
                    let entry = palette
                        .get(index)
                        .ok_or_else(|| format!("{}: palette index {index} is out of range", path.display()))?;
                    let alpha = transparency.get(index).copied().unwrap_or(255);
                    (entry[0], entry[1], entry[2], alpha)
                }
                4 => (high(0), high(0), high(0), high(1)),
                _ => (high(0), high(1), high(2), high(3)),
            };
            rgba[target] = red;
            rgba[target + 1] = green;
            rgba[target + 2] = blue;
            rgba[target + 3] = alpha;
        }
    }
    Ok(Frame { width, height, rgba })
}

/// Reverse the five PNG scanline filters. Every row carries a filter byte
/// ahead of its samples: none, sub, up, average or Paeth. `pixel_size` is the
/// width of one pixel in bytes, so the sub and Paeth predictors read the
/// right neighbour.
fn defilter(raw: &[u8], width: usize, height: usize, pixel_size: usize) -> R<Vec<u8>> {
    let row_bytes = width * pixel_size;
    let mut output = vec![0u8; row_bytes * height];
    let mut previous = vec![0u8; row_bytes];
    for y in 0..height {
        let row_start = y * (row_bytes + 1);
        if row_start + 1 + row_bytes > raw.len() {
            return Err(format!("the PNG image data ends in scanline {y}"));
        }
        let filter = raw[row_start];
        let mut row = vec![0u8; row_bytes];
        for x in 0..row_bytes {
            let sample = raw[row_start + 1 + x] as i32;
            let left = if x >= pixel_size {
                row[x - pixel_size] as i32
            } else {
                0
            };
            let up = previous[x] as i32;
            let upper_left = if x >= pixel_size {
                previous[x - pixel_size] as i32
            } else {
                0
            };
            let value = match filter {
                0 => sample,
                1 => sample + left,
                2 => sample + up,
                3 => sample + (left + up) / 2,
                4 => sample + paeth_predictor(left, up, upper_left),
                other => return Err(format!("unknown PNG scanline filter {other}")),
            };
            row[x] = value as u8;
        }
        output[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(&row);
        previous = row;
    }
    Ok(output)
}

fn paeth_predictor(left: i32, up: i32, upper_left: i32) -> i32 {
    let estimate = left + up - upper_left;
    let distance_left = (estimate - left).abs();
    let distance_up = (estimate - up).abs();
    let distance_corner = (estimate - upper_left).abs();
    if distance_left <= distance_up && distance_left <= distance_corner {
        left
    } else if distance_up <= distance_corner {
        up
    } else {
        upper_left
    }
}

// ---------------------------------------------------------------------------
// The zlib deflate decoder
// ---------------------------------------------------------------------------

/// A bit reader over a byte slice, reading the least significant bit first,
/// the way the deflate format packs bits.
struct BitReader<'a> {
    data: &'a [u8],
    byte: usize,
    bit: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader { data, byte: 0, bit: 0 }
    }

    fn bit(&mut self) -> R<u32> {
        if self.byte >= self.data.len() {
            return Err("the deflate stream ends mid-block".into());
        }
        let value = (self.data[self.byte] >> self.bit) & 1;
        self.bit += 1;
        if self.bit == 8 {
            self.bit = 0;
            self.byte += 1;
        }
        Ok(value as u32)
    }

    fn bits(&mut self, count: u32) -> R<u32> {
        let mut value = 0u32;
        for index in 0..count {
            value |= self.bit()? << index;
        }
        Ok(value)
    }

    fn skip_to_byte(&mut self) -> R<()> {
        if self.bit != 0 {
            self.byte += 1;
            self.bit = 0;
        }
        if self.byte > self.data.len() {
            return Err("the deflate stream ends mid-block".into());
        }
        Ok(())
    }
}

/// A canonical Huffman code: the number of codes of every length and the
/// symbols in canonical order.
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

fn huffman_build(lengths: &[u8]) -> R<Huffman> {
    let mut counts = [0u16; 16];
    for &length in lengths {
        counts[length as usize] += 1;
    }
    counts[0] = 0;
    let mut offsets = [0u16; 16];
    for length in 1..16 {
        offsets[length] = offsets[length - 1] + counts[length - 1];
    }
    let total = lengths.iter().filter(|&&length| length > 0).count();
    let mut symbols = vec![0u16; total];
    for (index, &length) in lengths.iter().enumerate() {
        if length > 0 {
            symbols[offsets[length as usize] as usize] = index as u16;
            offsets[length as usize] += 1;
        }
    }
    Ok(Huffman { counts, symbols })
}

fn huffman_decode(reader: &mut BitReader, code_table: &Huffman) -> R<u16> {
    let mut code: i32 = 0;
    let mut first: i32 = 0;
    let mut index: i32 = 0;
    for length in 1..=15usize {
        code |= reader.bit()? as i32;
        let count = code_table.counts[length] as i32;
        if code - count < first {
            return Ok(code_table.symbols[(index + (code - first)) as usize]);
        }
        index += count;
        first = (first + count) << 1;
        code <<= 1;
    }
    Err("the deflate stream carries an invalid Huffman code".into())
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Inflate a whole zlib stream: the two header bytes are checked, the deflate
/// blocks are decoded and the Adler-32 trailer is verified.
fn inflate_zlib(data: &[u8]) -> R<Vec<u8>> {
    if data.len() < 6 {
        return Err("the zlib stream is too short".into());
    }
    let cmf = data[0];
    let flg = data[1];
    if cmf & 0x0F != 8 {
        return Err("the PNG image data is not a zlib deflate stream".into());
    }
    if ((cmf as u16) << 8 | flg as u16) % 31 != 0 {
        return Err("the zlib header fails its check digit".into());
    }
    let mut reader = BitReader::new(&data[2..]);
    if flg & 0x20 != 0 {
        reader.skip_to_byte()?;
        if reader.byte + 4 > reader.data.len() {
            return Err("the zlib stream ends in its dictionary header".into());
        }
        reader.byte += 4;
    }
    let mut output = Vec::new();
    inflate_blocks(&mut reader, &mut output)?;
    let stored = be_u32(&data[data.len() - 4..]);
    if adler32(&output) != stored {
        return Err("the zlib stream fails its Adler-32 check".into());
    }
    Ok(output)
}

fn inflate_blocks(reader: &mut BitReader, output: &mut Vec<u8>) -> R<()> {
    loop {
        let last = reader.bit()?;
        let kind = reader.bits(2)?;
        match kind {
            0 => {
                reader.skip_to_byte()?;
                if reader.byte + 4 > reader.data.len() {
                    return Err("the stored deflate block is truncated".into());
                }
                let length = u16::from_le_bytes([reader.data[reader.byte], reader.data[reader.byte + 1]]) as usize;
                let complement = u16::from_le_bytes([reader.data[reader.byte + 2], reader.data[reader.byte + 3]]);
                reader.byte += 4;
                if length as u32 ^ 0xFFFF != complement as u32 {
                    return Err("the stored deflate block fails its length check".into());
                }
                if reader.byte + length > reader.data.len() {
                    return Err("the stored deflate block is truncated".into());
                }
                output.extend_from_slice(&reader.data[reader.byte..reader.byte + length]);
                reader.byte += length;
            }
            1 => {
                let mut lengths = Vec::with_capacity(288);
                for symbol in 0..288u32 {
                    lengths.push(if symbol < 144 {
                        8
                    } else if symbol < 256 {
                        9
                    } else if symbol < 280 {
                        7
                    } else {
                        8
                    });
                }
                let literal_table = huffman_build(&lengths)?;
                let distance_table = huffman_build(&[5u8; 30])?;
                inflate_symbols(reader, output, &literal_table, &distance_table)?;
            }
            2 => {
                let literal_count = reader.bits(5)? as usize + 257;
                let distance_count = reader.bits(5)? as usize + 1;
                let code_length_count = reader.bits(4)? as usize + 4;
                const CODE_LENGTH_ORDER: [usize; 19] = [
                    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                ];
                let mut code_lengths = [0u8; 19];
                for index in 0..code_length_count {
                    code_lengths[CODE_LENGTH_ORDER[index]] = reader.bits(3)? as u8;
                }
                let code_length_table = huffman_build(&code_lengths)?;
                let mut lengths = vec![0u8; literal_count + distance_count];
                let mut filled = 0usize;
                while filled < lengths.len() {
                    let symbol = huffman_decode(reader, &code_length_table)?;
                    match symbol {
                        0..=15 => {
                            lengths[filled] = symbol as u8;
                            filled += 1;
                        }
                        16 => {
                            if filled == 0 {
                                return Err("the dynamic block repeats before a length".into());
                            }
                            let previous = lengths[filled - 1];
                            let repeats = 3 + reader.bits(2)? as usize;
                            for _ in 0..repeats {
                                if filled >= lengths.len() {
                                    return Err("the dynamic block overruns its code lengths".into());
                                }
                                lengths[filled] = previous;
                                filled += 1;
                            }
                        }
                        17 => {
                            let repeats = 3 + reader.bits(3)? as usize;
                            for _ in 0..repeats {
                                if filled >= lengths.len() {
                                    return Err("the dynamic block overruns its code lengths".into());
                                }
                                lengths[filled] = 0;
                                filled += 1;
                            }
                        }
                        18 => {
                            let repeats = 11 + reader.bits(7)? as usize;
                            for _ in 0..repeats {
                                if filled >= lengths.len() {
                                    return Err("the dynamic block overruns its code lengths".into());
                                }
                                lengths[filled] = 0;
                                filled += 1;
                            }
                        }
                        other => {
                            return Err(format!(
                                "the dynamic block carries code length symbol {other}"
                            ));
                        }
                    }
                }
                let literal_table = huffman_build(&lengths[..literal_count])?;
                let distance_table = huffman_build(&lengths[literal_count..])?;
                inflate_symbols(reader, output, &literal_table, &distance_table)?;
            }
            other => return Err(format!("the deflate stream carries block type {other}")),
        }
        if last == 1 {
            return Ok(());
        }
    }
}

fn inflate_symbols(
    reader: &mut BitReader,
    output: &mut Vec<u8>,
    literal_table: &Huffman,
    distance_table: &Huffman,
) -> R<()> {
    loop {
        let symbol = huffman_decode(reader, literal_table)?;
        match symbol {
            0..=255 => output.push(symbol as u8),
            256 => return Ok(()),
            257..=285 => {
                let index = symbol as usize - 257;
                let length =
                    LENGTH_BASE[index] as usize + reader.bits(LENGTH_EXTRA[index])? as usize;
                let distance_symbol = huffman_decode(reader, distance_table)? as usize;
                if distance_symbol >= DISTANCE_BASE.len() {
                    return Err(format!(
                        "the deflate stream carries distance symbol {distance_symbol}"
                    ));
                }
                let distance =
                    DISTANCE_BASE[distance_symbol] as usize + reader.bits(DISTANCE_EXTRA[distance_symbol])? as usize;
                if distance == 0 || distance > output.len() {
                    return Err("the deflate stream carries a distance beyond the output".into());
                }
                let start = output.len() - distance;
                for offset in 0..length {
                    let byte = output[start + offset];
                    output.push(byte);
                }
            }
            other => {
                return Err(format!(
                    "the deflate stream carries literal or length symbol {other}"
                ));
            }
        }
    }
}

/// Read one whitespace- and comment-tolerant header token, the way the
/// repository's picture reader does.
fn ppm_token(bytes: &[u8], at: &mut usize) -> R<String> {
    while *at < bytes.len() {
        if bytes[*at] == b'#' {
            while *at < bytes.len() && bytes[*at] != b'\n' {
                *at += 1
            }
        } else if bytes[*at].is_ascii_whitespace() {
            *at += 1;
        } else {
            break;
        }
    }
    let start = *at;
    while *at < bytes.len() && !bytes[*at].is_ascii_whitespace() {
        *at += 1;
    }
    if start == *at {
        return Err("Truncated PPM header".into());
    }
    String::from_utf8(bytes[start..*at].to_vec()).map_err(|e| e.to_string())
}

/// Read a real binary P6 PPM file with the same rules as the repository's
/// picture reader: 8-bit samples, no empty picture and an exact pixel count.
fn read_ppm(path: &Path) -> R<Frame> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut at = 0;
    if ppm_token(&bytes, &mut at)? != "P6" {
        return Err(format!("{}: only binary P6 PPM is supported", path.display()));
    }
    let width = ppm_token(&bytes, &mut at)?
        .parse::<u32>()
        .map_err(|_| format!("{}: invalid width", path.display()))?;
    let height = ppm_token(&bytes, &mut at)?
        .parse::<u32>()
        .map_err(|_| format!("{}: invalid height", path.display()))?;
    if ppm_token(&bytes, &mut at)? != "255" {
        return Err(format!("{}: only 8-bit PPM is supported", path.display()));
    }
    if width == 0 || height == 0 {
        return Err(format!("{}: empty picture", path.display()));
    }
    let len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| format!("{}: picture too large", path.display()))?;
    if bytes.get(at).is_none_or(|b| !b.is_ascii_whitespace()) {
        return Err(format!("{}: invalid PPM data separator", path.display()));
    }
    at += 1;
    if bytes.len() - at != len {
        return Err(format!("{}: PPM pixel count mismatch", path.display()));
    }
    Ok(Frame::from_rgb(width, height, &bytes[at..]))
}

/// Decode a real BMP file into a frame. Twenty-four and thirty-two bit
/// uncompressed and bitfield pictures are supported, top-down and
/// bottom-up alike.
fn decode_bmp(bytes: &[u8], path: &Path) -> R<Frame> {
    if bytes.len() < 26 || &bytes[0..2] != b"BM" {
        return Err(format!("{}: not a BMP file", path.display()));
    }
    let data_offset = le_u32(&bytes[10..14]) as usize;
    let header_size = le_u32(&bytes[14..18]) as usize;
    if header_size < 40 {
        return Err(format!(
            "{}: unsupported BMP header size {header_size}",
            path.display()
        ));
    }
    let width_signed = le_i32(&bytes[18..22]);
    let height_signed = le_i32(&bytes[22..26]);
    let planes = le_u16(&bytes[26..28]);
    let bits_per_pixel = le_u16(&bytes[28..30]);
    let compression = le_u32(&bytes[30..34]);
    if planes != 1 {
        return Err(format!(
            "{}: unsupported BMP plane count {planes}",
            path.display()
        ));
    }
    if width_signed <= 0 || height_signed == 0 {
        return Err(format!("{}: the BMP carries a zero edge", path.display()));
    }
    let width = width_signed as u32;
    let height = height_signed.unsigned_abs();
    if width > MAX_CANVAS_EDGE || height > MAX_CANVAS_EDGE {
        return Err(format!(
            "{}: BMP dimensions {}x{} exceed maximum edge {MAX_CANVAS_EDGE}",
            path.display(),
            width,
            height
        ));
    }
    let top_down = height_signed < 0;
    if compression != 0 && compression != 3 {
        return Err(format!(
            "{}: unsupported BMP compression {compression}",
            path.display()
        ));
    }
    if bits_per_pixel != 24 && bits_per_pixel != 32 {
        return Err(format!(
            "{}: unsupported BMP depth {bits_per_pixel} bits",
            path.display()
        ));
    }
    let (red_mask, green_mask, blue_mask, alpha_mask) = if compression == 3 {
        let masks_at = 54usize;
        if bytes.len() < masks_at + 16 {
            return Err(format!("{}: the BMP bitfield masks are truncated", path.display()));
        }
        (
            le_u32(&bytes[masks_at..masks_at + 4]),
            le_u32(&bytes[masks_at + 4..masks_at + 8]),
            le_u32(&bytes[masks_at + 8..masks_at + 12]),
            le_u32(&bytes[masks_at + 12..masks_at + 16]),
        )
    } else {
        (0x00FF_0000, 0x0000_FF00, 0x0000_00FF, 0xFF00_0000)
    };
    let stride = (width as usize * bits_per_pixel as usize + 31) / 32 * 4;
    if data_offset.checked_add(stride * height as usize).map_or(true, |end| end > bytes.len()) {
        return Err(format!("{}: the BMP pixel data is truncated", path.display()));
    }
    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    for row in 0..height {
        let source_row = if top_down { row } else { height - 1 - row };
        let base = data_offset + source_row as usize * stride;
        for column in 0..width {
            let pixel_base = base + column as usize * (bits_per_pixel as usize / 8);
            let (red, green, blue, alpha) = if bits_per_pixel == 24 {
                (
                    bytes[pixel_base + 2],
                    bytes[pixel_base + 1],
                    bytes[pixel_base],
                    255,
                )
            } else {
                let value = le_u32(&bytes[pixel_base..pixel_base + 4]);
                let extract = |mask: u32| -> u8 {
                    if mask == 0 {
                        return 255;
                    }
                    let shift = mask.trailing_zeros();
                    let maximum = mask >> shift;
                    let held = (value & mask) >> shift;
                    (held * 255 / maximum) as u8
                };
                (
                    extract(red_mask),
                    extract(green_mask),
                    extract(blue_mask),
                    extract(alpha_mask),
                )
            };
            let target = (row * width + column) as usize * 4;
            rgba[target] = red;
            rgba[target + 1] = green;
            rgba[target + 2] = blue;
            rgba[target + 3] = alpha;
        }
    }
    Ok(Frame { width, height, rgba })
}

/// Read a raw RGBA file into a frame. The descriptor must name the width and
/// the height, because the file carries no header.
fn decode_raw_rgba(bytes: &[u8], path: &Path, expected: Option<(u32, u32)>) -> R<Frame> {
    let (width, height) = expected.ok_or_else(|| {
        format!(
            "The raw RGBA scene {} needs width and height in its descriptor",
            path.display()
        )
    })?;
    if width == 0 || width > MAX_CANVAS_EDGE || height == 0 || height > MAX_CANVAS_EDGE {
        return Err(format!(
            "The raw RGBA scene {} dimensions {}x{} must be between 1 and {MAX_CANVAS_EDGE} pixels",
            path.display(),
            width,
            height
        ));
    }
    let needed = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| format!("The raw RGBA scene {} dimensions overflow", path.display()))?;
    if bytes.len() != needed {
        return Err(format!(
            "The raw RGBA scene {} carries {} bytes, expected {} for {}x{}",
            path.display(),
            bytes.len(),
            needed,
            width,
            height
        ));
    }
    Ok(Frame { width, height, rgba: bytes.to_vec() })
}

/// Read one real scene image file by its extension.
fn load_image_file(path: &Path, expected: Option<(u32, u32)>) -> R<Frame> {
    if !path.is_file() {
        return Err(format!("Scene file not found: {}", path.display()));
    }
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let frame = match extension.as_str() {
        "png" => {
            let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            decode_png(&bytes, path)?
        }
        "ppm" => read_ppm(path)?,
        "bmp" => {
            let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            decode_bmp(&bytes, path)?
        }
        "rgba" | "raw" => {
            let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            decode_raw_rgba(&bytes, path, expected)?
        }
        other => {
            return Err(format!(
                "Unsupported scene image format '{other}' for {}; expected png, ppm, bmp or raw rgba",
                path.display()
            ));
        }
    };
    if let Some((width, height)) = expected {
        if frame.width != width || frame.height != height {
            return Err(format!(
                "Scene file {} is {}x{}, expected {}x{}",
                path.display(),
                frame.width,
                frame.height,
                width,
                height
            ));
        }
    }
    Ok(frame)
}

/// Generate a test pattern frame.
fn pattern_frame(pattern: Pattern, width: u32, height: u32) -> Frame {
    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    match pattern {
        Pattern::Bars => {
            const BARS: [[u8; 3]; 7] = [
                [255, 255, 255],
                [255, 235, 0],
                [0, 255, 255],
                [0, 192, 0],
                [255, 0, 255],
                [255, 0, 0],
                [0, 0, 255],
            ];
            for row in 0..height as usize {
                for column in 0..width as usize {
                    let bar = (column * 7 / width as usize).min(6);
                    let target = (row * width as usize + column) * 4;
                    rgba[target..target + 3].copy_from_slice(&BARS[bar]);
                    rgba[target + 3] = 255;
                }
            }
        }
        Pattern::Gradient => {
            for row in 0..height as usize {
                for column in 0..width as usize {
                    let value = (column as u32 * 255 / width.max(1)) as u8;
                    let target = (row * width as usize + column) * 4;
                    rgba[target] = value;
                    rgba[target + 1] = value;
                    rgba[target + 2] = value;
                    rgba[target + 3] = 255;
                }
            }
        }
    }
    Frame { width, height, rgba }
}

// ---------------------------------------------------------------------------
// The compositor
// ---------------------------------------------------------------------------

fn set_pixel(canvas: &mut [u8], width: u32, height: u32, x: u32, y: u32, rgb: [u8; 3]) {
    if x >= width || y >= height {
        return;
    }
    let offset = (y as usize * width as usize + x as usize) * 3;
    canvas[offset] = rgb[0];
    canvas[offset + 1] = rgb[1];
    canvas[offset + 2] = rgb[2];
}

fn blend_pixel(canvas: &mut [u8], width: u32, height: u32, x: u32, y: u32, rgb: [u8; 3], opacity: f64) {
    if x >= width || y >= height {
        return;
    }
    let offset = (y as usize * width as usize + x as usize) * 3;
    let opacity = opacity.clamp(0.0, 1.0);
    for channel in 0..3 {
        let base = canvas[offset + channel] as f64;
        canvas[offset + channel] =
            (base * (1.0 - opacity) + rgb[channel] as f64 * opacity).round().clamp(0.0, 255.0) as u8;
    }
}

fn fill_rect(canvas: &mut [u8], width: u32, height: u32, x: u32, y: u32, rect_width: u32, rect_height: u32, rgb: [u8; 3]) {
    for row in y..(y + rect_height).min(height) {
        for column in x..(x + rect_width).min(width) {
            set_pixel(canvas, width, height, column, row, rgb);
        }
    }
}

fn blend_rect(canvas: &mut [u8], width: u32, height: u32, x: u32, y: u32, rect_width: u32, rect_height: u32, rgb: [u8; 3], opacity: f64) {
    for row in y..(y + rect_height).min(height) {
        for column in x..(x + rect_width).min(width) {
            blend_pixel(canvas, width, height, column, row, rgb, opacity);
        }
    }
}

/// Draw a crisp rectangular outline of the given thickness inside the rect.
fn outline_rect(canvas: &mut [u8], width: u32, height: u32, x: u32, y: u32, rect_width: u32, rect_height: u32, thickness: u32, rgb: [u8; 3]) {
    let thickness = thickness.max(1).min(rect_width / 2).min(rect_height / 2);
    if thickness == 0 {
        return;
    }
    fill_rect(canvas, width, height, x, y, rect_width, thickness, rgb);
    fill_rect(canvas, width, height, x, y + rect_height - thickness, rect_width, thickness, rgb);
    fill_rect(canvas, width, height, x, y + thickness, thickness, rect_height - 2 * thickness, rgb);
    fill_rect(canvas, width, height, x + rect_width - thickness, y + thickness, thickness, rect_height - 2 * thickness, rgb);
}

/// The broadcast safe-area guides of one tile: the action-safe box at ninety
/// percent, the title-safe box at eighty percent and the 4:3 centre-cut
/// vertical guides.
fn draw_safe_guides(canvas: &mut [u8], width: u32, height: u32, x: u32, y: u32, tile_width: u32, tile_height: u32, color: [u8; 3], opacity: f64) {
    let line = if tile_width.min(tile_height) >= 16 { 2 } else { 1 };
    let guide_outline = |canvas: &mut [u8], x: u32, y: u32, rect_width: u32, rect_height: u32| {
        blend_rect(canvas, width, height, x, y, rect_width, line, color, opacity);
        blend_rect(canvas, width, height, x, y + rect_height - line, rect_width, line, color, opacity);
        blend_rect(canvas, width, height, x, y + line, line, rect_height - 2 * line, color, opacity);
        blend_rect(canvas, width, height, x + rect_width - line, y + line, line, rect_height - 2 * line, color, opacity);
    };
    let action_x = x + (tile_width as f64 * 0.05).round() as u32;
    let action_y = y + (tile_height as f64 * 0.05).round() as u32;
    let action_width = (tile_width as f64 * 0.90).round() as u32;
    let action_height = (tile_height as f64 * 0.90).round() as u32;
    if action_width > 2 * line && action_height > 2 * line {
        guide_outline(canvas, action_x, action_y, action_width, action_height);
    }
    let title_x = x + (tile_width as f64 * 0.10).round() as u32;
    let title_y = y + (tile_height as f64 * 0.10).round() as u32;
    let title_width = (tile_width as f64 * 0.80).round() as u32;
    let title_height = (tile_height as f64 * 0.80).round() as u32;
    if title_width > 2 * line && title_height > 2 * line {
        guide_outline(canvas, title_x, title_y, title_width, title_height);
    }
    let half = tile_height as f64 * 4.0 / 3.0 / 2.0;
    let center = x as f64 + tile_width as f64 / 2.0;
    let left = center - half;
    let right = center + half;
    if left >= x as f64 && right <= (x + tile_width) as f64 {
        blend_rect(canvas, width, height, left.round() as u32, y, line, tile_height, color, opacity);
        blend_rect(canvas, width, height, (right.round() as u32).saturating_sub(line), y, line, tile_height, color, opacity);
    }
}

/// The geometry of the safe-area guides, as the `safe_areas` action reports it.
fn safe_guide_geometry(width: u32, height: u32) -> Value {
    let action_x = (width as f64 * 0.05).round() as u32;
    let action_y = (height as f64 * 0.05).round() as u32;
    let title_x = (width as f64 * 0.10).round() as u32;
    let title_y = (height as f64 * 0.10).round() as u32;
    let half = height as f64 * 4.0 / 3.0 / 2.0;
    let center = width as f64 / 2.0;
    json!({
        "action_safe": {
            "x": action_x,
            "y": action_y,
            "width": (width as f64 * 0.90).round() as u32,
            "height": (height as f64 * 0.90).round() as u32,
        },
        "title_safe": {
            "x": title_x,
            "y": title_y,
            "width": (width as f64 * 0.80).round() as u32,
            "height": (height as f64 * 0.80).round() as u32,
        },
        "center_cut": {
            "left": (center - half).round() as u32,
            "right": (center + half).round() as u32,
            "width": (height as f64 * 4.0 / 3.0).round() as u32,
        },
    })
}

// ---------------------------------------------------------------------------
// The built-in bitmap font
// ---------------------------------------------------------------------------

const FONT_WIDTH: u32 = 5;
const FONT_HEIGHT: u32 = 8;
const FONT_GAP: u32 = 1;

/// The built-in 5x8 bitmap font. Every glyph is eight rows of five pixels,
/// bit four is the leftmost pixel of the row. The font covers the letters,
/// the digits and the punctuation a scene label needs; it needs no font file
/// and no text shaping process.
const FONT: &[(char, [u8; 8])] = &[
    (' ', [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
    ('!', [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04, 0x00]),
    ('"', [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
    ('#', [0x0A, 0x1F, 0x0A, 0x0A, 0x0A, 0x1F, 0x0A, 0x00]),
    ('$', [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x0F, 0x04, 0x00]),
    ('%', [0x19, 0x1B, 0x02, 0x04, 0x08, 0x1B, 0x13, 0x00]),
    ('&', [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D, 0x00]),
    ('\'', [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
    ('(', [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02, 0x00]),
    (')', [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08, 0x00]),
    ('*', [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00, 0x00]),
    ('+', [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00, 0x00]),
    (',', [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08]),
    ('-', [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00, 0x00]),
    ('.', [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00]),
    ('/', [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10, 0x00]),
    ('0', [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E, 0x00]),
    ('1', [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E, 0x00]),
    ('2', [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F, 0x00]),
    ('3', [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E, 0x00]),
    ('4', [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02, 0x00]),
    ('5', [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E, 0x00]),
    ('6', [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E, 0x00]),
    ('7', [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08, 0x00]),
    ('8', [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E, 0x00]),
    ('9', [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C, 0x00]),
    (':', [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00, 0x00]),
    (';', [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08, 0x00]),
    ('<', [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02, 0x00]),
    ('=', [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00, 0x00]),
    ('>', [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08, 0x00]),
    ('?', [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04, 0x00]),
    ('@', [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E, 0x00]),
    ('A', [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11, 0x00]),
    ('B', [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E, 0x00]),
    ('C', [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E, 0x00]),
    ('D', [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C, 0x00]),
    ('E', [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F, 0x00]),
    ('F', [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10, 0x00]),
    ('G', [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F, 0x00]),
    ('H', [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11, 0x00]),
    ('I', [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E, 0x00]),
    ('J', [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C, 0x00]),
    ('K', [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11, 0x00]),
    ('L', [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F, 0x00]),
    ('M', [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11, 0x00]),
    ('N', [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11, 0x00]),
    ('O', [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E, 0x00]),
    ('P', [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10, 0x00]),
    ('Q', [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D, 0x00]),
    ('R', [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11, 0x00]),
    ('S', [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E, 0x00]),
    ('T', [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00]),
    ('U', [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E, 0x00]),
    ('V', [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04, 0x00]),
    ('W', [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11, 0x00]),
    ('X', [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11, 0x00]),
    ('Y', [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04, 0x00]),
    ('Z', [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F, 0x00]),
    ('[', [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E, 0x00]),
    ('\\', [0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01, 0x00]),
    (']', [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E, 0x00]),
    ('_', [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F, 0x00]),
];

fn glyph_for(character: char) -> Option<&'static [u8; 8]> {
    let character = character.to_ascii_uppercase();
    FONT
        .binary_search_by(|&(glyph, _)| glyph.cmp(&character))
        .ok()
        .map(|index| &FONT[index].1)
}

/// Draw one line of text with the built-in bitmap font. Characters outside
/// the font draw as blanks, so a label never breaks the compositor.
fn draw_text(canvas: &mut [u8], width: u32, height: u32, x: u32, y: u32, text: &str, scale: u32, rgb: [u8; 3]) {
    let mut cursor = x as i64;
    for character in text.chars() {
        if let Some(glyph) = glyph_for(character) {
            for row in 0..FONT_HEIGHT {
                for column in 0..FONT_WIDTH {
                    if glyph[row as usize] & (1u8 << (FONT_WIDTH - 1 - column)) != 0 {
                        let pixel_x = cursor + column as i64 * scale as i64;
                        let pixel_y = y as i64 + row as i64 * scale as i64;
                        if pixel_x >= 0 && pixel_y >= 0 {
                            fill_rect(
                                canvas,
                                width,
                                height,
                                pixel_x as u32,
                                pixel_y as u32,
                                scale,
                                scale,
                                rgb,
                            );
                        }
                    }
                }
            }
        }
        cursor += (FONT_WIDTH + FONT_GAP) as i64 * scale as i64;
    }
}

/// Draw the scene label of one tile: a dark chamfered pill at the bottom left
/// of the tile with the label drawn in white by the built-in font.
fn draw_label(canvas: &mut [u8], width: u32, height: u32, tile: &Tile, text: &str) {
    let text = text.to_ascii_uppercase();
    let characters = text.chars().count();
    if characters == 0 {
        return;
    }
    let scale = (tile.height / 40).clamp(1, 3);
    let padding = 3 * scale;
    let bar_width = (characters as u32 * (FONT_WIDTH + FONT_GAP) - FONT_GAP) * scale + padding * 2;
    let bar_height = FONT_HEIGHT * scale + padding * 2;
    let mut x = tile.x + padding;
    let mut y = tile.y + tile.height.saturating_sub(bar_height + padding);
    if x + bar_width > tile.x + tile.width {
        x = (tile.x + tile.width).saturating_sub(bar_width);
    }
    if x < tile.x {
        x = tile.x;
    }
    if y < tile.y {
        y = tile.y;
    }
    for row in 0..bar_height {
        for column in 0..bar_width {
            let from_left = column;
            let from_right = bar_width - 1 - column;
            let from_top = row;
            let from_bottom = bar_height - 1 - row;
            let chamfered = (from_left < scale
                && from_top < scale
                && from_left + from_top < scale)
                || (from_right < scale && from_top < scale && from_right + from_top < scale)
                || (from_left < scale && from_bottom < scale && from_left + from_bottom < scale)
                || (from_right < scale && from_bottom < scale && from_right + from_bottom < scale);
            if !chamfered {
                blend_pixel(canvas, width, height, x + column, y + row, [0, 0, 0], 0.7);
            }
        }
    }
    draw_text(canvas, width, height, x + padding, y + padding, &text, scale, [255, 255, 255]);
}

/// Blit one scene frame into one tile, scaled to fit the tile and centred,
/// with the frame's alpha honoured against the canvas.
fn blit_frame(canvas: &mut [u8], width: u32, height: u32, frame: &Frame, tile: &Tile) {
    let scale = (tile.width as f64 / frame.width as f64).min(tile.height as f64 / frame.height as f64);
    let dst_width = ((frame.width as f64 * scale).round() as u32).max(1).min(tile.width);
    let dst_height = ((frame.height as f64 * scale).round() as u32).max(1).min(tile.height);
    let offset_x = tile.x + (tile.width - dst_width) / 2;
    let offset_y = tile.y + (tile.height - dst_height) / 2;
    for row in 0..dst_height {
        let source_y = ((row as u64 * frame.height as u64) / dst_height as u64).min(frame.height as u64 - 1) as u32;
        for column in 0..dst_width {
            let source_x = ((column as u64 * frame.width as u64) / dst_width as u64).min(frame.width as u64 - 1) as u32;
            let source = (source_y as usize * frame.width as usize + source_x as usize) * 4;
            let alpha = frame.rgba[source + 3];
            let target_x = offset_x + column;
            let target_y = offset_y + row;
            if target_x >= width || target_y >= height {
                continue;
            }
            let target = (target_y as usize * width as usize + target_x as usize) * 3;
            if alpha == 255 {
                canvas[target] = frame.rgba[source];
                canvas[target + 1] = frame.rgba[source + 1];
                canvas[target + 2] = frame.rgba[source + 2];
            } else if alpha != 0 {
                let opacity = alpha as f64 / 255.0;
                for channel in 0..3 {
                    canvas[target + channel] = (frame.rgba[source + channel] as f64 * opacity
                        + canvas[target + channel] as f64 * (1.0 - opacity))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// The fields accepted by `status`.
const STATUS_FIELDS: [&str; 6] = [
    "layout",
    "show_labels",
    "show_safe_areas",
    "tally_borders",
    "width",
    "height",
];
/// The fields accepted by `layouts`.
const LAYOUTS_FIELDS: [&str; 2] = ["width", "height"];
/// The fields accepted by `render`.
const RENDER_ALL_FIELDS: [&str; 11] = [
    "layout",
    "show_labels",
    "show_safe_areas",
    "tally_borders",
    "width",
    "height",
    "scenes",
    "output",
    "border_width",
    "guide_color",
    "guide_opacity",
];
/// The fields accepted by `safe_areas`.
const SAFE_AREAS_FIELDS: [&str; 4] = ["source", "output", "guide_color", "guide_opacity"];
/// The fields allowed in saved `multiview_grid` operation defaults.
const DEFAULT_FIELDS: [&str; 9] = [
    "layout",
    "show_labels",
    "show_safe_areas",
    "tally_borders",
    "width",
    "height",
    "border_width",
    "guide_color",
    "guide_opacity",
];

/// The output image formats this compositor genuinely encodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    /// Portable Network Graphics (`.png`).
    Png,
    /// Binary P6 Portable Pixmap (`.ppm`).
    Ppm,
}

impl OutputFormat {
    /// The canonical lowercase format name reported in receipts.
    pub fn name(self) -> &'static str {
        match self {
            OutputFormat::Png => "png",
            OutputFormat::Ppm => "ppm",
        }
    }
}

/// Strictly validate an output file path's extension against the formats this
/// compositor genuinely encodes (`.png` and `.ppm`). Missing, empty,
/// directory, or unsupported extensions are refused before any file is created.
pub fn parse_output_format(output: &str) -> R<OutputFormat> {
    if output.trim().is_empty() {
        return Err("Field 'output' must not be empty".into());
    }
    if output.ends_with('/') || output.ends_with('\\') {
        return Err(format!(
            "Output path '{output}' is a directory; expected a .png or .ppm file path"
        ));
    }
    let path = Path::new(output);
    if path.is_dir() {
        return Err(format!(
            "Output path '{output}' is a directory; expected a .png or .ppm file path"
        ));
    }
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return Err(format!(
            "Unsupported output format for '{output}': missing file extension; expected .png or .ppm"
        ));
    };
    if ext.is_empty() {
        return Err(format!(
            "Unsupported output format for '{output}': missing file extension; expected .png or .ppm"
        ));
    }
    match ext.to_ascii_lowercase().as_str() {
        "png" => Ok(OutputFormat::Png),
        "ppm" => Ok(OutputFormat::Ppm),
        other => Err(format!(
            "Unsupported output format '.{other}' for '{output}'; expected .png or .ppm"
        )),
    }
}

/// Parse and strictly validate the `action` field of a `multiview_grid` request.
pub fn parse_action(map: &Map<String, Value>) -> R<&'static str> {
    match map.get("action") {
        None => Err("Missing action: expected one of status, layouts, render, safe_areas".into()),
        Some(Value::Null) => Err(
            "Field 'action' must not be null; expected one of status, layouts, render, safe_areas"
                .into(),
        ),
        Some(Value::String(text)) => {
            if text.trim().is_empty() {
                return Err(
                    "Field 'action' must not be empty; expected one of status, layouts, render, safe_areas"
                        .into(),
                );
            }
            match text.as_str() {
                "status" => Ok("status"),
                "layouts" => Ok("layouts"),
                "render" => Ok("render"),
                "safe_areas" => Ok("safe_areas"),
                other => Err(format!(
                    "Unknown action '{other}'; expected one of status, layouts, render, safe_areas"
                )),
            }
        }
        Some(_) => Err("Field 'action' must be a string".into()),
    }
}

/// The non-`action` fields accepted by a validated `multiview_grid` action.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    match action {
        "status" => Ok(&STATUS_FIELDS),
        "layouts" => Ok(&LAYOUTS_FIELDS),
        "render" => Ok(&RENDER_ALL_FIELDS),
        "safe_areas" => Ok(&SAFE_AREAS_FIELDS),
        other => Err(format!(
            "Unknown action '{other}'; expected one of status, layouts, render, safe_areas"
        )),
    }
}

/// Validate a saved `multiview.width` or `multiview.height` canvas edge setting.
pub fn validate_canvas_edge(key: &str, value: i64) -> R<()> {
    let axis = if key.ends_with("height") {
        "height"
    } else {
        "width"
    };
    if !(1..=i64::from(MAX_CANVAS_EDGE)).contains(&value) {
        return Err(format!(
            "The canvas {axis} must be between 1 and {MAX_CANVAS_EDGE} pixels"
        ));
    }
    Ok(())
}

/// Validate saved `multiview_grid` operation defaults identically across CLI,
/// MCP `settings_set`, dotted `settings.set`, and `studio.json` loading.
pub fn validate_defaults(map: &Map<String, Value>) -> R<()> {
    if map.contains_key("scenes") {
        return Err("Provide scenes with the operation, not as a saved default".into());
    }
    for key in map.keys() {
        if !DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "Unknown multiview_grid field '{key}'; expected one of {}",
                DEFAULT_FIELDS.join(", ")
            ));
        }
    }
    let layout = read_layout(map)?;
    if !LAYOUTS.contains(&layout.as_str()) {
        return Err(format!(
            "Unknown layout '{layout}'; expected one of {}",
            LAYOUTS.join(", ")
        ));
    }
    let _ = read_canvas(map)?;
    let _ = read_switches(map)?;
    let border_width = field_u32(map, "border_width")?.unwrap_or(DEFAULT_BORDER_WIDTH);
    if border_width == 0 || border_width > 64 {
        return Err(format!(
            "Field 'border_width' must be between 1 and 64 pixels, got {border_width}"
        ));
    }
    let _ = read_guides(map)?;
    Ok(())
}

/// Validate an explicit `multiview_grid` request's action and per-action field
/// allowlist before settings injection runs.
pub fn validate_request_fields(map: &Map<String, Value>) -> R<&'static str> {
    let action = parse_action(map)?;
    let allowed = allowed_fields_for_action(action)?;
    reject_unknown_fields(map, action, allowed)?;
    Ok(action)
}

fn reject_unknown_fields(map: &Map<String, Value>, action: &str, allowed: &[&str]) -> R<()> {
    for key in map.keys() {
        if key == "action" || allowed.contains(&key.as_str()) {
            continue;
        }
        return Err(format!(
            "Unknown field '{key}' for action '{action}'; expected one of {}",
            allowed.join(", ")
        ));
    }
    Ok(())
}

fn field_str<'a>(map: &'a Map<String, Value>, key: &str) -> R<Option<&'a str>> {
    match map.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("Field '{key}' must not be null")),
        Some(Value::String(text)) => {
            if text.trim().is_empty() {
                Err(format!("Field '{key}' must not be empty"))
            } else {
                Ok(Some(text))
            }
        }
        Some(_) => Err(format!("Field '{key}' must be a string")),
    }
}

fn field_u32(map: &Map<String, Value>, key: &str) -> R<Option<u32>> {
    match map.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("Field '{key}' must not be null")),
        Some(Value::Number(number)) => match number.as_u64() {
            Some(value) if value <= u32::MAX as u64 => Ok(Some(value as u32)),
            Some(_) => Err(format!("Field '{key}' must not exceed {}", u32::MAX)),
            None => Err(format!("Field '{key}' must be a whole number")),
        },
        Some(_) => Err(format!("Field '{key}' must be a number")),
    }
}

fn field_bool(map: &Map<String, Value>, key: &str) -> R<Option<bool>> {
    match map.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("Field '{key}' must not be null")),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(format!("Field '{key}' must be true or false")),
    }
}

fn field_f64(map: &Map<String, Value>, key: &str) -> R<Option<f64>> {
    match map.get(key) {
        None => Ok(None),
        Some(Value::Null) => Err(format!("Field '{key}' must not be null")),
        Some(Value::Number(number)) => number
            .as_f64()
            .filter(|v| v.is_finite())
            .map(Some)
            .ok_or_else(|| format!("Field '{key}' must be a finite number")),
        Some(_) => Err(format!("Field '{key}' must be a number")),
    }
}

/// Parse a `#RRGGBB` colour.
fn parse_color(text: &str) -> R<[u8; 3]> {
    let hex = text
        .strip_prefix('#')
        .ok_or_else(|| format!("Color '{text}' must be a #RRGGBB hex triplet"))?;
    if hex.len() != 6 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!("Color '{text}' must be a #RRGGBB hex triplet"));
    }
    let value = u32::from_str_radix(hex, 16)
        .map_err(|_| format!("Color '{text}' must be a #RRGGBB hex triplet"))?;
    Ok([(value >> 16) as u8, (value >> 8) as u8, value as u8])
}

fn read_layout(map: &Map<String, Value>) -> R<String> {
    Ok(field_str(map, "layout")?
        .unwrap_or(DEFAULT_LAYOUT)
        .to_owned())
}

fn read_canvas(map: &Map<String, Value>) -> R<(u32, u32)> {
    let width = field_u32(map, "width")?.unwrap_or(DEFAULT_WIDTH);
    let height = field_u32(map, "height")?.unwrap_or(DEFAULT_HEIGHT);
    if width == 0 || width > MAX_CANVAS_EDGE {
        return Err(format!(
            "The canvas width must be between 1 and {MAX_CANVAS_EDGE} pixels"
        ));
    }
    if height == 0 || height > MAX_CANVAS_EDGE {
        return Err(format!(
            "The canvas height must be between 1 and {MAX_CANVAS_EDGE} pixels"
        ));
    }
    Ok((width, height))
}

fn read_guides(map: &Map<String, Value>) -> R<([u8; 3], f64)> {
    let color = parse_color(field_str(map, "guide_color")?.unwrap_or(DEFAULT_GUIDE_COLOR))?;
    let opacity = field_f64(map, "guide_opacity")?.unwrap_or(DEFAULT_GUIDE_OPACITY);
    if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
        return Err(format!(
            "Field 'guide_opacity' must be a number between zero and one, got {opacity}"
        ));
    }
    Ok((color, opacity))
}

fn read_switches(map: &Map<String, Value>) -> R<(bool, bool, bool)> {
    let show_labels = field_bool(map, "show_labels")?.unwrap_or(true);
    let show_safe_areas = field_bool(map, "show_safe_areas")?.unwrap_or(true);
    let tally_borders = field_bool(map, "tally_borders")?.unwrap_or(true);
    Ok((show_labels, show_safe_areas, tally_borders))
}

fn tiles_json(tiles: &[Tile]) -> Vec<Value> {
    tiles
        .iter()
        .map(|tile| tile.to_json(None, None, false))
        .collect()
}

/// The `status` action: the current multiview settings and the geometry of
/// the active layout.
fn status(map: &Map<String, Value>) -> R<Value> {
    reject_unknown_fields(map, "status", &STATUS_FIELDS)?;
    let layout = read_layout(map)?;
    if !LAYOUTS.contains(&layout.as_str()) {
        return Err(format!(
            "Unknown layout '{layout}'; expected one of {}",
            LAYOUTS.join(", ")
        ));
    }
    let (width, height) = read_canvas(map)?;
    let (show_labels, show_safe_areas, tally_borders) = read_switches(map)?;
    let tiles = layout_tiles(&layout, width, height)?;
    Ok(json!({
        "operation": "multiview_grid",
        "action": "status",
        "layout": layout,
        "width": width,
        "height": height,
        "show_labels": show_labels,
        "show_safe_areas": show_safe_areas,
        "tally_borders": tally_borders,
        "layouts": LAYOUTS.len(),
        "scene_tiles": tiles.iter().filter(|tile| tile.role == TileRole::Scene).count(),
        "tally": {
            "program": format!("#{:02X}{:02X}{:02X}", PROGRAM_BORDER[0], PROGRAM_BORDER[1], PROGRAM_BORDER[2]),
            "preview": format!("#{:02X}{:02X}{:02X}", PREVIEW_BORDER[0], PREVIEW_BORDER[1], PREVIEW_BORDER[2]),
            "inactive": format!("#{:02X}{:02X}{:02X}", INACTIVE_BORDER[0], INACTIVE_BORDER[1], INACTIVE_BORDER[2]),
        },
        "guides": {
            "action_safe": "90%",
            "title_safe": "80%",
            "center_cut": "4:3",
        },
        "tiles": tiles_json(&tiles),
    }))
}

/// The `layouts` action: every supported layout with its exact tile geometry
/// on the requested canvas.
fn layouts(map: &Map<String, Value>) -> R<Value> {
    reject_unknown_fields(map, "layouts", &LAYOUTS_FIELDS)?;
    let (width, height) = read_canvas(map)?;
    let mut reported = Vec::new();
    for name in LAYOUTS {
        let tiles = layout_tiles(name, width, height)?;
        reported.push(json!({
            "name": name,
            "description": layout_description(name),
            "tiles": tiles_json(&tiles),
            "scene_tiles": tiles.iter().filter(|tile| tile.role == TileRole::Scene).count(),
        }));
    }
    Ok(json!({
        "operation": "multiview_grid",
        "action": "layouts",
        "width": width,
        "height": height,
        "layouts": reported,
    }))
}

/// One scene descriptor of the render action.
struct Scene {
    content: SceneContent,
    label: Option<String>,
    tile: Option<usize>,
}

fn read_scenes(map: &Map<String, Value>, layout: &str, tiles: &[Tile]) -> R<Vec<Scene>> {
    let scenes = match map.get("scenes") {
        None => return Err("The render action needs a scenes array".into()),
        Some(Value::Null) => return Err("Field 'scenes' must not be null".into()),
        Some(value) => value
            .as_array()
            .ok_or("The scenes field must be an array of scene descriptors")?,
    };
    if scenes.is_empty() {
        return Err("The render action needs at least one scene".into());
    }
    let mut free_tiles = tiles
        .iter()
        .filter(|tile| tile.role == TileRole::Scene)
        .map(|tile| tile.index)
        .collect::<Vec<_>>();
    let mut assigned = Vec::new();
    for (position, scene) in scenes.iter().enumerate() {
        let descriptor = scene
            .as_object()
            .ok_or_else(|| format!("Scene {position} must be a JSON object"))?;
        for (key, value) in descriptor {
            if !matches!(
                key.as_str(),
                "source" | "label" | "color" | "pattern" | "tile" | "width" | "height"
            ) {
                return Err(format!(
                    "Scene {position}: unknown field '{key}'; expected source, label, color, pattern, tile, width or height"
                ));
            }
            if value.is_null() {
                return Err(format!("Scene {position}: field '{key}' must not be null"));
            }
        }
        let has = |key: &str| descriptor.contains_key(key);
        let kinds = ["source", "color", "pattern"]
            .iter()
            .filter(|key| has(key))
            .count();
        if kinds != 1 {
            return Err(format!(
                "Scene {position}: give exactly one of source, color or pattern"
            ));
        }
        let label = match descriptor.get("label") {
            None => None,
            Some(Value::String(text)) => {
                if text.trim().is_empty() {
                    return Err(format!("Scene {position}: label must not be empty"));
                }
                Some(text.clone())
            }
            Some(_) => return Err(format!("Scene {position}: label must be a string")),
        };
        let width = field_u32(descriptor, "width")?;
        let height = field_u32(descriptor, "height")?;
        if let Some(w) = width {
            if w == 0 || w > MAX_CANVAS_EDGE {
                return Err(format!(
                    "Scene {position}: width must be between 1 and {MAX_CANVAS_EDGE} pixels"
                ));
            }
        }
        if let Some(h) = height {
            if h == 0 || h > MAX_CANVAS_EDGE {
                return Err(format!(
                    "Scene {position}: height must be between 1 and {MAX_CANVAS_EDGE} pixels"
                ));
            }
        }
        let content = if has("source") {
            let path = descriptor["source"]
                .as_str()
                .ok_or_else(|| format!("Scene {position}: source must be a path"))?;
            if path.trim().is_empty() {
                return Err(format!("Scene {position}: source must not be empty"));
            }
            SceneContent::File {
                path: PathBuf::from(path),
                expected: match (width, height) {
                    (Some(width), Some(height)) => Some((width, height)),
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(format!(
                            "Scene {position}: width and height must be given together"
                        ))
                    }
                    (None, None) => None,
                },
            }
        } else if has("color") {
            if width.is_some() || height.is_some() {
                return Err(format!(
                    "Scene {position}: width and height only apply to source or pattern scenes"
                ));
            }
            let text = descriptor["color"]
                .as_str()
                .ok_or_else(|| format!("Scene {position}: color must be a #RRGGBB hex triplet"))?;
            if text.trim().is_empty() {
                return Err(format!("Scene {position}: color must not be empty"));
            }
            SceneContent::Solid {
                rgb: parse_color(text)?,
            }
        } else {
            let text = descriptor["pattern"]
                .as_str()
                .ok_or_else(|| format!("Scene {position}: pattern must be a name"))?;
            if text.trim().is_empty() {
                return Err(format!("Scene {position}: pattern must not be empty"));
            }
            let pattern = match text {
                "bars" => Pattern::Bars,
                "gradient" => Pattern::Gradient,
                other => {
                    return Err(format!(
                        "Scene {position}: unknown pattern '{other}'; expected bars or gradient"
                    ))
                }
            };
            let size = match (width, height) {
                (Some(width), Some(height)) => (width, height),
                (None, None) => (PATTERN_WIDTH, PATTERN_HEIGHT),
                _ => {
                    return Err(format!(
                        "Scene {position}: pattern width and height must be given together"
                    ))
                }
            };
            SceneContent::Pattern { pattern, size }
        };
        let tile = match descriptor.get("tile") {
            None => match free_tiles.first().copied() {
                Some(free) => {
                    free_tiles.remove(0);
                    free
                }
                None => {
                    return Err(format!(
                        "Scene {position}: the layout '{layout}' has no free scene tiles left"
                    ))
                }
            },
            Some(value) => {
                let raw = value
                    .as_u64()
                    .ok_or_else(|| format!("Scene {position}: tile must be a whole number"))?;
                let index = usize::try_from(raw).map_err(|_| {
                    format!(
                        "Scene {position}: tile index {raw} is out of range for layout '{layout}' (0..{})",
                        tiles.len() - 1
                    )
                })?;
                if index >= tiles.len() {
                    return Err(format!(
                        "Scene {position}: tile index {index} is out of range for layout '{layout}' (0..{})",
                        tiles.len() - 1
                    ));
                }
                if assigned.iter().any(|scene: &Scene| scene.tile == Some(index)) {
                    return Err(format!(
                        "Scene {position}: tile {index} is assigned twice"
                    ));
                }
                // An explicitly addressed tile leaves the free list.
                free_tiles.retain(|free| *free != index);
                index
            }
        };
        assigned.push(Scene { content, label, tile: Some(tile) });
    }
    Ok(assigned)
}

/// The label one tile of the render carries.
fn tile_label(tile: &Tile, scenes: &[Scene], position: Option<usize>) -> String {
    if let Some(scene_position) = position {
        if let Some(scene) = scenes.get(scene_position) {
            if let Some(label) = &scene.label {
                return label.clone();
            }
            return format!("Scene {}", scene_position + 1);
        }
    }
    match tile.role {
        TileRole::Preview => "PREVIEW".to_owned(),
        TileRole::Program => "PROGRAM".to_owned(),
        TileRole::Scene => "EMPTY".to_owned(),
    }
}

/// Write the composited canvas to `output` in the genuine format matching its
/// validated extension (`.png` or `.ppm`).
fn write_output(output: &str, canvas: &[u8], width: u32, height: u32) -> R<(PathBuf, usize, OutputFormat)> {
    let format = parse_output_format(output)?;
    let (absolute, bytes) = match format {
        OutputFormat::Png => write_png(output, canvas, width, height)?,
        OutputFormat::Ppm => write_ppm(output, canvas, width, height)?,
    };
    Ok((absolute, bytes, format))
}

/// Write the composited canvas to `output` as a genuine PNG with the
/// repository's own snapshot encoder, and return the absolute path and the
/// byte count.
fn write_png(output: &str, canvas: &[u8], width: u32, height: u32) -> R<(PathBuf, usize)> {
    if parse_output_format(output)? != OutputFormat::Png {
        return Err(format!(
            "Unsupported output format for '{output}': expected .png"
        ));
    }
    let pixels: Vec<u32> = canvas
        .chunks_exact(3)
        .map(|pixel| ((pixel[0] as u32) << 16) | ((pixel[1] as u32) << 8) | pixel[2] as u32)
        .collect();
    let png = crate::snapshot_png::encode(width as usize, height as usize, &pixels, &[]);
    verify_png_bytes(&png, width, height)?;
    let target = Path::new(output);
    fs::write(target, &png).map_err(|e| format!("{}: {e}", target.display()))?;
    let absolute = target
        .canonicalize()
        .map_err(|e| format!("{}: {e}", target.display()))?;
    Ok((absolute, png.len()))
}

/// Write the composited canvas to `output` as a genuine binary P6 PPM image
/// and return the absolute path and byte count.
fn write_ppm(output: &str, canvas: &[u8], width: u32, height: u32) -> R<(PathBuf, usize)> {
    if parse_output_format(output)? != OutputFormat::Ppm {
        return Err(format!(
            "Unsupported output format for '{output}': expected .ppm"
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or("The rendered PPM dimensions overflow")?;
    if canvas.len() != expected {
        return Err("The rendered PPM pixel buffer has the wrong length".into());
    }
    let header = format!("P6\n{width} {height}\n255\n");
    let mut ppm = Vec::with_capacity(header.len() + canvas.len());
    ppm.extend_from_slice(header.as_bytes());
    ppm.extend_from_slice(canvas);
    let target = Path::new(output);
    fs::write(target, &ppm).map_err(|e| format!("{}: {e}", target.display()))?;
    let absolute = target
        .canonicalize()
        .map_err(|e| format!("{}: {e}", target.display()))?;
    Ok((absolute, ppm.len()))
}

/// Prove the encoded bytes are a genuine PNG: the signature, an IHDR carrying
/// the requested dimensions, at least one IDAT and an IEND.
fn verify_png_bytes(png: &[u8], width: u32, height: u32) -> R<()> {
    if png.len() < 8 || png[..8] != PNG_SIGNATURE {
        return Err("the rendered PNG lost its signature".into());
    }
    let mut position = 8usize;
    let mut saw_ihdr = false;
    let mut saw_idat = false;
    let mut saw_iend = false;
    while position + 8 <= png.len() {
        let length = be_u32(&png[position..position + 4]) as usize;
        let kind = [png[position + 4], png[position + 5], png[position + 6], png[position + 7]];
        let data_end = position + 8 + length;
        if data_end + 4 > png.len() {
            return Err("the rendered PNG carries a truncated chunk".into());
        }
        match &kind {
            b"IHDR" => {
                if length != 13 {
                    return Err("the rendered PNG carries a malformed IHDR".into());
                }
                if be_u32(&png[position + 8..position + 12]) != width
                    || be_u32(&png[position + 12..position + 16]) != height
                {
                    return Err("the rendered PNG carries the wrong dimensions".into());
                }
                saw_ihdr = true;
            }
            b"IDAT" => saw_idat = true,
            b"IEND" => saw_iend = true,
            _ => {}
        }
        position = data_end + 4;
    }
    if !(saw_ihdr && saw_idat && saw_iend) {
        return Err("the rendered PNG is missing IHDR, IDAT or IEND".into());
    }
    Ok(())
}

/// The bounded CPU worker count discovered from the host topology.
fn worker_budget(items: usize) -> usize {
    if items <= 1 {
        return 1;
    }
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    cores.min(items).max(1)
}

/// Composite one disjoint tile into its own tight RGB buffer.
fn render_tile_buffer(
    tile: &Tile,
    frame: Option<&Frame>,
    label: &str,
    border_width: u32,
    tally_borders: bool,
    show_safe_areas: bool,
    show_labels: bool,
    guide_color: [u8; 3],
    guide_opacity: f64,
) -> Vec<u8> {
    let mut buf = vec![0u8; (tile.width as usize) * (tile.height as usize) * 3];
    let local = Tile {
        index: tile.index,
        role: tile.role,
        x: 0,
        y: 0,
        width: tile.width,
        height: tile.height,
    };
    fill_rect(&mut buf, tile.width, tile.height, 0, 0, tile.width, tile.height, EMPTY_TILE);
    if let Some(frame) = frame {
        blit_frame(&mut buf, tile.width, tile.height, frame, &local);
    }
    if tally_borders {
        let color = match tile.role {
            TileRole::Program => PROGRAM_BORDER,
            TileRole::Preview => PREVIEW_BORDER,
            TileRole::Scene => INACTIVE_BORDER,
        };
        let thickness = border_width
            .min(tile.width / 2)
            .min(tile.height / 2)
            .max(1);
        outline_rect(
            &mut buf,
            tile.width,
            tile.height,
            0,
            0,
            tile.width,
            tile.height,
            thickness,
            color,
        );
    }
    if show_safe_areas && tile.role != TileRole::Scene {
        draw_safe_guides(
            &mut buf,
            tile.width,
            tile.height,
            0,
            0,
            tile.width,
            tile.height,
            guide_color,
            guide_opacity,
        );
    }
    if show_labels {
        draw_label(&mut buf, tile.width, tile.height, &local, label);
    }
    buf
}

/// The `render` action: composite the multiview canvas and write it in the
/// validated output format (`.png` or `.ppm`).
fn render(map: &Map<String, Value>) -> R<Value> {
    reject_unknown_fields(map, "render", &RENDER_ALL_FIELDS)?;
    let layout = read_layout(map)?;
    if !LAYOUTS.contains(&layout.as_str()) {
        return Err(format!(
            "Unknown layout '{layout}'; expected one of {}",
            LAYOUTS.join(", ")
        ));
    }
    let (width, height) = read_canvas(map)?;
    let (show_labels, show_safe_areas, tally_borders) = read_switches(map)?;
    let border_width = field_u32(map, "border_width")?.unwrap_or(DEFAULT_BORDER_WIDTH);
    if border_width == 0 || border_width > 64 {
        return Err(format!(
            "Field 'border_width' must be between 1 and 64 pixels, got {border_width}"
        ));
    }
    let (guide_color, guide_opacity) = read_guides(map)?;
    let output = field_str(map, "output")?
        .ok_or("The render action needs an output path")?
        .to_owned();
    // Validate the output format before reading scenes or writing any bytes.
    let _ = parse_output_format(&output)?;
    let tiles = layout_tiles(&layout, width, height)?;
    let scenes = read_scenes(map, &layout, &tiles)?;

    // Decode all assigned scenes across the bounded multicore CPU pool with
    // deterministic error ordering.
    let workers = worker_budget(scenes.len());
    let loaded_scenes: Vec<R<Frame>> = if workers > 1 {
        let next = AtomicUsize::new(0);
        let slots: Vec<std::sync::Mutex<Option<R<Frame>>>> =
            (0..scenes.len()).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= scenes.len() {
                        break;
                    }
                    let res = scenes[idx].content.load();
                    *slots[idx].lock().unwrap() = Some(res);
                });
            }
        });
        slots
            .into_iter()
            .map(|slot| slot.into_inner().unwrap().unwrap())
            .collect()
    } else {
        scenes.iter().map(|scene| scene.content.load()).collect()
    };
    let mut frames = Vec::with_capacity(loaded_scenes.len());
    for result in loaded_scenes {
        frames.push(result?);
    }

    // Prepare per-tile metadata and composite disjoint tiles across the bounded
    // multicore CPU pool, then assemble deterministically into the canvas.
    let tile_plans: Vec<(Option<usize>, String, Option<String>)> = tiles
        .iter()
        .map(|tile| {
            let found = scenes
                .iter()
                .enumerate()
                .find(|(_, scene)| scene.tile == Some(tile.index));
            match found {
                Some((position, scene)) => (
                    Some(position),
                    tile_label(tile, &scenes, Some(position)),
                    Some(scene.content.description()),
                ),
                None => (None, tile_label(tile, &scenes, None), None),
            }
        })
        .collect();

    let tile_workers = worker_budget(tiles.len());
    let rendered_tiles: Vec<Vec<u8>> = if tile_workers > 1 {
        let next = AtomicUsize::new(0);
        let slots: Vec<std::sync::Mutex<Option<Vec<u8>>>> =
            (0..tiles.len()).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..tile_workers {
                scope.spawn(|| loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= tiles.len() {
                        break;
                    }
                    let tile = &tiles[idx];
                    let (scene_pos, ref label, _) = tile_plans[idx];
                    let frame = scene_pos.map(|pos| &frames[pos]);
                    let buf = render_tile_buffer(
                        tile,
                        frame,
                        label,
                        border_width,
                        tally_borders,
                        show_safe_areas,
                        show_labels,
                        guide_color,
                        guide_opacity,
                    );
                    *slots[idx].lock().unwrap() = Some(buf);
                });
            }
        });
        slots
            .into_iter()
            .map(|slot| slot.into_inner().unwrap().unwrap())
            .collect()
    } else {
        tiles
            .iter()
            .enumerate()
            .map(|(idx, tile)| {
                let (scene_pos, ref label, _) = tile_plans[idx];
                let frame = scene_pos.map(|pos| &frames[pos]);
                render_tile_buffer(
                    tile,
                    frame,
                    label,
                    border_width,
                    tally_borders,
                    show_safe_areas,
                    show_labels,
                    guide_color,
                    guide_opacity,
                )
            })
            .collect()
    };

    let mut canvas = vec![0u8; (width as usize) * (height as usize) * 3];
    fill_rect(&mut canvas, width, height, 0, 0, width, height, CANVAS_BACKGROUND);
    let mut tile_metadata = Vec::with_capacity(tiles.len());
    let mut rendered_scenes = 0usize;
    for (idx, tile) in tiles.iter().enumerate() {
        let tile_buf = &rendered_tiles[idx];
        let tile_row_bytes = tile.width as usize * 3;
        for row in 0..tile.height as usize {
            let src_start = row * tile_row_bytes;
            let dst_start = ((tile.y as usize + row) * width as usize + tile.x as usize) * 3;
            canvas[dst_start..dst_start + tile_row_bytes]
                .copy_from_slice(&tile_buf[src_start..src_start + tile_row_bytes]);
        }
        let (scene_pos, ref label, ref source) = tile_plans[idx];
        if scene_pos.is_some() {
            rendered_scenes += 1;
        }
        tile_metadata.push(tile.to_json(
            if show_labels { Some(label.as_str()) } else { None },
            source.as_deref(),
            scene_pos.is_none(),
        ));
    }
    let (absolute, bytes, format) = write_output(&output, &canvas, width, height)?;
    Ok(json!({
        "operation": "multiview_grid",
        "action": "render",
        "output": absolute.display().to_string(),
        "format": format.name(),
        "bytes": bytes,
        "width": width,
        "height": height,
        "layout": layout,
        "border_width": border_width,
        "show_labels": show_labels,
        "show_safe_areas": show_safe_areas,
        "tally_borders": tally_borders,
        "scenes": rendered_scenes,
        "scene_tiles": tiles.iter().filter(|tile| tile.role == TileRole::Scene).count(),
        "tiles": tile_metadata,
    }))
}

/// The `safe_areas` action: overlay the broadcast safe-area guides on one
/// real frame and write it in the validated output format (`.png` or `.ppm`).
fn safe_areas(map: &Map<String, Value>) -> R<Value> {
    reject_unknown_fields(map, "safe_areas", &SAFE_AREAS_FIELDS)?;
    let source = field_str(map, "source")?
        .ok_or("The safe_areas action needs a source image path")?
        .to_owned();
    let output = field_str(map, "output")?
        .ok_or("The safe_areas action needs an output path")?
        .to_owned();
    // Validate the output format before opening source files or writing bytes.
    let _ = parse_output_format(&output)?;
    let (guide_color, guide_opacity) = read_guides(map)?;
    let path = Path::new(&source);
    let frame = load_image_file(path, None)?;
    let (width, height) = (frame.width, frame.height);
    let mut canvas = frame.to_rgb();
    draw_safe_guides(
        &mut canvas,
        width,
        height,
        0,
        0,
        width,
        height,
        guide_color,
        guide_opacity,
    );
    let (absolute, bytes, format) = write_output(&output, &canvas, width, height)?;
    Ok(json!({
        "operation": "multiview_grid",
        "action": "safe_areas",
        "output": absolute.display().to_string(),
        "format": format.name(),
        "bytes": bytes,
        "width": width,
        "height": height,
        "source": path.display().to_string(),
        "guide_color": format!("#{:02X}{:02X}{:02X}", guide_color[0], guide_color[1], guide_color[2]),
        "guide_opacity": guide_opacity,
        "guides": safe_guide_geometry(width, height),
    }))
}

/// Run one multiview grid action.
///
/// The accepted actions are `status`, `layouts`, `render` and `safe_areas`.
/// Every action enforces its strict per-action field allowlist, rejects null or
/// blank values, validates output extensions before touching the filesystem,
/// and refuses unknown actions, invalid dimensions, out-of-range tile indices,
/// and missing source files with a clear error.
pub fn operation(input: &Value) -> R<Value> {
    let map = input
        .as_object()
        .ok_or("The multiview_grid input must be a JSON object")?;
    let action = parse_action(map)?;
    match action {
        "status" => status(map),
        "layouts" => layouts(map),
        "render" => render(map),
        "safe_areas" => safe_areas(map),
        other => Err(format!(
            "Unknown action '{other}'; expected one of status, layouts, render, safe_areas"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static SCRATCH: AtomicUsize = AtomicUsize::new(0);

    struct ScratchGuard(PathBuf);

    impl ScratchGuard {
        fn new(name: &str) -> Self {
            let directory = std::env::temp_dir()
                .join(format!("disc-library-multiview-{name}-{}", std::process::id()))
                .join(SCRATCH.fetch_add(1, Ordering::SeqCst).to_string());
            fs::create_dir_all(&directory).expect("the scratch directory is created");
            ScratchGuard(directory)
        }

        fn join<P: AsRef<Path>>(&self, path: P) -> PathBuf {
            self.0.join(path)
        }
    }

    impl Drop for ScratchGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn scratch_dir(name: &str) -> ScratchGuard {
        ScratchGuard::new(name)
    }

    fn solid_frame(width: u32, height: u32, rgb: [u8; 3]) -> Frame {
        let mut rgba = vec![0u8; (width * height) as usize * 4];
        for pixel in rgba.chunks_exact_mut(4) {
            pixel[..3].copy_from_slice(&rgb);
            pixel[3] = 255;
        }
        Frame { width, height, rgba }
    }

    #[test]
    fn every_layout_tiles_its_canvas_exactly() {
        for (width, height) in [(1920u32, 1080u32), (1280, 720), (1001, 577), (64, 64), (16384, 9)] {
            for name in LAYOUTS {
                let tiles = layout_tiles(name, width, height).expect("the layout tiles");
                let mut area = 0u64;
                let mut indices = Vec::new();
                for tile in &tiles {
                    assert!(tile.x + tile.width <= width, "{name}: the tile leaves the canvas");
                    assert!(tile.y + tile.height <= height, "{name}: the tile leaves the canvas");
                    area += tile.width as u64 * tile.height as u64;
                    indices.push(tile.index);
                }
                assert_eq!(area, width as u64 * height as u64, "{name}: the tiles do not cover the canvas at {width}x{height}");
                indices.sort_unstable();
                indices.dedup();
                assert_eq!(indices.len(), tiles.len(), "{name}: the tile indices repeat");
                assert_eq!(indices[0], 0, "{name}: the tile indices do not start at zero");
                for (position, index) in indices.iter().enumerate() {
                    assert_eq!(*index, position, "{name}: the tile indices are not dense");
                }
                match name {
                    "2x2" => assert_eq!(tiles.len(), 4),
                    "3x3" => assert_eq!(tiles.len(), 9),
                    "4x4" => assert_eq!(tiles.len(), 16),
                    "24_scenes" => assert_eq!(tiles.len(), 24),
                    _ => {
                        assert_eq!(tiles.len(), 10, "{name}: the layout carries ten tiles");
                        assert_eq!(
                            tiles.iter().filter(|tile| tile.role == TileRole::Preview).count(),
                            1
                        );
                        assert_eq!(
                            tiles.iter().filter(|tile| tile.role == TileRole::Program).count(),
                            1
                        );
                        assert_eq!(
                            tiles.iter().filter(|tile| tile.role == TileRole::Scene).count(),
                            8
                        );
                    }
                }
            }
        }
        assert!(layout_tiles("2x2", 0, 1080).is_err());
        assert!(layout_tiles("2x2", 1920, 0).is_err());
        assert!(layout_tiles("2x2", 20000, 1080).is_err());
        assert!(layout_tiles("5x5", 1920, 1080).is_err());
    }

    #[test]
    fn the_inflate_decoder_reads_every_block_type() {
        // Four streams produced by a real deflate encoder: a stored block,
        // a text block, a dynamic block over incompressible bytes and a
        // dynamic block that carries long back references.
        let stored = "The quick brown fox jumps over the lazy dog. ".repeat(3);
        let text = "multiview grid scene labels and tally borders".repeat(6);
        let mut dynamic: Vec<u8> = Vec::new();
        for _ in 0..5 {
            dynamic.extend(0..=255u8);
        }
        dynamic.extend(std::iter::repeat(0u8).take(100));
        let mut matches: Vec<u8> = Vec::new();
        for _ in 0..200 {
            matches.extend_from_slice(b"ABCDEFGHIJ");
        }
        matches.extend(std::iter::repeat(0xFFu8).take(300));
        for _ in 0..50 {
            matches.extend_from_slice(b"KLMNOPQRST");
        }
        let cases: Vec<(Vec<u8>, Vec<u8>)> = vec![
            (
                hex("780101870078ff54686520717569636b2062726f776e20666f78206a756d7073206f76657220746865206c617a7920646f672e2054686520717569636b2062726f776e20666f78206a756d7073206f76657220746865206c617a7920646f672e2054686520717569636b2062726f776e20666f78206a756d7073206f76657220746865206c617a7920646f672e20f93c3076"),
                stored.into_bytes(),
            ),
            (
                hex("789ccb2dcd29c92ccb4c2d57482fca4c51284e4ecd4b55c8494c4acd295648cc4b512849ccc9a95448ca2f4a492d2ace1dee8a015c55668b"),
                text.into_bytes(),
            ),
            (
                hex("78da6360646266616563e7e0e4e2e6e1e5e3171014121611151397909492969195935750545256515553d7d0d4d2d6d1d5d33730343236313533b7b0b4b2b6b1b5b37770747276717573f7f0f4f2f6f1f5f30f080c0a0e090d0b8f888c8a8e898d8b4f484c4a4e494d4bcfc8cccacec9cdcb2f282c2a2e292d2bafa8acaaaea9adab6f686c6a6e696d6befe8eceaeee9edeb9f3071d2e42953a74d9f3173d6ec3973e7cd5fb070d1e2254b972d5fb172d5ea356bd7addfb071d3e62d5bb76ddfb173d7ee3d7bf7ed3f70f0d0e123478f1d3f71f2d4e93367cf9dbf70f1d2e52b57af5dbf71f3d6ed3b77efdd7ff0f0d1e3274f9f3d7ff1f2d5eb376fdfbdfff0f1d3e72f5fbf7dfff1f3d7ef3f7ffffd6718f5ffa8ff47fd3f72fd4f070000c5ab7d9f"),
                dynamic,
            ),
            (
                hex("78da73747276717573f7f0f4721c658db24659a3ac51d6286b94354459ff4701d1c0dbc7d7cf3f20302838649435525800e272e540"),
                matches,
            ),
        ];
        for (compressed, expected) in &cases {
            let decoded = inflate_zlib(compressed).expect("the zlib stream inflates");
            assert_eq!(&decoded, expected, "the decoded bytes differ");
        }
        // A corrupt Adler-32 is caught.
        let mut corrupt = hex("789ccb2dcd29c92ccb4c2d57482fca4c51284e4ecd4b55c8494c4acd295648cc4b512849ccc9a95448ca2f4a492d2ace1dee8a015c55668b");
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xFF;
        assert!(inflate_zlib(&corrupt).is_err());
    }

    #[test]
    fn the_png_round_trip_is_exact() {
        let width = 37u32;
        let height = 11u32;
        let frame = solid_frame(width, height, [0x20, 0x80, 0xE0]);
        let rgb = frame.to_rgb();
        let pixels: Vec<u32> = rgb
            .chunks_exact(3)
            .map(|pixel| ((pixel[0] as u32) << 16) | ((pixel[1] as u32) << 8) | pixel[2] as u32)
            .collect();
        let png = crate::snapshot_png::encode(width as usize, height as usize, &pixels, &[]);
        let directory = scratch_dir("round-trip");
        let path = directory.join("frame.png");
        fs::write(&path, &png).expect("the PNG is written");
        let decoded = decode_png_file(&path).expect("the PNG decodes");
        assert_eq!(decoded, frame);
        // A file that is not a PNG is refused with a real error.
        fs::write(directory.join("broken.png"), b"not a png at all").expect("the file is written");
        let error = decode_png_file(&directory.join("broken.png")).unwrap_err();
        assert!(error.contains("not a PNG file"), "{error}");
    }

    #[test]
    fn the_bmp_decoder_reads_both_depths() {
        // A 24-bit bottom-up BMP with two pixels: blue and green.
        let mut bmp = Vec::new();
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&[0, 0, 0, 0]); // file size, unused here
        bmp.extend_from_slice(&[0, 0, 0, 0]); // reserved
        bmp.extend_from_slice(&54u32.to_le_bytes()); // pixel data offset
        bmp.extend_from_slice(&40u32.to_le_bytes()); // header size
        bmp.extend_from_slice(&2u32.to_le_bytes()); // width
        bmp.extend_from_slice(&1u32.to_le_bytes()); // height
        bmp.extend_from_slice(&1u16.to_le_bytes()); // planes
        bmp.extend_from_slice(&24u16.to_le_bytes()); // bits per pixel
        bmp.extend_from_slice(&0u32.to_le_bytes()); // compression
        bmp.extend_from_slice(&[0, 0, 0, 0]); // image size
        bmp.extend_from_slice(&[0, 0, 0, 0]); // x per metre
        bmp.extend_from_slice(&[0, 0, 0, 0]); // y per metre
        bmp.extend_from_slice(&[0, 0, 0, 0]); // colours used
        bmp.extend_from_slice(&[0, 0, 0, 0]); // colours important
        // Bottom row (the only row) is green then blue in BGR order, padded
        // to the four byte row boundary.
        bmp.extend_from_slice(&[0x00, 0x80, 0x00]); // green pixel
        bmp.extend_from_slice(&[0xFF, 0x00, 0x00]); // blue pixel
        bmp.extend_from_slice(&[0x00, 0x00]); // row padding
        let path = Path::new("/does/not/matter.bmp");
        let frame = decode_bmp(&bmp, path).expect("the BMP decodes");
        assert_eq!((frame.width, frame.height), (2, 1));
        assert_eq!(&frame.rgba[0..4], &[0x00, 0x80, 0x00, 0xFF]);
        assert_eq!(&frame.rgba[4..8], &[0x00, 0x00, 0xFF, 0xFF]);
        // A 32-bit BMP with the default BGRA masks.
        let mut wide = Vec::new();
        wide.extend_from_slice(b"BM");
        wide.extend_from_slice(&[0, 0, 0, 0]);
        wide.extend_from_slice(&[0, 0, 0, 0]);
        wide.extend_from_slice(&54u32.to_le_bytes());
        wide.extend_from_slice(&40u32.to_le_bytes());
        wide.extend_from_slice(&1u32.to_le_bytes());
        wide.extend_from_slice(&1u32.to_le_bytes());
        wide.extend_from_slice(&1u16.to_le_bytes());
        wide.extend_from_slice(&32u16.to_le_bytes());
        wide.extend_from_slice(&0u32.to_le_bytes());
        wide.extend_from_slice(&[0, 0, 0, 0]);
        wide.extend_from_slice(&[0, 0, 0, 0]);
        wide.extend_from_slice(&[0, 0, 0, 0]);
        wide.extend_from_slice(&[0, 0, 0, 0]);
        wide.extend_from_slice(&[0, 0, 0, 0]);
        wide.extend_from_slice(&[0xE5, 0x39, 0xE5, 0x80]); // BGR A: red 229, alpha 128
        let frame = decode_bmp(&wide, path).expect("the 32-bit BMP decodes");
        assert_eq!(frame.rgba[0], 0xE5);
        assert_eq!(frame.rgba[1], 0x39);
        assert_eq!(frame.rgba[2], 0xE5);
        assert_eq!(frame.rgba[3], 0x80);
    }

    #[test]
    fn the_font_and_the_label_render() {
        assert!(glyph_for('A').is_some());
        assert!(glyph_for('a').is_some());
        assert!(glyph_for('9').is_some());
        assert!(glyph_for('#').is_some());
        assert!(glyph_for('\u{1F600}').is_none());
        let mut canvas = vec![0x21u8; 64 * 48 * 3];
        draw_text(&mut canvas, 64, 48, 0, 0, "A", 1, [255, 255, 255]);
        assert!(
            canvas.chunks_exact(3).any(|pixel| pixel == [255, 255, 255]),
            "the glyph draws"
        );
        let tile = Tile {
            index: 0,
            role: TileRole::Scene,
            x: 0,
            y: 0,
            width: 64,
            height: 32,
        };
        draw_label(&mut canvas, 64, 48, &tile, "Scene 1");
        // The pill darkens the tile below the tile fill and the white label
        // text survives on top of it.
        assert!(
            canvas.chunks_exact(3).any(|pixel| pixel[0] < 30),
            "the pill darkens the tile"
        );
        assert!(
            canvas.chunks_exact(3).any(|pixel| pixel == [255, 255, 255]),
            "the label text survives"
        );
    }

    #[test]
    fn the_color_parser_is_strict() {
        assert_eq!(parse_color("#E53935").unwrap(), [0xE5, 0x39, 0x35]);
        assert_eq!(parse_color("#43a047").unwrap(), [0x43, 0xA0, 0x47]);
        assert!(parse_color("E53935").is_err());
        assert!(parse_color("#E5393").is_err());
        assert!(parse_color("#E5393535").is_err());
        assert!(parse_color("#GGHHII").is_err());
    }

    #[test]
    fn the_operation_refuses_bad_input() {
        let error = operation(&json!({"action": "explode"})).unwrap_err();
        assert!(error.contains("Unknown action 'explode'"), "{error}");
        let error = operation(&json!({"action": "status", "bogus": 1})).unwrap_err();
        assert!(error.contains("Unknown field 'bogus'"), "{error}");
        let error = operation(&json!({})).unwrap_err();
        assert!(error.contains("Missing action"), "{error}");
        let error = operation(&json!({"action": "layouts", "width": 0})).unwrap_err();
        assert!(error.contains("canvas width"), "{error}");
        let directory = scratch_dir("scenes");
        let error = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 32,
            "scenes": [{"source": "missing.png"}],
            "output": directory.join("out.png").to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(error.contains("Scene file not found"), "{error}");
        let error = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 32,
            "scenes": [{"tile": 9, "color": "#FF0000"}],
            "output": directory.join("out.png").to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(error.contains("out of range"), "{error}");
        let error = operation(&json!({
            "action": "render",
            "layout": "8_horizontal_top",
            "width": 640,
            "height": 360,
            "scenes": [
                {"tile": 2, "color": "#FF0000"},
                {"tile": 2, "color": "#00FF00"},
            ],
            "output": directory.join("out.png").to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(error.contains("assigned twice"), "{error}");
        let error = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 32,
            "scenes": [],
            "output": directory.join("out.png").to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(error.contains("at least one scene"), "{error}");
        let error = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 32,
            "scenes": [{"color": "#FF00"}],
            "output": directory.join("out.png").to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(error.contains("#RRGGBB"), "{error}");
        let error = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 32,
            "scenes": [{"color": "#FF0000"}],
            "border_width": 0,
            "output": directory.join("out.png").to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(error.contains("border_width"), "{error}");
        let error = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 32,
            "scenes": [{"color": "#FF0000"}],
        }))
        .unwrap_err();
        assert!(error.contains("output path"), "{error}");
        let error = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 32,
            "scenes": [{"source": "a.png", "color": "#FF0000"}],
            "output": directory.join("out.png").to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(error.contains("exactly one"), "{error}");
        let error = operation(&json!({
            "action": "safe_areas",
            "source": directory.join("missing.png").to_str().unwrap(),
            "output": directory.join("out.png").to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(error.contains("Scene file not found"), "{error}");
    }

    #[test]
    fn the_render_composites_real_pixels() {
        let directory = scratch_dir("render");
        let output = directory.join("multiview.png");
        let scenes: Vec<Value> = [
            ("#E53935", "Red"),
            ("#43A047", "Green"),
            ("#1E88E5", "Blue"),
            ("#FDD835", "Yellow"),
        ]
        .iter()
        .map(|(color, label)| json!({"color": color, "label": label}))
        .collect();
        let result = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 128,
            "height": 64,
            "scenes": scenes,
            "output": output.to_str().unwrap(),
        }))
        .expect("the render succeeds");
        assert_eq!(result["action"], "render");
        assert_eq!(result["width"], 128);
        assert_eq!(result["height"], 64);
        assert_eq!(result["scenes"], 4);
        let bytes = fs::read(&output).expect("the output exists");
        assert_eq!(&bytes[..8], &PNG_SIGNATURE);
        let frame = decode_png_file(&output).expect("the output decodes");
        assert_eq!((frame.width, frame.height), (128, 64));
        // The four scene tiles carry their scene colours above the label
        // pills, which sit at the bottom left of every tile.
        let pixel = |x: u32, y: u32| {
            let offset = (y * 128 + x) as usize * 4;
            [frame.rgba[offset], frame.rgba[offset + 1], frame.rgba[offset + 2]]
        };
        assert_eq!(pixel(48, 8), [0xE5, 0x39, 0x35]);
        assert_eq!(pixel(112, 8), [0x43, 0xA0, 0x47]);
        assert_eq!(pixel(48, 40), [0x1E, 0x88, 0xE5]);
        assert_eq!(pixel(112, 40), [0xFD, 0xD8, 0x35]);
        // The neutral inactive borders sit on the tile edges.
        assert_eq!(pixel(1, 32), INACTIVE_BORDER);
        // The label pill darkens the bottom left of a tile.
        assert!(pixel(6, 58)[0] < 60, "the label pill draws");
    }

    #[test]
    fn the_safe_areas_action_overlays_the_guides() {
        let directory = scratch_dir("safe-areas");
        let source = directory.join("frame.ppm");
        // A real P6 PPM frame in the product blue.
        let mut ppm = b"P6\n32 16\n255\n".to_vec();
        for _ in 0..32 * 16 {
            ppm.extend_from_slice(&[0x30, 0x3F, 0x9F]);
        }
        fs::write(&source, &ppm).expect("the PPM is written");
        let output = directory.join("guided.png");
        let result = operation(&json!({
            "action": "safe_areas",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
        }))
        .expect("the safe_areas action succeeds");
        assert_eq!(result["width"], 32);
        assert_eq!(result["height"], 16);
        let frame = decode_png_file(&output).expect("the output decodes");
        let pixel = |x: u32, y: u32| {
            let offset = (y * 32 + x) as usize * 4;
            [frame.rgba[offset], frame.rgba[offset + 1], frame.rgba[offset + 2]]
        };
        // The centre stays the product blue: no guide crosses it.
        assert_eq!(pixel(16, 8), [0x30, 0x3F, 0x9F]);
        // The action-safe outline at five percent is bright white.
        let action = pixel(2, 2);
        assert!(action[0] > 180 && action[1] > 180 && action[2] > 180, "{action:?}");
        // The 4:3 centre-cut lines sit at a quarter and three quarters of the
        // width: on a 32 pixel wide frame that is columns five and six.
        let cut = pixel(6, 8);
        assert!(cut[0] > 180, "{cut:?}");
    }

    #[test]
    fn output_extension_validation_refuses_spoofing_and_supports_genuine_ppm() {
        let directory = scratch_dir("output-format");
        let source = directory.join("source.ppm");
        let mut ppm = b"P6\n16 8\n255\n".to_vec();
        for _ in 0..16 * 8 {
            ppm.extend_from_slice(&[0x10, 0x80, 0xC0]);
        }
        fs::write(&source, &ppm).expect("the source PPM is written");

        // Unsupported and missing extensions are refused before any file is created.
        for bad_name in [
            "spoof.mp4",
            "spoof.jpg",
            "spoof.bmp",
            "spoof.xyz",
            "noext",
            "trailingdot.",
            ".png",
        ] {
            let bad_path = directory.join(bad_name);
            let err_render = operation(&json!({
                "action": "render",
                "layout": "2x2",
                "width": 32,
                "height": 16,
                "scenes": [{"color": "#FF0000"}],
                "output": bad_path.to_str().unwrap(),
            }))
            .unwrap_err();
            assert!(
                err_render.contains("Unsupported output format"),
                "{bad_name}: {err_render}"
            );
            assert!(!bad_path.exists(), "render created file for {bad_name}");

            let err_safe = operation(&json!({
                "action": "safe_areas",
                "source": source.to_str().unwrap(),
                "output": bad_path.to_str().unwrap(),
            }))
            .unwrap_err();
            assert!(
                err_safe.contains("Unsupported output format"),
                "{bad_name}: {err_safe}"
            );
            assert!(!bad_path.exists(), "safe_areas created file for {bad_name}");

            let err_png = write_png(bad_path.to_str().unwrap(), &[0u8; 12], 2, 2).unwrap_err();
            assert!(
                err_png.contains("Unsupported output format"),
                "write_png {bad_name}: {err_png}"
            );
            assert!(!bad_path.exists(), "write_png created file for {bad_name}");
        }

        // Genuine .ppm output writes a real P6 PPM file that decodes cleanly.
        let render_ppm = directory.join("grid.ppm");
        let rendered = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 32,
            "height": 16,
            "show_labels": false,
            "tally_borders": false,
            "scenes": [{"color": "#112233"}],
            "output": render_ppm.to_str().unwrap(),
        }))
        .expect("render writes genuine PPM");
        assert_eq!(rendered["format"], "ppm");
        let raw_ppm = fs::read(&render_ppm).expect("grid.ppm exists");
        assert!(raw_ppm.starts_with(b"P6\n32 16\n255\n"));
        assert_ne!(&raw_ppm[..8], &PNG_SIGNATURE);
        let decoded_grid = read_ppm(&render_ppm).expect("grid.ppm decodes as P6 PPM");
        assert_eq!((decoded_grid.width, decoded_grid.height), (32, 16));
        let center = (4 * 32 + 8) * 4;
        assert_eq!(&decoded_grid.rgba[center..center + 3], &[0x11, 0x22, 0x33]);

        let safe_ppm = directory.join("guided.ppm");
        let safe_res = operation(&json!({
            "action": "safe_areas",
            "source": source.to_str().unwrap(),
            "output": safe_ppm.to_str().unwrap(),
        }))
        .expect("safe_areas writes genuine PPM");
        assert_eq!(safe_res["format"], "ppm");
        let decoded_safe = read_ppm(&safe_ppm).expect("guided.ppm decodes as P6 PPM");
        assert_eq!((decoded_safe.width, decoded_safe.height), (16, 8));
    }

    #[test]
    fn null_and_blank_fields_and_invalid_defaults_are_refused() {
        for bad in [
            json!({"action": null}),
            json!({"action": ""}),
            json!({"action": "   "}),
            json!({"action": "status", "layout": null}),
            json!({"action": "status", "layout": ""}),
            json!({"action": "status", "width": null}),
            json!({"action": "status", "height": null}),
            json!({"action": "status", "show_labels": null}),
            json!({"action": "status", "show_safe_areas": null}),
            json!({"action": "status", "tally_borders": null}),
            json!({"action": "layouts", "layout": "2x2"}),
            json!({"action": "safe_areas", "source": "a.ppm", "output": "b.png", "width": 64}),
            json!({"action": "safe_areas", "source": "   ", "output": "b.png"}),
            json!({"action": "safe_areas", "source": "a.ppm", "output": "   "}),
            json!({"action": "safe_areas", "source": "a.ppm", "output": "b.png", "guide_color": null}),
            json!({"action": "safe_areas", "source": "a.ppm", "output": "b.png", "guide_opacity": null}),
            json!({"action": "render", "scenes": [{"color": "#FF0000", "label": null}], "output": "b.png"}),
            json!({"action": "render", "scenes": [{"color": "#FF0000", "label": "   "}], "output": "b.png"}),
            json!({"action": "render", "scenes": [{"color": "#FF0000", "source": null}], "output": "b.png"}),
            json!({"action": "render", "scenes": [{"pattern": "bars", "width": 0, "height": 10}], "output": "b.png"}),
            json!({"action": "render", "scenes": [{"color": "#FF0000", "tile": null}], "output": "b.png"}),
            json!({"action": "render", "scenes": [{"color": "#FF0000"}], "output": "b.png", "border_width": null}),
        ] {
            assert!(operation(&bad).is_err(), "{bad} should fail");
        }
        assert!(validate_defaults(json!({"layout": "2x2", "width": 640, "height": 360}).as_object().unwrap()).is_ok());
        assert!(validate_defaults(json!({"bogus": 1}).as_object().unwrap()).is_err());
        assert!(validate_defaults(json!({"scenes": []}).as_object().unwrap()).is_err());
        assert!(validate_defaults(json!({"layout": null}).as_object().unwrap()).is_err());
        assert!(validate_defaults(json!({"width": 20000}).as_object().unwrap()).is_err());
        assert!(validate_canvas_edge("multiview.width", 1920).is_ok());
        assert!(validate_canvas_edge("multiview.width", 0).is_err());
        assert!(validate_canvas_edge("multiview.height", 20000).is_err());
    }

    fn hex(text: &str) -> Vec<u8> {
        (0..text.len() / 2)
            .map(|index| u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).unwrap())
            .collect()
    }
}