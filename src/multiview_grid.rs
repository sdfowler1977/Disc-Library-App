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
//! module's own codecs is used.

use serde_json::{json, Map, Value};
use std::fs::{self, File, OpenOptions};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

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
/// The maximum pixels a single scene frame (pattern or source image) may carry (DCI 8K 8192×4320).
pub const MAX_SCENE_PIXELS: u64 = 8192 * 4320;
/// The maximum pixels a single canvas or safe-area frame may carry (64 MiPx, 8192×8192).
pub const MAX_SAFE_AREA_PIXELS: u64 = 8192 * 8192;
/// The maximum pixels any single frame may carry when the R16 memory budget
/// is unbounded (YOLO mode lifts every software memory ceiling): the largest
/// canvas this compositor can address, 16384×16384.
pub const MAX_CONTAINER_PIXELS: u64 = 16384 * 16384;
/// The default Standard-mode working-set memory ceiling for one multiview operation (512 MiB).
pub const DEFAULT_MULTIVIEW_BUDGET_BYTES: u64 = 512 << 20;
/// The unbounded budget ceiling the R16 YOLO mode publishes for every
/// software memory cap — the bin-only memory_budget module's
/// `UNBOUNDED_CEILING`, mirrored here because this module compiles into the
/// library independently of that module.
const UNBOUNDED_BUDGET_BYTES: u64 = u64::MAX;
/// The size of a pattern frame when a descriptor does not name one.
const PATTERN_WIDTH: u32 = 640;
const PATTERN_HEIGHT: u32 = 360;

static TEMP_OUTPUT_SEQ: AtomicU64 = AtomicU64::new(0);

/// Fallibly allocate a zero-initialized byte buffer without aborting the process on OOM.
fn try_alloc_zeroed(len: usize, label: &str) -> R<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| {
        format!(
            "Memory allocation of {len} bytes failed for {label}; reduce dimensions or raise memory budget"
        )
    })?;
    buf.resize(len, 0u8);
    Ok(buf)
}

/// Reserve additional capacity in a growable byte buffer without aborting on OOM.
fn try_grow(buf: &mut Vec<u8>, additional: usize, label: &str) -> R<()> {
    if buf.capacity().saturating_sub(buf.len()) < additional {
        buf.try_reserve(additional).map_err(|_| {
            format!(
                "Memory allocation of {additional} bytes failed for {label}; reduce dimensions or raise memory budget"
            )
        })?;
    }
    Ok(())
}

/// Compute the default host-aware R16 Standard-mode budget when called directly
/// without an explicit engine budget policy.
fn default_operation_budget_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = fs::read_to_string("/proc/meminfo") {
            let mut total_kb: Option<u64> = None;
            let mut avail_kb: Option<u64> = None;
            for line in text.lines() {
                if total_kb.is_none() {
                    if let Some(rest) = line.strip_prefix("MemTotal:") {
                        total_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok());
                    }
                }
                if avail_kb.is_none() {
                    if let Some(rest) = line.strip_prefix("MemAvailable:") {
                        avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok());
                    }
                }
                if total_kb.is_some() && avail_kb.is_some() {
                    break;
                }
            }
            if let Some(total) = total_kb.map(|kb| kb.saturating_mul(1024)) {
                if total > 0 {
                    let standard_half = total / 2;
                    let avail = avail_kb
                        .map(|kb| kb.saturating_mul(1024))
                        .unwrap_or(standard_half);
                    return DEFAULT_MULTIVIEW_BUDGET_BYTES
                        .min(standard_half)
                        .min(avail.max(1 << 20));
                }
            }
        }
    }
    DEFAULT_MULTIVIEW_BUDGET_BYTES
}

fn validate_pixel_budget(
    width: u32,
    height: u32,
    max_pixels: u64,
    subject: &str,
) -> R<u64> {
    let pixels = u64::from(width) * u64::from(height);
    if pixels > max_pixels {
        return Err(format!(
            "{subject} dimensions {width}x{height} ({pixels} pixels) exceed maximum budget of {max_pixels} pixels"
        ));
    }
    Ok(pixels)
}

/// The pixel cap one frame may carry under an R16 memory budget: the bounded
/// safety cap in Standard and Performance mode, and the container maximum in
/// YOLO mode, where every software memory ceiling is lifted.
fn pixel_cap(bounded: u64, budget_bytes: u64) -> u64 {
    if budget_bytes == UNBOUNDED_BUDGET_BYTES {
        MAX_CONTAINER_PIXELS
    } else {
        bounded
    }
}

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
    /// The frame as opaque red, green and blue pixels over black.
    fn to_rgb(&self) -> R<Vec<u8>> {
        let len = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or("Frame dimensions overflow RGB buffer")?;
        let mut rgb = try_alloc_zeroed(len, "RGB frame conversion")?;
        for (pixel, out) in self.rgba.chunks_exact(4).zip(rgb.chunks_exact_mut(3)) {
            let alpha = pixel[3] as u32;
            for channel in 0..3 {
                out[channel] = (pixel[channel] as u32 * alpha / 255) as u8;
            }
        }
        Ok(rgb)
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
    fn load(&self, max_pixels: u64, budget_bytes: u64) -> R<Frame> {
        match self {
            SceneContent::File { path, expected } => {
                load_image_file_bounded(path, *expected, max_pixels, budget_bytes)
            }
            SceneContent::Solid { rgb } => {
                let width = 64u32;
                let height = 36u32;
                let mut rgba = try_alloc_zeroed((width * height) as usize * 4, "solid scene")?;
                for pixel in rgba.chunks_exact_mut(4) {
                    pixel[..3].copy_from_slice(rgb);
                    pixel[3] = 255;
                }
                Ok(Frame { width, height, rgba })
            }
            SceneContent::Pattern { pattern, size } => {
                let pixels = validate_pixel_budget(size.0, size.1, max_pixels, "Pattern scene")?;
                let bytes = pixels.saturating_mul(4);
                if bytes > budget_bytes {
                    return Err(format!(
                        "Pattern scene {}x{} requires {bytes} bytes, exceeding memory budget of {budget_bytes} bytes",
                        size.0, size.1
                    ));
                }
                pattern_frame(*pattern, size.0, size.1)
            }
        }
    }

    fn known_rgba_bytes(&self) -> u64 {
        match self {
            SceneContent::Solid { .. } => 64 * 36 * 4,
            SceneContent::Pattern { size, .. } => u64::from(size.0) * u64::from(size.1) * 4,
            SceneContent::File { expected: Some((w, h)), .. } => u64::from(*w) * u64::from(*h) * 4,
            SceneContent::File { expected: None, .. } => 0,
        }
    }

    fn source_path(&self) -> Option<&Path> {
        match self {
            SceneContent::File { path, .. } => Some(path.as_path()),
            _ => None,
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

/// The CRC-32 of a PNG chunk type and payload.
fn crc32_chunk(kind: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in kind.iter().chain(data.iter()) {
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

fn try_read_file_bounded(path: &Path, max_bytes: u64) -> R<Vec<u8>> {
    let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = meta.len();
    if len > max_bytes {
        return Err(format!(
            "{}: file size ({len} bytes) exceeds maximum input budget ({max_bytes} bytes)",
            path.display()
        ));
    }
    let cap = usize::try_from(len)
        .map_err(|_| format!("{}: file size overflows addressable memory", path.display()))?;
    let mut buf = try_alloc_zeroed(cap, "image file")?;
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    file.read_exact(&mut buf)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if file.read(&mut [0]).map_err(|e| format!("{}: {e}", path.display()))? != 0 {
        return Err(format!("{}: file changed during image read", path.display()));
    }
    Ok(buf)
}

/// Read a real PNG file into a frame.
pub fn decode_png_file(path: &Path) -> R<Frame> {
    let budget = default_operation_budget_bytes();
    let bytes = try_read_file_bounded(path, budget)?;
    decode_png_bounded(&bytes, path, MAX_SAFE_AREA_PIXELS, budget)
}

fn png_pixel_size(color: u8, depth: u8, path: &Path) -> R<usize> {
    let channels = match color {
        0 | 3 => 1usize,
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
        8 => 1usize,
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
    Ok(channels * bytes_per_sample)
}

/// Size all IDAT chunks, including those beyond the probe prefix, without
/// allocating their payloads. Repeat against the bytes actually decoded.
fn png_idat_len(mut input: impl Read + Seek, file_len: u64) -> R<u64> {
    let mut offset = PNG_SIGNATURE.len() as u64;
    let mut total = 0u64;
    while file_len.saturating_sub(offset) >= 12 {
        let mut header = [0u8; 8];
        input.seek(SeekFrom::Start(offset))
            .and_then(|_| input.read_exact(&mut header))
            .map_err(|e| format!("PNG chunk header: {e}"))?;
        let length = u64::from(be_u32(&header[..4]));
        if length > file_len - offset - 12 {
            return Err("Truncated PNG chunk".into());
        }
        match &header[4..] {
            b"IDAT" => total += length,
            b"IEND" => return Ok(total),
            _ => {}
        }
        offset += length + 12;
    }
    Err("The PNG has no IEND chunk".into())
}

/// Reserve the input file, compressed stream, scanlines, defiltered samples
/// and returned frame. The raw scanlines are released before RGBA expansion.
fn png_working_bytes(
    pixels: u64, pixel_size: usize, expected_raw_len: usize, file_len: u64, idat_len: u64,
) -> u64 {
    file_len
        .saturating_add(idat_len)
        .saturating_add(pixels.saturating_mul(4))
        .saturating_add(expected_raw_len as u64)
        .saturating_add(pixels.saturating_mul(pixel_size as u64))
}

/// Compare samples at their original precision, before 16-bit channels are
/// reduced for the display frame. Legacy short keys contain one byte per
/// channel. Some older 8-bit writers also left-justified or repeated all
/// channels; recognize those encodings only for out-of-range keys.
fn transparency_matches(key: &[u8], depth: u8, pixel: &[u8]) -> bool {
    let channels = pixel.len() / usize::from(depth / 8);
    if depth == 8 && key.len() == channels {
        return key == pixel;
    }
    if key.len() != channels * 2 {
        return false;
    }
    if depth == 16 {
        return key == pixel;
    }
    let pairs = key.chunks_exact(2);
    if pairs.clone().all(|pair| pair[0] == 0) {
        return pairs.zip(pixel).all(|(pair, &sample)| {
            u16::from_be_bytes([pair[0], pair[1]]) == u16::from(sample)
        });
    }
    (pairs.clone().all(|pair| pair[1] == 0)
        || pairs.clone().all(|pair| pair[0] == pair[1]))
        && pairs.zip(pixel).all(|(pair, &sample)| pair[0] == sample)
}

fn decode_png_bounded(
    bytes: &[u8],
    path: &Path,
    max_pixels: u64,
    budget_bytes: u64,
) -> R<Frame> {
    if bytes.len() < 8 || bytes[..8] != PNG_SIGNATURE {
        return Err(format!("{}: not a PNG file", path.display()));
    }
    let mut position = 8usize;
    let mut header: Option<(u32, u32, u8, u8, usize, usize)> = None;
    let mut palette: &[u8] = &[];
    let mut transparency: &[u8] = &[];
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
        if crc32_chunk(&kind, data) != stored_crc {
            return Err(format!(
                "{}: the {} chunk fails its CRC check",
                path.display(),
                chunk_name(&kind)
            ));
        }
        match &kind {
            b"IHDR" => {
                if header.is_some() {
                    return Err(format!("{}: duplicate IHDR chunk", path.display()));
                }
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
                if width > MAX_CANVAS_EDGE || height > MAX_CANVAS_EDGE {
                    return Err(format!(
                        "{}: PNG dimensions {}x{} exceed maximum edge {MAX_CANVAS_EDGE}",
                        path.display(),
                        width,
                        height
                    ));
                }
                let pixels = validate_pixel_budget(
                    width,
                    height,
                    max_pixels,
                    &format!("{}: PNG", path.display()),
                )?;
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
                let pixel_size = png_pixel_size(color, depth, path)?;
                let expected_raw_len = (width as usize)
                    .checked_mul(pixel_size)
                    .and_then(|row| row.checked_add(1))
                    .and_then(|stride| stride.checked_mul(height as usize))
                    .ok_or_else(|| format!("{}: PNG scanline dimensions overflow", path.display()))?;
                let file_len = bytes.len() as u64;
                let idat_len = png_idat_len(Cursor::new(bytes), file_len)?;
                let working_bytes = png_working_bytes(
                    pixels, pixel_size, expected_raw_len, file_len, idat_len,
                );
                if working_bytes > budget_bytes {
                    return Err(format!(
                        "{}: PNG dimensions {}x{} require {working_bytes} bytes, exceeding memory budget of {budget_bytes} bytes",
                        path.display(),
                        width,
                        height
                    ));
                }
                let max_idat = expected_raw_len + expected_raw_len / 8 + 65_536;
                if idat_len > max_idat as u64 {
                    return Err(format!(
                        "{}: compressed IDAT stream exceeds bound for declared PNG dimensions",
                        path.display()
                    ));
                }
                idat.try_reserve_exact(idat_len as usize)
                    .map_err(|_| "Memory allocation failed for PNG IDAT stream")?;
                header = Some((width, height, depth, color, pixel_size, expected_raw_len));
            }
            b"PLTE" => {
                if length % 3 != 0 || length > 256 * 3 {
                    return Err(format!("{}: the PLTE chunk is malformed", path.display()));
                }
                palette = data;
            }
            b"tRNS" => {
                if length > 256 {
                    return Err(format!("{}: the tRNS chunk is malformed", path.display()));
                }
                transparency = data;
            }
            b"IDAT" => {
                if header.is_none() {
                    return Err(format!("{}: IDAT chunk appears before IHDR", path.display()));
                }
                idat.extend_from_slice(data);
            }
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
    let (width, height, depth, color, pixel_size, expected_raw_len) = header
        .ok_or_else(|| format!("{}: the PNG has no IHDR chunk", path.display()))?;
    if idat.is_empty() {
        return Err(format!("{}: the PNG carries no image data", path.display()));
    }
    let bytes_per_sample = if depth == 16 { 2usize } else { 1usize };
    let raw = inflate_zlib(&idat, expected_raw_len)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if raw.len() != expected_raw_len {
        return Err(format!(
            "{}: PNG image data length mismatch (got {} bytes, expected {expected_raw_len})",
            path.display(),
            raw.len()
        ));
    }
    let samples = defilter(&raw, width as usize, height as usize, pixel_size)?;
    drop(raw);
    let mut rgba = try_alloc_zeroed((width as usize) * (height as usize) * 4, "PNG RGBA frame")?;
    for row in 0..height as usize {
        for column in 0..width as usize {
            let sample_base = row * width as usize * pixel_size + column * pixel_size;
            let pixel = &samples[sample_base..sample_base + pixel_size];
            let high = |offset: usize| samples[sample_base + offset * bytes_per_sample];
            let target = (row * width as usize + column) * 4;
            let (red, green, blue, alpha) = match color {
                0 => {
                    let value = high(0);
                    let alpha = if transparency_matches(transparency, depth, pixel) {
                        0
                    } else {
                        255
                    };
                    (value, value, value, alpha)
                }
                2 => {
                    let (r, g, b) = (high(0), high(1), high(2));
                    let alpha = if transparency_matches(transparency, depth, pixel) {
                        0
                    } else {
                        255
                    };
                    (r, g, b, alpha)
                }
                3 => {
                    let index = high(0) as usize;
                    let entry = palette
                        .get(index * 3..index * 3 + 3)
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
    let mut output = try_alloc_zeroed(row_bytes * height, "PNG defiltered samples")?;
    for y in 0..height {
        let row_start = y * (row_bytes + 1);
        if row_start + 1 + row_bytes > raw.len() {
            return Err(format!("the PNG image data ends in scanline {y}"));
        }
        let filter = raw[row_start];
        let (previous, next) = output.split_at_mut(y * row_bytes);
        let row = &mut next[..row_bytes];
        let previous = previous.rchunks_exact(row_bytes).next();
        for x in 0..row_bytes {
            let sample = raw[row_start + 1 + x] as i32;
            let left = if x >= pixel_size {
                row[x - pixel_size] as i32
            } else {
                0
            };
            let up = previous.map_or(0, |prev| prev[x] as i32);
            let upper_left = if x >= pixel_size {
                previous.map_or(0, |prev| prev[x - pixel_size] as i32)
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
    symbols: [u16; 288],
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
    let mut symbols = [0u16; 288];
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

/// Inflate a whole zlib stream under a strict `max_output` byte cap: the two
/// header bytes are checked, the deflate blocks are decoded without ever
/// growing past `max_output`, trailing excess bytes are rejected, and the
/// Adler-32 trailer is verified.
fn inflate_zlib(data: &[u8], max_output: usize) -> R<Vec<u8>> {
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
    if flg & 0x20 != 0 {
        return Err("PNG zlib streams must not use a preset dictionary (FDICT=1)".into());
    }
    let mut reader = BitReader::new(&data[2..]);
    let mut output = Vec::new();
    output.try_reserve_exact(max_output)
        .map_err(|_| "Memory allocation failed for PNG scanlines")?;
    inflate_blocks(&mut reader, &mut output, max_output)?;
    reader.skip_to_byte()?;
    if reader.byte + 4 > reader.data.len() {
        return Err("the zlib stream is missing its Adler-32 trailer".into());
    }
    if reader.byte + 4 != reader.data.len() {
        return Err("the zlib stream carries trailing excess data after the final deflate block".into());
    }
    let stored = be_u32(&reader.data[reader.byte..reader.byte + 4]);
    if adler32(&output) != stored {
        return Err("the zlib stream fails its Adler-32 check".into());
    }
    Ok(output)
}

fn inflate_blocks(reader: &mut BitReader, output: &mut Vec<u8>, max_output: usize) -> R<()> {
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
                if output.len().saturating_add(length) > max_output {
                    return Err(format!(
                        "PNG deflate stream exceeds declared image data cap ({max_output} bytes)"
                    ));
                }
                try_grow(output, length, "zlib inflate stored block")?;
                output.extend_from_slice(&reader.data[reader.byte..reader.byte + length]);
                reader.byte += length;
            }
            1 => {
                let mut lengths = [0u8; 288];
                for (symbol, length) in lengths.iter_mut().enumerate() {
                    *length = if symbol < 144 {
                        8
                    } else if symbol < 256 {
                        9
                    } else if symbol < 280 {
                        7
                    } else {
                        8
                    };
                }
                let literal_table = huffman_build(&lengths)?;
                let distance_table = huffman_build(&[5u8; 30])?;
                inflate_symbols(reader, output, &literal_table, &distance_table, max_output)?;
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
                let mut lengths = [0u8; 288 + 32];
                let lengths = &mut lengths[..literal_count + distance_count];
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
                inflate_symbols(reader, output, &literal_table, &distance_table, max_output)?;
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
    max_output: usize,
) -> R<()> {
    loop {
        let symbol = huffman_decode(reader, literal_table)?;
        match symbol {
            0..=255 => {
                if output.len() >= max_output {
                    return Err(format!(
                        "PNG deflate stream exceeds declared image data cap ({max_output} bytes)"
                    ));
                }
                try_grow(output, 1, "zlib inflate literal")?;
                output.push(symbol as u8);
            }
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
                if output.len().saturating_add(length) > max_output {
                    return Err(format!(
                        "PNG deflate stream exceeds declared image data cap ({max_output} bytes)"
                    ));
                }
                try_grow(output, length, "zlib inflate match")?;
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

/// Read one whitespace- and comment-tolerant ASCII header token from a PPM stream.
fn read_ppm_header_token<RRead: Read>(reader: &mut RRead, pending: &mut Option<u8>, budget: &mut usize) -> R<(String, u8)> {
    let next_byte = |reader: &mut RRead, pending: &mut Option<u8>, budget: &mut usize| -> R<Option<u8>> {
        if let Some(b) = pending.take() {
            return Ok(Some(b));
        }
        if *budget == 0 {
            return Err("PPM header exceeds 4096 bytes".into());
        }
        let mut buf = [0u8; 1];
        match reader.read(&mut buf) {
            Ok(0) => Ok(None),
            Ok(_) => {
                *budget -= 1;
                Ok(Some(buf[0]))
            }
            Err(e) => Err(e.to_string()),
        }
    };
    let first = loop {
        let Some(b) = next_byte(reader, pending, budget)? else {
            return Err("Truncated PPM header".into());
        };
        if b == b'#' {
            loop {
                let Some(c) = next_byte(reader, pending, budget)? else {
                    return Err("Truncated PPM header".into());
                };
                if c == b'\n' {
                    break;
                }
            }
        } else if b.is_ascii_whitespace() {
            continue;
        } else {
            break b;
        }
    };
    if !first.is_ascii_graphic() {
        return Err("invalid binary P6 PPM header (only binary P6 PPM is supported)".into());
    }
    let mut token = vec![first];
    let terminator = loop {
        let Some(b) = next_byte(reader, pending, budget)? else {
            return Err("Truncated PPM header".into());
        };
        if b == b'#' {
            *pending = Some(b'#');
            break b' ';
        }
        if b.is_ascii_whitespace() {
            break b;
        }
        if !b.is_ascii_graphic() || token.len() >= 64 {
            return Err("invalid binary P6 PPM header (only binary P6 PPM is supported)".into());
        }
        token.push(b);
    };
    let text = String::from_utf8(token)
        .map_err(|_| "invalid binary P6 PPM header (only binary P6 PPM is supported)".to_owned())?;
    Ok((text, terminator))
}

#[cfg(test)]
fn read_ppm(path: &Path) -> R<Frame> {
    read_ppm_bounded(path, MAX_SAFE_AREA_PIXELS, default_operation_budget_bytes())
}

/// Read a real binary P6 PPM file with strict header-first edge, pixel-count,
/// and R16 memory budget enforcement before allocating or reading pixel data.
fn read_ppm_bounded(path: &Path, max_pixels: u64, budget_bytes: u64) -> R<Frame> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let mut header_budget = 4096usize;
    let header_budget_start = header_budget;
    let mut pending = None;
    let (magic, _) = read_ppm_header_token(&mut file, &mut pending, &mut header_budget)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if magic != "P6" {
        return Err(format!("{}: only binary P6 PPM is supported", path.display()));
    }
    let (width_tok, _) = read_ppm_header_token(&mut file, &mut pending, &mut header_budget)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let width = width_tok
        .parse::<u32>()
        .map_err(|_| format!("{}: invalid width", path.display()))?;
    let (height_tok, _) = read_ppm_header_token(&mut file, &mut pending, &mut header_budget)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let height = height_tok
        .parse::<u32>()
        .map_err(|_| format!("{}: invalid height", path.display()))?;
    let (maxval, sep) = read_ppm_header_token(&mut file, &mut pending, &mut header_budget)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if maxval != "255" {
        return Err(format!("{}: only 8-bit PPM is supported", path.display()));
    }
    if pending.is_some() || !sep.is_ascii_whitespace() {
        return Err(format!("{}: invalid PPM data separator", path.display()));
    }
    if width == 0 || height == 0 {
        return Err(format!("{}: empty picture", path.display()));
    }
    if width > MAX_CANVAS_EDGE || height > MAX_CANVAS_EDGE {
        return Err(format!(
            "{}: PPM dimensions {}x{} exceed maximum edge {MAX_CANVAS_EDGE}",
            path.display(),
            width,
            height
        ));
    }
    let pixels = validate_pixel_budget(
        width,
        height,
        max_pixels,
        &format!("{}: PPM", path.display()),
    )?;
    let rgba_bytes = pixels
        .checked_mul(4)
        .ok_or_else(|| format!("{}: picture too large", path.display()))?;
    if rgba_bytes > budget_bytes {
        return Err(format!(
            "{}: PPM dimensions {}x{} require {rgba_bytes} bytes, exceeding memory budget of {budget_bytes} bytes",
            path.display(),
            width,
            height
        ));
    }
    let rgb_len = pixels
        .checked_mul(3)
        .ok_or_else(|| format!("{}: picture too large", path.display()))?;
    let header_bytes_consumed = (header_budget_start - header_budget) as u64;
    if file_len.saturating_sub(header_bytes_consumed) != rgb_len {
        return Err(format!("{}: PPM pixel count mismatch", path.display()));
    }
    let rgba_len = usize::try_from(rgba_bytes)
        .map_err(|_| format!("{}: picture too large", path.display()))?;
    let mut rgba = try_alloc_zeroed(rgba_len, "PPM RGBA frame")?;
    let mut chunk = [0u8; 24 * 1024]; // multiple of 3 bytes
    let mut pixel_idx = 0usize;
    let total_pixels = (width as usize) * (height as usize);
    while pixel_idx < total_pixels {
        let remaining_rgb = (total_pixels - pixel_idx) * 3;
        let to_read = remaining_rgb.min(chunk.len());
        file.read_exact(&mut chunk[..to_read])
            .map_err(|_| format!("{}: PPM pixel count mismatch", path.display()))?;
        for rgb in chunk[..to_read].chunks_exact(3) {
            let dst = pixel_idx * 4;
            rgba[dst] = rgb[0];
            rgba[dst + 1] = rgb[1];
            rgba[dst + 2] = rgb[2];
            rgba[dst + 3] = 255;
            pixel_idx += 1;
        }
    }
    let mut extra = [0u8; 1];
    if file
        .read(&mut extra)
        .map_err(|e| format!("{}: {e}", path.display()))?
        != 0
    {
        return Err(format!("{}: PPM pixel count mismatch", path.display()));
    }
    Ok(Frame { width, height, rgba })
}

/// Header interpretation is shared by file probes and in-memory decoding.
/// The probe needs only the fixed fields and up to four masks.
struct Bitmap {
    width: u32,
    height: u32,
    top_down: bool,
    bits_per_pixel: u16,
    data_offset: usize,
    stride: usize,
    masks: Option<[u32; 4]>,
    working_bytes: u64,
}

fn bitmap_header(
    bytes: &[u8],
    file_len: u64,
    path: &Path,
    max_pixels: u64,
    budget_bytes: u64,
) -> R<Bitmap> {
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
    if bytes.len() < 34 {
        return Err(format!("{}: truncated BMP header", path.display()));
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
    let pixels = validate_pixel_budget(
        width,
        height,
        max_pixels,
        &format!("{}: BMP", path.display()),
    )?;
    let working_bytes = file_len.saturating_add(pixels * 4);
    if working_bytes > budget_bytes {
        return Err(format!(
            "{}: BMP dimensions {width}x{height} require {working_bytes} bytes, exceeding memory budget of {budget_bytes} bytes",
            path.display()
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
    if data_offset < 14usize.saturating_add(header_size) {
        return Err(format!("{}: BMP pixels overlap the header", path.display()));
    }
    let masks = if compression == 3 {
        // The masks immediately follow the 40-byte base fields, even when
        // embedded in an extended header. Never read a pixel as alpha.
        if data_offset < 66 || bytes.len() < 66 {
            return Err(format!("{}: the BMP bitfield masks are truncated", path.display()));
        }
        let alpha = if (header_size == 40 && data_offset >= 70) || header_size >= 56 {
            le_u32(bytes.get(66..70).ok_or("Truncated BMP alpha mask")?)
        } else {
            0
        };
        Some([le_u32(&bytes[54..58]), le_u32(&bytes[58..62]), le_u32(&bytes[62..66]), alpha])
    } else {
        None
    };
    let stride = (width as usize * bits_per_pixel as usize + 31) / 32 * 4;
    if data_offset as u64 + stride as u64 * u64::from(height) > file_len {
        return Err(format!("{}: the BMP pixel data is truncated", path.display()));
    }
    Ok(Bitmap { width, height, top_down, bits_per_pixel, data_offset, stride, masks, working_bytes })
}

fn decode_bmp_bounded(
    bytes: &[u8],
    path: &Path,
    max_pixels: u64,
    budget_bytes: u64,
) -> R<Frame> {
    let Bitmap { width, height, top_down, bits_per_pixel, data_offset, stride, masks, .. } =
        bitmap_header(bytes, bytes.len() as u64, path, max_pixels, budget_bytes)?;
    let [red_mask, green_mask, blue_mask, alpha_mask] = masks.unwrap_or_else(|| {
        // BI_RGB permits an unused zero byte. Preserve the entire alpha
        // plane, including transparent pixels, when any alpha is present.
        let has_alpha = bits_per_pixel == 32
            && bytes[data_offset..data_offset + stride * height as usize]
                .chunks_exact(4).any(|pixel| pixel[3] != 0);
        [0x00FF_0000, 0x0000_FF00, 0x0000_00FF, if has_alpha { 0xFF00_0000 } else { 0 }]
    });
    let mut rgba = try_alloc_zeroed((width as usize) * (height as usize) * 4, "BMP RGBA frame")?;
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
                    let maximum = u64::from(mask >> shift);
                    let held = u64::from((value & mask) >> shift);
                    ((held * 255) / maximum).min(255) as u8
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

#[cfg(test)]
fn decode_bmp(bytes: &[u8], path: &Path) -> R<Frame> {
    decode_bmp_bounded(bytes, path, MAX_SAFE_AREA_PIXELS, default_operation_budget_bytes())
}

/// Read a raw RGBA file into a frame. The descriptor must name the width and
/// the height, because the file carries no header.
fn decode_raw_rgba_file(
    path: &Path,
    expected: Option<(u32, u32)>,
    max_pixels: u64,
    budget_bytes: u64,
) -> R<Frame> {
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
    let pixels = validate_pixel_budget(
        width,
        height,
        max_pixels,
        &format!("The raw RGBA scene {}", path.display()),
    )?;
    let needed_u64 = pixels
        .checked_mul(4)
        .ok_or_else(|| format!("The raw RGBA scene {} dimensions overflow", path.display()))?;
    if needed_u64 > budget_bytes {
        return Err(format!(
            "The raw RGBA scene {} ({width}x{height}) requires {needed_u64} bytes, exceeding memory budget of {budget_bytes} bytes",
            path.display()
        ));
    }
    let needed = usize::try_from(needed_u64)
        .map_err(|_| format!("The raw RGBA scene {} dimensions overflow", path.display()))?;
    let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if meta.len() != needed_u64 {
        return Err(format!(
            "The raw RGBA scene {} carries {} bytes, expected {} for {}x{}",
            path.display(),
            meta.len(),
            needed,
            width,
            height
        ));
    }
    let mut rgba = try_alloc_zeroed(needed, "raw RGBA frame")?;
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    file.read_exact(&mut rgba)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Frame { width, height, rgba })
}

/// Read one real scene image file by its extension under pixel and memory bounds.
fn load_image_file_bounded(
    path: &Path,
    expected: Option<(u32, u32)>,
    max_pixels: u64,
    budget_bytes: u64,
) -> R<Frame> {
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
            let bytes = try_read_file_bounded(path, budget_bytes)?;
            decode_png_bounded(&bytes, path, max_pixels, budget_bytes)?
        }
        "ppm" => read_ppm_bounded(path, max_pixels, budget_bytes)?,
        "bmp" => {
            let bytes = try_read_file_bounded(path, budget_bytes)?;
            decode_bmp_bounded(&bytes, path, max_pixels, budget_bytes)?
        }
        "rgba" | "raw" => decode_raw_rgba_file(path, expected, max_pixels, budget_bytes)?,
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

/// Only the amount committed by this worker is available to its decoder,
/// even if the file changed after probing or another worker just finished.
fn decode_reserved_scene(
    content: &SceneContent,
    index: usize,
    max_pixels: u64,
    working: u64,
    budget: u64,
    reserved: &AtomicU64,
) -> R<Frame> {
    reserved.fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
        used.checked_add(working).filter(|&total| total <= budget)
    }).map_err(|used| format!(
        "Scene {index}: aggregate scene memory ({} bytes) exceeds memory budget ({budget} bytes)",
        used.saturating_add(working)
    ))?;
    match content.load(max_pixels, working) {
        Ok(frame) => {
            let retained = frame.rgba.len() as u64;
            reserved.fetch_sub(working - retained, Ordering::AcqRel);
            Ok(frame)
        }
        Err(error) => {
            reserved.fetch_sub(working, Ordering::AcqRel);
            Err(error)
        }
    }
}

/// Probe one scene's working bytes before decoding: the exact size for
/// pattern and solid scenes, and a header-sized read for file scenes. The
/// parallel decode pool reserves these bytes atomically before allocating,
/// so concurrent workers cannot collectively overshoot the budget.
fn probe_scene_working_bytes(
    content: &SceneContent,
    max_pixels: u64,
    budget_bytes: u64,
) -> R<u64> {
    match content {
        SceneContent::Solid { .. } => Ok(64 * 36 * 4),
        SceneContent::Pattern { size, .. } => {
            validate_pixel_budget(size.0, size.1, max_pixels, "Pattern scene")?;
            let bytes = u64::from(size.0) * u64::from(size.1) * 4;
            if bytes > budget_bytes {
                return Err(format!(
                    "Pattern scene {}x{} requires {bytes} bytes, exceeding memory budget of {budget_bytes} bytes",
                    size.0, size.1
                ));
            }
            Ok(bytes)
        }
        SceneContent::File { path, expected } => {
            probe_file_working_bytes(path, *expected, max_pixels, budget_bytes)
        }
    }
}

/// Probe one file scene's working bytes by reading its header, mirroring
/// each decoder's header checks without inflating, defiltering or decoding
/// any pixel. The figure matches the working bytes the decoder gates on.
fn probe_file_working_bytes(
    path: &Path,
    expected: Option<(u32, u32)>,
    max_pixels: u64,
    budget_bytes: u64,
) -> R<u64> {
    if !path.is_file() {
        return Err(format!("Scene file not found: {}", path.display()));
    }
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    match extension.as_str() {
        "png" | "ppm" | "bmp" => {
            // No heap-backed file buffers before the worker's reservation.
            let mut header = [0u8; 4096];
            let limit = match extension.as_str() {
                "png" => 33, // signature and mandatory first IHDR
                "bmp" => 70, // fixed fields and four masks
                _ => header.len(), // PPM token limit
            };
            let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let len = file.metadata().map_err(|e| e.to_string())?.len().min(limit as u64);
            let head = &mut header[..len as usize];
            file.read_exact(head).map_err(|e| format!("{}: {e}", path.display()))?;
            match extension.as_str() {
                "png" => probe_png_working_bytes(head, path, max_pixels, budget_bytes),
                "bmp" => probe_bmp_working_bytes(head, path, max_pixels, budget_bytes),
                _ => probe_ppm_working_bytes(head, path, max_pixels, budget_bytes),
            }
        }
        "rgba" | "raw" => {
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
            validate_pixel_budget(
                width,
                height,
                max_pixels,
                &format!("The raw RGBA scene {}", path.display()),
            )?;
            let needed = u64::from(width) * u64::from(height) * 4;
            let file_len =
                fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
            if file_len != needed {
                return Err(format!(
                    "The raw RGBA scene {} carries {file_len} bytes, expected {needed}",
                    path.display()
                ));
            }
            if needed > budget_bytes {
                return Err(format!(
                    "The raw RGBA scene {} needs {needed} bytes, exceeding memory budget of {budget_bytes} bytes",
                    path.display()
                ));
            }
            Ok(needed)
        }
        other => Err(format!(
            "Unsupported scene image format '{other}' for {}; expected png, ppm, bmp or raw rgba",
            path.display()
        )),
    }
}

/// Probe a PNG header for its working bytes, mirroring the decoder's IHDR
/// checks without inflating or defiltering anything.
fn probe_png_working_bytes(
    head: &[u8],
    path: &Path,
    max_pixels: u64,
    budget_bytes: u64,
) -> R<u64> {
    if head.len() < 8 || head[..8] != PNG_SIGNATURE {
        return Err(format!("{}: not a PNG file", path.display()));
    }
    let mut position = 8usize;
    while position + 8 <= head.len() {
        let length = be_u32(&head[position..position + 4]) as usize;
        let kind = [
            head[position + 4],
            head[position + 5],
            head[position + 6],
            head[position + 7],
        ];
        let data_start = position + 8;
        let data_end = data_start
            .checked_add(length)
            .and_then(|end| end.checked_add(4))
            .ok_or_else(|| {
                format!(
                    "{}: the {} chunk length overflows",
                    path.display(),
                    chunk_name(&kind)
                )
            })?;
        if data_end > head.len() {
            return Err(format!(
                "{}: the {} chunk is truncated",
                path.display(),
                chunk_name(&kind)
            ));
        }
        let data = &head[data_start..data_end - 4];
        let stored_crc = be_u32(&head[data_end - 4..data_end]);
        if crc32_chunk(&kind, data) != stored_crc {
            return Err(format!(
                "{}: the {} chunk fails its CRC check",
                path.display(),
                chunk_name(&kind)
            ));
        }
        if &kind == b"IHDR" {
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
            if width > MAX_CANVAS_EDGE || height > MAX_CANVAS_EDGE {
                return Err(format!(
                    "{}: PNG dimensions {}x{} exceed maximum edge {MAX_CANVAS_EDGE}",
                    path.display(),
                    width,
                    height
                ));
            }
            let pixels = validate_pixel_budget(
                width,
                height,
                max_pixels,
                &format!("{}: PNG", path.display()),
            )?;
            let pixel_size = png_pixel_size(color, depth, path)?;
            let expected_raw_len = (width as usize)
                .checked_mul(pixel_size)
                .and_then(|row| row.checked_add(1))
                .and_then(|stride| stride.checked_mul(height as usize))
                .ok_or_else(|| {
                    format!("{}: PNG scanline dimensions overflow", path.display())
                })?;
            let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let file_len = file.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
            if file_len > budget_bytes {
                return Err(format!("{}: PNG file exceeds memory budget", path.display()));
            }
            let idat_len = png_idat_len(file, file_len)?;
            let working_bytes = png_working_bytes(
                pixels, pixel_size, expected_raw_len, file_len, idat_len,
            );
            if working_bytes > budget_bytes {
                return Err(format!(
                    "{}: PNG dimensions {}x{} require {working_bytes} bytes, exceeding memory budget of {budget_bytes} bytes",
                    path.display(),
                    width,
                    height
                ));
            }
            return Ok(working_bytes);
        }
        if &kind == b"IEND" {
            break;
        }
        position = data_end;
    }
    Err(format!("{}: the PNG has no IHDR chunk", path.display()))
}

/// Probe a PPM header for its working bytes, mirroring the decoder's header
/// checks without reading pixel data.
fn probe_ppm_working_bytes(
    head: &[u8],
    path: &Path,
    max_pixels: u64,
    budget_bytes: u64,
) -> R<u64> {
    let mut cursor = Cursor::new(head);
    let mut pending = None;
    let mut header_budget = 4096usize;
    let mut read_token = || -> R<String> {
        read_ppm_header_token(&mut cursor, &mut pending, &mut header_budget)
            .map(|(text, _)| text)
            .map_err(|e| format!("{}: {e}", path.display()))
    };
    let magic = read_token()?;
    if magic != "P6" {
        return Err(format!("{}: only binary P6 PPM is supported", path.display()));
    }
    let width_tok = read_token()?;
    let width = width_tok
        .parse::<u32>()
        .map_err(|_| format!("{}: invalid width", path.display()))?;
    let height_tok = read_token()?;
    let height = height_tok
        .parse::<u32>()
        .map_err(|_| format!("{}: invalid height", path.display()))?;
    let (maxval, sep) = read_ppm_header_token(&mut cursor, &mut pending, &mut header_budget)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if maxval != "255" {
        return Err(format!("{}: only 8-bit PPM is supported", path.display()));
    }
    if pending.is_some() || !sep.is_ascii_whitespace() {
        return Err(format!("{}: invalid PPM data separator", path.display()));
    }
    if width == 0 || height == 0 {
        return Err(format!("{}: empty picture", path.display()));
    }
    if width > MAX_CANVAS_EDGE || height > MAX_CANVAS_EDGE {
        return Err(format!(
            "{}: PPM dimensions {}x{} exceed maximum edge {MAX_CANVAS_EDGE}",
            path.display(),
            width,
            height
        ));
    }
    let pixels = validate_pixel_budget(
        width,
        height,
        max_pixels,
        &format!("{}: PPM", path.display()),
    )?;
    let rgba_bytes = pixels * 4;
    if rgba_bytes > budget_bytes {
        return Err(format!(
            "{}: PPM dimensions {}x{} require {rgba_bytes} bytes, exceeding memory budget of {budget_bytes} bytes",
            path.display(),
            width,
            height
        ));
    }
    Ok(rgba_bytes)
}

/// Probe a BMP header for its working bytes, mirroring the decoder's header
/// checks without decoding any pixel.
fn probe_bmp_working_bytes(
    head: &[u8],
    path: &Path,
    max_pixels: u64,
    budget_bytes: u64,
) -> R<u64> {
    let file_len = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
    Ok(bitmap_header(head, file_len, path, max_pixels, budget_bytes)?.working_bytes)
}

/// Generate a test pattern frame with fallible allocation.
fn pattern_frame(pattern: Pattern, width: u32, height: u32) -> R<Frame> {
    let len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or("Pattern scene dimensions overflow")?;
    let mut rgba = try_alloc_zeroed(len, "pattern scene")?;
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
    Ok(Frame { width, height, rgba })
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

fn fold_latin_to_ascii(character: char) -> Option<char> {
    match character {
        'À'..='Å' | 'à'..='å' => Some('A'),
        'Ç' | 'ç' => Some('C'),
        'È'..='Ë' | 'è'..='ë' => Some('E'),
        'Ì'..='Ï' | 'ì'..='ï' => Some('I'),
        'Ñ' | 'ñ' => Some('N'),
        'Ò'..='Ö' | 'Ø' | 'ò'..='ö' | 'ø' => Some('O'),
        'Ù'..='Ü' | 'ù'..='ü' => Some('U'),
        'Ý' | 'ý' | 'ÿ' => Some('Y'),
        'ß' => Some('S'),
        '–' | '—' | '−' => Some('-'),
        '·' | '•' => Some('.'),
        '×' => Some('X'),
        _ => None,
    }
}

/// Deterministic 5x8 visible glyph for non-ASCII Unicode codepoints outside
/// the built-in Latin table, ensuring international UMD labels always render
/// crisp visible glyphs instead of silently dropping characters.
fn unicode_fallback_glyph(character: char) -> [u8; 8] {
    let code = character as u32;
    let r1 = 0x11 | (((code & 0x07) as u8) << 1);
    let r2 = 0x11 | ((((code >> 3) & 0x07) as u8) << 1);
    let r3 = 0x11 | ((((code >> 6) & 0x07) as u8) << 1);
    let r4 = 0x11 | ((((code >> 9) & 0x07) as u8) << 1);
    let r5 = 0x11 | ((((code >> 12) & 0x07) as u8) << 1);
    [0x1F, r1, r2, r3, r4, r5, 0x1F, 0x00]
}

/// Draw one line of text with the built-in bitmap font. Accented Latin folds
/// cleanly to uppercase glyphs and non-Latin Unicode renders deterministic
/// visible glyphs rather than blank pills.
fn draw_text(canvas: &mut [u8], width: u32, height: u32, x: u32, y: u32, text: &str, scale: u32, rgb: [u8; 3]) {
    let mut cursor = x as i64;
    for character in text.chars() {
        let fallback;
        let glyph_opt = if let Some(g) = glyph_for(character) {
            Some(g)
        } else if let Some(folded) = fold_latin_to_ascii(character) {
            glyph_for(folded)
        } else if character.is_whitespace() {
            None
        } else {
            fallback = unicode_fallback_glyph(character);
            Some(&fallback)
        };
        if let Some(glyph) = glyph_opt {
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

/// Sample one destination pixel from `frame` using exact fractional-coverage
/// area integration (box filter) along any downscaled axis and crisp pixel
/// sampling along any upscaled or 1:1 axis.
fn sample_scaled_rgba(
    frame: &Frame,
    dst_col: u32,
    dst_row: u32,
    dst_width: u32,
    dst_height: u32,
) -> [u8; 4] {
    let src_w = frame.width as u64;
    let src_h = frame.height as u64;
    let dst_w = dst_width as u64;
    let dst_h = dst_height as u64;
    if src_w <= dst_w && src_h <= dst_h {
        let sx = ((dst_col as u64 * src_w) / dst_w).min(src_w - 1) as usize;
        let sy = ((dst_row as u64 * src_h) / dst_h).min(src_h - 1) as usize;
        let idx = (sy * frame.width as usize + sx) * 4;
        return [
            frame.rgba[idx],
            frame.rgba[idx + 1],
            frame.rgba[idx + 2],
            frame.rgba[idx + 3],
        ];
    }

    // Fixed-point box coverage: in source-pixel * dst_dim coordinates, each
    // source pixel `s` occupies `[s * dst_dim, (s + 1) * dst_dim]` and the
    // destination pixel `d` covers `[d * src_dim, (d + 1) * src_dim]`.
    let (x_start, x_end, x_box) = if src_w > dst_w {
        let a = dst_col as u64 * src_w;
        let b = (dst_col as u64 + 1) * src_w;
        ((a / dst_w) as usize, ((b + dst_w - 1) / dst_w).min(src_w) as usize, Some((a, b, dst_w)))
    } else {
        let sx = ((dst_col as u64 * src_w) / dst_w).min(src_w - 1) as usize;
        (sx, sx + 1, None)
    };
    let (y_start, y_end, y_box) = if src_h > dst_h {
        let a = dst_row as u64 * src_h;
        let b = (dst_row as u64 + 1) * src_h;
        ((a / dst_h) as usize, ((b + dst_h - 1) / dst_h).min(src_h) as usize, Some((a, b, dst_h)))
    } else {
        let sy = ((dst_row as u64 * src_h) / dst_h).min(src_h - 1) as usize;
        (sy, sy + 1, None)
    };

    let mut total_weight = 0u128;
    let mut sum_alpha_weight = 0u128;
    let mut sum_r = 0u128;
    let mut sum_g = 0u128;
    let mut sum_b = 0u128;

    for sy in y_start..y_end {
        let wy = match y_box {
            Some((ya, yb, dh)) => {
                let s0 = (sy as u64 * dh).max(ya);
                let s1 = ((sy as u64 + 1) * dh).min(yb);
                u128::from(s1.saturating_sub(s0))
            }
            None => 1u128,
        };
        if wy == 0 {
            continue;
        }
        let row_offset = sy * frame.width as usize;
        for sx in x_start..x_end {
            let wx = match x_box {
                Some((xa, xb, dw)) => {
                    let s0 = (sx as u64 * dw).max(xa);
                    let s1 = ((sx as u64 + 1) * dw).min(xb);
                    u128::from(s1.saturating_sub(s0))
                }
                None => 1u128,
            };
            let w = wx * wy;
            if w == 0 {
                continue;
            }
            let idx = (row_offset + sx) * 4;
            let a = u128::from(frame.rgba[idx + 3]);
            let aw = w * a;
            total_weight += w;
            sum_alpha_weight += aw;
            sum_r += aw * u128::from(frame.rgba[idx]);
            sum_g += aw * u128::from(frame.rgba[idx + 1]);
            sum_b += aw * u128::from(frame.rgba[idx + 2]);
        }
    }

    if total_weight == 0 || sum_alpha_weight == 0 {
        return [0, 0, 0, 0];
    }
    let alpha = ((sum_alpha_weight + total_weight / 2) / total_weight).min(255) as u8;
    let r = ((sum_r + sum_alpha_weight / 2) / sum_alpha_weight).min(255) as u8;
    let g = ((sum_g + sum_alpha_weight / 2) / sum_alpha_weight).min(255) as u8;
    let b = ((sum_b + sum_alpha_weight / 2) / sum_alpha_weight).min(255) as u8;
    [r, g, b, alpha]
}

/// Blit one scene frame into one tile, scaled to fit the tile and centred,
/// with area-averaging downscale anti-aliasing and alpha compositing.
fn blit_frame(canvas: &mut [u8], width: u32, height: u32, frame: &Frame, tile: &Tile) {
    if tile.width == 0 || tile.height == 0 || frame.width == 0 || frame.height == 0 {
        return;
    }
    let scale = (tile.width as f64 / frame.width as f64).min(tile.height as f64 / frame.height as f64);
    let dst_width = ((frame.width as f64 * scale).round() as u32).max(1).min(tile.width);
    let dst_height = ((frame.height as f64 * scale).round() as u32).max(1).min(tile.height);
    let offset_x = tile.x + (tile.width - dst_width) / 2;
    let offset_y = tile.y + (tile.height - dst_height) / 2;
    for row in 0..dst_height {
        let target_y = offset_y + row;
        if target_y >= height {
            continue;
        }
        for column in 0..dst_width {
            let target_x = offset_x + column;
            if target_x >= width {
                continue;
            }
            let [r, g, b, alpha] = sample_scaled_rgba(frame, column, row, dst_width, dst_height);
            let target = (target_y as usize * width as usize + target_x as usize) * 3;
            if alpha == 255 {
                canvas[target] = r;
                canvas[target + 1] = g;
                canvas[target + 2] = b;
            } else if alpha != 0 {
                let opacity = alpha as f64 / 255.0;
                let src_rgb = [r, g, b];
                for channel in 0..3 {
                    canvas[target + channel] = (src_rgb[channel] as f64 * opacity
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
const RENDER_ALL_FIELDS: [&str; 12] = [
    "layout",
    "show_labels",
    "show_safe_areas",
    "tally_borders",
    "width",
    "height",
    "scenes",
    "output",
    "overwrite",
    "border_width",
    "guide_color",
    "guide_opacity",
];
/// The fields accepted by `safe_areas`.
const SAFE_AREAS_FIELDS: [&str; 5] = [
    "source",
    "output",
    "overwrite",
    "guide_color",
    "guide_opacity",
];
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

fn reject_path_traversal(raw: &str, field_name: &str) -> R<()> {
    let path = Path::new(raw);
    if path.components().any(|c| matches!(c, Component::ParentDir))
        || raw.split(['/', '\\']).any(|seg| seg == "..")
    {
        return Err(format!(
            "Path traversal ('..') is not allowed in {field_name} '{raw}'"
        ));
    }
    Ok(())
}

fn is_platform_root_ancestor(candidate: &Path) -> bool {
    let temp = std::env::temp_dir();
    if temp.starts_with(candidate) {
        return true;
    }
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.starts_with(candidate) {
            return true;
        }
    }
    false
}

fn reject_symlink_escape(path: &Path, raw: &str, field_name: &str) -> R<()> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "Symlink target is not allowed for {field_name} '{raw}'"
            ));
        }
    }
    if path.is_relative() {
        let cwd = std::env::current_dir()
            .map_err(|e| format!("Failed to resolve working directory: {e}"))?;
        let canon_cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.clone());
        let mut cursor = cwd.clone();
        for comp in path.components() {
            match comp {
                Component::CurDir => {}
                Component::Normal(seg) => {
                    cursor.push(seg);
                    if let Ok(meta) = fs::symlink_metadata(&cursor) {
                        if meta.file_type().is_symlink() {
                            return Err(format!(
                                "Symlink escape is not allowed for {field_name} '{raw}'"
                            ));
                        }
                    }
                }
                Component::ParentDir => {
                    return Err(format!(
                        "Path traversal ('..') is not allowed in {field_name} '{raw}'"
                    ));
                }
                Component::RootDir | Component::Prefix(_) => {}
            }
        }
        let joined = cwd.join(path);
        let mut probe = joined.as_path();
        while let Some(parent) = probe.parent() {
            if let Ok(canon_parent) = parent.canonicalize() {
                if !canon_parent.starts_with(&canon_cwd) {
                    return Err(format!(
                        "Symlink escape outside working directory is not allowed for {field_name} '{raw}'"
                    ));
                }
                break;
            }
            probe = parent;
        }
    } else {
        for ancestor in path.ancestors() {
            if ancestor.as_os_str().is_empty() || is_platform_root_ancestor(ancestor) {
                continue;
            }
            if let Ok(meta) = fs::symlink_metadata(ancestor) {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "Symlink escape is not allowed for {field_name} '{raw}'"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn validate_source_path(raw: &str) -> R<()> {
    reject_path_traversal(raw, "source")?;
    reject_symlink_escape(Path::new(raw), raw, "source")?;
    Ok(())
}

fn same_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn validate_output_writable(output: &str, overwrite: bool, sources: &[&Path]) -> R<OutputFormat> {
    let format = parse_output_format(output)?;
    let target = Path::new(output);
    if !overwrite && sources.iter().any(|src| same_path(target, src)) {
        return Err(format!(
            "Output path '{output}' already exists and matches source; pass overwrite: true to replace it"
        ));
    }
    match fs::symlink_metadata(target) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "Symlink target is not allowed for output '{output}'"
                ));
            }
            if meta.is_dir() {
                return Err(format!(
                    "Output path '{output}' is a directory; expected a .png or .ppm file path"
                ));
            }
            if !meta.is_file() {
                return Err(format!(
                    "Output path '{output}' is not a regular file"
                ));
            }
            if !overwrite {
                return Err(format!(
                    "Output path '{output}' already exists; pass overwrite: true to replace it"
                ));
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(format!("{}: {err}", target.display())),
    }
    Ok(format)
}

/// Strictly validate an output file path's safety and extension against the
/// formats this compositor genuinely encodes (`.png` and `.ppm`). Missing,
/// empty, traversal (`..`), symlink escape, directory, or unsupported
/// extensions are refused before any file is created.
pub fn parse_output_format(output: &str) -> R<OutputFormat> {
    if output.trim().is_empty() {
        return Err("Field 'output' must not be empty".into());
    }
    if output.ends_with('/') || output.ends_with('\\') {
        return Err(format!(
            "Output path '{output}' is a directory; expected a .png or .ppm file path"
        ));
    }
    reject_path_traversal(output, "output")?;
    let path = Path::new(output);
    reject_symlink_escape(path, output, "output")?;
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

fn read_scenes(
    map: &Map<String, Value>,
    layout: &str,
    tiles: &[Tile],
    scene_cap: u64,
) -> R<Vec<Scene>> {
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
    let mut parsed: Vec<(SceneContent, Option<String>, Option<usize>)> =
        Vec::with_capacity(scenes.len());

    // Pass 1: validate every scene descriptor and reserve explicitly requested
    // tiles first so tile assignment does not depend on descriptor ordering.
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
            validate_source_path(path).map_err(|e| format!("Scene {position}: {e}"))?;
            let expected = match (width, height) {
                (Some(w), Some(h)) => {
                    validate_pixel_budget(
                        w,
                        h,
                        scene_cap,
                        &format!("Scene {position}"),
                    )?;
                    Some((w, h))
                }
                (Some(_), None) | (None, Some(_)) => {
                    return Err(format!(
                        "Scene {position}: width and height must be given together"
                    ))
                }
                (None, None) => None,
            };
            SceneContent::File {
                path: PathBuf::from(path),
                expected,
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
                (Some(w), Some(h)) => {
                    validate_pixel_budget(
                        w,
                        h,
                        scene_cap,
                        &format!("Scene {position} pattern"),
                    )?;
                    (w, h)
                }
                (None, None) => (PATTERN_WIDTH, PATTERN_HEIGHT),
                _ => {
                    return Err(format!(
                        "Scene {position}: pattern width and height must be given together"
                    ))
                }
            };
            SceneContent::Pattern { pattern, size }
        };
        let explicit_tile = match descriptor.get("tile") {
            None => None,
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
                if parsed.iter().any(|(_, _, t)| *t == Some(index)) {
                    return Err(format!(
                        "Scene {position}: tile {index} is assigned twice"
                    ));
                }
                free_tiles.retain(|free| *free != index);
                Some(index)
            }
        };
        parsed.push((content, label, explicit_tile));
    }

    // Pass 2: assign implicit scenes deterministically to the remaining free scene tiles.
    let mut assigned = Vec::with_capacity(parsed.len());
    let mut free_iter = free_tiles.into_iter();
    for (position, (content, label, explicit_tile)) in parsed.into_iter().enumerate() {
        let tile = match explicit_tile {
            Some(index) => index,
            None => free_iter.next().ok_or_else(|| {
                format!(
                    "Scene {position}: the layout '{layout}' has no free scene tiles left"
                )
            })?,
        };
        assigned.push(Scene {
            content,
            label,
            tile: Some(tile),
        });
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

// ---------------------------------------------------------------------------
// Streaming LZ77 + RFC 1951 Fixed-Huffman PNG encoder
// ---------------------------------------------------------------------------

const PNG_CHUNK_BYTES: usize = 32_768;
const DEFLATE_WINDOW: usize = 65_536;
const HASH_BUCKETS: usize = 16_384;
const HISTORY_ENTRIES: usize = 32_768;

fn png_encode_peak(width: u32, height: u32) -> u64 {
    let row = u64::from(width) * 3;
    let tables = (HASH_BUCKETS + HISTORY_ENTRIES) * std::mem::size_of::<usize>();
    // RGB canvas, previous/selected/candidate rows, window, match tables
    // and a single bounded chunk. Output size does not affect residency.
    row * u64::from(height) + 3 * row + 2
        + (DEFLATE_WINDOW + tables + PNG_CHUNK_BYTES) as u64
}

fn match_table(len: usize) -> R<Vec<usize>> {
    let mut table = Vec::new();
    table.try_reserve_exact(len)
        .map_err(|_| "Memory allocation failed for PNG match table")?;
    table.resize(len, 0);
    Ok(table)
}

struct ZlibFixedEncoder<F> {
    emit: F,
    out: Vec<u8>,
    bit_buf: u64,
    bit_count: u32,
    adler_a: u32,
    adler_b: u32,
    buf: Vec<u8>,
    base: usize,
    cursor: usize,
    filled: usize,
    head: Vec<usize>,
    prev: Vec<usize>,
}

impl<F: FnMut(&[u8]) -> R<()>> ZlibFixedEncoder<F> {
    fn new(emit: F) -> R<Self> {
        let mut out = Vec::new();
        out.try_reserve_exact(PNG_CHUNK_BYTES)
            .map_err(|_| "Memory allocation failed for PNG chunk")?;
        out.extend_from_slice(&[0x78, 0x9C]);
        let mut enc = Self {
            emit,
            out,
            bit_buf: 0,
            bit_count: 0,
            adler_a: 1,
            adler_b: 0,
            buf: try_alloc_zeroed(DEFLATE_WINDOW, "PNG deflate window")?,
            base: 32_769,
            cursor: 0,
            filled: 0,
            head: match_table(HASH_BUCKETS)?,
            prev: match_table(HISTORY_ENTRIES)?,
        };
        // Final block (BFINAL = 1), Fixed Huffman (BTYPE = 01 in LSB order).
        enc.write_bits_lsb(1, 1)?;
        enc.write_bits_lsb(0b01, 2)?;
        Ok(enc)
    }

    #[inline]
    fn emit_byte(&mut self, byte: u8) -> R<()> {
        if self.out.len() == PNG_CHUNK_BYTES {
            (self.emit)(&self.out)?;
            self.out.clear();
        }
        self.out.push(byte);
        Ok(())
    }

    #[inline]
    fn flush_whole_bytes(&mut self) -> R<()> {
        while self.bit_count >= 8 {
            self.emit_byte(self.bit_buf as u8)?;
            self.bit_buf >>= 8;
            self.bit_count -= 8;
        }
        Ok(())
    }

    #[inline]
    fn write_bits_lsb(&mut self, value: u32, count: u32) -> R<()> {
        if count > 0 {
            let mask = (1u64 << count) - 1;
            self.bit_buf |= (u64::from(value) & mask) << self.bit_count;
            self.bit_count += count;
            self.flush_whole_bytes()?;
        }
        Ok(())
    }

    #[inline]
    fn write_huffman(&mut self, code: u32, len: u32) -> R<()> {
        let mut rev = 0u32;
        for i in 0..len {
            if (code >> (len - 1 - i)) & 1 != 0 {
                rev |= 1 << i;
            }
        }
        self.write_bits_lsb(rev, len)
    }

    #[inline]
    fn emit_literal_or_length(&mut self, sym: u16) -> R<()> {
        match sym {
            0..=143 => self.write_huffman(0x30 + u32::from(sym), 8),
            144..=255 => self.write_huffman(0x190 + u32::from(sym - 144), 9),
            256..=279 => self.write_huffman(u32::from(sym - 256), 7),
            _ => self.write_huffman(0xC0 + u32::from(sym - 280), 8),
        }
    }

    fn emit_match(&mut self, length: usize, distance: usize) -> R<()> {
        let len_idx = (0..LENGTH_BASE.len())
            .rev()
            .find(|&i| length >= LENGTH_BASE[i] as usize)
            .unwrap_or(0);
        self.emit_literal_or_length(257 + len_idx as u16)?;
        let len_extra = LENGTH_EXTRA[len_idx];
        if len_extra > 0 {
            self.write_bits_lsb((length - LENGTH_BASE[len_idx] as usize) as u32, len_extra)?;
        }
        let dist_idx = (0..DISTANCE_BASE.len())
            .rev()
            .find(|&i| distance >= DISTANCE_BASE[i] as usize)
            .unwrap_or(0);
        self.write_huffman(dist_idx as u32, 5)?;
        let dist_extra = DISTANCE_EXTRA[dist_idx];
        if dist_extra > 0 {
            self.write_bits_lsb(
                (distance - DISTANCE_BASE[dist_idx] as usize) as u32,
                dist_extra,
            )?;
        }
        Ok(())
    }

    #[inline]
    fn hash3(&self, idx: usize) -> usize {
        (((self.buf[idx] as usize) << 10)
            ^ ((self.buf[idx + 1] as usize) << 5)
            ^ (self.buf[idx + 2] as usize))
            & 0x3FFF
    }

    fn compress_available(&mut self, flush: bool) -> R<()> {
        while self.cursor < self.filled {
            let avail = self.filled - self.cursor;
            if !flush && avail < 260 {
                break;
            }
            let gpos = self.base + self.cursor;
            let mut best_len = 0usize;
            let mut best_dist = 0usize;
            if avail >= 3 {
                let h = self.hash3(self.cursor);
                let mut cand_gpos = self.head[h];
                self.head[h] = gpos;
                self.prev[gpos & 0x7FFF] = cand_gpos;
                let max_len = avail.min(258);
                let mut steps = 0usize;
                while cand_gpos >= self.base
                    && cand_gpos < gpos
                    && gpos - cand_gpos <= 32_768
                    && steps < 24
                {
                    let cand_idx = cand_gpos - self.base;
                    if best_len < max_len
                        && self.buf[cand_idx + best_len] == self.buf[self.cursor + best_len]
                        && self.buf[cand_idx] == self.buf[self.cursor]
                    {
                        let mut m = 0usize;
                        while m < max_len
                            && self.buf[cand_idx + m] == self.buf[self.cursor + m]
                        {
                            m += 1;
                        }
                        if m >= 3 && m > best_len {
                            best_len = m;
                            best_dist = gpos - cand_gpos;
                            if best_len >= max_len {
                                break;
                            }
                        }
                    }
                    cand_gpos = self.prev[cand_gpos & 0x7FFF];
                    steps += 1;
                }
            }
            if best_len >= 3 {
                self.emit_match(best_len, best_dist)?;
                for step in 1..best_len {
                    if self.cursor + step + 2 < self.filled {
                        let gp = gpos + step;
                        let h = self.hash3(self.cursor + step);
                        let old = self.head[h];
                        self.head[h] = gp;
                        self.prev[gp & 0x7FFF] = old;
                    }
                }
                self.cursor += best_len;
            } else {
                self.emit_literal_or_length(u16::from(self.buf[self.cursor]))?;
                self.cursor += 1;
            }
        }
        Ok(())
    }

    fn push(&mut self, mut data: &[u8]) -> R<()> {
        for &b in data {
            self.adler_a = (self.adler_a + u32::from(b)) % 65_521;
            self.adler_b = (self.adler_b + self.adler_a) % 65_521;
        }
        while !data.is_empty() {
            if self.filled == self.buf.len() {
                self.compress_available(false)?;
                if self.cursor >= 32_768 {
                    self.buf.copy_within(32_768..self.filled, 0);
                    self.cursor -= 32_768;
                    self.filled -= 32_768;
                    self.base += 32_768;
                }
            }
            let space = self.buf.len() - self.filled;
            let take = space.min(data.len());
            self.buf[self.filled..self.filled + take].copy_from_slice(&data[..take]);
            self.filled += take;
            data = &data[take..];
            self.compress_available(false)?;
        }
        Ok(())
    }

    fn finish(mut self) -> R<()> {
        self.compress_available(true)?;
        self.emit_literal_or_length(256)?;
        if self.bit_count > 0 {
            self.emit_byte(self.bit_buf as u8)?;
        }
        let adler = (self.adler_b << 16) | self.adler_a;
        for byte in adler.to_be_bytes() {
            self.emit_byte(byte)?;
        }
        (self.emit)(&self.out)
    }
}

fn append_png_chunk(out: &mut impl Write, kind: &[u8; 4], data: &[u8]) -> R<()> {
    let len = u32::try_from(data.len()).map_err(|_| "PNG chunk length overflow")?;
    out.write_all(&len.to_be_bytes())
        .and_then(|_| out.write_all(kind))
        .and_then(|_| out.write_all(data))
        .and_then(|_| out.write_all(&crc32_chunk(kind, data).to_be_bytes()))
        .map_err(|e| format!("PNG {} chunk: {e}", chunk_name(kind)))
}

/// Stream-encode an RGB24 canvas into a genuine compressed PNG with adaptive
/// scanline filtering (None / Sub / Up / Average / Paeth), zero metadata/trail
/// chunks, and no intermediate full-frame copies.
fn encode_compressed_rgb_png(
    out: &mut impl Write, width: u32, height: u32, canvas: &[u8],
) -> R<()> {
    let row_bytes = (width as usize)
        .checked_mul(3)
        .ok_or("PNG row width overflows")?;
    let expected = row_bytes
        .checked_mul(height as usize)
        .ok_or("PNG canvas dimensions overflow")?;
    if canvas.len() != expected {
        return Err("The rendered PNG pixel buffer has the wrong length".into());
    }
    let zero_prev = try_alloc_zeroed(row_bytes, "PNG filter zero row")?;
    let mut best_line = try_alloc_zeroed(1 + row_bytes, "PNG best scanline")?;
    let mut cand_line = try_alloc_zeroed(1 + row_bytes, "PNG candidate scanline")?;
    out.write_all(&PNG_SIGNATURE).map_err(|e| e.to_string())?;
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 2;
    append_png_chunk(out, b"IHDR", &ihdr)?;
    let mut encoder = ZlibFixedEncoder::new(|data| append_png_chunk(out, b"IDAT", data))?;

    for y in 0..height as usize {
        let row = &canvas[y * row_bytes..(y + 1) * row_bytes];
        let prev = if y == 0 {
            zero_prev.as_slice()
        } else {
            &canvas[(y - 1) * row_bytes..y * row_bytes]
        };
        let mut best_score = u64::MAX;
        for filter in [0u8, 1, 2, 3, 4] {
            cand_line[0] = filter;
            let mut score = 0u64;
            for x in 0..row_bytes {
                let left = if x >= 3 { row[x - 3] as i32 } else { 0 };
                let up = prev[x] as i32;
                let ul = if x >= 3 { prev[x - 3] as i32 } else { 0 };
                let pred = match filter {
                    0 => 0,
                    1 => left,
                    2 => up,
                    3 => (left + up) / 2,
                    _ => paeth_predictor(left, up, ul),
                };
                let diff = (row[x] as i32 - pred) as u8;
                cand_line[1 + x] = diff;
                score += u64::from((diff as i8).unsigned_abs());
                if score >= best_score {
                    break;
                }
            }
            if score < best_score {
                best_score = score;
                std::mem::swap(&mut best_line, &mut cand_line);
                if best_score == 0 {
                    break;
                }
            }
        }
        encoder.push(&best_line)?;
    }

    encoder.finish()?;
    append_png_chunk(out, b"IEND", &[])
}

fn commit_output(
    output: &str,
    expected_format: OutputFormat,
    overwrite: bool,
    write: impl FnOnce(&mut File) -> R<()>,
) -> R<(PathBuf, usize)> {
    let actual_format = validate_output_writable(output, overwrite, &[])?;
    if actual_format != expected_format {
        return Err(format!(
            "Unsupported output format for '{output}': expected .{}",
            expected_format.name()
        ));
    }
    let target = Path::new(output);
    let total_bytes;
    let publish = |mut file: File| -> R<usize> {
        write(&mut file)?;
        file.flush().map_err(|e| e.to_string())?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        usize::try_from(len).map_err(|_| "Output size overflow".into())
    };

    if !overwrite {
        let file = OpenOptions::new()
            .read(expected_format == OutputFormat::Png)
            .write(true)
            .create_new(true)
            .open(target)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    format!(
                        "Output path '{output}' already exists; pass overwrite: true to replace it"
                    )
                } else {
                    format!("{}: {e}", target.display())
                }
            })?;
        total_bytes = publish(file).map_err(|e| {
            let _ = fs::remove_file(target);
            format!("{}: {e}", target.display())
        })?;
    } else {
        reject_symlink_escape(target, output, "output")?;
        let parent = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let seq = TEMP_OUTPUT_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            ".multiview-out-{}-{seq}.tmp",
            std::process::id()
        );
        let tmp_path = parent.join(tmp_name);
        let tmp_file = OpenOptions::new()
            .read(expected_format == OutputFormat::Png)
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| format!("{}: {e}", target.display()))?;
        total_bytes = publish(tmp_file).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            format!("{}: {e}", target.display())
        })?;
        if let Err(e) = validate_output_writable(output, true, &[]) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        if let Err(e) = fs::rename(&tmp_path, target) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("{}: {e}", target.display()));
        }
    }

    let absolute = target
        .canonicalize()
        .map_err(|e| format!("{}: {e}", target.display()))?;
    Ok((absolute, total_bytes))
}

/// Write the composited canvas to `output` in the genuine format matching its
/// validated extension (`.png` or `.ppm`).
fn write_output(
    output: &str,
    canvas: &[u8],
    width: u32,
    height: u32,
    overwrite: bool,
    budget_bytes: u64,
) -> R<(PathBuf, usize, OutputFormat)> {
    let format = validate_output_writable(output, overwrite, &[])?;
    let (absolute, bytes) = match format {
        OutputFormat::Png => {
            let peak = png_encode_peak(width, height);
            if peak > budget_bytes {
                return Err(format!(
                    "PNG encoding requires {peak} bytes, exceeding memory budget of {budget_bytes} bytes"
                ));
            }
            write_png(output, canvas, width, height, overwrite)?
        }
        OutputFormat::Ppm => write_ppm(output, canvas, width, height, overwrite)?,
    };
    Ok((absolute, bytes, format))
}

/// Write the composited canvas to `output` as a genuine compressed PNG and
/// return the absolute path and the byte count.
fn write_png(
    output: &str,
    canvas: &[u8],
    width: u32,
    height: u32,
    overwrite: bool,
) -> R<(PathBuf, usize)> {
    if parse_output_format(output)? != OutputFormat::Png {
        return Err(format!(
            "Unsupported output format for '{output}': expected .png"
        ));
    }
    let _ = validate_output_writable(output, overwrite, &[])?;
    commit_output(output, OutputFormat::Png, overwrite, |file| {
        encode_compressed_rgb_png(file, width, height, canvas)?;
        verify_png(file, width, height)
    })
}

/// Write the composited canvas to `output` as a genuine binary P6 PPM image
/// directly from the header and RGB canvas without copying the full frame.
fn write_ppm(
    output: &str,
    canvas: &[u8],
    width: u32,
    height: u32,
    overwrite: bool,
) -> R<(PathBuf, usize)> {
    if parse_output_format(output)? != OutputFormat::Ppm {
        return Err(format!(
            "Unsupported output format for '{output}': expected .ppm"
        ));
    }
    let _ = validate_output_writable(output, overwrite, &[])?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or("The rendered PPM dimensions overflow")?;
    if canvas.len() != expected {
        return Err("The rendered PPM pixel buffer has the wrong length".into());
    }
    let header = format!("P6\n{width} {height}\n255\n");
    commit_output(output, OutputFormat::Ppm, overwrite, |file| {
        file.write_all(header.as_bytes())
            .and_then(|_| file.write_all(canvas))
            .map_err(|e| e.to_string())
    })
}

/// Prove the encoded bytes are a genuine PNG: the signature, an IHDR carrying
/// the requested dimensions, at least one IDAT and an IEND.
fn verify_png(file: &mut File, width: u32, height: u32) -> R<()> {
    let mut header = [0u8; 33];
    file.rewind().and_then(|_| file.read_exact(&mut header))
        .map_err(|e| format!("PNG header: {e}"))?;
    if header[..8] != PNG_SIGNATURE || be_u32(&header[8..12]) != 13
        || &header[12..16] != b"IHDR" || be_u32(&header[16..20]) != width
        || be_u32(&header[20..24]) != height
        || be_u32(&header[29..]) != crc32_chunk(b"IHDR", &header[16..29])
    {
        return Err("The rendered PNG header or dimensions are invalid".into());
    }
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    if png_idat_len(file, file_len)? == 0 {
        return Err("The rendered PNG has no image data".into());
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
) -> R<Vec<u8>> {
    if tile.width == 0 || tile.height == 0 {
        return Ok(Vec::new());
    }
    let len = (tile.width as usize)
        .checked_mul(tile.height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or("Tile dimensions overflow RGB buffer")?;
    let mut buf = try_alloc_zeroed(len, "multiview tile buffer")?;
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
    Ok(buf)
}

/// The `render` action: composite the multiview canvas and write it in the
/// validated output format (`.png` or `.ppm`).
fn render(map: &Map<String, Value>, budget_bytes: u64) -> R<Value> {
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
    let overwrite = field_bool(map, "overwrite")?.unwrap_or(false);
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
    // Validate output format, path traversal, and symlink escape before touching scenes.
    let _ = parse_output_format(&output)?;
    let tiles = layout_tiles(&layout, width, height)?;
    let scene_cap = pixel_cap(MAX_SCENE_PIXELS, budget_bytes);
    let scenes = read_scenes(map, &layout, &tiles, scene_cap)?;

    let canvas_pixels = validate_pixel_budget(
        width,
        height,
        pixel_cap(MAX_SAFE_AREA_PIXELS, budget_bytes),
        "Multiview canvas",
    )?;
    let canvas_rgb_bytes = canvas_pixels.saturating_mul(3);
    // Peak compositing working set holds disjoint tile buffers + final RGB canvas.
    let canvas_peak_bytes = canvas_rgb_bytes.saturating_mul(2);
    if canvas_peak_bytes > budget_bytes {
        return Err(format!(
            "Multiview canvas {width}x{height} requires {canvas_peak_bytes} bytes, exceeding memory budget of {budget_bytes} bytes"
        ));
    }

    // Check source existence and output==source / existing-output refusal before allocating frames.
    let source_paths: Vec<&Path> = scenes
        .iter()
        .filter_map(|s| s.content.source_path())
        .collect();
    if !overwrite {
        let out_path = Path::new(&output);
        if source_paths.iter().any(|src| same_path(out_path, src)) {
            return Err(format!(
                "Output path '{output}' already exists and matches scene source; pass overwrite: true to replace it"
            ));
        }
    }
    for src in &source_paths {
        if !src.is_file() {
            return Err(format!("Scene file not found: {}", src.display()));
        }
    }
    let _ = validate_output_writable(&output, overwrite, &source_paths)?;

    let scene_budget = budget_bytes.saturating_sub(canvas_rgb_bytes);
    let known_scene_bytes: u64 = scenes
        .iter()
        .fold(0u64, |acc, s| acc.saturating_add(s.content.known_rgba_bytes()));
    if known_scene_bytes > scene_budget {
        return Err(format!(
            "Total scene memory ({known_scene_bytes} bytes across {} scenes) exceeds memory budget ({scene_budget} bytes)",
            scenes.len()
        ));
    }

    // Decode all assigned scenes across the bounded multicore CPU pool with
    // deterministic error ordering and shared aggregate byte accounting: each
    // worker probes its scene's working bytes from the container header,
    // reserves them atomically before allocating, then settles the
    // reservation to the frame's real size, so concurrent workers cannot
    // collectively overshoot the budget.
    let decoded_bytes = AtomicU64::new(0);
    let stop = AtomicBool::new(false);
    let decode_one = |idx: usize| -> R<Frame> {
        let content = &scenes[idx].content;
        let working = probe_scene_working_bytes(content, scene_cap, scene_budget)?;
        decode_reserved_scene(content, idx, scene_cap, working, scene_budget, &decoded_bytes)
    };

    let workers = worker_budget(scenes.len());
    let loaded_scenes: Vec<Option<R<Frame>>> = if workers > 1 {
        let next = AtomicUsize::new(0);
        let slots: Vec<std::sync::Mutex<Option<R<Frame>>>> =
            (0..scenes.len()).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= scenes.len() {
                        break;
                    }
                    let res = decode_one(idx);
                    if res.is_err() {
                        stop.store(true, Ordering::Relaxed);
                    }
                    *slots[idx].lock().unwrap() = Some(res);
                });
            }
        });
        slots
            .into_iter()
            .map(|slot| slot.into_inner().unwrap())
            .collect()
    } else {
        let mut out = Vec::with_capacity(scenes.len());
        for idx in 0..scenes.len() {
            let res = decode_one(idx);
            let failed = res.is_err();
            out.push(Some(res));
            if failed {
                break;
            }
        }
        out
    };
    let mut frames = Vec::with_capacity(scenes.len());
    for (idx, result_opt) in loaded_scenes.into_iter().enumerate() {
        match result_opt {
            Some(Ok(frame)) => frames.push(frame),
            Some(Err(err)) => return Err(err),
            None => {
                return Err(format!(
                    "Scene {idx}: cancelled after earlier scene decode error"
                ))
            }
        }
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
    let rendered_results: Vec<R<Vec<u8>>> = if tile_workers > 1 {
        let next = AtomicUsize::new(0);
        let slots: Vec<std::sync::Mutex<Option<R<Vec<u8>>>>> =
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
    // Release decoded RGBA scene frames before allocating the final RGB canvas.
    drop(frames);

    let mut rendered_tiles = Vec::with_capacity(rendered_results.len());
    for res in rendered_results {
        rendered_tiles.push(res?);
    }

    let canvas_len = usize::try_from(canvas_rgb_bytes)
        .map_err(|_| "Multiview canvas dimensions overflow addressable memory".to_owned())?;
    let mut canvas = try_alloc_zeroed(canvas_len, "multiview RGB canvas")?;
    fill_rect(&mut canvas, width, height, 0, 0, width, height, CANVAS_BACKGROUND);
    let mut tile_metadata = Vec::with_capacity(tiles.len());
    let mut rendered_scenes = 0usize;
    for (idx, tile) in tiles.iter().enumerate() {
        let tile_buf = &rendered_tiles[idx];
        let tile_row_bytes = tile.width as usize * 3;
        if tile.width > 0 && tile.height > 0 {
            for row in 0..tile.height as usize {
                let src_start = row * tile_row_bytes;
                let dst_start = ((tile.y as usize + row) * width as usize + tile.x as usize) * 3;
                canvas[dst_start..dst_start + tile_row_bytes]
                    .copy_from_slice(&tile_buf[src_start..src_start + tile_row_bytes]);
            }
        }
        let (scene_pos, ref label, ref source) = tile_plans[idx];
        if scene_pos.is_some() && tile.width > 0 && tile.height > 0 {
            rendered_scenes += 1;
        }
        tile_metadata.push(tile.to_json(
            if show_labels { Some(label.as_str()) } else { None },
            source.as_deref(),
            scene_pos.is_none(),
        ));
    }
    // Release per-tile buffers before encoding and writing the output file.
    drop(rendered_tiles);

    let (absolute, bytes, format) = write_output(&output, &canvas, width, height, overwrite, budget_bytes)?;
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
fn safe_areas(map: &Map<String, Value>, budget_bytes: u64) -> R<Value> {
    reject_unknown_fields(map, "safe_areas", &SAFE_AREAS_FIELDS)?;
    let source = field_str(map, "source")?
        .ok_or("The safe_areas action needs a source image path")?
        .to_owned();
    let output = field_str(map, "output")?
        .ok_or("The safe_areas action needs an output path")?
        .to_owned();
    let overwrite = field_bool(map, "overwrite")?.unwrap_or(false);
    // Validate output format, path traversal, and symlink escapes before opening source files.
    let _ = parse_output_format(&output)?;
    validate_source_path(&source)?;
    let (guide_color, guide_opacity) = read_guides(map)?;
    let path = Path::new(&source);
    if !overwrite && same_path(Path::new(&output), path) {
        return Err(format!(
            "Output path '{output}' already exists and matches source; pass overwrite: true to replace it"
        ));
    }
    if !path.is_file() {
        return Err(format!("Scene file not found: {}", path.display()));
    }
    let _ = validate_output_writable(&output, overwrite, &[path])?;
    let frame = load_image_file_bounded(
        path,
        None,
        pixel_cap(MAX_SAFE_AREA_PIXELS, budget_bytes),
        budget_bytes,
    )?;
    let (width, height) = (frame.width, frame.height);
    // The RGB canvas allocates while the RGBA frame is still live, so hold
    // both buffers against the budget before converting.
    let peak_bytes = u64::from(width).saturating_mul(u64::from(height)).saturating_mul(7);
    if peak_bytes > budget_bytes {
        return Err(format!(
            "The safe_areas source {width}x{height} requires {peak_bytes} bytes (RGBA frame plus RGB canvas), exceeding memory budget of {budget_bytes} bytes"
        ));
    }
    let mut canvas = frame.to_rgb()?;
    drop(frame);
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
    let (absolute, bytes, format) = write_output(&output, &canvas, width, height, overwrite, budget_bytes)?;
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

/// Run one multiview grid action under an explicit R16 memory budget ceiling.
pub fn operation_with_budget(input: &Value, budget_bytes: Option<u64>) -> R<Value> {
    let map = input
        .as_object()
        .ok_or("The multiview_grid input must be a JSON object")?;
    let action = parse_action(map)?;
    let effective_budget = budget_bytes.unwrap_or_else(default_operation_budget_bytes);
    match action {
        "status" => status(map),
        "layouts" => layouts(map),
        "render" => render(map, effective_budget),
        "safe_areas" => safe_areas(map, effective_budget),
        other => Err(format!(
            "Unknown action '{other}'; expected one of status, layouts, render, safe_areas"
        )),
    }
}

/// Run one multiview grid action.
///
/// The accepted actions are `status`, `layouts`, `render` and `safe_areas`.
/// Every action enforces its strict per-action field allowlist, rejects null or
/// blank values, validates output extensions, path traversal and overwrite rules
/// before touching the filesystem, and refuses unknown actions, invalid
/// dimensions, oversized scenes, decompression bombs, out-of-range tile indices,
/// and missing source files with a clear error.
pub fn operation(input: &Value) -> R<Value> {
    operation_with_budget(input, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    static SCRATCH: AtomicUsize = AtomicUsize::new(0);

    fn fixture_encoder(idat: &mut Vec<u8>) -> ZlibFixedEncoder<impl FnMut(&[u8]) -> R<()> + '_> {
        ZlibFixedEncoder::new(|data| {
            idat.extend_from_slice(data);
            Ok(())
        }).unwrap()
    }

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
            let decoded = inflate_zlib(compressed, expected.len()).expect("the zlib stream inflates");
            assert_eq!(&decoded, expected, "the decoded bytes differ");
        }
        // A corrupt Adler-32 is caught.
        let mut corrupt = hex("789ccb2dcd29c92ccb4c2d57482fca4c51284e4ecd4b55c8494c4acd295648cc4b512849ccc9a95448ca2f4a492d2ace1dee8a015c55668b");
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xFF;
        assert!(inflate_zlib(&corrupt, 1024).is_err());
    }

    #[test]
    fn the_png_round_trip_is_exact() {
        let width = 37u32;
        let height = 11u32;
        let frame = solid_frame(width, height, [0x20, 0x80, 0xE0]);
        let rgb = frame.to_rgb().expect("the RGB buffer allocates");
        let mut png = Vec::new();
        encode_compressed_rgb_png(&mut png, width, height, &rgb).expect("compressed PNG encodes");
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
    fn bitmap_mask_layouts_and_reserved_alpha_agree_across_both_actions() {
        let dir = scratch_dir("bitmap-masks");
        let path = dir.join("source.bmp");
        for (dib, offset, compression, alpha, expected) in [
            (40u32, 54u32, 0u32, 0u8, 255u8), // BGRX
            (40, 66, 3, 0, 255), // three DWORDs, pixels immediately follow
            (40, 70, 3, 80, 80), // legacy fourth mask
            (52, 66, 3, 0, 255),
            (108, 122, 3, 255, 255),
            (124, 138, 3, 0, 0), // explicit zero alpha stays transparent
        ] {
            let mut bmp = vec![0u8; offset as usize];
            bmp[..2].copy_from_slice(b"BM");
            bmp[2..6].copy_from_slice(&(offset + 4).to_le_bytes());
            bmp[10..14].copy_from_slice(&offset.to_le_bytes());
            bmp[14..18].copy_from_slice(&dib.to_le_bytes());
            bmp[18..22].copy_from_slice(&1i32.to_le_bytes());
            bmp[22..26].copy_from_slice(&(-1i32).to_le_bytes());
            bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
            bmp[28..30].copy_from_slice(&32u16.to_le_bytes());
            bmp[30..34].copy_from_slice(&compression.to_le_bytes());
            if compression == 3 {
                bmp[54..58].copy_from_slice(&0xff0000u32.to_le_bytes());
                bmp[58..62].copy_from_slice(&0xff00u32.to_le_bytes());
                bmp[62..66].copy_from_slice(&0xffu32.to_le_bytes());
                if offset >= 70 {
                    bmp[66..70].copy_from_slice(&0xff000000u32.to_le_bytes());
                }
            }
            bmp.extend_from_slice(&[0, 0, 255, alpha]);
            fs::write(&path, &bmp).unwrap();
            let budget = bmp.len() as u64 + 4;
            assert_eq!(probe_file_working_bytes(&path, None, 1, budget).unwrap(), budget);
            let frame = load_image_file_bounded(&path, None, 1, budget).unwrap();
            assert_eq!(frame.rgba, [255, 0, 0, expected], "DIB {dib}, offset {offset}");
            for request in [
                json!({"action":"render", "layout":"2x2", "width":32, "height":32,
                    "scenes":[{"source":path}], "show_labels":false, "tally_borders":false,
                    "output":dir.join("grid.ppm"), "overwrite":true}),
                json!({"action":"safe_areas", "source":path, "guide_opacity":0.0,
                    "output":dir.join("guide.ppm"), "overwrite":true}),
            ] {
                let result = operation(&request).unwrap();
                if expected == 255 {
                    let output = read_ppm(Path::new(result["output"].as_str().unwrap())).unwrap();
                    assert_eq!(&output.rgba[..4], &[255, 0, 0, 255]);
                }
            }
            if compression == 0 {
                bmp[18..22].copy_from_slice(&2i32.to_le_bytes());
                bmp.extend_from_slice(&[0, 255, 0, 42]);
                assert_eq!(decode_bmp(&bmp, &path).unwrap().rgba, [255,0,0,0, 0,255,0,42]);
            }
        }
    }

    #[test]
    fn bitmap_file_and_frame_share_the_worker_reservation() {
        let dir = scratch_dir("bitmap-budget");
        let path = dir.join("input.bmp");
        let mut bmp = vec![0u8; 54 + 256 * 256 * 3];
        bmp[..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&256i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&256i32.to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        fs::write(&path, &bmp).unwrap();
        let content = SceneContent::File { path: path.clone(), expected: None };
        let working = probe_scene_working_bytes(&content, MAX_SCENE_PIXELS, 458_806).unwrap();
        assert_eq!(working, 458_806);
        for limit in [400_000, working - 1] {
            assert!(probe_scene_working_bytes(&content, MAX_SCENE_PIXELS, limit).is_err());
            assert!(content.load(MAX_SCENE_PIXELS, limit).is_err());
        }
        let reserved = AtomicU64::new(100);
        // The file changes between probe and load. Spare pool bytes must
        // never let a worker allocate beyond its own reservation.
        bmp.push(0);
        fs::write(&path, &bmp).unwrap();
        let err = decode_reserved_scene(&content, 0, MAX_SCENE_PIXELS, working, 900_000, &reserved)
            .unwrap_err();
        assert!(err.contains("memory budget"), "{err}");
        assert_eq!(reserved.load(Ordering::Acquire), 100);
        let frame = decode_reserved_scene(&content, 0, MAX_SCENE_PIXELS, working + 1, 900_000, &reserved)
            .unwrap();
        assert_eq!(reserved.load(Ordering::Acquire), 100 + frame.rgba.len() as u64);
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

            let err_png = write_png(bad_path.to_str().unwrap(), &[0u8; 12], 2, 2, false).unwrap_err();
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
        // overwrite must not be accepted in saved operation defaults or non-write actions.
        assert!(validate_defaults(json!({"overwrite": true}).as_object().unwrap()).is_err());
        assert!(operation(&json!({"action": "status", "overwrite": true})).is_err());
        assert!(operation(&json!({"action": "layouts", "overwrite": false})).is_err());
        assert!(operation(&json!({"action": "render", "scenes": [{"color": "#FF0000"}], "output": "b.png", "overwrite": null})).is_err());
        assert!(operation(&json!({"action": "render", "scenes": [{"color": "#FF0000"}], "output": "b.png", "overwrite": "true"})).is_err());
    }

    #[test]
    fn overwrite_protection_refuses_existing_files_source_in_place_and_symlinks() {
        let directory = scratch_dir("overwrite-guard");
        let keep_png = directory.join("keep.png");
        fs::write(&keep_png, b"precious-user-bytes").unwrap();

        // 1. render refuses to overwrite an existing file by default and when overwrite=false.
        for payload in [
            json!({
                "action": "render",
                "layout": "2x2",
                "width": 32,
                "height": 16,
                "scenes": [{"color": "#FF0000"}],
                "output": keep_png.to_str().unwrap(),
            }),
            json!({
                "action": "render",
                "layout": "2x2",
                "width": 32,
                "height": 16,
                "scenes": [{"color": "#FF0000"}],
                "output": keep_png.to_str().unwrap(),
                "overwrite": false,
            }),
        ] {
            let err = operation(&payload).unwrap_err();
            assert!(err.contains("already exists"), "{err}");
            assert_eq!(fs::read(&keep_png).unwrap(), b"precious-user-bytes");
        }

        // Passing overwrite: true explicitly replaces the regular file with a valid PNG.
        let replaced = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 32,
            "height": 16,
            "scenes": [{"color": "#00FF00"}],
            "output": keep_png.to_str().unwrap(),
            "overwrite": true,
        }))
        .expect("explicit overwrite: true replaces existing regular file");
        assert_eq!(replaced["format"], "png");
        let decoded = decode_png_file(&keep_png).expect("replaced PNG decodes");
        assert_eq!((decoded.width, decoded.height), (32, 16));

        // 2. safe_areas refuses output == source unless overwrite: true is explicitly passed.
        let victim_ppm = directory.join("victim.ppm");
        let mut ppm = b"P6\n16 8\n255\n".to_vec();
        for _ in 0..16 * 8 {
            ppm.extend_from_slice(&[0x22, 0x44, 0x88]);
        }
        fs::write(&victim_ppm, &ppm).unwrap();

        let err_in_place = operation(&json!({
            "action": "safe_areas",
            "source": victim_ppm.to_str().unwrap(),
            "output": victim_ppm.to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(err_in_place.contains("already exists"), "{err_in_place}");
        assert_eq!(fs::read(&victim_ppm).unwrap(), ppm, "source must remain byte-identical");

        // render also refuses output == scene.source unless overwrite: true is passed.
        let err_scene_same = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 32,
            "height": 16,
            "scenes": [{"source": victim_ppm.to_str().unwrap()}],
            "output": victim_ppm.to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(err_scene_same.contains("already exists"), "{err_scene_same}");
        assert_eq!(fs::read(&victim_ppm).unwrap(), ppm);

        // Explicit overwrite: true allows safe_areas in-place replacement without corrupting source.
        let in_place_ok = operation(&json!({
            "action": "safe_areas",
            "source": victim_ppm.to_str().unwrap(),
            "output": victim_ppm.to_str().unwrap(),
            "overwrite": true,
        }))
        .expect("explicit overwrite: true replaces safe_areas source cleanly");
        assert_eq!(in_place_ok["format"], "ppm");
        let decoded_in_place = read_ppm(&victim_ppm).expect("in-place PPM decodes cleanly");
        assert_eq!((decoded_in_place.width, decoded_in_place.height), (16, 8));

        // 3. Symlink targets (existing and dangling) are ALWAYS refused even with overwrite: true.
        #[cfg(unix)]
        {
            let target_file = directory.join("target_of_link.png");
            fs::write(&target_file, b"untouched-symlink-target").unwrap();
            let link_file = directory.join("link.png");
            std::os::unix::fs::symlink(&target_file, &link_file).unwrap();

            for ov in [false, true] {
                let err = operation(&json!({
                    "action": "render",
                    "layout": "2x2",
                    "width": 32,
                    "height": 16,
                    "scenes": [{"color": "#FF0000"}],
                    "output": link_file.to_str().unwrap(),
                    "overwrite": ov,
                }))
                .unwrap_err();
                assert!(err.to_ascii_lowercase().contains("symlink"), "{err}");
                assert_eq!(fs::read(&target_file).unwrap(), b"untouched-symlink-target");
            }

            let dangling_target = directory.join("never_created.png");
            let dangling_link = directory.join("dangling.png");
            std::os::unix::fs::symlink(&dangling_target, &dangling_link).unwrap();
            for ov in [false, true] {
                let err = operation(&json!({
                    "action": "render",
                    "layout": "2x2",
                    "width": 32,
                    "height": 16,
                    "scenes": [{"color": "#FF0000"}],
                    "output": dangling_link.to_str().unwrap(),
                    "overwrite": ov,
                }))
                .unwrap_err();
                assert!(err.to_ascii_lowercase().contains("symlink"), "{err}");
                assert!(!dangling_target.exists());
            }
        }
    }

    #[test]
    fn path_traversal_and_symlink_directory_escapes_are_rejected_with_zero_bytes_written() {
        let outer = scratch_dir("traversal-outer");
        let work = outer.join("work");
        let outside = outer.join("outside");
        fs::create_dir_all(&work).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let valid_src = work.join("cam.ppm");
        let mut ppm = b"P6\n8 8\n255\n".to_vec();
        ppm.resize(ppm.len() + 8 * 8 * 3, 0x55);
        fs::write(&valid_src, &ppm).unwrap();

        let escape_via_dots = format!("{}/../outside/escaped.png", work.display());
        for bad_out in [
            "../escaped.png",
            "sub/../../escaped.png",
            "..\\escaped.png",
            escape_via_dots.as_str(),
        ] {
            let err = operation(&json!({
                "action": "render",
                "layout": "2x2",
                "width": 32,
                "height": 16,
                "scenes": [{"color": "#FF0000"}],
                "output": bad_out,
                "overwrite": true,
            }))
            .unwrap_err();
            assert!(err.contains("Path traversal"), "{bad_out}: {err}");

            let err_safe = operation(&json!({
                "action": "safe_areas",
                "source": valid_src.to_str().unwrap(),
                "output": bad_out,
                "overwrite": true,
            }))
            .unwrap_err();
            assert!(err_safe.contains("Path traversal"), "{bad_out}: {err_safe}");
        }

        // Source traversal is also refused.
        let bad_src = format!("{}/../work/cam.ppm", work.display());
        let ok_out = work.join("clean.png");
        assert!(operation(&json!({
            "action": "safe_areas",
            "source": bad_src,
            "output": ok_out.to_str().unwrap(),
        }))
        .unwrap_err()
        .contains("Path traversal"));
        assert!(!ok_out.exists());

        #[cfg(unix)]
        {
            let link_dir = work.join("escape_dir");
            std::os::unix::fs::symlink(&outside, &link_dir).unwrap();
            let escaped_out = link_dir.join("via_symlink_dir.png");
            for ov in [false, true] {
                let err = operation(&json!({
                    "action": "render",
                    "layout": "2x2",
                    "width": 32,
                    "height": 16,
                    "scenes": [{"color": "#FF0000"}],
                    "output": escaped_out.to_str().unwrap(),
                    "overwrite": ov,
                }))
                .unwrap_err();
                assert!(err.to_ascii_lowercase().contains("symlink"), "{err}");
            }
        }
        assert_eq!(fs::read_dir(&outside).unwrap().count(), 0, "0 files written outside");
    }

    #[test]
    fn oversized_scenes_ppm_edges_and_aggregate_budget_fail_cleanly_without_oom() {
        let directory = scratch_dir("oversized-guard");
        let out_png = directory.join("never.png");

        // 1. P2-1: 16384x16384 pattern scene (1 GiB RGBA) is refused immediately.
        let err = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 36,
            "scenes": [{"pattern": "bars", "width": 16384, "height": 16384}],
            "output": out_png.to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(err.contains("exceed maximum budget"), "{err}");
        assert!(!out_png.exists());

        // 2. P3-3 + P2-1: PPM source exceeding MAX_CANVAS_EDGE (20000x1) or MAX_SCENE_PIXELS (16384x16384 header) is refused at header parse.
        let wide_ppm = directory.join("wide.ppm");
        let mut wide_bytes = b"P6\n20000 1\n255\n".to_vec();
        wide_bytes.resize(wide_bytes.len() + 20_000 * 3, 0x80);
        fs::write(&wide_ppm, &wide_bytes).unwrap();
        let err_wide = operation(&json!({
            "action": "safe_areas",
            "source": wide_ppm.to_str().unwrap(),
            "output": out_png.to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(err_wide.contains("exceed maximum edge"), "{err_wide}");
        assert!(!out_png.exists());

        let huge_header_ppm = directory.join("huge_header.ppm");
        fs::write(&huge_header_ppm, b"P6\n16384 16384\n255\n").unwrap();
        let err_huge = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 36,
            "scenes": [{"source": huge_header_ppm.to_str().unwrap()}],
            "output": out_png.to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(err_huge.contains("exceed maximum budget"), "{err_huge}");
        assert!(!out_png.exists());

        // 3. R16 aggregate scene memory budget enforcement via operation_with_budget.
        let four_4k_scenes: Vec<Value> = (0..4)
            .map(|_| json!({"pattern": "bars", "width": 3840, "height": 2160}))
            .collect();
        // 4 * 3840 * 2160 * 4 = 132.7 MiB > 32 MiB explicit R16 budget.
        let err_budget = operation_with_budget(
            &json!({
                "action": "render",
                "layout": "2x2",
                "width": 64,
                "height": 36,
                "scenes": four_4k_scenes,
                "output": out_png.to_str().unwrap(),
            }),
            Some(32 << 20),
        )
        .unwrap_err();
        assert!(err_budget.contains("memory budget"), "{err_budget}");
        assert!(!out_png.exists());
    }

    #[test]
    fn png_decompression_bomb_is_refused_at_declared_ihdr_byte_bound() {
        let directory = scratch_dir("png-bomb");
        let bomb_path = directory.join("bomb.png");
        let out_path = directory.join("out.png");

        // Build a 1x1 8-bit RGB IHDR (declared raw scanline size = 1 * (1 + 3) = 4 bytes)
        // paired with a high-ratio LZ77 Fixed-Huffman zlib IDAT stream inflating to 2 MiB of zeros.
        let mut bomb_idat = Vec::new();
        let mut enc = fixture_encoder(&mut bomb_idat);
        let chunk = [0u8; 32_768];
        for _ in 0..64 {
            enc.push(&chunk).unwrap(); // 2 MiB uncompressed -> ~6 KiB compressed IDAT
        }
        enc.finish().unwrap();
        assert!(bomb_idat.len() < 16_384, "compressed bomb IDAT is tiny: {}", bomb_idat.len());

        let mut png = PNG_SIGNATURE.to_vec();
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&1u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&1u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 2; // RGB -> 4 bytes expected raw stream
        append_png_chunk(&mut png, b"IHDR", &ihdr).unwrap();
        append_png_chunk(&mut png, b"IDAT", &bomb_idat).unwrap();
        append_png_chunk(&mut png, b"IEND", &[]).unwrap();
        fs::write(&bomb_path, &png).unwrap();

        let err_direct = decode_png_file(&bomb_path).unwrap_err();
        assert!(err_direct.contains("exceeds declared image data cap"), "{err_direct}");

        let err_safe = operation(&json!({
            "action": "safe_areas",
            "source": bomb_path.to_str().unwrap(),
            "output": out_path.to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(err_safe.contains("exceeds declared image data cap"), "{err_safe}");
        assert!(!out_path.exists());

        let err_render = operation(&json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 36,
            "scenes": [{"source": bomb_path.to_str().unwrap()}],
            "output": out_path.to_str().unwrap(),
        }))
        .unwrap_err();
        assert!(err_render.contains("exceeds declared image data cap"), "{err_render}");
        assert!(!out_path.exists());
    }

    #[test]
    fn p3_tile_assignment_decoders_unicode_downscale_compression_and_zero_area_tiles() {
        let directory = scratch_dir("p3-fixes");

        // 1. P3-2: Order-independent explicit vs implicit tile assignment.
        let out_a = directory.join("order_a.png");
        let res_a = operation(&json!({
            "action": "render",
            "layout": "8_horizontal_bottom",
            "width": 320,
            "height": 180,
            "scenes": [
                {"color": "#FF0000"},
                {"color": "#00FF00", "tile": 0}
            ],
            "output": out_a.to_str().unwrap(),
        }))
        .expect("implicit scene yields to later explicit tile 0");
        assert_eq!(res_a["scenes"], 2);
        assert_eq!(res_a["tiles"][0]["source"], "#00FF00");
        assert_eq!(res_a["tiles"][1]["source"], "#FF0000");

        // 2. P3-4: PNG renamed .ppm produces a clear PPM header error, and 32-bit BMP mask does not overflow.
        let fake_ppm = directory.join("renamed.ppm");
        fs::copy(&out_a, &fake_ppm).unwrap();
        let err_ppm = read_ppm(&fake_ppm).unwrap_err();
        assert!(err_ppm.contains("only binary P6 PPM is supported"), "{err_ppm}");
        assert!(!err_ppm.contains("utf-8"), "{err_ppm}");

        let mut bmp32 = Vec::new();
        bmp32.extend_from_slice(b"BM");
        bmp32.extend_from_slice(&[0u8; 8]);
        bmp32.extend_from_slice(&70u32.to_le_bytes()); // data offset after 14 + 40 + 16 masks
        bmp32.extend_from_slice(&40u32.to_le_bytes()); // BITMAPINFOHEADER
        bmp32.extend_from_slice(&1i32.to_le_bytes());
        bmp32.extend_from_slice(&1i32.to_le_bytes());
        bmp32.extend_from_slice(&1u16.to_le_bytes());
        bmp32.extend_from_slice(&32u16.to_le_bytes());
        bmp32.extend_from_slice(&3u32.to_le_bytes()); // BI_BITFIELDS
        bmp32.extend_from_slice(&[0u8; 20]);
        bmp32.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // 32-bit wide red mask
        bmp32.extend_from_slice(&0x0000_FF00u32.to_le_bytes());
        bmp32.extend_from_slice(&0x0000_00FFu32.to_le_bytes());
        bmp32.extend_from_slice(&0x0000_0000u32.to_le_bytes());
        bmp32.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        let bmp_frame = decode_bmp(&bmp32, Path::new("wide_mask.bmp")).expect("32-bit mask decodes without overflow");
        assert_eq!(bmp_frame.rgba[0], 255);

        // 3. P3-5: Non-ASCII Unicode labels render visible white glyph pixels inside the pill.
        let mut label_canvas = vec![0x30u8; 160 * 60 * 3];
        let label_tile = Tile {
            index: 0,
            role: TileRole::Scene,
            x: 0,
            y: 0,
            width: 160,
            height: 60,
        };
        draw_label(&mut label_canvas, 160, 60, &label_tile, "日本語カメラ");
        assert!(
            label_canvas.chunks_exact(3).any(|px| px == [255, 255, 255]),
            "Unicode label must draw visible white glyph pixels"
        );

        // 4. P3-6: Area-averaging downscale anti-aliases 2x checkerboard and 1080p PNG compresses tightly.
        let mut checker_rgba = vec![0u8; 4 * 4 * 4];
        for y in 0..4usize {
            for x in 0..4usize {
                let v = if (x + y) % 2 == 0 { 0u8 } else { 255u8 };
                let idx = (y * 4 + x) * 4;
                checker_rgba[idx] = v;
                checker_rgba[idx + 1] = v;
                checker_rgba[idx + 2] = v;
                checker_rgba[idx + 3] = 255;
            }
        }
        let checker = Frame { width: 4, height: 4, rgba: checker_rgba };
        let mut down_canvas = vec![0u8; 2 * 2 * 3];
        let down_tile = Tile { index: 0, role: TileRole::Scene, x: 0, y: 0, width: 2, height: 2 };
        blit_frame(&mut down_canvas, 2, 2, &checker, &down_tile);
        assert!(
            (126..=129).contains(&down_canvas[0]),
            "2x downscale of 0/255 checkerboard must area-average to ~128, got {}",
            down_canvas[0]
        );

        let hd_png = directory.join("hd1080.png");
        let hd_res = operation(&json!({
            "action": "render",
            "layout": "8_horizontal_top",
            "width": 1920,
            "height": 1080,
            "scenes": [{"pattern": "bars"}, {"pattern": "gradient"}],
            "output": hd_png.to_str().unwrap(),
        }))
        .expect("1080p compressed PNG renders");
        let hd_bytes = hd_res["bytes"].as_u64().unwrap();
        assert!(
            hd_bytes < 300_000,
            "1080p PNG must use deflate compression (<300 KB, got {hd_bytes} bytes)"
        );

        // 5. P3-10: Zero-area tile on 1x1 24_scenes does not count as a rendered scene.
        let tiny_png = directory.join("tiny_1x1.png");
        let tiny_res = operation(&json!({
            "action": "render",
            "layout": "24_scenes",
            "width": 1,
            "height": 1,
            "scenes": [{"color": "#FF0000", "tile": 1}],
            "output": tiny_png.to_str().unwrap(),
        }))
        .expect("1x1 24_scenes renders without panic");
        assert_eq!(tiny_res["scenes"], 0, "0-area tile must report 0 rendered scenes");
    }

    #[test]
    fn png_working_bytes_counts_the_defilter_samples_buffer() {
        // The working set of one PNG decode carries the RGBA frame, the
        // inflated raw scanlines and the defiltered samples buffer.
        assert_eq!(png_working_bytes(256, 3, 784, 181, 124), 256 * 4 + 784 + 256 * 3 + 181 + 124);
        assert_eq!(png_working_bytes(0, 3, 0, 0, 0), 0);
    }

    #[test]
    fn scene_probes_match_the_decoder_budget_gate() {
        let directory = scratch_dir("scene-probes");

        // Solid and pattern scenes report their exact frame size.
        let solid = SceneContent::Solid { rgb: [1, 2, 3] };
        assert_eq!(
            probe_scene_working_bytes(&solid, MAX_SCENE_PIXELS, UNBOUNDED_BUDGET_BYTES).unwrap(),
            64 * 36 * 4
        );
        let pattern = SceneContent::Pattern {
            pattern: Pattern::Bars,
            size: (16, 8),
        };
        assert_eq!(
            probe_scene_working_bytes(&pattern, MAX_SCENE_PIXELS, UNBOUNDED_BUDGET_BYTES)
                .unwrap(),
            16 * 8 * 4
        );

        // A PPM file scene reports the RGBA frame size from its header alone.
        let ppm = directory.join("scene.ppm");
        let mut ppm_bytes = b"P6\n4 2\n255\n".to_vec();
        ppm_bytes.resize(ppm_bytes.len() + 4 * 2 * 3, 0x70);
        fs::write(&ppm, &ppm_bytes).unwrap();
        let ppm_content = SceneContent::File {
            path: ppm.clone(),
            expected: None,
        };
        let ppm_working = 4 * 2 * 4;
        assert_eq!(
            probe_scene_working_bytes(&ppm_content, MAX_SCENE_PIXELS, UNBOUNDED_BUDGET_BYTES)
                .unwrap(),
            ppm_working
        );
        // The decoder accepts exactly the probed budget and one byte less refuses.
        let decoded = load_image_file_bounded(&ppm, None, MAX_SCENE_PIXELS, ppm_working).unwrap();
        assert_eq!((decoded.width, decoded.height), (4, 2));
        let tight =
            load_image_file_bounded(&ppm, None, MAX_SCENE_PIXELS, ppm_working - 1).unwrap_err();
        assert!(tight.contains("exceeding memory budget"), "{tight}");

        // The PNG reservation includes the file and both compressed chunks.
        let png = directory.join("scene.png");
        let mut idat = Vec::new();
        let mut encoder = fixture_encoder(&mut idat);
        for _ in 0..2 {
            let mut line = vec![0u8];
            line.extend(std::iter::repeat(0x5A).take(4 * 3));
            encoder.push(&line).unwrap();
        }
        encoder.finish().unwrap();
        let mut png_bytes = PNG_SIGNATURE.to_vec();
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&4u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&2u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 2;
        append_png_chunk(&mut png_bytes, b"IHDR", &ihdr).unwrap();
        append_png_chunk(&mut png_bytes, b"IDAT", &idat[..2]).unwrap();
        append_png_chunk(&mut png_bytes, b"IDAT", &idat[2..]).unwrap();
        append_png_chunk(&mut png_bytes, b"IEND", &[]).unwrap();
        fs::write(&png, &png_bytes).unwrap();
        let png_content = SceneContent::File {
            path: png.clone(),
            expected: None,
        };
        let png_working = 8 * 4 + 2 * (4 * 3 + 1) + 8 * 3 + png_bytes.len() as u64 + idat.len() as u64;
        assert_eq!(
            probe_scene_working_bytes(&png_content, MAX_SCENE_PIXELS, UNBOUNDED_BUDGET_BYTES)
                .unwrap(),
            png_working
        );
        let decoded = load_image_file_bounded(&png, None, MAX_SCENE_PIXELS, png_working).unwrap();
        assert_eq!((decoded.width, decoded.height), (4, 2));
        let tight =
            load_image_file_bounded(&png, None, MAX_SCENE_PIXELS, png_working - 1).unwrap_err();
        assert!(tight.contains("exceeding memory budget"), "{tight}");
    }

    #[test]
    fn parallel_scene_decode_reserves_before_allocating() {
        let directory = scratch_dir("reservation");
        let scene = |name: &str, level: u8| {
            let path = directory.join(name);
            let mut idat = Vec::new();
            let mut encoder = fixture_encoder(&mut idat);
            for _ in 0..64 {
                let mut line = vec![0u8];
                line.extend(std::iter::repeat(level).take(64 * 3));
                encoder.push(&line).unwrap();
            }
            encoder.finish().unwrap();
            let mut png = PNG_SIGNATURE.to_vec();
            let mut ihdr = [0u8; 13];
            ihdr[0..4].copy_from_slice(&64u32.to_be_bytes());
            ihdr[4..8].copy_from_slice(&64u32.to_be_bytes());
            ihdr[8] = 8;
            ihdr[9] = 2;
            append_png_chunk(&mut png, b"IHDR", &ihdr).unwrap();
            append_png_chunk(&mut png, b"IDAT", &idat).unwrap();
            append_png_chunk(&mut png, b"IEND", &[]).unwrap();
            fs::write(&path, &png).unwrap();
            path
        };
        let first = scene("first.png", 0x40);
        let second = scene("second.png", 0x80);

        let working = |path: &Path| {
            let file = fs::metadata(path).unwrap().len();
            41024 + file + (file - 57) // frame + scanlines + samples + file + IDAT
        };
        let both = working(&first) + working(&second);
        // A 64x36 canvas costs 6912 bytes of RGB and 13824 bytes of peak.
        let canvas_rgb = 64 * 36 * 3;

        let input = |output: &Path| {
            json!({
                "action": "render",
                "layout": "2x2",
                "width": 64,
                "height": 36,
                "scenes": [
                    {"source": first.to_str().unwrap()},
                    {"source": second.to_str().unwrap()}
                ],
                "output": output.to_str().unwrap(),
            })
        };

        // A pool budget that carries exactly one scene's working bytes: the
        // second worker's reservation must fail without allocating.
        let tight = directory.join("tight.ppm");
        let err = operation_with_budget(&input(&tight), Some(canvas_rgb + working(&first) + 1000))
            .unwrap_err();
        assert!(err.contains("aggregate scene memory"), "{err}");
        assert!(!tight.exists());

        // The same scenes render when the pool carries both reservations.
        let roomy = operation_with_budget(&input(&tight), Some(canvas_rgb + both))
            .expect("both scenes reserve within the roomy budget");
        assert_eq!(roomy["scenes"], 2);
        assert!(tight.exists());
    }

    #[test]
    fn yolo_budget_lifts_the_pixel_caps_to_the_container_maximum() {
        // The helper lifts a bounded cap only under an unbounded budget.
        assert_eq!(
            pixel_cap(MAX_SCENE_PIXELS, DEFAULT_MULTIVIEW_BUDGET_BYTES),
            MAX_SCENE_PIXELS
        );
        assert_eq!(
            pixel_cap(MAX_SAFE_AREA_PIXELS, DEFAULT_MULTIVIEW_BUDGET_BYTES),
            MAX_SAFE_AREA_PIXELS
        );
        assert_eq!(
            pixel_cap(MAX_SCENE_PIXELS, UNBOUNDED_BUDGET_BYTES),
            MAX_CONTAINER_PIXELS
        );
        assert_eq!(
            pixel_cap(MAX_SAFE_AREA_PIXELS, UNBOUNDED_BUDGET_BYTES),
            MAX_CONTAINER_PIXELS
        );

        let directory = scratch_dir("yolo-caps");
        // 9000x4000 = 36000000 pixels: above the bounded scene cap
        // (8192*4320 = 35389440) and below the container maximum.
        let out = directory.join("yolo.png");
        let input = json!({
            "action": "render",
            "layout": "2x2",
            "width": 64,
            "height": 36,
            "scenes": [{"pattern": "bars", "width": 9000, "height": 4000}],
            "output": out.to_str().unwrap(),
        });
        let bounded = operation_with_budget(&input, Some(DEFAULT_MULTIVIEW_BUDGET_BYTES))
            .unwrap_err();
        assert!(bounded.contains("exceed maximum budget"), "{bounded}");
        assert!(!out.exists());
        let yolo = operation_with_budget(&input, Some(UNBOUNDED_BUDGET_BYTES))
            .expect("YOLO lifts the scene pixel cap to the container maximum");
        assert_eq!(yolo["scenes"], 1);
        assert!(out.exists());
    }

    #[test]
    fn png_encoder_charges_bounded_workspace_and_streams_noisy_images() {
        let dir = scratch_dir("encoder-budget");
        let source = dir.join("noise.ppm");
        let output = dir.join("grid.png");
        let mut image = b"P6\n256 256\n255\n".to_vec();
        let mut state = 1u32;
        for _ in 0..256 * 256 * 3 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            image.push((state >> 24) as u8);
        }
        fs::write(&source, &image).unwrap();
        let peak = png_encode_peak(256, 256);
        let safe = json!({"action":"safe_areas", "source":source, "output":output,
            "guide_opacity":0.0, "overwrite":true});
        let render = json!({"action":"render", "layout":"2x2", "width":256, "height":256,
            "scenes":[{"source":source}], "output":output, "overwrite":true});
        for input in [&render, &safe] {
            fs::write(&output, b"existing").unwrap();
            for limit in [500_000, peak - 1] {
                let error = operation_with_budget(input, Some(limit)).unwrap_err();
                assert!(error.contains("PNG encoding"), "{error}");
                assert_eq!(fs::read(&output).unwrap(), b"existing");
            }
            let result = operation_with_budget(input, Some(peak)).unwrap();
            assert_eq!(result["bytes"], fs::metadata(&output).unwrap().len());
        }
        let bytes = fs::read(&output).unwrap();
        let mut pos = 8;
        let mut chunks = 0;
        while pos < bytes.len() {
            let size = be_u32(&bytes[pos..pos + 4]) as usize;
            if &bytes[pos + 4..pos + 8] == b"IDAT" {
                assert!(size <= PNG_CHUNK_BYTES);
                chunks += 1;
            }
            pos += size + 12;
        }
        assert!(chunks > 1);
        let working = probe_file_working_bytes(&output, None, MAX_SCENE_PIXELS, u64::MAX).unwrap();
        assert!(load_image_file_bounded(&output, None, MAX_SCENE_PIXELS, working - 1).is_err());
        let decoded = load_image_file_bounded(&output, None, MAX_SCENE_PIXELS, working).unwrap();
        assert_eq!(decoded, read_ppm(&source).unwrap());
    }

    #[test]
    fn safe_areas_holds_the_rgb_canvas_against_the_budget() {
        let directory = scratch_dir("safe-areas-peak");
        let source = directory.join("source.ppm");
        // 4096x2048: the RGBA frame is 33554432 bytes and the RGB canvas
        // 25165824, so the pair peaks at 58720256 bytes.
        let mut ppm = b"P6\n4096 2048\n255\n".to_vec();
        ppm.resize(ppm.len() + 4096 * 2048 * 3, 0x30);
        fs::write(&source, &ppm).unwrap();
        let output = directory.join("safe.png");
        let input = json!({
            "action": "safe_areas",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
        });

        // 50 MiB carries the frame alone but not the frame plus canvas.
        let err = operation_with_budget(&input, Some(50 << 20)).unwrap_err();
        assert!(err.contains("RGBA frame plus RGB canvas"), "{err}");
        assert!(!output.exists());

        // 60 MiB carries both and renders.
        let result = operation_with_budget(&input, Some(60 << 20))
            .expect("60 MiB carries the frame plus the canvas");
        assert_eq!(result["width"], 4096);
        assert_eq!(result["height"], 2048);
        assert!(output.exists());
    }

    #[test]
    fn safe_areas_refuses_a_source_above_the_bounded_pixel_cap() {
        let directory = scratch_dir("safe-areas-cap");
        let source = directory.join("source.ppm");
        // 8193x8193 exceeds the bounded safe-area cap (8192x8192); the header
        // alone is enough because the cap refuses before any pixel is read.
        fs::write(&source, b"P6\n8193 8193\n255\n").unwrap();
        let err = operation_with_budget(
            &json!({
                "action": "safe_areas",
                "source": source.to_str().unwrap(),
                "output": directory.join("safe.png").to_str().unwrap(),
            }),
            Some(DEFAULT_MULTIVIEW_BUDGET_BYTES),
        )
        .unwrap_err();
        assert!(err.contains("exceed maximum budget"), "{err}");
        assert!(!directory.join("safe.png").exists());
    }

    #[test]
    fn png_trns_accepts_spec_two_byte_and_six_byte_keys() {
        let directory = scratch_dir("trns-spec");
        let store_rows = |rows: &[&[u8]]| -> Vec<u8> {
            let mut idat = Vec::new();
            let mut encoder = fixture_encoder(&mut idat);
            for row in rows {
                let mut line = vec![0u8];
                line.extend_from_slice(row);
                encoder.push(&line).unwrap();
            }
            encoder.finish().unwrap();
            idat
        };
        let build_png = |width: u32, height: u32, depth: u8, color: u8, trns: &[u8], idat: &[u8]| {
            let mut png = PNG_SIGNATURE.to_vec();
            let mut ihdr = [0u8; 13];
            ihdr[0..4].copy_from_slice(&width.to_be_bytes());
            ihdr[4..8].copy_from_slice(&height.to_be_bytes());
            ihdr[8] = depth;
            ihdr[9] = color;
            append_png_chunk(&mut png, b"IHDR", &ihdr).unwrap();
            append_png_chunk(&mut png, b"tRNS", trns).unwrap();
            append_png_chunk(&mut png, b"IDAT", idat).unwrap();
            append_png_chunk(&mut png, b"IEND", &[]).unwrap();
            png
        };
        let decode = |bytes: &[u8], name: &str| {
            let path = directory.join(name);
            fs::write(&path, bytes).unwrap();
            decode_png_bounded(
                &fs::read(&path).unwrap(),
                &path,
                MAX_SAFE_AREA_PIXELS,
                DEFAULT_MULTIVIEW_BUDGET_BYTES,
            )
            .expect("the PNG decodes")
        };

        // Grayscale, spec two-byte tRNS key in the right-justified form.
        let gray = decode(
            &build_png(2, 1, 8, 0, &[0x00, 0x2A], &store_rows(&[&[0x2A, 0x77]])),
            "gray_trns.png",
        );
        assert_eq!(gray.rgba[3], 0, "the two-byte key must make 0x2A transparent");
        assert_eq!(gray.rgba[7], 255, "the other sample stays opaque");
        let black = decode(
            &build_png(1, 1, 8, 0, &[0, 255], &store_rows(&[&[0]])),
            "gray_black.png",
        );
        assert_eq!(black.rgba, [0, 0, 0, 255]);

        // The same key in the left-justified and byte-scaled forms.
        for key in [&[0x2A, 0x00][..], &[0x2A, 0x2A][..]] {
            let frame = decode(
                &build_png(2, 1, 8, 0, key, &store_rows(&[&[0x2A, 0x77]])),
                "gray_trns_left.png",
            );
            assert_eq!(frame.rgba[3], 0, "the key must match the sample");
        }

        // Sixteen-bit grayscale, spec two-byte key equal to the full sample.
        let gray16 = decode(
            &build_png(
                2,
                1,
                16,
                0,
                &[0x12, 0x34],
                &store_rows(&[&[0x12, 0x34, 0x56, 0x78]]),
            ),
            "gray16_trns.png",
        );
        assert_eq!(gray16.rgba[3], 0);
        assert_eq!(gray16.rgba[7], 255);
        let near_gray = decode(
            &build_png(1, 1, 16, 0, &[0x12, 0x34], &store_rows(&[&[0x12, 0x35]])),
            "gray_low_byte.png",
        );
        assert_eq!(near_gray.rgba[3], 255);

        // RGB, spec six-byte tRNS key, one two-byte channel per pair.
        let rgb = decode(
            &build_png(
                2,
                1,
                8,
                2,
                &[0x00, 0x11, 0x00, 0x22, 0x00, 0x33],
                &store_rows(&[&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66]]),
            ),
            "rgb_trns.png",
        );
        assert_eq!(rgb.rgba[3], 0, "the six-byte key must make the first pixel transparent");
        assert_eq!(rgb.rgba[7], 255, "the other pixel stays opaque");
        let zero_channels = decode(
            &build_png(3, 1, 8, 2, &[0, 170, 0, 187, 0, 204],
                &store_rows(&[&[0, 0, 0, 170, 0, 204, 170, 187, 204]])),
            "zero_channels.png",
        );
        assert_eq!(zero_channels.rgba, [0, 0, 0, 255, 170, 0, 204, 255, 170, 187, 204, 0]);
        let rgb16 = decode(
            &build_png(2, 1, 16, 2, &[1, 2, 3, 4, 5, 6],
                &store_rows(&[&[1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 7]])),
            "rgb_low_byte.png",
        );
        assert_eq!(rgb16.rgba, [1, 3, 5, 0, 1, 3, 5, 255]);

        // The legacy one-byte and three-byte forms keep working.
        let legacy_gray = decode(
            &build_png(2, 1, 8, 0, &[0x2A], &store_rows(&[&[0x2A, 0x77]])),
            "gray_legacy.png",
        );
        assert_eq!(legacy_gray.rgba[3], 0);
        let legacy_rgb = decode(
            &build_png(
                2,
                1,
                8,
                2,
                &[0x11, 0x22, 0x33],
                &store_rows(&[&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66]]),
            ),
            "rgb_legacy.png",
        );
        assert_eq!(legacy_rgb.rgba[3], 0);
        assert_eq!(legacy_rgb.rgba[7], 255);

        // A key that matches nothing leaves every pixel opaque.
        let opaque = decode(
            &build_png(
                2,
                1,
                8,
                2,
                &[0x00, 0x99, 0x00, 0x99, 0x00, 0x99],
                &store_rows(&[&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66]]),
            ),
            "rgb_nomatch.png",
        );
        assert_eq!(opaque.rgba[3], 255);
        assert_eq!(opaque.rgba[7], 255);
    }

    #[test]
    fn png_preset_dictionary_is_rejected_without_replacing_output() {
        let directory = scratch_dir("dictionary");
        let source = directory.join("dictionary.png");
        let output = directory.join("keep.ppm");
        let mut png = PNG_SIGNATURE.to_vec();
        append_png_chunk(&mut png, b"IHDR", &[0,0,0,1, 0,0,0,1, 8,2,0,0,0]).unwrap();
        // Valid header check digit, dictionary ID, stored block and Adler checksum.
        let mut stream = vec![0x78, 0xbb, 0,0,0,1, 1,4,0,0xfb,0xff, 0,1,2,3];
        stream.extend_from_slice(&adler32(&[0,1,2,3]).to_be_bytes());
        append_png_chunk(&mut png, b"IDAT", &stream).unwrap();
        append_png_chunk(&mut png, b"IEND", &[]).unwrap();
        fs::write(&source, png).unwrap();
        fs::write(&output, b"previous").unwrap();
        let error = operation(&json!({
            "action":"safe_areas", "source":source, "output":output, "overwrite":true
        })).unwrap_err();
        assert!(error.contains("FDICT=1"), "{error}");
        assert_eq!(fs::read(output).unwrap(), b"previous");
    }

    #[test]
    fn the_encoder_emits_the_average_filter_when_it_wins() {
        let directory = scratch_dir("avg-filter");
        // Row 0 keeps red 200 over black; row 1 keeps red 100 over black.
        // On row 1 the Average predictor (left+up)/2 = 100 matches the pixel
        // exactly while Sub, Up and Paeth each miss by 100.
        let canvas: [u8; 18] = [
            200, 0, 0, 0, 0, 0, 0, 0, 0, 100, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let mut png = Vec::new();
        encode_compressed_rgb_png(&mut png, 3, 2, &canvas).expect("the PNG encodes");
        let path = directory.join("avg.png");
        fs::write(&path, &png).unwrap();
        let decoded = decode_png_file(&path).expect("the PNG decodes");
        assert_eq!((decoded.width, decoded.height), (3, 2));
        assert_eq!(&decoded.rgba[0..4], &[200, 0, 0, 255]);
        assert_eq!(&decoded.rgba[12..16], &[100, 0, 0, 255]);

        // The second scanline carries filter byte 3 (Average).
        let mut idat = Vec::new();
        let mut position = 8usize;
        while position + 8 <= png.len() {
            let length =
                u32::from_be_bytes(png[position..position + 4].try_into().unwrap()) as usize;
            let kind = [
                png[position + 4],
                png[position + 5],
                png[position + 6],
                png[position + 7],
            ];
            if &kind == b"IDAT" {
                idat.extend_from_slice(&png[position + 8..position + 8 + length]);
            }
            position += 12 + length;
        }
        let raw = inflate_zlib(&idat, 2 * (1 + 9)).expect("the IDAT inflates");
        assert_eq!(raw[0], 0, "the first row uses the None filter");
        assert_eq!(raw[1 + 9], 3, "the second row uses the Average filter");
    }

    fn hex(text: &str) -> Vec<u8> {
        (0..text.len() / 2)
            .map(|index| u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).unwrap())
            .collect()
    }
}
